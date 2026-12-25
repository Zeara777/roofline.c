#include "quant.h"

#include <string.h>

#include "dequant.h"

bool tc_quant_supported(ggml_type_t t)
{
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K;
}

size_t tc_quant_row_bytes(ggml_type_t t, int K)
{
    if (!tc_quant_supported(t) || K < 0) return 0;
    const size_t qk = ggml_blck_size(t), bytes = ggml_type_size(t);
    if (qk == 0 || (size_t)K % qk != 0) return 0;
    return (size_t)K / qk * bytes;
}

/* One weight, decoded in place from the row that holds it. Element-indexed on
 * purpose: the reference should read like the format description, so a
 * reader checks "which block, which byte" here and nowhere else. The cost — a
 * scale decoded per weight rather than per block — is the reference's to pay.
 *
 * Q8_0: block b = k / 32 sits at b * 34 bytes; its first two bytes are the f16
 * scale d, the next 32 are the int8 weights. w = d * q, exact in fp32. */
static float q8_0_weight(const unsigned char *row, size_t k)
{
    const unsigned char *blk = row + (k / TC_Q8_0_QK) * TC_Q8_0_BYTES;
    uint16_t d16;
    memcpy(&d16, blk, sizeof d16);
    const signed char *qs = (const signed char *)(blk + 2);
    return tc_f16_to_f32(d16) * (float)qs[k % TC_Q8_0_QK];
}

/* Q4_K: superblock k / 256 at 144 bytes each. Within it, weight j = k % 256
 * is in 64-weight group g = j / 64, at i = j % 64: the low nibble of
 * qs[32g + i] for i < 32 (sub-block 2g), the high nibble of qs[32g + i - 32]
 * otherwise (sub-block 2g + 1). w = (d * sc) * q - (dmin * m), where every
 * product is exact (quant.h) and the subtraction rounds once. */
static float q4_k_weight(const unsigned char *row, size_t k)
{
    const unsigned char *blk = row + (k / TC_Q4_K_QK) * TC_Q4_K_BYTES;
    const size_t j = k % TC_Q4_K_QK, g = j / 64, i = j % 64;
    const unsigned sub = (unsigned)(2 * g + (i >= 32 ? 1 : 0));
    uint16_t d16, m16;
    memcpy(&d16, blk, sizeof d16);
    memcpy(&m16, blk + 2, sizeof m16);
    unsigned sc, m;
    tc_q4_k_scale_min(blk + 4, sub, &sc, &m);
    const unsigned char byte = blk[16 + 32 * g + i % 32];
    const unsigned q = i < 32 ? (byte & 15u) : (unsigned)(byte >> 4);
    const float d1 = tc_f16_to_f32(d16) * (float)sc;
    const float m1 = tc_f16_to_f32(m16) * (float)m;
    return d1 * (float)q - m1;
}

/* Q6_K: superblock k / 256 at 210 bytes each, d in its last two. Weight
 * j = k % 256 is in half h = j / 128, at i = j % 128, part p = i / 32, lane
 * l = i % 32; quant.h tabulates which nibble and which bit pair that is. The
 * stored code is q + 32. w = (d * sc) * q, exact. */
static float q6_k_weight(const unsigned char *row, size_t k)
{
    const unsigned char *blk = row + (k / TC_Q6_K_QK) * TC_Q6_K_BYTES;
    const size_t j = k % TC_Q6_K_QK, h = j / 128, i = j % 128, p = i / 32, l = i % 32;
    const unsigned char *ql = blk, *qh = blk + 128;
    const signed char *scales = (const signed char *)(blk + 192);
    uint16_t d16;
    memcpy(&d16, blk + 208, sizeof d16);
    const unsigned char lb = ql[64 * h + 32 * (p & 1) + l];
    const unsigned lo = p < 2 ? (lb & 15u) : (unsigned)(lb >> 4);
    const unsigned hi = ((unsigned)qh[32 * h + l] >> (2 * p)) & 3u;
    const int q = (int)(lo | (hi << 4)) - 32;
    const float d1 = tc_f16_to_f32(d16) * (float)scales[j / 16];
    return d1 * (float)q;
}

typedef float (*weight_fn)(const unsigned char *row, size_t k);

bool tc_ref_linear_q(float *y, const float *x, const void *W, ggml_type_t wt,
                     const float *bias, int M, int N, int K)
{
    if (!tc_quant_supported(wt) || M < 0 || N < 0 || K < 0) return false;
    const size_t row_bytes = tc_quant_row_bytes(wt, K);
    if (row_bytes == 0 && K != 0) return false;      /* K is not whole blocks */

    weight_fn weight;
    switch (wt) {
    case GGML_TYPE_Q8_0: weight = q8_0_weight; break;
    case GGML_TYPE_Q4_K: weight = q4_k_weight; break;
    case GGML_TYPE_Q6_K: weight = q6_k_weight; break;
    default:             return false;   /* unreachable: refused above */
    }

    /* tc_ref_gemm's loop, with B[n,k] replaced by the decoded weight: the same
     * fp32 accumulator, the same sequential k order, the bias after. Indices
     * in size_t for the reason ops.c gives. */
    const size_t Ms = (size_t)M, Ns = (size_t)N, Ks = (size_t)K;
    const unsigned char *Wb = (const unsigned char *)W;
    for (size_t m = 0; m < Ms; m++) {
        for (size_t n = 0; n < Ns; n++) {
            const unsigned char *row = Wb + n * row_bytes;
            float acc = 0.0f;
            for (size_t k = 0; k < Ks; k++) acc += x[m * Ks + k] * weight(row, k);
            y[m * Ns + n] = acc;
        }
    }
    if (bias != NULL)
        for (size_t m = 0; m < Ms; m++)
            for (size_t n = 0; n < Ns; n++) y[m * Ns + n] += bias[n];
    return true;
}

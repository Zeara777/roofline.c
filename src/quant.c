#include "quant.h"

#include <string.h>

#include "dequant.h"

bool tc_quant_supported(ggml_type_t t)
{
    return t == GGML_TYPE_Q8_0;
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

typedef float (*weight_fn)(const unsigned char *row, size_t k);

bool tc_ref_linear_q(float *y, const float *x, const void *W, ggml_type_t wt,
                     const float *bias, int M, int N, int K)
{
    if (!tc_quant_supported(wt) || M < 0 || N < 0 || K < 0) return false;
    const size_t row_bytes = tc_quant_row_bytes(wt, K);
    if (row_bytes == 0 && K != 0) return false;      /* K is not whole blocks */

    weight_fn weight = q8_0_weight;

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

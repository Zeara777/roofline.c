#include "dequant.h"

#include <string.h>

#include "quant.h"

float tc_f16_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;                       /* +/-0 */
        } else {
            /* Subnormal f16. Normalize by shifting the mantissa left until the
             * implicit bit appears, paying one exponent step per shift. fp32
             * has the range to hold every one of these as a normal number. */
            exp = 127u - 15u + 1u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        /* Inf or NaN. The payload is preserved rather than canonicalized, so a
         * NaN that reaches a kernel can still be traced back to its source. */
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }

    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

bool tc_dequant(float *dst, const void *src, size_t n, ggml_type_t t)
{
    switch (t) {
    case GGML_TYPE_F32:
        /* memcpy, not a cast-and-loop: GGUF only guarantees the tensor data
         * section is aligned to general.alignment (32 by default), which is
         * enough for float, but the byte-copy is free and cannot be wrong. */
        memcpy(dst, src, n * sizeof(float));
        return true;

    case GGML_TYPE_F16: {
        const unsigned char *p = (const unsigned char *)src;
        for (size_t i = 0; i < n; i++) {
            uint16_t h;
            memcpy(&h, p + i * 2u, sizeof h);
            dst[i] = tc_f16_to_f32(h);
        }
        return true;
    }

    case GGML_TYPE_Q8_0: {
        /* { f16 d; int8 qs[32]; } per 32 weights, w = d * q. The product is
         * exact in fp32 (11 + 8 significant bits), so this is THE value of
         * each weight — the one quant.h's reference decodes in place. A block
         * loop here and an element-indexed read there: two readings of the
         * layout, which test_quant holds to the same bits. */
        if (n % 32u != 0) return false;
        const unsigned char *p = (const unsigned char *)src;
        for (size_t b = 0; b < n / 32u; b++, p += 34) {
            uint16_t h;
            memcpy(&h, p, sizeof h);
            const float d = tc_f16_to_f32(h);
            const signed char *qs = (const signed char *)(p + 2);
            for (size_t j = 0; j < 32u; j++) dst[b * 32u + j] = d * (float)qs[j];
        }
        return true;
    }

    case GGML_TYPE_Q4_K: {
        /* 144-byte superblocks of 256 weights; the layout is tabulated in
         * quant.h. Group by group, as ggml writes it out: 32 low nibbles for
         * sub-block 2g, then 32 high nibbles of the same bytes for 2g + 1. */
        if (n % 256u != 0) return false;
        const unsigned char *p = (const unsigned char *)src;
        float *o = dst;
        for (size_t b = 0; b < n / 256u; b++, p += 144) {
            uint16_t h;
            memcpy(&h, p, sizeof h);
            const float d = tc_f16_to_f32(h);
            memcpy(&h, p + 2, sizeof h);
            const float dmin = tc_f16_to_f32(h);
            const unsigned char *qs = p + 16;
            for (unsigned g = 0; g < 4; g++, qs += 32) {
                unsigned sc, m;
                tc_q4_k_scale_min(p + 4, 2 * g, &sc, &m);
                const float d1 = d * (float)sc, m1 = dmin * (float)m;
                tc_q4_k_scale_min(p + 4, 2 * g + 1, &sc, &m);
                const float d2 = d * (float)sc, m2 = dmin * (float)m;
                for (size_t i = 0; i < 32u; i++) *o++ = d1 * (float)(qs[i] & 15u) - m1;
                for (size_t i = 0; i < 32u; i++) *o++ = d2 * (float)(qs[i] >> 4) - m2;
            }
        }
        return true;
    }

    case GGML_TYPE_Q6_K: {
        /* 210-byte superblocks of 256 weights; the layout is tabulated in
         * quant.h. Half by half, as ggml writes it out: 32 lanes at a time,
         * each lane giving the four weights l, l + 32, l + 64 and l + 96 that
         * share the byte qh[l]. No min and no rounding. */
        if (n % 256u != 0) return false;
        const unsigned char *p = (const unsigned char *)src;
        float *o = dst;
        for (size_t b = 0; b < n / 256u; b++, p += 210) {
            uint16_t h;
            memcpy(&h, p + 208, sizeof h);
            const float d = tc_f16_to_f32(h);
            const unsigned char *ql = p, *qh = p + 128;
            const signed char *sc = (const signed char *)(p + 192);
            for (unsigned half = 0; half < 2; half++, ql += 64, qh += 32, sc += 8, o += 128) {
                for (size_t l = 0; l < 32u; l++) {
                    const size_t s = l / 16u;
                    const unsigned top = qh[l];
                    const int q0 = (int)((ql[l]       & 15u) | ((top & 3u) << 4)) - 32;
                    const int q1 = (int)((ql[l + 32u] & 15u) | (((top >> 2) & 3u) << 4)) - 32;
                    const int q2 = (int)((unsigned)(ql[l]       >> 4) | (((top >> 4) & 3u) << 4)) - 32;
                    const int q3 = (int)((unsigned)(ql[l + 32u] >> 4) | ((top >> 6) << 4)) - 32;
                    o[l]       = d * (float)sc[s]      * (float)q0;
                    o[l + 32u] = d * (float)sc[s + 2u] * (float)q1;
                    o[l + 64u] = d * (float)sc[s + 4u] * (float)q2;
                    o[l + 96u] = d * (float)sc[s + 6u] * (float)q3;
                }
            }
        }
        return true;
    }

    default:
        /* Everything else, the other quantized types included, has no
         * conversion. Refused, never approximated. */
        return false;
    }
}

const float *tc_dequant_view(const gguf_tensor_t *t, arena_t *a, bool *converted)
{
    if (t == NULL || t->data == NULL) return NULL;

    if (t->type == GGML_TYPE_F32) {
        if (converted) *converted = false;
        return (const float *)t->data;
    }

    float *buf = (float *)arena_alloc(a, t->n_elem * sizeof(float), ARENA_DEFAULT_ALIGN);
    if (buf == NULL) return NULL;
    if (!tc_dequant(buf, t->data, t->n_elem, t->type)) return NULL;

    if (converted) *converted = true;
    return buf;
}

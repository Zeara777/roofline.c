#include "lm_ops.h"

#include <math.h>

void tc_ref_rmsnorm(float *out, const float *x, const float *gamma,
                    int rows, int cols, float eps)
{
    for (size_t r = 0; r < (size_t)rows; r++) {
        const float *in = x + r * (size_t)cols;
        float *o = out + r * (size_t)cols;
        double sum = 0.0;
        for (int c = 0; c < cols; c++) sum += (double)in[c] * (double)in[c];
        const float inv = (float)(1.0 / sqrt(sum / (double)cols + (double)eps));
        for (int c = 0; c < cols; c++) o[c] = in[c] * inv * gamma[c];
    }
}

void tc_ref_swiglu(float *out, const float *gate, const float *up, size_t n)
{
    for (size_t i = 0; i < n; i++)
        out[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

void tc_ref_rope_freqs(double *freq, int head_dim, double base, const float *factor)
{
    for (int i = 0; i < head_dim / 2; i++) {
        freq[i] = pow(base, -2.0 * (double)i / (double)head_dim);
        if (factor != NULL) freq[i] /= (double)factor[i];
    }
}

void tc_ref_rope(float *x, int T, int n_head, int head_dim, int pos0, const double *freq)
{
    const size_t hd = (size_t)head_dim, D = (size_t)n_head * hd;
    for (int t = 0; t < T; t++) {
        for (size_t i = 0; i < hd / 2; i++) {
            const double angle = (double)(pos0 + t) * freq[i];
            const float c = (float)cos(angle), s = (float)sin(angle);
            for (size_t h = 0; h < (size_t)n_head; h++) {
                float *p = x + (size_t)t * D + h * hd + 2 * i;
                const float a = p[0], b = p[1];
                p[0] = a * c - b * s;
                p[1] = a * s + b * c;
            }
        }
    }
}

void tc_ref_attend(float *out, const float *q, const float *k, const float *v,
                   size_t n_key, size_t stride, size_t head_dim, float *scratch)
{
    /* The same arithmetic in the same order as one query of tc_ref_mha. */
    const float scale = 1.0f / sqrtf((float)head_dim);
    float mx = -INFINITY;
    for (size_t s = 0; s < n_key; s++) {
        const float *ks = k + s * stride;
        float acc = 0.0f;
        for (size_t d = 0; d < head_dim; d++) acc += q[d] * ks[d];
        acc *= scale;
        scratch[s] = acc;
        if (acc > mx) mx = acc;
    }
    double sum = 0.0;
    for (size_t s = 0; s < n_key; s++) {
        scratch[s] = expf(scratch[s] - mx);
        sum += (double)scratch[s];
    }
    const float inv = (float)(1.0 / sum);
    for (size_t d = 0; d < head_dim; d++) out[d] = 0.0f;
    for (size_t s = 0; s < n_key; s++) {
        const float w = scratch[s] * inv;
        const float *vs = v + s * stride;
        for (size_t d = 0; d < head_dim; d++) out[d] += w * vs[d];
    }
}

bool tc_ref_gqa(float *out, const float *q, const float *k, const float *v,
                int T, int pos0, int n_head, int n_kv_head, int head_dim, float *scratch)
{
    if (T < 0 || pos0 < 0 || n_head <= 0 || n_kv_head <= 0 || head_dim <= 0 ||
        n_head % n_kv_head != 0) return false;
    const size_t hd = (size_t)head_dim, D = (size_t)n_head * hd, S = (size_t)n_kv_head * hd;
    const size_t share = (size_t)(n_head / n_kv_head);
    for (size_t t = 0; t < (size_t)T; t++)
        for (size_t h = 0; h < (size_t)n_head; h++) {
            const size_t g = h / share * hd;
            tc_ref_attend(out + t * D + h * hd, q + t * D + h * hd, k + g, v + g,
                          (size_t)pos0 + t + 1, S, hd, scratch);
        }
    return true;
}

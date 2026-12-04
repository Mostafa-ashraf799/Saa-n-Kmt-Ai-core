/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#include "../core/sakmt.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

static size_t g_budget;

static int cpu_probe(sk_hw_info *o) {
    memset(o, 0, sizeof *o);
    strncpy(o->name, "cpu-ref", sizeof o->name - 1);
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
    __builtin_cpu_init();
    /* __builtin_cpu_supports بترجّع قناع بتات مش 0/1، فنطبّعها */
    o->has_avx2 = !!__builtin_cpu_supports("avx2");
    o->has_avx512 = !!__builtin_cpu_supports("avx512f");
#endif
#if defined(__ARM_NEON)
    o->has_neon = 1;
#endif
#if defined(__unix__) || defined(__APPLE__)
    long pages = sysconf(_SC_PHYS_PAGES), ps = sysconf(_SC_PAGESIZE);
    if (pages > 0 && ps > 0) o->mem_bytes = (size_t)pages * (size_t)ps;
#endif
    return 0;
}

static int  cpu_init(size_t budget) { g_budget = budget; return 0; }
static void cpu_shutdown(void) { g_budget = 0; }
static int  cpu_upload(sk_tensor *t) { (void)t; return 0; }  /* RAM أصلاً */
static void cpu_evict(sk_tensor *t) { (void)t; }

#if defined(__AVX2__) && defined(__FMA__)
static float dot_f32(const float *a, const float *b, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float r = _mm_cvtss_f32(s);
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}
#else
static float dot_f32(const float *a, const float *b, int64_t n) {
    float r = 0.0f;
    for (int64_t i = 0; i < n; i++) r += a[i] * b[i];
    return r;
}
#endif

/* y[b*rows + r] = sum_c W[r,c] * x[b*cols + c] */
static int cpu_matmul(const sk_tensor *w, const float *x, float *y,
                      int64_t rows, int64_t cols, int64_t batch) {
    if (!w || !w->data || !x || !y || rows <= 0 || cols <= 0 || batch <= 0) return -1;
    if (w->dtype == SK_DT_F32) {
        const float *W = (const float *)w->data;
        for (int64_t r = 0; r < rows; r++)
            for (int64_t b = 0; b < batch; b++)
                y[b * rows + r] = dot_f32(W + r * cols, x + b * cols, cols);
        return 0;
    }
    if (w->dtype == SK_DT_Q4_ROW) {
        if (cols % 2) return -1;
        size_t stride = sk_q4_row_stride(cols);
        const unsigned char *base = (const unsigned char *)w->data;
        for (int64_t r = 0; r < rows; r++) {
            const unsigned char *row = base + (size_t)r * stride;
            float scale;
            memcpy(&scale, row, sizeof scale);
            const unsigned char *p = row + sizeof(float);
            for (int64_t b = 0; b < batch; b++) {
                const float *xb = x + b * cols;
                float acc = 0.0f;
                for (int64_t i = 0; i < cols / 2; i++) {
                    int lo = (int)(p[i] & 0x0F) - 8;
                    int hi = (int)(p[i] >> 4) - 8;
                    acc += (float)lo * xb[2 * i] + (float)hi * xb[2 * i + 1];
                }
                y[b * rows + r] = acc * scale;
            }
        }
        return 0;
    }
    /* باقي الصيغ (F16/BF16/ggml): نفك صف واحد في buffer مؤقت ونضرب.
     * الوزن بيفضل مكمّم في الرامات؛ الـ float بيتحجز صف واحد بس. */
    size_t rb = sk_row_bytes(w->dtype, cols);
    if (!rb) return -1;
    float *tmp = (float *)malloc((size_t)cols * sizeof(float));
    if (!tmp) return -1;
    const unsigned char *base = (const unsigned char *)w->data;
    for (int64_t r = 0; r < rows; r++) {
        if (sk_dequant_row(w->dtype, base + (size_t)r * rb, tmp, cols) != 0) { free(tmp); return -1; }
        for (int64_t b = 0; b < batch; b++)
            y[b * rows + r] = dot_f32(tmp, x + b * cols, cols);
    }
    free(tmp);
    return 0;
}

static int cpu_rmsnorm(const float *x, const float *g, float *y, int64_t n, float eps) {
    if (!x || !g || !y || n <= 0) return -1;
    double ss = 0.0;
    for (int64_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    for (int64_t i = 0; i < n; i++) y[i] = x[i] * inv * g[i];
    return 0;
}

/* لسه ماتنفذش: بيرجع -1 عشان ما نفتكرش إنه شغال */
static int cpu_attention(void *st, const float *q, const float *k,
                         const float *v, float *out) {
    (void)st; (void)q; (void)k; (void)v; (void)out;
    return -1;
}

static const sk_backend CPU_REF = {
    .name = "cpu-ref", .probe = cpu_probe, .init = cpu_init,
    .shutdown = cpu_shutdown, .upload = cpu_upload, .evict = cpu_evict,
    .matmul = cpu_matmul, .rmsnorm = cpu_rmsnorm, .attention = cpu_attention,
};

void sk_register_cpu_ref(void) { sk_register_backend(&CPU_REF); }

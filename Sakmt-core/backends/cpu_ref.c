/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * backend مرجعي للـ CPU. الـ matmul:
 *  - بيتوزع على صفوف بين threads (كل صف بيتحسب كامل في thread واحد، فالنتيجة
 *    متطابقة بايت ببايت مهما كان عدد الـ threads)
 *  - على x86 بيختار نواة AVX2/FMA وقت التشغيل (من غير ما نحتاج -mavx2 وقت البناء)، وعلى aarch64 نواة NEON
 *    مدموج فيها فك التكميم: كل صيغ GGUF المدعومة وF16 (والباقي، لو وُجد، بيتفك لصف مؤقت) */
#include "../core/sakmt.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif
#if defined(__x86_64__) && defined(__GNUC__)
#define SK_X86 1
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define SK_ARM 1
#include <arm_neon.h>
#endif

static size_t g_budget;
static int g_simd;      /* نواة SIMD متاحة: x86 = avx2+fma+f16c، ARM = NEON (aarch64) */
static int g_threads;   /* 0 = تلقائي */

void sk_cpu_set_threads(int n) { g_threads = n < 0 ? 0 : (n > 64 ? 64 : n); }

static int resolve_threads(void) {
    if (g_threads > 0) return g_threads;
    const char *e = getenv("SAKMT_THREADS");
    if (e && atoi(e) > 0) return atoi(e) > 64 ? 64 : atoi(e);
#if defined(_SC_NPROCESSORS_ONLN)
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) return n > 64 ? 64 : (int)n;
#endif
    return 1;
}

static void detect_isa(void) {
#ifdef SK_X86
    __builtin_cpu_init();
    g_simd = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#elif defined(SK_ARM)
    g_simd = 1;
#else
    g_simd = 0;
#endif
    if (getenv("SAKMT_NO_AVX2") || getenv("SAKMT_NO_SIMD")) g_simd = 0;   /* للاختبار: يجبر المسار السكالر */
}

static int cpu_probe(sk_hw_info *o) {
    memset(o, 0, sizeof *o);
    strncpy(o->name, "cpu-ref", sizeof o->name - 1);
#ifdef SK_X86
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

static int  cpu_init(size_t budget) { g_budget = budget; detect_isa(); return 0; }
static void cpu_shutdown(void) { g_budget = 0; }
static int  cpu_upload(sk_tensor *t) { (void)t; return 0; }  /* RAM أصلاً */
static void cpu_evict(sk_tensor *t) { (void)t; }

static float dot_scalar(const float *a, const float *b, int64_t n) {
    float r = 0.0f;
    for (int64_t i = 0; i < n; i++) r += a[i] * b[i];
    return r;
}

#ifdef SK_X86
#define TGT __attribute__((target("avx2,fma,f16c")))

TGT static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
TGT static inline float h2f(const unsigned char *p) { unsigned short h; memcpy(&h, p, 2); return _cvtsh_ss(h); }
TGT static inline __m256 cvt_u8(__m128i v) { return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)); }
TGT static inline __m256 cvt_s8(__m128i v) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)); }

TGT static float dot_simd(const float *a, const float *b, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    float r = hsum(acc);
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}

/* sum(bytes * x) لـ 16 قيمة، وبيزوّد sx بمجموع x */
TGT static inline __m256 dot16u8(__m128i v, const float *x, __m256 *sx) {
    __m256 x0 = _mm256_loadu_ps(x), x1 = _mm256_loadu_ps(x + 8);
    *sx = _mm256_add_ps(*sx, _mm256_add_ps(x0, x1));
    return _mm256_fmadd_ps(cvt_u8(_mm_srli_si128(v, 8)), x1, _mm256_mul_ps(cvt_u8(v), x0));
}

/* بتات عالية: لكل بايت i في الناتج 0x10 لو البت المقابلة في mask اتحطت */
TGT static inline __m128i hibits(__m128i q, __m128i bit) {
    return _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(q, bit), bit), _mm_set1_epi8(0x10));
}

static void scale_min_k4(int j, const unsigned char *q, unsigned char *d, unsigned char *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (unsigned char)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (unsigned char)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

/* بيرجع 1 لو النوع ليه نواة مدموجة، والناتج في *out */
TGT static int rowdot_simd(sk_dtype dt, const unsigned char *row, const float *x, int64_t cols, float *out) {
    __m256 acc = _mm256_setzero_ps();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    switch (dt) {
    case SK_DT_F16: {
        int64_t i = 0;
        for (; i + 8 <= cols; i += 8) {
            __m256 w = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row + 2 * i)));
            acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), acc);
        }
        float r = hsum(acc);
        for (; i < cols; i++) { unsigned short h; memcpy(&h, row + 2 * i, 2); r += _cvtsh_ss(h) * x[i]; }
        *out = r; return 1; }
    case SK_DT_Q8_0:
        for (int64_t i = 0; i < cols / 32; i++) {
            const unsigned char *b = row + i * 34; const float *xb = x + i * 32;
            __m256 s = _mm256_setzero_ps();
            for (int k = 0; k < 4; k++)
                s = _mm256_fmadd_ps(cvt_s8(_mm_loadl_epi64((const __m128i *)(b + 2 + 8 * k))), _mm256_loadu_ps(xb + 8 * k), s);
            acc = _mm256_fmadd_ps(s, _mm256_set1_ps(h2f(b)), acc);
        }
        *out = hsum(acc); return 1;
    case SK_DT_Q4_0: case SK_DT_Q4_1: {
        int sz = dt == SK_DT_Q4_0 ? 18 : 20, qo = dt == SK_DT_Q4_0 ? 2 : 4;
        for (int64_t i = 0; i < cols / 32; i++) {
            const unsigned char *b = row + i * sz; const float *xb = x + i * 32;
            __m128i raw = _mm_loadu_si128((const __m128i *)(b + qo));
            __m256 sx = _mm256_setzero_ps();
            __m256 s = dot16u8(_mm_and_si128(raw, m0f), xb, &sx);                          /* قيم 0..15 */
            s = _mm256_add_ps(s, dot16u8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), xb + 16, &sx)); /* 16..31 */
            float d = h2f(b), off = dt == SK_DT_Q4_0 ? -8.0f * d : h2f(b + 2);
            acc = _mm256_fmadd_ps(s, _mm256_set1_ps(d), acc);
            acc = _mm256_fmadd_ps(sx, _mm256_set1_ps(off), acc);
        }
        *out = hsum(acc); return 1; }
    case SK_DT_Q4_K:
        for (int64_t i = 0; i < cols / 256; i++) {
            const unsigned char *b = row + i * 144, *sc = b + 4, *q = b + 16; const float *xb = x + i * 256;
            float d = h2f(b), dmin = h2f(b + 2);
            for (int j = 0; j < 4; j++) {
                unsigned char s1, m1, s2, m2;
                scale_min_k4(2 * j, sc, &s1, &m1); scale_min_k4(2 * j + 1, sc, &s2, &m2);
                __m128i r0 = _mm_loadu_si128((const __m128i *)q), r1 = _mm_loadu_si128((const __m128i *)(q + 16));
                const float *xa = xb + 64 * j;
                __m256 sx1 = _mm256_setzero_ps(), sx2 = _mm256_setzero_ps();
                __m256 sq1 = _mm256_add_ps(dot16u8(_mm_and_si128(r0, m0f), xa, &sx1), dot16u8(_mm_and_si128(r1, m0f), xa + 16, &sx1));
                __m256 sq2 = _mm256_add_ps(dot16u8(_mm_and_si128(_mm_srli_epi16(r0, 4), m0f), xa + 32, &sx2),
                                           dot16u8(_mm_and_si128(_mm_srli_epi16(r1, 4), m0f), xa + 48, &sx2));
                acc = _mm256_fmadd_ps(sq1, _mm256_set1_ps(d * s1), acc);
                acc = _mm256_fmadd_ps(sx1, _mm256_set1_ps(-dmin * m1), acc);
                acc = _mm256_fmadd_ps(sq2, _mm256_set1_ps(d * s2), acc);
                acc = _mm256_fmadd_ps(sx2, _mm256_set1_ps(-dmin * m2), acc);
                q += 32;
            }
        }
        *out = hsum(acc); return 1;
    case SK_DT_Q5_0: case SK_DT_Q5_1: {
        int sz = dt == SK_DT_Q5_0 ? 22 : 24, ho = dt == SK_DT_Q5_0 ? 2 : 4;
        const __m128i bm = _mm_set1_epi64x((long long)0x8040201008040201ULL);
        const __m128i sh0 = _mm_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1), sh1 = _mm_setr_epi8(2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
        for (int64_t i = 0; i < cols / 32; i++) {
            const unsigned char *b = row + i * sz; const float *xb = x + i * 32;
            int qo = ho + 4;
            uint32_t qh; memcpy(&qh, b + ho, 4);
            __m128i hq = _mm_set1_epi32((int)qh), raw = _mm_loadu_si128((const __m128i *)(b + qo));
            __m128i v0 = _mm_or_si128(_mm_and_si128(raw, m0f), hibits(_mm_shuffle_epi8(hq, sh0), bm));
            __m128i v1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), hibits(_mm_shuffle_epi8(hq, sh1), bm));
            __m256 sx = _mm256_setzero_ps();
            __m256 sq = _mm256_add_ps(dot16u8(v0, xb, &sx), dot16u8(v1, xb + 16, &sx));
            float d = h2f(b), off = dt == SK_DT_Q5_0 ? -16.0f * d : h2f(b + 2);
            acc = _mm256_fmadd_ps(sq, _mm256_set1_ps(d), acc);
            acc = _mm256_fmadd_ps(sx, _mm256_set1_ps(off), acc);
        }
        *out = hsum(acc); return 1; }
    case SK_DT_Q5_K:
        for (int64_t i = 0; i < cols / 256; i++) {
            const unsigned char *b = row + i * 176, *sc = b + 4, *qh = b + 16, *q = b + 48; const float *xb = x + i * 256;
            float d = h2f(b), dmin = h2f(b + 2);
            __m128i h0 = _mm_loadu_si128((const __m128i *)qh), h1 = _mm_loadu_si128((const __m128i *)(qh + 16));
            for (int j = 0; j < 4; j++) {
                unsigned char s1, m1, s2, m2;
                scale_min_k4(2 * j, sc, &s1, &m1); scale_min_k4(2 * j + 1, sc, &s2, &m2);
                __m128i r0 = _mm_loadu_si128((const __m128i *)q), r1 = _mm_loadu_si128((const __m128i *)(q + 16));
                __m128i u1 = _mm_set1_epi8((char)(1 << (2 * j))), u2 = _mm_set1_epi8((char)(2 << (2 * j)));
                const float *xa = xb + 64 * j;
                __m256 sx1 = _mm256_setzero_ps(), sx2 = _mm256_setzero_ps();
                __m128i a0 = _mm_or_si128(_mm_and_si128(r0, m0f), hibits(h0, u1)), a1 = _mm_or_si128(_mm_and_si128(r1, m0f), hibits(h1, u1));
                __m128i c0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r0, 4), m0f), hibits(h0, u2));
                __m128i c1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r1, 4), m0f), hibits(h1, u2));
                __m256 sq1 = _mm256_add_ps(dot16u8(a0, xa, &sx1), dot16u8(a1, xa + 16, &sx1));
                __m256 sq2 = _mm256_add_ps(dot16u8(c0, xa + 32, &sx2), dot16u8(c1, xa + 48, &sx2));
                acc = _mm256_fmadd_ps(sq1, _mm256_set1_ps(d * s1), acc);
                acc = _mm256_fmadd_ps(sx1, _mm256_set1_ps(-dmin * m1), acc);
                acc = _mm256_fmadd_ps(sq2, _mm256_set1_ps(d * s2), acc);
                acc = _mm256_fmadd_ps(sx2, _mm256_set1_ps(-dmin * m2), acc);
                q += 32;
            }
        }
        *out = hsum(acc); return 1;
    case SK_DT_Q6_K:
        for (int64_t i = 0; i < cols / 256; i++) {
            const unsigned char *b = row + i * 210, *ql = b, *qh = b + 128;
            const signed char *sc = (const signed char *)(b + 192);
            float d = h2f(b + 208); const float *xb = x + i * 256;
            const __m256i m3 = _mm256_set1_epi32(3), m15 = _mm256_set1_epi32(15), c32 = _mm256_set1_epi32(32);
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; l += 8) {
                    int is = l / 16;
                    __m256i a = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ql + l)));
                    __m256i a2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ql + l + 32)));
                    __m256i h = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qh + l)));
                    __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(a, m15), _mm256_slli_epi32(_mm256_and_si256(h, m3), 4)), c32);
                    __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(a2, m15), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 2), m3), 4)), c32);
                    __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(a, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 4), m3), 4)), c32);
                    __m256i q4 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(a2, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 6), m3), 4)), c32);
                    const float *xp = xb + l;
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q1), _mm256_loadu_ps(xp)), _mm256_set1_ps(d * sc[is]), acc);
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q2), _mm256_loadu_ps(xp + 32)), _mm256_set1_ps(d * sc[is + 2]), acc);
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q3), _mm256_loadu_ps(xp + 64)), _mm256_set1_ps(d * sc[is + 4]), acc);
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q4), _mm256_loadu_ps(xp + 96)), _mm256_set1_ps(d * sc[is + 6]), acc);
                }
                ql += 64; qh += 32; sc += 8; xb += 128;
            }
        }
        *out = hsum(acc); return 1;
    default: return 0;
    }
}
#endif /* SK_X86 */

#ifdef SK_ARM
/* ---------- نواة NEON (aarch64): نفس منطق نواة AVX2، متحقق منها بنفس الاختبارات ---------- */
static inline float h2f(const unsigned char *p) {
    uint16_t h; memcpy(&h, p, 2);
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
}

static float dot_simd(const float *a, const float *b, int64_t n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i), vld1q_f32(b + i));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float r = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}

/* sum(bytes*x) لـ 16 قيمة، وsx += مجموع x */
static inline float32x4_t dot16u8(uint8x16_t v, const float *x, float32x4_t *sx) {
    uint16x8_t lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_u8(vget_high_u8(v));
    float32x4_t x0 = vld1q_f32(x), x1 = vld1q_f32(x + 4), x2 = vld1q_f32(x + 8), x3 = vld1q_f32(x + 12);
    *sx = vaddq_f32(*sx, vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)));
    float32x4_t s = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), x0);
    s = vfmaq_f32(s, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), x1);
    s = vfmaq_f32(s, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), x2);
    return vfmaq_f32(s, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), x3);
}
static inline float32x4_t dot16s8(int8x16_t v, const float *x) {
    int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_s8(vget_high_s8(v));
    float32x4_t s = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(x));
    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(x + 4));
    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(x + 8));
    return vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(x + 12));
}
static inline uint8x16_t hibits(uint8x16_t q, uint8x16_t bit) {
    return vandq_u8(vceqq_u8(vandq_u8(q, bit), bit), vdupq_n_u8(0x10));
}

static void scale_min_k4(int j, const unsigned char *q, unsigned char *d, unsigned char *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (unsigned char)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (unsigned char)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static int rowdot_simd(sk_dtype dt, const unsigned char *row, const float *x, int64_t cols, float *out) {
    float32x4_t acc = vdupq_n_f32(0);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    switch (dt) {
    case SK_DT_F16: {
        int64_t i = 0;
        for (; i + 8 <= cols; i += 8) {
            uint16x8_t h = vld1q_u16((const uint16_t *)(const void *)(row + 2 * i));
            acc = vfmaq_f32(acc, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))), vld1q_f32(x + i));
            acc = vfmaq_f32(acc, vcvt_high_f32_f16(vreinterpretq_f16_u16(h)), vld1q_f32(x + i + 4));
        }
        float r = vaddvq_f32(acc);
        for (; i < cols; i++) r += sk_f16_to_f32((uint16_t)(row[2 * i] | (row[2 * i + 1] << 8))) * x[i];
        *out = r; return 1; }
    case SK_DT_Q8_0:
        for (int64_t i = 0; i < cols / 32; i++) {
            const unsigned char *b = row + i * 34; const float *xb = x + i * 32;
            float32x4_t s = vaddq_f32(dot16s8(vld1q_s8((const int8_t *)(b + 2)), xb), dot16s8(vld1q_s8((const int8_t *)(b + 18)), xb + 16));
            acc = vfmaq_n_f32(acc, s, h2f(b));
        }
        *out = vaddvq_f32(acc); return 1;
    case SK_DT_Q4_0: case SK_DT_Q4_1: {
        int sz = dt == SK_DT_Q4_0 ? 18 : 20, qo = dt == SK_DT_Q4_0 ? 2 : 4;
        for (int64_t i = 0; i < cols / 32; i++) {
            const unsigned char *b = row + i * sz; const float *xb = x + i * 32;
            uint8x16_t raw = vld1q_u8(b + qo);
            float32x4_t sx = vdupq_n_f32(0);
            float32x4_t s = vaddq_f32(dot16u8(vandq_u8(raw, m0f), xb, &sx), dot16u8(vshrq_n_u8(raw, 4), xb + 16, &sx));
            float d = h2f(b), off = dt == SK_DT_Q4_0 ? -8.0f * d : h2f(b + 2);
            acc = vfmaq_n_f32(acc, s, d);
            acc = vfmaq_n_f32(acc, sx, off);
        }
        *out = vaddvq_f32(acc); return 1; }
    case SK_DT_Q5_0: case SK_DT_Q5_1: {
        int sz = dt == SK_DT_Q5_0 ? 22 : 24, ho = dt == SK_DT_Q5_0 ? 2 : 4;
        static const uint8_t I0[16] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1}, I1[16] = {2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3};
        const uint8x16_t bm = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL)), i0 = vld1q_u8(I0), i1 = vld1q_u8(I1);
        for (int64_t i = 0; i < cols / 32; i++) {
            const unsigned char *b = row + i * sz; const float *xb = x + i * 32;
            uint32_t qh; memcpy(&qh, b + ho, 4);
            uint8x16_t hq = vreinterpretq_u8_u32(vdupq_n_u32(qh)), raw = vld1q_u8(b + ho + 4);
            uint8x16_t v0 = vorrq_u8(vandq_u8(raw, m0f), hibits(vqtbl1q_u8(hq, i0), bm));
            uint8x16_t v1 = vorrq_u8(vshrq_n_u8(raw, 4), hibits(vqtbl1q_u8(hq, i1), bm));
            float32x4_t sx = vdupq_n_f32(0);
            float32x4_t sq = vaddq_f32(dot16u8(v0, xb, &sx), dot16u8(v1, xb + 16, &sx));
            float d = h2f(b), off = dt == SK_DT_Q5_0 ? -16.0f * d : h2f(b + 2);
            acc = vfmaq_n_f32(acc, sq, d);
            acc = vfmaq_n_f32(acc, sx, off);
        }
        *out = vaddvq_f32(acc); return 1; }
    case SK_DT_Q4_K: case SK_DT_Q5_K: {
        int five = dt == SK_DT_Q5_K, sz = five ? 176 : 144;
        for (int64_t i = 0; i < cols / 256; i++) {
            const unsigned char *b = row + i * sz, *sc = b + 4, *qh = b + 16, *q = b + (five ? 48 : 16); const float *xb = x + i * 256;
            float d = h2f(b), dmin = h2f(b + 2);
            uint8x16_t h0 = five ? vld1q_u8(qh) : vdupq_n_u8(0), h1 = five ? vld1q_u8(qh + 16) : vdupq_n_u8(0);
            for (int j = 0; j < 4; j++) {
                unsigned char s1, m1, s2, m2;
                scale_min_k4(2 * j, sc, &s1, &m1); scale_min_k4(2 * j + 1, sc, &s2, &m2);
                uint8x16_t r0 = vld1q_u8(q), r1 = vld1q_u8(q + 16);
                uint8x16_t a0 = vandq_u8(r0, m0f), a1 = vandq_u8(r1, m0f), c0 = vshrq_n_u8(r0, 4), c1 = vshrq_n_u8(r1, 4);
                if (five) {
                    uint8x16_t u1 = vdupq_n_u8((uint8_t)(1 << (2 * j))), u2 = vdupq_n_u8((uint8_t)(2 << (2 * j)));
                    a0 = vorrq_u8(a0, hibits(h0, u1)); a1 = vorrq_u8(a1, hibits(h1, u1));
                    c0 = vorrq_u8(c0, hibits(h0, u2)); c1 = vorrq_u8(c1, hibits(h1, u2));
                }
                const float *xa = xb + 64 * j;
                float32x4_t sx1 = vdupq_n_f32(0), sx2 = sx1;
                float32x4_t sq1 = vaddq_f32(dot16u8(a0, xa, &sx1), dot16u8(a1, xa + 16, &sx1));
                float32x4_t sq2 = vaddq_f32(dot16u8(c0, xa + 32, &sx2), dot16u8(c1, xa + 48, &sx2));
                acc = vfmaq_n_f32(acc, sq1, d * s1);
                acc = vfmaq_n_f32(acc, sx1, -dmin * m1);
                acc = vfmaq_n_f32(acc, sq2, d * s2);
                acc = vfmaq_n_f32(acc, sx2, -dmin * m2);
                q += 32;
            }
        }
        *out = vaddvq_f32(acc); return 1; }
    case SK_DT_Q6_K:
        for (int64_t i = 0; i < cols / 256; i++) {
            const unsigned char *b = row + i * 210, *ql = b, *qh = b + 128;
            const signed char *sc = (const signed char *)(b + 192);
            float d = h2f(b + 208); const float *xb = x + i * 256;
            const uint8x16_t m15 = vdupq_n_u8(15), m3 = vdupq_n_u8(3);
            const int8x16_t c32 = vdupq_n_s8(32);
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; l += 16) {
                    int is = l / 16;
                    uint8x16_t a = vld1q_u8(ql + l), a2 = vld1q_u8(ql + l + 32), h = vld1q_u8(qh + l);
                    uint8x16_t u1 = vorrq_u8(vandq_u8(a, m15), vshlq_n_u8(vandq_u8(h, m3), 4));
                    uint8x16_t u2 = vorrq_u8(vandq_u8(a2, m15), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m3), 4));
                    uint8x16_t u3 = vorrq_u8(vshrq_n_u8(a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m3), 4));
                    uint8x16_t u4 = vorrq_u8(vshrq_n_u8(a2, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 6), m3), 4));
                    const float *xp = xb + l;
                    acc = vfmaq_n_f32(acc, dot16s8(vsubq_s8(vreinterpretq_s8_u8(u1), c32), xp), d * sc[is]);
                    acc = vfmaq_n_f32(acc, dot16s8(vsubq_s8(vreinterpretq_s8_u8(u2), c32), xp + 32), d * sc[is + 2]);
                    acc = vfmaq_n_f32(acc, dot16s8(vsubq_s8(vreinterpretq_s8_u8(u3), c32), xp + 64), d * sc[is + 4]);
                    acc = vfmaq_n_f32(acc, dot16s8(vsubq_s8(vreinterpretq_s8_u8(u4), c32), xp + 96), d * sc[is + 6]);
                }
                ql += 64; qh += 32; sc += 8; xb += 128;
            }
        }
        *out = vaddvq_f32(acc); return 1;
    default: return 0;
    }
}
#endif /* SK_ARM */

static float dot_f32(const float *a, const float *b, int64_t n) {
#if defined(SK_X86) || defined(SK_ARM)
    if (g_simd) return dot_simd(a, b, n);
#endif
    return dot_scalar(a, b, n);
}

typedef struct {
    const sk_tensor *w; const float *x; float *y;
    int64_t rows, cols, batch, r0, r1;
    int rc;
} job_t;

/* y[b*rows + r] = sum_c W[r,c] * x[b*cols + c] لصفوف [r0, r1) */
static void run_rows(job_t *j) {
    const sk_tensor *w = j->w;
    const unsigned char *base = (const unsigned char *)w->data;
    int64_t cols = j->cols;
    j->rc = 0;
    if (w->dtype == SK_DT_F32) {
        const float *W = (const float *)w->data;
        for (int64_t r = j->r0; r < j->r1; r++)
            for (int64_t b = 0; b < j->batch; b++)
                j->y[b * j->rows + r] = dot_f32(W + r * cols, j->x + b * cols, cols);
        return;
    }
    if (w->dtype == SK_DT_Q4_ROW) {
        size_t stride = sk_q4_row_stride(cols);
        for (int64_t r = j->r0; r < j->r1; r++) {
            const unsigned char *row = base + (size_t)r * stride;
            float scale;
            memcpy(&scale, row, sizeof scale);
            const unsigned char *p = row + sizeof(float);
            for (int64_t b = 0; b < j->batch; b++) {
                const float *xb = j->x + b * cols;
                float acc = 0.0f;
                for (int64_t i = 0; i < cols / 2; i++) {
                    int lo = (int)(p[i] & 0x0F) - 8;
                    int hi = (int)(p[i] >> 4) - 8;
                    acc += (float)lo * xb[2 * i] + (float)hi * xb[2 * i + 1];
                }
                j->y[b * j->rows + r] = acc * scale;
            }
        }
        return;
    }
    size_t rb = sk_row_bytes(w->dtype, cols);
    float *tmp = NULL;
    for (int64_t r = j->r0; r < j->r1; r++) {
        const unsigned char *row = base + (size_t)r * rb;
        int fused = 0;
#if defined(SK_X86) || defined(SK_ARM)
        if (g_simd) {
            fused = 1;
            for (int64_t b = 0; b < j->batch && fused; b++)
                fused = rowdot_simd(w->dtype, row, j->x + b * cols, cols, &j->y[b * j->rows + r]);
        }
#endif
        if (fused) continue;
        if (!tmp) { tmp = (float *)malloc((size_t)cols * sizeof(float)); if (!tmp) { j->rc = -1; return; } }
        if (sk_dequant_row(w->dtype, row, tmp, cols) != 0) { free(tmp); j->rc = -1; return; }
        for (int64_t b = 0; b < j->batch; b++)
            j->y[b * j->rows + r] = dot_f32(tmp, j->x + b * cols, cols);
    }
    free(tmp);
}

static void *worker(void *p) { run_rows((job_t *)p); return NULL; }

static int cpu_matmul(const sk_tensor *w, const float *x, float *y,
                      int64_t rows, int64_t cols, int64_t batch) {
    if (!w || !w->data || !x || !y || rows <= 0 || cols <= 0 || batch <= 0) return -1;
    if (w->dtype == SK_DT_Q4_ROW) { if (cols % 2) return -1; }
    else if (w->dtype != SK_DT_F32 && !sk_row_bytes(w->dtype, cols)) return -1;
    if (!g_simd && !g_budget) detect_isa();   /* لو الـ backend ما اتعملوش init */

    int nt = resolve_threads();
    /* شغل صغير: الـ threads تكلفتها أكتر من فايدتها */
    if ((double)rows * (double)cols * (double)batch < 524288.0 || rows < 2) nt = 1;
    if (nt > rows) nt = (int)rows;
    job_t jobs[64]; pthread_t th[64]; int started[64];
    int64_t per = (rows + nt - 1) / nt;
    for (int i = 0; i < nt; i++) {
        jobs[i] = (job_t){ w, x, y, rows, cols, batch, i * per, (i + 1) * per < rows ? (i + 1) * per : rows, 0 };
        if (jobs[i].r0 > jobs[i].r1) jobs[i].r0 = jobs[i].r1;
    }
    for (int i = 1; i < nt; i++) started[i] = pthread_create(&th[i], NULL, worker, &jobs[i]) == 0;
    run_rows(&jobs[0]);
    int rc = jobs[0].rc;
    for (int i = 1; i < nt; i++) {
        if (started[i]) pthread_join(th[i], NULL);
        else run_rows(&jobs[i]);               /* لو الـ thread ما اتخلقش نحسب الجزء ده هنا */
        if (jobs[i].rc) rc = -1;
    }
    return rc;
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
const sk_backend *sk_cpu_ref_backend(void) { return &CPU_REF; }

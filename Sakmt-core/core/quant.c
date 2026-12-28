/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * فك تكميم صيغ ggml. الصيغ والمعادلات مأخوذة من وصف الفورمات المنشور
 * (ggml-common.h / dequantize_row_* في llama.cpp)، والكود مكتوب من جديد
 * والتحقق بيتم في الاختبارات مقابل مكتبة gguf-py كمرجع مستقل. */
#include "quant.h"
#include <math.h>
#include <string.h>

float sk_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F, man = h & 0x3FF, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {                       /* subnormal -> normalized */
            int e = -1;
            do { e++; man <<= 1; } while (!(man & 0x400));
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((man & 0x3FF) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (man << 13);
    else bits = sign | ((exp + 112) << 23) | (man << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

float sk_bf16_to_f32(uint16_t h) {
    uint32_t b = (uint32_t)h << 16; float f; memcpy(&f, &b, 4); return f;
}

size_t sk_dt_block_elems(sk_dtype dt) {
    switch (dt) {
    case SK_DT_F32: case SK_DT_F16: case SK_DT_BF16: return 1;
    case SK_DT_Q4_0: case SK_DT_Q4_1: case SK_DT_Q5_0: case SK_DT_Q5_1: case SK_DT_Q8_0: return 32;
    case SK_DT_Q4_K: case SK_DT_Q5_K: case SK_DT_Q6_K: return 256;
    default: return 0;
    }
}

size_t sk_dt_block_bytes(sk_dtype dt) {
    switch (dt) {
    case SK_DT_F32: return 4;
    case SK_DT_F16: case SK_DT_BF16: return 2;
    case SK_DT_Q4_0: return 18;
    case SK_DT_Q4_1: return 20;
    case SK_DT_Q5_0: return 22;
    case SK_DT_Q5_1: return 24;
    case SK_DT_Q8_0: return 34;
    case SK_DT_Q4_K: return 144;
    case SK_DT_Q5_K: return 176;
    case SK_DT_Q6_K: return 210;
    default: return 0;
    }
}

size_t sk_row_bytes(sk_dtype dt, int64_t cols) {
    size_t be = sk_dt_block_elems(dt), bb = sk_dt_block_bytes(dt);
    if (!be || cols <= 0 || (size_t)cols % be) return 0;
    return (size_t)cols / be * bb;
}

static float rd_f16(const unsigned char *p) { uint16_t h = (uint16_t)(p[0] | (p[1] << 8)); return sk_f16_to_f32(h); }

/* scale/min لصيغ K: 12 بايت بتحوي 8 أزواج 6-بت */
static void scale_min_k4(int j, const unsigned char *q, unsigned char *d, unsigned char *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (unsigned char)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (unsigned char)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void deq_block(sk_dtype dt, const unsigned char *b, float *y) {
    switch (dt) {
    case SK_DT_Q4_0: {
        float d = rd_f16(b); const unsigned char *qs = b + 2;
        for (int j = 0; j < 16; j++) { y[j] = ((qs[j] & 0xF) - 8) * d; y[j + 16] = ((qs[j] >> 4) - 8) * d; }
        break; }
    case SK_DT_Q4_1: {
        float d = rd_f16(b), m = rd_f16(b + 2); const unsigned char *qs = b + 4;
        for (int j = 0; j < 16; j++) { y[j] = (qs[j] & 0xF) * d + m; y[j + 16] = (qs[j] >> 4) * d + m; }
        break; }
    case SK_DT_Q5_0: {
        float d = rd_f16(b); uint32_t qh = (uint32_t)b[2] | ((uint32_t)b[3] << 8) | ((uint32_t)b[4] << 16) | ((uint32_t)b[5] << 24);
        const unsigned char *qs = b + 6;
        for (int j = 0; j < 16; j++) {
            int x0 = (qs[j] & 0xF) | (int)(((qh >> j) & 1) << 4);
            int x1 = (qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1) << 4);
            y[j] = (x0 - 16) * d; y[j + 16] = (x1 - 16) * d;
        }
        break; }
    case SK_DT_Q5_1: {
        float d = rd_f16(b), m = rd_f16(b + 2); uint32_t qh = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
        const unsigned char *qs = b + 8;
        for (int j = 0; j < 16; j++) {
            int x0 = (qs[j] & 0xF) | (int)(((qh >> j) & 1) << 4);
            int x1 = (qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1) << 4);
            y[j] = x0 * d + m; y[j + 16] = x1 * d + m;
        }
        break; }
    case SK_DT_Q8_0: {
        float d = rd_f16(b);
        for (int j = 0; j < 32; j++) y[j] = (float)(signed char)b[2 + j] * d;
        break; }
    case SK_DT_Q4_K: {
        float d = rd_f16(b), dmin = rd_f16(b + 2);
        const unsigned char *sc = b + 4, *q = b + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            unsigned char s1, m1, s2, m2;
            scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
            float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
            for (int l = 0; l < 32; l++) y[j + l] = d1 * (q[l] & 0xF) - mm1;
            for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * (q[l] >> 4) - mm2;
            q += 32; is += 2;
        }
        break; }
    case SK_DT_Q5_K: {
        float d = rd_f16(b), dmin = rd_f16(b + 2);
        const unsigned char *sc = b + 4, *qh = b + 16, *ql = b + 48;
        int is = 0; unsigned u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            unsigned char s1, m1, s2, m2;
            scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
            float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
            for (int l = 0; l < 32; l++) y[j + l] = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1;
            for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - mm2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
        break; }
    case SK_DT_Q6_K: {
        const unsigned char *ql = b, *qh = b + 128; const signed char *sc = (const signed char *)(b + 192);
        float d = rd_f16(b + 208);
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[n + l] = d * sc[is] * q1;
                y[n + l + 32] = d * sc[is + 2] * q2;
                y[n + l + 64] = d * sc[is + 4] * q3;
                y[n + l + 96] = d * sc[is + 6] * q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
        break; }
    default: break;
    }
}

int sk_dequant_row(sk_dtype dt, const void *src, float *dst, int64_t n) {
    size_t be = sk_dt_block_elems(dt), bb = sk_dt_block_bytes(dt);
    if (!src || !dst || !be || n < 0 || (size_t)n % be) return -1;
    const unsigned char *p = (const unsigned char *)src;
    if (dt == SK_DT_F32) { memcpy(dst, src, (size_t)n * 4); return 0; }
    if (dt == SK_DT_F16) { for (int64_t i = 0; i < n; i++) dst[i] = rd_f16(p + 2 * i); return 0; }
    if (dt == SK_DT_BF16) { for (int64_t i = 0; i < n; i++) dst[i] = sk_bf16_to_f32((uint16_t)(p[2 * i] | (p[2 * i + 1] << 8))); return 0; }
    for (int64_t i = 0; i < n / (int64_t)be; i++) deq_block(dt, p + (size_t)i * bb, dst + (size_t)i * be);
    return 0;
}


/* f32 -> f16 بأقرب زوجي (زي ggml) */
uint16_t sk_f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, e = (x >> 23) & 0xFF, man = x & 0x7FFFFFu;
    if (e == 0xFF) return (uint16_t)(sign | 0x7C00u | (man ? 0x200u : 0));
    int ne = (int)e - 127 + 15;
    if (ne >= 31) return (uint16_t)(sign | 0x7C00u);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t)sign;
        man |= 0x800000u;
        int sh = 14 - ne;
        uint32_t r = man >> sh, rem = man & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((uint32_t)ne << 10) | (man >> 13), rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) r++;
    return (uint16_t)(sign | r);
}

/* Q8_0 (ggml): n مضاعف 32؛ scale = amax/127 كـ f16، والقيم = round(x/scale) */
void sk_quant_q8_0(const float *x, void *dst, int64_t n) {
    unsigned char *o = (unsigned char *)dst;
    for (int64_t b = 0; b < n / 32; b++, o += 34) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
        float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t h = sk_f32_to_f16(d);
        memcpy(o, &h, 2);
        for (int i = 0; i < 32; i++) o[2 + i] = (unsigned char)(signed char)roundf(xb[i] * id);
    }
}

/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#include "sakmt.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SK_MAX_BACKENDS 16
static const sk_backend *g_backends[SK_MAX_BACKENDS];
static int g_n;

int sk_register_backend(const sk_backend *b) {
    if (!b || g_n >= SK_MAX_BACKENDS) return -1;
    for (int i = 0; i < g_n; i++) if (g_backends[i] == b) return 0;
    g_backends[g_n++] = b;
    return 0;
}

int sk_backend_count(void) { return g_n; }

/* ترتيب التسجيل = ترتيب الأولوية: أول backend ينجح probe بتاعه يتختار */
const sk_backend *sk_select_backend(sk_hw_info *hw) {
    const char *force = getenv("SAKMT_BACKEND");
    for (int i = 0; i < g_n; i++) {
        sk_hw_info tmp;
        if (force && *force && strcmp(force, g_backends[i]->name)) continue;
        memset(&tmp, 0, sizeof tmp);
        if (g_backends[i]->probe && g_backends[i]->probe(&tmp) == 0) {
            if (hw) *hw = tmp;
            return g_backends[i];
        }
    }
    return NULL;
}

void sk_plan(const sk_plan_item *items, int n, sk_budget b, sk_tier *out) {
    if (n <= 0) return;
    int *idx = (int *)malloc((size_t)n * sizeof *idx);
    if (!idx) { for (int i = 0; i < n; i++) out[i] = SK_TIER_DISK; return; }
    for (int i = 0; i < n; i++) idx[i] = i;
    /* insertion sort تنازلي بالحرارة، ثابت (stable) */
    for (int i = 1; i < n; i++) {
        int k = idx[i], j = i - 1;
        while (j >= 0 && items[idx[j]].heat < items[k].heat) { idx[j + 1] = idx[j]; j--; }
        idx[j + 1] = k;
    }
    size_t vram = b.vram_bytes, ram = b.ram_bytes;
    for (int i = 0; i < n; i++) {
        int k = idx[i];
        size_t sz = items[k].nbytes;
        if (sz <= vram)      { out[k] = SK_TIER_VRAM; vram -= sz; }
        else if (sz <= ram)  { out[k] = SK_TIER_RAM;  ram  -= sz; }
        else                 { out[k] = SK_TIER_DISK; }
    }
    free(idx);
}

size_t sk_q4_row_stride(int64_t cols) { return sizeof(float) + (size_t)(cols / 2); }

void sk_q4_quantize(const float *src, int64_t rows, int64_t cols, unsigned char *dst) {
    size_t stride = sk_q4_row_stride(cols);
    for (int64_t r = 0; r < rows; r++) {
        const float *row = src + r * cols;
        float m = 0.0f;
        for (int64_t c = 0; c < cols; c++) { float a = fabsf(row[c]); if (a > m) m = a; }
        float scale = m > 0.0f ? m / 7.0f : 1.0f;
        unsigned char *out = dst + (size_t)r * stride;
        memcpy(out, &scale, sizeof scale);
        unsigned char *p = out + sizeof(float);
        for (int64_t c = 0; c < cols; c += 2) {
            int q0 = (int)lrintf(row[c] / scale);
            int q1 = (int)lrintf(row[c + 1] / scale);
            if (q0 < -7) q0 = -7;
            if (q0 > 7) q0 = 7;
            if (q1 < -7) q1 = -7;
            if (q1 > 7) q1 = 7;
            p[c / 2] = (unsigned char)((q0 + 8) | ((q1 + 8) << 4));
        }
    }
}

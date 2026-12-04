/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * sk_bench: قياس سرعة matmul لكل صيغة على أوزان عشوائية مولّدة في الذاكرة (مفيش ملفات).
 *   sk_bench [rows=4096] [cols=4096] [seconds=1.0] */
#include "../core/sakmt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    long rows = argc > 1 ? atol(argv[1]) : 4096, cols = argc > 2 ? atol(argv[2]) : 4096;
    double secs = argc > 3 ? atof(argv[3]) : 1.0;
    sk_register_cpu_ref();
    sk_hw_info hw; const sk_backend *be = sk_select_backend(&hw);
    if (!be || be->init(0)) return 1;
    printf("backend=%s avx2=%d neon=%d  matrix %ld x %ld\n", hw.name, hw.has_avx2, hw.has_neon, rows, cols);
    const struct { const char *n; sk_dtype dt; } T[] = {
        {"F32", SK_DT_F32}, {"F16", SK_DT_F16}, {"Q8_0", SK_DT_Q8_0}, {"Q4_0", SK_DT_Q4_0}, {"Q4_1", SK_DT_Q4_1},
        {"Q5_0", SK_DT_Q5_0}, {"Q4_K", SK_DT_Q4_K}, {"Q5_K", SK_DT_Q5_K}, {"Q6_K", SK_DT_Q6_K} };
    float *x = (float *)malloc((size_t)cols * 4), *y = (float *)malloc((size_t)rows * 4);
    for (long i = 0; i < cols; i++) x[i] = (float)((i * 37) % 101) / 50.0f - 1.0f;
    unsigned s = 1;
    for (size_t k = 0; k < sizeof T / sizeof T[0]; k++) {
        size_t rb = sk_row_bytes(T[k].dt, cols);
        if (!rb) continue;
        size_t nb = rb * (size_t)rows;
        unsigned char *w = (unsigned char *)malloc(nb);
        for (size_t i = 0; i < nb; i++) { s = s * 1664525u + 1013904223u; w[i] = (unsigned char)(s >> 24); }
        sk_tensor t; memset(&t, 0, sizeof t);
        t.data = w; t.tier = SK_TIER_RAM; t.dtype = T[k].dt; t.shape[0] = rows; t.shape[1] = cols; t.nbytes = nb;
        if (be->matmul(&t, x, y, rows, cols, 1)) { printf("%-5s error\n", T[k].n); free(w); continue; }
        double t0 = now(); int it = 0;
        while (now() - t0 < secs) { be->matmul(&t, x, y, rows, cols, 1); it++; }
        double dt = (now() - t0) / it;
        printf("%-5s %8.2f ms/matvec  %6.2f GB/s weights  %7.1f Mparams/s\n", T[k].n, dt * 1e3, nb / dt / 1e9, (double)rows * cols / dt / 1e6);
        free(w);
    }
    return 0;
}

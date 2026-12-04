/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#include "../core/sakmt.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)

static uint32_t g_s = 12345u;
static float frand(void) {
    g_s = g_s * 1664525u + 1013904223u;
    return (float)((g_s >> 8) & 0xFFFF) / 32768.0f - 1.0f;
}

static void test_registry(void) {
    sk_register_cpu_ref();
    sk_register_cpu_ref(); /* تسجيل مرتين لازم ما يكررش */
    CHECK(sk_backend_count() == 1, "count=%d", sk_backend_count());
    sk_hw_info hw;
    const sk_backend *be = sk_select_backend(&hw);
    CHECK(be != NULL, "no backend selected");
    if (be) {
        CHECK(strcmp(be->name, "cpu-ref") == 0, "name=%s", be->name);
        CHECK(be->init((size_t)1 << 30) == 0, "init failed");
        CHECK((hw.has_avx2 == 0 || hw.has_avx2 == 1) && (hw.has_avx512 == 0 || hw.has_avx512 == 1) &&
              (hw.has_neon == 0 || hw.has_neon == 1),
              "hw flags must be 0/1: avx2=%d avx512=%d neon=%d", hw.has_avx2, hw.has_avx512, hw.has_neon);
        CHECK(hw.mem_bytes > 0, "mem_bytes not detected");
        printf("  backend=%s avx2=%d avx512=%d neon=%d mem=%zu MB\n", hw.name,
               hw.has_avx2, hw.has_avx512, hw.has_neon, hw.mem_bytes >> 20);
    }
}

static void test_matmul_f32(void) {
    enum { R = 17, C = 67, B = 3 }; /* C فردي عمداً: يختبر ذيل الـ SIMD */
    float W[R * C], x[B * C], y[B * R];
    for (int i = 0; i < R * C; i++) W[i] = frand();
    for (int i = 0; i < B * C; i++) x[i] = frand();
    sk_tensor t; memset(&t, 0, sizeof t);
    t.data = W; t.tier = SK_TIER_RAM; t.dtype = SK_DT_F32;
    t.shape[0] = R; t.shape[1] = C; t.nbytes = sizeof W;
    const sk_backend *be = sk_select_backend(NULL);
    if (!be) { CHECK(0, "no backend"); return; }
    CHECK(be->matmul(&t, x, y, R, C, B) == 0, "matmul f32 error");
    int bad = 0;
    for (int b = 0; b < B; b++) for (int r = 0; r < R; r++) {
        double ref = 0;
        for (int c = 0; c < C; c++) ref += (double)W[r * C + c] * x[b * C + c];
        if (fabs(y[b * R + r] - ref) > 1e-4 * (1.0 + fabs(ref))) bad++;
    }
    CHECK(bad == 0, "f32 matmul mismatches: %d", bad);
}

static void test_matmul_q4(void) {
    enum { R = 17, C = 64, B = 3 };
    float W[R * C], x[B * C], y[B * R];
    for (int i = 0; i < R * C; i++) W[i] = frand();
    for (int i = 0; i < B * C; i++) x[i] = frand();
    size_t stride = sk_q4_row_stride(C);
    unsigned char *Q = (unsigned char *)malloc(R * stride);
    sk_q4_quantize(W, R, C, Q);
    sk_tensor t; memset(&t, 0, sizeof t);
    t.data = Q; t.tier = SK_TIER_RAM; t.dtype = SK_DT_Q4_ROW;
    t.shape[0] = R; t.shape[1] = C; t.nbytes = R * stride;
    const sk_backend *be = sk_select_backend(NULL);
    if (!be) { CHECK(0, "no backend"); free(Q); return; }
    CHECK(be->matmul(&t, x, y, R, C, B) == 0, "matmul q4 error");

    int bad = 0; double err2 = 0, ref2 = 0;
    for (int r = 0; r < R; r++) {
        float sc; memcpy(&sc, Q + r * stride, sizeof sc);
        const unsigned char *p = Q + r * stride + sizeof(float);
        for (int b = 0; b < B; b++) {
            double refq = 0, reff = 0;
            for (int c = 0; c < C; c++) {
                int nib = (c % 2 == 0) ? (p[c / 2] & 0xF) : (p[c / 2] >> 4);
                refq += (double)((nib - 8) * sc) * x[b * C + c];  /* dequant صريح */
                reff += (double)W[r * C + c] * x[b * C + c];
            }
            double got = y[b * R + r];
            if (fabs(got - refq) > 1e-4 * (1.0 + fabs(refq))) bad++;
            err2 += (got - reff) * (got - reff); ref2 += reff * reff;
        }
    }
    CHECK(bad == 0, "q4 matmul != dequant reference: %d", bad);
    printf("  q4 relative RMSE vs f32 = %.4f (للمعلومية، مش شرط)\n", sqrt(err2 / ref2));

    t.shape[1] = 63; /* cols فردي لازم يرفض */
    CHECK(be->matmul(&t, x, y, R, 63, 1) == -1, "odd cols should fail");
    free(Q);
}

static void test_rmsnorm(void) {
    enum { N = 33 };
    float x[N], g[N], y[N];
    for (int i = 0; i < N; i++) { x[i] = frand(); g[i] = 1.0f + 0.1f * frand(); }
    const sk_backend *be = sk_select_backend(NULL);
    if (!be) { CHECK(0, "no backend"); return; }
    CHECK(be->rmsnorm(x, g, y, N, 1e-6f) == 0, "rmsnorm error");
    double ss = 0; for (int i = 0; i < N; i++) ss += (double)x[i] * x[i];
    double inv = 1.0 / sqrt(ss / N + 1e-6);
    int bad = 0;
    for (int i = 0; i < N; i++) if (fabs(y[i] - x[i] * inv * g[i]) > 1e-5) bad++;
    CHECK(bad == 0, "rmsnorm mismatches: %d", bad);
}

static void test_planner(void) {
    sk_plan_item it[5] = {{100, 0.1f}, {100, 0.9f}, {100, 0.5f}, {100, 0.7f}, {100, 0.3f}};
    sk_tier out[5];
    sk_budget b = {200, 200};
    sk_plan(it, 5, b, out);
    CHECK(out[1] == SK_TIER_VRAM && out[3] == SK_TIER_VRAM, "hot items not in VRAM");
    CHECK(out[2] == SK_TIER_RAM && out[4] == SK_TIER_RAM, "warm items not in RAM");
    CHECK(out[0] == SK_TIER_DISK, "cold item not on disk");

    sk_plan_item big[2] = {{500, 1.0f}, {100, 0.5f}};
    sk_budget b2 = {200, 0};
    sk_plan(big, 2, b2, out);
    CHECK(out[0] == SK_TIER_DISK && out[1] == SK_TIER_VRAM, "big item should spill to disk");
}

int main(void) {
    printf("[registry]\n");  test_registry();
    printf("[matmul f32]\n"); test_matmul_f32();
    printf("[matmul q4]\n");  test_matmul_q4();
    printf("[rmsnorm]\n");    test_rmsnorm();
    printf("[planner]\n");    test_planner();
    if (g_fail) { printf("\n%d CHECK(S) FAILED\n", g_fail); return 1; }
    printf("\nALL TESTS PASSED\n");
    return 0;
}

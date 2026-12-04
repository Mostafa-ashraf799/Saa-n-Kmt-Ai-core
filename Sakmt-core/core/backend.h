/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_BACKEND_H
#define SAKMT_BACKEND_H
#include <stddef.h>
#include <stdint.h>

typedef enum { SK_TIER_DISK, SK_TIER_RAM, SK_TIER_VRAM } sk_tier;
typedef enum { SK_DT_F32, SK_DT_BF16, SK_DT_F16, SK_DT_I8,
               SK_DT_Q4_ROW, SK_DT_MXFP4,
               /* صيغ ggml/GGUF المكمّمة: بتتخزن في الرامات كما هي وبتتفك وقت الحساب */
               SK_DT_Q4_0, SK_DT_Q4_1, SK_DT_Q5_0, SK_DT_Q5_1, SK_DT_Q8_0,
               SK_DT_Q4_K, SK_DT_Q5_K, SK_DT_Q6_K } sk_dtype;

typedef struct sk_tensor {
    void    *data;        /* مكانه حسب tier */
    sk_tier  tier;
    sk_dtype dtype;
    int64_t  shape[4];
    size_t   nbytes;
} sk_tensor;

typedef struct sk_hw_info {
    char   name[64];
    int    has_avx2, has_avx512, has_neon, has_sve, has_i8mm;
    size_t mem_bytes;     /* RAM أو VRAM المتاحة */
    int    is_unified;    /* iGPU / Apple / GB10: ذاكرة مشتركة */
} sk_hw_info;

typedef struct sk_backend {
    const char *name;
    int  (*probe)(sk_hw_info *out);                 /* 0 = موجود وصالح */
    int  (*init)(size_t mem_budget_bytes);
    void (*shutdown)(void);

    /* نقل الأوزان بين الطبقات */
    int  (*upload)(sk_tensor *t);                   /* RAM -> VRAM */
    void (*evict)(sk_tensor *t);

    /* العمليات الأساسية */
    int  (*matmul)(const sk_tensor *w, const float *x, float *y,
                   int64_t rows, int64_t cols, int64_t batch);
    int  (*rmsnorm)(const float *x, const float *g, float *y, int64_t n, float eps);
    int  (*attention)(void *state, const float *q, const float *k,
                      const float *v, float *out);
} sk_backend;

/* كل backend يسجل نفسه؛ الـ planner يفحص بالترتيب ويختار الأنسب */
int sk_register_backend(const sk_backend *b);
#endif

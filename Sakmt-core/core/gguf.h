/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_GGUF_H
#define SAKMT_GGUF_H
#include <stddef.h>
#include <stdint.h>

#define SK_GGUF_NAME_MAX 128

/* أنواع قيم الـ metadata في GGUF */
enum { GK_U8, GK_I8, GK_U16, GK_I16, GK_U32, GK_I32, GK_F32, GK_BOOL,
       GK_STR, GK_ARR, GK_U64, GK_I64, GK_F64 };

typedef struct {
    char    *key;
    int      type;           /* GK_* */
    uint64_t u;              /* قيم صحيحة/bool (الموقّعة محفوظة كـ int64 داخل u) */
    double   f;              /* f32/f64 */
    char    *str;            /* GK_STR */
    int      arr_type;       /* GK_ARR: نوع العناصر. المحتوى نفسه بيتم تخطيه */
    uint64_t arr_n;
    char   **astr;           /* مصفوفة strings (مثلاً tokenizer.ggml.tokens) */
    float   *af;             /* مصفوفة f32 (scores) */
    int32_t *ai;             /* مصفوفة أعداد صحيحة صغيرة (token_type) */
} sk_gguf_kv;

typedef struct {
    char     name[SK_GGUF_NAME_MAX];
    int      ndim;
    int64_t  dims[4];        /* بترتيب ggml: dims[0] هو الأسرع (الأعمدة) */
    int      ggml_type;
    uint64_t off;            /* نسبة لـ data_off */
} sk_gguf_tensor;

typedef struct {
    uint32_t version;
    sk_gguf_kv *kv;      int64_t n_kv;
    sk_gguf_tensor *t;   int64_t n_t;
    uint64_t data_off;   /* بداية بيانات الـ tensors في الملف (بعد المحاذاة) */
} sk_gguf;

/* بيقرأ الهيدر فقط (مش البيانات). 0 = نجاح، غير كده err فيها السبب. */
int  sk_gguf_load(int fd, uint64_t fsize, sk_gguf *g, char *err, size_t errcap);
void sk_gguf_free(sk_gguf *g);
const sk_gguf_kv *sk_gguf_find(const sk_gguf *g, const char *key);
#endif

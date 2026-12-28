/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_SAMPLER_H
#define SAKMT_SAMPLER_H
#include <stddef.h>
#include <stdint.h>

/* ترتيب الخطوات (زي llama.cpp): penalties -> top_k -> top_p -> min_p -> temperature -> سحب عشوائي.
 * temperature <= 0 = greedy (أول فهرس عند التعادل). 0 في top_k/top_p(=1)/min_p معناه "مقفول". */
typedef struct {
    float    temperature;
    int      top_k;             /* 0 = مقفول */
    float    top_p;             /* 1 أو 0 = مقفول */
    float    min_p;             /* 0 = مقفول */
    float    repeat_penalty;    /* 1 أو 0 = مقفول */
    int      repeat_last_n;     /* حجم النافذة؛ 0 أو سالب = كل التاريخ المحفوظ */
    float    freq_penalty, presence_penalty;
    uint64_t seed;
} sk_sampler_cfg;

typedef struct sk_sampler sk_sampler;
sk_sampler_cfg sk_sampler_default_cfg(void);   /* greedy، كل الفلاتر مقفولة */
sk_sampler *sk_sampler_new(const sk_sampler_cfg *c, int vocab);
void        sk_sampler_free(sk_sampler *s);
void        sk_sampler_accept(sk_sampler *s, int token);     /* سجّل توكن (برومبت أو ناتج) في التاريخ */
void        sk_sampler_reset(sk_sampler *s);                 /* امسح التاريخ وأعد الـ seed */
/* التوزيع النهائي بعد كل الفلاتر (مجموعه 1؛ الممنوع = 0). logits ما بتتعدّلش. */
int         sk_sampler_probs(sk_sampler *s, const float *logits, float *probs);
/* سحب توكن (وبيسجّله في التاريخ). -1 لو فشل */
int         sk_sampler_sample(sk_sampler *s, const float *logits);

/* stop strings أثناء الـ streaming: بتحجز أي ذيل ممكن يبقى بداية stop string لحد ما يتأكد */
typedef struct sk_stop sk_stop;
sk_stop *sk_stop_new(const char *const *stops, int n);
void     sk_stop_free(sk_stop *s);
/* بيضيف نص جديد. بيرجّع عدد البايتات اللي ينفع تتطبع دلوقتي من الناتج (out) — تتسحب بـ sk_stop_take.
 * *stopped = 1 لو اتلقى stop string (النص بيتقص قبله، والـ stop string نفسها ما بتتطبعش). */
int      sk_stop_feed(sk_stop *s, const char *text, size_t n, int *stopped);
/* اسحب النص الجاهز (بيتفرّغ من الـ buffer). بيرجّع الطول المنسوخ */
size_t   sk_stop_take(sk_stop *s, char *out, size_t cap);
/* في آخر الكلام: اسحب اللي كان محجوز (لو ما اتلقاش stop) */
size_t   sk_stop_flush(sk_stop *s, char *out, size_t cap);
#endif

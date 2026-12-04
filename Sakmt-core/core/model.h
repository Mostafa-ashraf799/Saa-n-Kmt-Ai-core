/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_MODEL_H
#define SAKMT_MODEL_H
#include "store.h"

typedef struct {
    int dim, n_layers, n_heads, n_kv_heads, head_dim, ffn_dim, vocab, max_seq;
    int n_experts;      /* 0 = dense */
    int top_k, moe_ffn_dim;
    float rms_eps, rope_theta;
} sk_config;

typedef struct sk_model sk_model;

/* بيبني sk_config من metadata ملف GGUF (arch=llama، dense). بيرفض بوضوح (مع السبب في err)
 * أي حاجة مش مدعومة: MoE، rope scaling، biases، arch تانية. max_seq_cap بيحد حجم الـ KV cache
 * (<=0 يعني 2048). كل tensors كل الطبقات بتتفحص (وجود + شكل) قبل ما يبدأ أي حساب. */
int sk_config_from_store(sk_store *st, int max_seq_cap, sk_config *cfg, char *err, size_t errcap);

sk_model *sk_model_create(const sk_config *c, sk_store *st, const sk_backend *be);
void      sk_model_free(sk_model *m);
/* token واحد في الموضع pos (لازم pos = 0,1,2,... بالترتيب)؛ logits حجمها vocab (أو NULL لو مش محتاجها: بيتخطى الـ lm_head) */
int       sk_forward(sk_model *m, int token, int pos, float *logits);
/* الخبير رقم j اللي اتختار في الطبقة layer في آخر sk_forward */
int       sk_model_selected(const sk_model *m, int layer, int j);
#endif

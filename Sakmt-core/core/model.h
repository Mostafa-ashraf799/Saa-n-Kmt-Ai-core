/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_MODEL_H
#define SAKMT_MODEL_H
#include "store.h"

typedef struct {
    int dim, n_layers, n_heads, n_kv_heads, head_dim, ffn_dim, vocab, max_seq;
    int n_experts;      /* 0 = dense */
    int top_k, moe_ffn_dim;
    int post_norms;        /* gemma2: RMSNorm بعد الـ attention وبعد الـ FFN قبل الـ residual */
    float attn_softcap, final_softcap;   /* gemma2: tanh soft-capping (0 = من غير) */
    int swa;               /* gemma2: نافذة sliding-window على الطبقات الزوجية (0 = من غير) */
    float attn_scale;      /* 0 = 1/sqrt(head_dim) */
    /* deepseek2: MLA (latent attention) + MoE بـ sigmoid/bias/groups */
    int mla, q_lora, kv_lora, qk_nope, qk_rope, v_head;   /* mla=1: head_dim = qk_nope+qk_rope ، n_kv_heads = 1 */
    int n_dense_lead;      /* أول N طبقات FFN عادي (dense) بدل MoE */
    int moe_sigmoid, moe_bias, n_group, group_used, shared_gated;
    int swa_pat;           /* 0: الطبقات الزوجية محلية (gemma2) ؛ N>0: الطبقة l محلية لو l%N < N-1 (gemma3، N=6) */
    float rope_theta_swa;  /* >0: rope base للطبقات المحلية (gemma3) — من غير scaling */
    int moe_norm;       /* GGUF MoE: renormalize top-k weights (mixtral/qwen3moe) */
    float moe_scale;    /* GGUF MoE: expert_weights_scale (0 أو 1 = من غير) */
    int shared_ffn_dim; /* GGUF MoE (qwen2moe): حجم الـ shared expert، 0 = مفيش */
    float rms_eps, rope_theta;
    /* معمارية (كلها 0 = سلوك llama القديم بالظبط) */
    int   rope_neox;        /* 1: أزواج (i, i+hd/2) ؛ 0: أزواج متجاورة (2i, 2i+1) */
    int   qkv_bias;         /* 1: attn_q/k/v.bias موجودة */
    int   qk_norm;          /* 1: attn_q_norm/attn_k_norm لكل head قبل الـ rope (qwen3) */
    int   act_gelu;         /* 1: GELU(tanh) بدل SiLU في الـ FFN (gemma) */
    float embed_scale;      /* >0: الـ embedding بيتضرب فيها (gemma = sqrt(dim)) */
    /* rope scaling (<=0 في freq_scale/mscale يعني 1) */
    float rope_freq_scale;  /* 1/factor */
    int   rope_yarn;        /* 1: YaRN */
    float rope_mscale;      /* attn_factor من الـ metadata */
    float rope_beta_fast, rope_beta_slow;
    int   rope_orig_ctx;
    int   rope_ff;          /* 1: rope_freqs.weight كعوامل تردد ؛ 2/3: rope_factors_long/short (LongRoPE، phi3) */
    int   kv_q8;            /* 1: KV cache مكمّم Q8_0 (head_dim مضاعف 32) — ذاكرة ~3.8x أقل بفرق دقة صغير */
} sk_config;

typedef struct sk_model sk_model;

/* بيبني sk_config من metadata ملف GGUF (arch = llama / qwen2 / qwen3 / gemma، dense). بيرفض بوضوح
 * (مع السبب في err) أي حاجة مش مدعومة: MoE، arch تانية، partial rotary، rope type غريب. max_seq_cap بيحد حجم الـ KV cache
 * (<=0 يعني 2048). كل tensors كل الطبقات بتتفحص (وجود + شكل) قبل ما يبدأ أي حساب. */
int sk_config_from_store(sk_store *st, int max_seq_cap, sk_config *cfg, char *err, size_t errcap);

sk_model *sk_model_create(const sk_config *c, sk_store *st, const sk_backend *be);
void      sk_model_free(sk_model *m);
/* token واحد في الموضع pos (لازم pos = 0,1,2,... بالترتيب)؛ logits حجمها vocab (أو NULL لو مش محتاجها: بيتخطى الـ lm_head) */
int       sk_forward(sk_model *m, int token, int pos, float *logits);
/* n توكن متتالية من الموضع pos0 في دفعات (الأوزان بتتقري مرة واحدة لكل دفعة بدل لكل توكن)، والناتج
 * بيطابق sk_forward توكن توكن بايت بايت. logits (أو NULL) للتوكن الأخير بس. */
int       sk_forward_batch(sk_model *m, const int *tokens, int n, int pos0, float *logits);
/* الخبير رقم j اللي اتختار في الطبقة layer في آخر sk_forward */
int       sk_model_selected(const sk_model *m, int layer, int j);
#endif

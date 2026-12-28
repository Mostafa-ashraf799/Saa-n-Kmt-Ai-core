/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_TOKENIZER_H
#define SAKMT_TOKENIZER_H
#include "store.h"

/* tokenizer من metadata ملف GGUF. المدعوم: tokenizer.ggml.model = "llama" (SentencePiece BPE بالـ scores
 * + byte fallback) و "gpt2" (byte-level BPE) مع pre-tokenizer: gpt-2 / llama-bpe(llama3) / qwen2.
 * غيره بيتفض بسبب واضح. */
typedef struct sk_tok sk_tok;

sk_tok *sk_tok_from_store(const sk_store *st, char *err, size_t errcap);
void    sk_tok_free(sk_tok *t);
int     sk_tok_n_vocab(const sk_tok *t);
int     sk_tok_bos(const sk_tok *t);   /* -1 لو مفيش */
int     sk_tok_eos(const sk_tok *t);
/* token نهاية توليد (EOS أو <|im_end|> / <|eot_id|> / <end_of_turn> … زي llama.cpp) */
int     sk_tok_is_eog(const sk_tok *t, int id);
/* هل الموديل عايز BOS في أول النص (من metadata أو الافتراضي حسب النوع) */
int     sk_tok_add_bos(const sk_tok *t);

/* بيرجع عدد الـ tokens، أو -1 لو cap صغير. add_bos=1 بيحط BOS في الأول.
 * الـ control tokens زي "<s>" بتتعامل كنص عادي هنا (استخدم sk_tok_encode_ex لتفسيرها). */
int     sk_tok_encode(const sk_tok *t, const char *text, int add_bos, int *out, int cap);

/* زي sk_tok_encode بس parse_special=1 بيحوّل النصوص الخاصة ("<|im_start|>" ، "<s>" …) لـ tokens بتاعتها.
 * (الـ user-defined بتتقسم دايماً زي llama.cpp، والـ control بس لما parse_special=1) */
int     sk_tok_encode_ex(const sk_tok *t, const char *text, int add_bos, int parse_special, int *out, int cap);

/* البايتات الخام للـ token (▁ -> مسافة، <0xNN> -> بايت). بيرجع الطول (ممكن 0 للـ control)،
 * وبيكتب لحد cap-1 بايت + NUL. */
int     sk_tok_piece(const sk_tok *t, int id, char *buf, size_t cap);
/* ids -> نص كامل. المسافة البادئة الوهمية في أول النص بتتشال (زي sentencepiece). */
int     sk_tok_decode(const sk_tok *t, const int *ids, int n, char *buf, size_t cap);
#endif

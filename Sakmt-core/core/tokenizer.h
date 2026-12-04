/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_TOKENIZER_H
#define SAKMT_TOKENIZER_H
#include "store.h"

/* tokenizer من metadata ملف GGUF. المدعوم: tokenizer.ggml.model = "llama"
 * (SentencePiece BPE بالـ scores + byte fallback). غيره بيتفض بسبب واضح. */
typedef struct sk_tok sk_tok;

sk_tok *sk_tok_from_store(const sk_store *st, char *err, size_t errcap);
void    sk_tok_free(sk_tok *t);
int     sk_tok_n_vocab(const sk_tok *t);
int     sk_tok_bos(const sk_tok *t);   /* -1 لو مفيش */
int     sk_tok_eos(const sk_tok *t);

/* بيرجع عدد الـ tokens، أو -1 لو cap صغير. add_bos=1 بيحط BOS في الأول.
 * ما بيفسّرش النصوص الخاصة زي "<s>" (بتتعامل كنص عادي). */
int     sk_tok_encode(const sk_tok *t, const char *text, int add_bos, int *out, int cap);

/* البايتات الخام للـ token (▁ -> مسافة، <0xNN> -> بايت). بيرجع الطول (ممكن 0 للـ control)،
 * وبيكتب لحد cap-1 بايت + NUL. */
int     sk_tok_piece(const sk_tok *t, int id, char *buf, size_t cap);
/* ids -> نص كامل. المسافة البادئة الوهمية في أول النص بتتشال (زي sentencepiece). */
int     sk_tok_decode(const sk_tok *t, const int *ids, int n, char *buf, size_t cap);
#endif

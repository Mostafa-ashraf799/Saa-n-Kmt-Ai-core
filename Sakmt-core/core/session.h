/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_SESSION_H
#define SAKMT_SESSION_H
#include "model.h"
#include "tokenizer.h"
#include "sampler.h"

/* جلسة توليد فوق موديل واحد: بتحتفظ بالـ KV cache وبتعيد استخدام أطول prefix مشترك بين الطلبات.
 * مش thread-safe: طلب واحد في الوقت. */
typedef struct sk_session sk_session;
typedef int (*sk_emit_fn)(void *ud, const char *s, size_t n);   /* بيرجع != 0 لو عايز توقف (العميل قفل مثلاً) */

sk_session *sk_session_new(sk_model *m, const sk_config *cfg, sk_tok *tok, int use_batch);
void        sk_session_free(sk_session *s);
void        sk_session_reset(sk_session *s);          /* انسَ الـ KV cache */

/* prefill لـ ids[0..np) ثم توليد لحد max_new توكن. النص بيتبعت لـ emit أول بأول (بعد تطبيق stops).
 * gen (اختياري، سعته max_new) بياخد التوكنات. finish: 0 = وصل الحد، 1 = توكن نهاية أو stop string، 2 = العميل أوقف.
 * بيرجع عدد التوكنات المولّدة أو -1 لو غلط. */
int sk_session_generate(sk_session *s, const int *ids, int np, int max_new, sk_sampler *smp,
                        const char *const *stops, int nstops, sk_emit_fn emit, void *ud, int *gen, int *finish);
#endif

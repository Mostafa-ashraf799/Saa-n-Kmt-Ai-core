/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#include "session.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct sk_session {
    sk_model *m; const sk_config *cfg; sk_tok *tok;
    int *cache; int ncache;            /* التوكنات اللي الـ KV شايلها: الموضع i = cache[i] */
    float *lg; int use_batch;
};

sk_session *sk_session_new(sk_model *m, const sk_config *cfg, sk_tok *tok, int use_batch) {
    sk_session *s = (sk_session *)calloc(1, sizeof *s);
    if (!s) return NULL;
    s->m = m; s->cfg = cfg; s->tok = tok; s->use_batch = use_batch;
    s->cache = (int *)malloc((size_t)cfg->max_seq * sizeof(int));
    s->lg = (float *)malloc((size_t)cfg->vocab * sizeof(float));
    if (!s->cache || !s->lg) { sk_session_free(s); return NULL; }
    return s;
}
void sk_session_free(sk_session *s) { if (s) { free(s->cache); free(s->lg); free(s); } }
void sk_session_reset(sk_session *s) { s->ncache = 0; }

int sk_session_generate(sk_session *s, const int *ids, int np, int max_new, sk_sampler *smp,
                        const char *const *stops, int nstops, sk_emit_fn emit, void *ud, int *gen, int *finish) {
    const sk_config *cfg = s->cfg;
    int fin = 0;
    if (finish) *finish = 0;
    if (np <= 0 || np >= cfg->max_seq) return -1;
    int common = 0;
    while (common < np - 1 && common < s->ncache && s->cache[common] == ids[common]) common++;
    int todo = np - 1 - common;
    s->ncache = common;               /* لو فشلنا في النص، الـ cache ما يتصدقش بعد النقطة دي */
    if (todo > 0) {
        int rc = 0;
        if (s->use_batch) rc = sk_forward_batch(s->m, ids + common, todo, common, NULL);
        else for (int i = 0; i < todo && !rc; i++) rc = sk_forward(s->m, ids[common + i], common + i, NULL);
        if (rc) return -1;
    }
    memcpy(s->cache, ids, (size_t)(np - 1) * sizeof(int)); s->ncache = np - 1;

    sk_sampler_reset(smp);
    for (int i = 0; i < np; i++) sk_sampler_accept(smp, ids[i]);
    sk_stop *sp = nstops > 0 ? sk_stop_new(stops, nstops) : NULL;

    int ng = 0, cur = ids[np - 1], pos = np - 1, stopped = 0, aborted = 0;
    char pb[1024], ob[8192];
    while (ng < max_new && pos < cfg->max_seq && !stopped && !aborted) {
        if (sk_forward(s->m, cur, pos, s->lg)) { sk_stop_free(sp); s->ncache = 0; return -1; }
        s->cache[s->ncache++] = cur;
        pos++;
        int nx = sk_sampler_sample(smp, s->lg);
        if (sk_tok_is_eog(s->tok, nx)) { fin = 1; break; }
        if (gen) gen[ng] = nx;
        ng++; cur = nx;
        sk_sampler_accept(smp, nx);
        int pl = ng == 1 ? sk_tok_decode(s->tok, &nx, 1, pb, sizeof pb) : sk_tok_piece(s->tok, nx, pb, sizeof pb);
        if (pl < 0) pl = 0;
        if (pl > (int)sizeof pb - 1) pl = (int)sizeof pb - 1;
        if (sp) {
            if (sk_stop_feed(sp, pb, (size_t)pl, &stopped) < 0) { sk_stop_free(sp); return -1; }
            size_t k = sk_stop_take(sp, ob, sizeof ob);
            if (k && emit && emit(ud, ob, k)) aborted = 1;
        } else if (pl && emit && emit(ud, pb, (size_t)pl)) aborted = 1;
    }
    if (sp) {
        if (!stopped && !aborted) { size_t k = sk_stop_flush(sp, ob, sizeof ob); if (k && emit && emit(ud, ob, k)) aborted = 1; }
        if (stopped) fin = 1;
        sk_stop_free(sp);
    }
    if (aborted) fin = 2;
    if (finish) *finish = fin;
    return ng;
}

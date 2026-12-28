/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#include "sampler.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct sk_sampler {
    sk_sampler_cfg c;
    int vocab;
    int *hist; size_t hn, hcap;
    int *cnt;                   /* عدّاد التكرار داخل النافذة */
    float *w; int *idx;         /* شغل مؤقت */
    uint64_t rng;
};

sk_sampler_cfg sk_sampler_default_cfg(void) {
    sk_sampler_cfg c; memset(&c, 0, sizeof c);
    c.top_p = 1.0f; c.repeat_penalty = 1.0f; c.seed = 1;
    return c;
}

static uint64_t rng_next(uint64_t *s) {           /* splitmix64: بسيط وثابت على كل المنصات */
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

sk_sampler *sk_sampler_new(const sk_sampler_cfg *c, int vocab) {
    if (!c || vocab <= 0) return NULL;
    sk_sampler *s = (sk_sampler *)calloc(1, sizeof *s);
    if (!s) return NULL;
    s->c = *c; s->vocab = vocab; s->rng = c->seed;
    s->cnt = (int *)calloc((size_t)vocab, sizeof(int));
    s->w = (float *)malloc((size_t)vocab * sizeof(float));
    s->idx = (int *)malloc((size_t)vocab * sizeof(int));
    if (!s->cnt || !s->w || !s->idx) { sk_sampler_free(s); return NULL; }
    return s;
}
void sk_sampler_free(sk_sampler *s) {
    if (s) { free(s->hist); free(s->cnt); free(s->w); free(s->idx); free(s); }
}
void sk_sampler_reset(sk_sampler *s) {
    s->hn = 0; memset(s->cnt, 0, (size_t)s->vocab * sizeof(int)); s->rng = s->c.seed;
}

static int window(const sk_sampler *s) {
    int n = s->c.repeat_last_n;
    return (n <= 0 || (size_t)n > s->hn) ? (int)s->hn : n;
}

void sk_sampler_accept(sk_sampler *s, int token) {
    if (token < 0 || token >= s->vocab) return;
    if (s->hn == s->hcap) {
        size_t nc = s->hcap ? s->hcap * 2 : 256;
        int *nh = (int *)realloc(s->hist, nc * sizeof(int));
        if (!nh) return;
        s->hist = nh; s->hcap = nc;
    }
    s->hist[s->hn++] = token;
}

/* ترتيب تنازلي بالقيمة، والتعادل بالفهرس الأصغر (ثابت وقابل للتكرار) */
static const float *g_key;
static int cmp_desc(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    if (g_key[x] != g_key[y]) return g_key[x] > g_key[y] ? -1 : 1;
    return x < y ? -1 : x > y;
}

int sk_sampler_probs(sk_sampler *s, const float *logits, float *probs) {
    int V = s->vocab;
    float *w = s->w;
    memcpy(w, logits, (size_t)V * sizeof(float));
    /* 1) penalties على آخر repeat_last_n توكن */
    int wn = window(s);
    int pen = (s->c.repeat_penalty > 0 && s->c.repeat_penalty != 1.0f) || s->c.freq_penalty != 0 || s->c.presence_penalty != 0;
    if (pen && wn > 0) {
        const int *h = s->hist + (s->hn - (size_t)wn);
        for (int i = 0; i < wn; i++) s->cnt[h[i]]++;
        for (int i = 0; i < wn; i++) {
            int t = h[i];
            if (s->cnt[t] <= 0) continue;           /* اتعالج قبل كده */
            int c = s->cnt[t]; s->cnt[t] = 0;
            if (s->c.repeat_penalty > 0 && s->c.repeat_penalty != 1.0f)
                w[t] = w[t] > 0 ? w[t] / s->c.repeat_penalty : w[t] * s->c.repeat_penalty;
            w[t] -= (float)c * s->c.freq_penalty + (c > 0 ? s->c.presence_penalty : 0.0f);
        }
    }
    /* greedy */
    for (int i = 0; i < V; i++) probs[i] = 0.0f;
    if (s->c.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; i++) if (w[i] > w[best]) best = i;
        probs[best] = 1.0f;
        return 0;
    }
    /* 2) ترتيب المرشحين (كلهم أو أعلى k) */
    int *idx = s->idx, n = V;
    for (int i = 0; i < V; i++) idx[i] = i;
    g_key = w;
    int k = s->c.top_k;
    if (k > 0 && k < V) {
        /* اختيار أعلى k بـ quickselect بسيط ثم ترتيبهم */
        int lo = 0, hi = V - 1;
        while (lo < hi) {
            int piv = idx[(lo + hi) / 2], i = lo, j = hi;
            while (i <= j) {
                while (cmp_desc(&idx[i], &piv) < 0) i++;
                while (cmp_desc(&idx[j], &piv) > 0) j--;
                if (i <= j) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j--; }
            }
            if (k - 1 <= j) hi = j; else if (k - 1 >= i) lo = i; else break;
        }
        n = k;
    }
    qsort(idx, (size_t)n, sizeof(int), cmp_desc);
    /* 3) top_p على softmax بين المرشحين */
    float mx = w[idx[0]], sum = 0.0f;
    float *p = (float *)malloc((size_t)n * sizeof(float));
    if (!p) return -1;
    for (int i = 0; i < n; i++) { p[i] = expf(w[idx[i]] - mx); sum += p[i]; }
    for (int i = 0; i < n; i++) p[i] /= sum;
    if (s->c.top_p > 0 && s->c.top_p < 1.0f) {
        float cum = 0.0f; int keep = n;
        for (int i = 0; i < n; i++) { cum += p[i]; if (cum >= s->c.top_p) { keep = i + 1; break; } }
        n = keep;
    }
    /* 4) min_p نسبةً لأعلى احتمال */
    if (s->c.min_p > 0) {
        float thr = s->c.min_p * p[0]; int keep = 0;
        while (keep < n && p[keep] >= thr) keep++;
        if (keep < 1) keep = 1;
        n = keep;
    }
    /* 5) temperature على اللي فاضل */
    float m2 = w[idx[0]], t2 = 0.0f;
    for (int i = 0; i < n; i++) { p[i] = expf((w[idx[i]] - m2) / s->c.temperature); t2 += p[i]; }
    for (int i = 0; i < n; i++) probs[idx[i]] = p[i] / t2;
    free(p);
    return 0;
}

int sk_sampler_sample(sk_sampler *s, const float *logits) {
    float *pr = (float *)malloc((size_t)s->vocab * sizeof(float));
    if (!pr) return -1;
    int tok = -1;
    if (sk_sampler_probs(s, logits, pr) == 0) {
        if (s->c.temperature <= 0.0f) {
            for (int i = 0; i < s->vocab; i++) if (pr[i] > 0) { tok = i; break; }
        } else {
            double u = (double)(rng_next(&s->rng) >> 11) * (1.0 / 9007199254740992.0), acc = 0.0;
            int last = -1;
            for (int i = 0; i < s->vocab; i++) {
                if (pr[i] <= 0) continue;
                last = i; acc += pr[i];
                if (u < acc) { tok = i; break; }
            }
            if (tok < 0) tok = last;         /* خطأ تقريب: آخر مرشح */
        }
    }
    free(pr);
    if (tok >= 0) sk_sampler_accept(s, tok);
    return tok;
}

/* ---------- stop strings ---------- */
struct sk_stop {
    char **s; size_t *len; int n;
    char *buf; size_t bn, bcap;     /* نص مش متطبع لسه */
    size_t safe;                    /* أول safe بايت جاهزين للطباعة */
    int done;
};

sk_stop *sk_stop_new(const char *const *stops, int n) {
    sk_stop *t = (sk_stop *)calloc(1, sizeof *t);
    if (!t) return NULL;
    t->s = (char **)calloc((size_t)(n > 0 ? n : 1), sizeof(char *));
    t->len = (size_t *)calloc((size_t)(n > 0 ? n : 1), sizeof(size_t));
    if (!t->s || !t->len) { sk_stop_free(t); return NULL; }
    for (int i = 0; i < n; i++) {
        if (!stops[i] || !stops[i][0]) continue;
        t->s[t->n] = strdup(stops[i]); t->len[t->n] = strlen(stops[i]);
        if (!t->s[t->n]) { sk_stop_free(t); return NULL; }
        t->n++;
    }
    return t;
}
void sk_stop_free(sk_stop *t) {
    if (!t) return;
    for (int i = 0; i < t->n; i++) free(t->s[i]);
    free(t->s); free(t->len); free(t->buf); free(t);
}

int sk_stop_feed(sk_stop *t, const char *text, size_t n, int *stopped) {
    if (stopped) *stopped = 0;
    if (t->done) { if (stopped) *stopped = 1; return (int)t->safe; }
    if (t->bn + n > t->bcap) {
        size_t nc = (t->bn + n) * 2 + 64;
        char *nb = (char *)realloc(t->buf, nc);
        if (!nb) return -1;
        t->buf = nb; t->bcap = nc;
    }
    memcpy(t->buf + t->bn, text, n); t->bn += n;
    /* أقدم موضع فيه stop string كاملة داخل الـ buffer */
    size_t hit = (size_t)-1;
    for (int i = 0; i < t->n; i++) {
        if (t->bn < t->len[i]) continue;
        for (size_t p = t->safe; p + t->len[i] <= t->bn && p < hit; p++)
            if (!memcmp(t->buf + p, t->s[i], t->len[i])) { hit = p; break; }
    }
    if (hit != (size_t)-1) {
        t->bn = hit; t->safe = hit; t->done = 1;
        if (stopped) *stopped = 1;
        return (int)t->safe;
    }
    /* احجز أطول ذيل هو بداية لأي stop string */
    size_t hold = 0;
    for (int i = 0; i < t->n; i++) {
        size_t m = t->len[i] - 1 < t->bn ? t->len[i] - 1 : t->bn;
        for (; m > hold; m--)
            if (!memcmp(t->buf + t->bn - m, t->s[i], m)) { hold = m; break; }
    }
    t->safe = t->bn - hold;
    return (int)t->safe;
}

size_t sk_stop_take(sk_stop *t, char *out, size_t cap) {
    size_t k = t->safe < cap ? t->safe : cap;
    memcpy(out, t->buf, k);
    memmove(t->buf, t->buf + k, t->bn - k);
    t->bn -= k; t->safe -= k;
    return k;
}

size_t sk_stop_flush(sk_stop *t, char *out, size_t cap) {
    size_t k = t->bn < cap ? t->bn : cap;
    memcpy(out, t->buf, k);
    memmove(t->buf, t->buf + k, t->bn - k);
    t->bn -= k; t->safe = t->safe > k ? t->safe - k : 0;
    return k;
}

/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * اختبارات على موديلات وهمية بتتولد وقت التشغيل في /tmp وبتتمسح.
 * ممنوع تتحط أي أوزان داخل الـ repo. */
#include "../core/model.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)
#define NM(...) snprintf(nb, sizeof nb, __VA_ARGS__)

static uint32_t g_s = 2024u;
static float frand(void) {
    g_s = g_s * 1664525u + 1013904223u;
    return (float)((g_s >> 8) & 0xFFFF) / 32768.0f - 1.0f;
}

/* ---------- موديل وهمي في الذاكرة ---------- */
#define MAXT 160
#define MAXD 128
typedef struct { char name[SK_NAME_MAX]; int64_t r, c; float *d; size_t n; } T;
typedef struct { T t[MAXT]; int n; } TL;

static void add(TL *l, const char *name, int64_t r, int64_t c, float scale, int norm) {
    if (l->n >= MAXT) { fprintf(stderr, "test bug: too many tensors\n"); exit(2); }
    T *t = &l->t[l->n++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->r = r; t->c = c;
    t->n = (size_t)r * (size_t)(c ? c : 1);
    t->d = (float *)malloc(t->n * sizeof(float));
    for (size_t i = 0; i < t->n; i++) t->d[i] = norm ? 1.0f + 0.1f * frand() : frand() * scale;
}

static void free_tl(TL *l) { for (int i = 0; i < l->n; i++) free(l->t[i].d); free(l); }

static void build(const sk_config *c, TL *l) {
    char nb[SK_NAME_MAX];
    int d = c->dim, qd = c->n_heads * c->head_dim, kvd = c->n_kv_heads * c->head_dim;
    float sd = 0.8f / sqrtf((float)d), sq = 0.8f / sqrtf((float)qd);
    add(l, "tok_embd", c->vocab, d, 0.5f, 0);
    for (int L = 0; L < c->n_layers; L++) {
        NM("layers.%d.attn_norm", L); add(l, nb, d, 0, 0, 1);
        NM("layers.%d.wq", L); add(l, nb, qd, d, sd, 0);
        NM("layers.%d.wk", L); add(l, nb, kvd, d, sd, 0);
        NM("layers.%d.wv", L); add(l, nb, kvd, d, sd, 0);
        NM("layers.%d.wo", L); add(l, nb, d, qd, sq, 0);
        NM("layers.%d.ffn_norm", L); add(l, nb, d, 0, 0, 1);
        if (c->n_experts == 0) {
            float sf = 0.8f / sqrtf((float)c->ffn_dim);
            NM("layers.%d.w_gate", L); add(l, nb, c->ffn_dim, d, sd, 0);
            NM("layers.%d.w_up", L);   add(l, nb, c->ffn_dim, d, sd, 0);
            NM("layers.%d.w_down", L); add(l, nb, d, c->ffn_dim, sf, 0);
        } else {
            float sf = 0.8f / sqrtf((float)c->moe_ffn_dim);
            NM("layers.%d.router", L); add(l, nb, c->n_experts, d, 1.0f, 0);
            for (int e = 0; e < c->n_experts; e++) {
                NM("layers.%d.exp.%d.w_gate", L, e); add(l, nb, c->moe_ffn_dim, d, sd, 0);
                NM("layers.%d.exp.%d.w_up", L, e);   add(l, nb, c->moe_ffn_dim, d, sd, 0);
                NM("layers.%d.exp.%d.w_down", L, e); add(l, nb, d, c->moe_ffn_dim, sf, 0);
            }
        }
    }
    add(l, "out_norm", d, 0, 0, 1);
    add(l, "lm_head", c->vocab, d, sd, 0);
}

static const T *findt(const TL *l, const char *n) {
    for (int i = 0; i < l->n; i++) if (!strcmp(l->t[i].name, n)) return &l->t[i];
    fprintf(stderr, "test bug: missing tensor %s\n", n);
    exit(2);
}

static int write_model_file(const char *path, const TL *l) {
    size_t cap = 4096 + (size_t)l->n * 256, o = 0;
    char *h = (char *)malloc(cap);
    if (!h) return -1;
    o += (size_t)snprintf(h + o, cap - o, "{\"__metadata__\":{\"format\":\"pt\"}");
    uint64_t off = 0;
    for (int i = 0; i < l->n; i++) {
        const T *t = &l->t[i];
        uint64_t sz = (uint64_t)t->n * 4;
        if (t->c)
            o += (size_t)snprintf(h + o, cap - o,
                ",\"%s\":{\"dtype\":\"F32\",\"shape\":[%lld,%lld],\"data_offsets\":[%llu,%llu]}",
                t->name, (long long)t->r, (long long)t->c,
                (unsigned long long)off, (unsigned long long)(off + sz));
        else
            o += (size_t)snprintf(h + o, cap - o,
                ",\"%s\":{\"dtype\":\"F32\",\"shape\":[%lld],\"data_offsets\":[%llu,%llu]}",
                t->name, (long long)t->r,
                (unsigned long long)off, (unsigned long long)(off + sz));
        off += sz;
    }
    o += (size_t)snprintf(h + o, cap - o, "}");
    while (o % 8) h[o++] = ' ';
    FILE *f = fopen(path, "wb");
    if (!f) { free(h); return -1; }
    unsigned char lb[8];
    for (int i = 0; i < 8; i++) lb[i] = (unsigned char)(((uint64_t)o >> (8 * i)) & 0xFF);
    fwrite(lb, 1, 8, f);
    fwrite(h, 1, o, f);
    for (int i = 0; i < l->n; i++) fwrite(l->t[i].d, sizeof(float), l->t[i].n, f);
    fclose(f);
    free(h);
    return 0;
}

/* ---------- المرجع: كتابة مستقلة بـ double ---------- */
static void ref_mm(const T *w, const double *x, double *y) {
    for (int64_t r = 0; r < w->r; r++) {
        double s = 0;
        for (int64_t k = 0; k < w->c; k++) s += (double)w->d[r * w->c + k] * x[k];
        y[r] = s;
    }
}

static void ref_norm(const T *g, const double *x, double *y, int n, double eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    double inv = 1.0 / sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * (double)g->d[i];
}

static void ref_ffn(const TL *l, const char *pfx, const double *in, double *out, int hid) {
    char nb[SK_NAME_MAX];
    double g[MAXD], u[MAXD], h[MAXD];
    NM("%s.w_gate", pfx); ref_mm(findt(l, nb), in, g);
    NM("%s.w_up", pfx);   ref_mm(findt(l, nb), in, u);
    for (int i = 0; i < hid; i++) h[i] = g[i] / (1.0 + exp(-g[i])) * u[i];
    NM("%s.w_down", pfx); ref_mm(findt(l, nb), h, out);
}

static void ref_rope(double *v, int nheads, int hd, int pos, double theta) {
    for (int h = 0; h < nheads; h++) {
        double *p = v + h * hd;
        for (int i = 0; i < hd / 2; i++) {
            double ang = pos * pow(theta, -2.0 * i / hd), cs = cos(ang), sn = sin(ang);
            double a = p[2 * i], b = p[2 * i + 1];
            p[2 * i] = a * cs - b * sn;
            p[2 * i + 1] = a * sn + b * cs;
        }
    }
}

static void ref_forward(const sk_config *c, const TL *l, int token, int pos,
                        double *kc, double *vc, double *logits, int *sel) {
    char nb[SK_NAME_MAX];
    int d = c->dim, hd = c->head_dim, qd = c->n_heads * hd, kvd = c->n_kv_heads * hd;
    double x[MAXD], xn[MAXD], q[MAXD], k[MAXD], v[MAXD], att[MAXD], tmp[MAXD], acc[MAXD];
    double rl[16], sc[32];
    (void)qd;
    const T *em = findt(l, "tok_embd");
    for (int i = 0; i < d; i++) x[i] = em->d[(size_t)token * d + i];
    for (int L = 0; L < c->n_layers; L++) {
        NM("layers.%d.attn_norm", L); ref_norm(findt(l, nb), x, xn, d, c->rms_eps);
        NM("layers.%d.wq", L); ref_mm(findt(l, nb), xn, q);
        NM("layers.%d.wk", L); ref_mm(findt(l, nb), xn, k);
        NM("layers.%d.wv", L); ref_mm(findt(l, nb), xn, v);
        ref_rope(q, c->n_heads, hd, pos, c->rope_theta);
        ref_rope(k, c->n_kv_heads, hd, pos, c->rope_theta);
        double *kl = kc + (size_t)L * c->max_seq * kvd, *vl = vc + (size_t)L * c->max_seq * kvd;
        memcpy(kl + (size_t)pos * kvd, k, (size_t)kvd * sizeof(double));
        memcpy(vl + (size_t)pos * kvd, v, (size_t)kvd * sizeof(double));
        int rep = c->n_heads / c->n_kv_heads;
        for (int h = 0; h < c->n_heads; h++) {
            int kvh = h / rep;
            double mx = -1e300, sum = 0;
            for (int p = 0; p <= pos; p++) {
                const double *kp = kl + (size_t)p * kvd + (size_t)kvh * hd;
                double s = 0;
                for (int i = 0; i < hd; i++) s += q[h * hd + i] * kp[i];
                sc[p] = s / sqrt((double)hd);
                if (sc[p] > mx) mx = sc[p];
            }
            for (int p = 0; p <= pos; p++) { sc[p] = exp(sc[p] - mx); sum += sc[p]; }
            for (int i = 0; i < hd; i++) {
                double o = 0;
                for (int p = 0; p <= pos; p++) o += sc[p] / sum * vl[(size_t)p * kvd + (size_t)kvh * hd + i];
                att[h * hd + i] = o;
            }
        }
        NM("layers.%d.wo", L); ref_mm(findt(l, nb), att, tmp);
        for (int i = 0; i < d; i++) x[i] += tmp[i];
        NM("layers.%d.ffn_norm", L); ref_norm(findt(l, nb), x, xn, d, c->rms_eps);
        if (c->n_experts == 0) {
            NM("layers.%d", L); ref_ffn(l, nb, xn, tmp, c->ffn_dim);
            for (int i = 0; i < d; i++) x[i] += tmp[i];
        } else {
            int E = c->n_experts, K = c->top_k;
            NM("layers.%d.router", L); ref_mm(findt(l, nb), xn, rl);
            int *s = sel + L * K;
            for (int j = 0; j < K; j++) {
                int best = -1;
                for (int e = 0; e < E; e++) {
                    int used = 0;
                    for (int z = 0; z < j; z++) if (s[z] == e) used = 1;
                    if (used) continue;
                    if (best < 0 || rl[e] > rl[best]) best = e;
                }
                s[j] = best;
            }
            double mxv = rl[s[0]], tot = 0, w[16];
            for (int j = 0; j < K; j++) { w[j] = exp(rl[s[j]] - mxv); tot += w[j]; }
            for (int i = 0; i < d; i++) acc[i] = 0;
            for (int j = 0; j < K; j++) {
                NM("layers.%d.exp.%d", L, s[j]);
                ref_ffn(l, nb, xn, tmp, c->moe_ffn_dim);
                for (int i = 0; i < d; i++) acc[i] += w[j] / tot * tmp[i];
            }
            for (int i = 0; i < d; i++) x[i] += acc[i];
        }
    }
    ref_norm(findt(l, "out_norm"), x, xn, d, c->rms_eps);
    ref_mm(findt(l, "lm_head"), xn, logits);
}

/* ---------- تتبع مسار البيانات ---------- */
typedef struct {
    int print;
    uint64_t n_hit_ram, n_hit_vram, n_miss, n_evict, n_promote;
    char exp_miss[128][SK_NAME_MAX];
    int n_exp_miss;
} TR;

static void on_event(const sk_event *ev, void *u) {
    TR *t = (TR *)u;
    const char *k = "?";
    switch (ev->kind) {
    case SK_EV_HIT_VRAM: t->n_hit_vram++; k = "VRAM hit"; break;
    case SK_EV_HIT_RAM:  t->n_hit_ram++;  k = "RAM hit"; break;
    case SK_EV_MISS_DISK: t->n_miss++;    k = "DISK -> RAM"; break;
    case SK_EV_EVICT:    t->n_evict++;    k = "RAM -> disk (evict)"; break;
    case SK_EV_PROMOTE:  t->n_promote++;  k = "RAM -> VRAM"; break;
    }
    if (t->print) printf("    %-20s %-26s %6zu B\n", k, ev->name, ev->nbytes);
    if (ev->kind == SK_EV_MISS_DISK && strstr(ev->name, ".exp.")) {
        for (int i = 0; i < t->n_exp_miss; i++) if (!strcmp(t->exp_miss[i], ev->name)) return;
        if (t->n_exp_miss < 128) snprintf(t->exp_miss[t->n_exp_miss++], SK_NAME_MAX, "%s", ev->name);
    }
}

static int run_engine(const sk_config *c, const char *path, size_t ram, size_t vram, int promote,
                      int print_tok0, const int *toks, int nt, float *logits_all,
                      TR *tr, sk_store_stats *out_stats, int *sel_log, int *miss_tok) {
    const sk_backend *be = sk_select_backend(NULL);
    sk_store_cfg sc;
    memset(&sc, 0, sizeof sc);
    sc.ram_budget = ram; sc.vram_budget = vram; sc.promote_after = promote;
    sc.backend = be; sc.trace = on_event; sc.trace_user = tr;
    sk_store *s = sk_store_open(path, &sc);
    if (!s) return -1;
    sk_model *m = sk_model_create(c, s, be);
    if (!m) { sk_store_close(s); return -1; }
    int rc = 0;
    for (int t = 0; t < nt; t++) {
        tr->print = print_tok0 && t == 0;
        uint64_t m0 = tr->n_miss;
        if (sk_forward(m, toks[t], t, logits_all + (size_t)t * c->vocab)) { rc = -1; break; }
        if (miss_tok) miss_tok[t] = (int)(tr->n_miss - m0);
        if (sel_log && c->n_experts)
            for (int l = 0; l < c->n_layers; l++)
                for (int j = 0; j < c->top_k; j++)
                    sel_log[(t * c->n_layers + l) * c->top_k + j] = sk_model_selected(m, l, j);
    }
    tr->print = 0;
    *out_stats = sk_store_get_stats(s);
    sk_model_free(m);
    sk_store_close(s);
    return rc;
}

static double max_err(const float *got, const double *ref, int n) {
    double m = 0;
    for (int i = 0; i < n; i++) {
        double e = fabs((double)got[i] - ref[i]) / (1.0 + fabs(ref[i]));
        if (isnan(e)) return 1e30;
        if (e > m) m = e;
    }
    return m;
}

static void file_sizes(const TL *l, size_t *total, size_t *largest) {
    *total = 0; *largest = 0;
    for (int i = 0; i < l->n; i++) {
        size_t b = l->t[i].n * 4;
        *total += b;
        if (b > *largest) *largest = b;
    }
}

/* ---------- الاختبارات ---------- */
static void test_dtypes(void) {
    printf("[safetensors: F16 / BF16 / metadata / truncated file]\n");
    const char *json =
        "{ \"__metadata__\": {\"format\":\"pt\",\"note\":\"x{y}[z]\"},"
        "\"a\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,8]},"
        "\"b\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[8,16]} }";
    uint16_t vals[8] = {0x3C00, 0xC000, 0x3800, 0x0000, 0x3F80, 0xC000, 0x3F00, 0x0000};
    unsigned char data[16];
    for (int i = 0; i < 8; i++) { data[2 * i] = vals[i] & 0xFF; data[2 * i + 1] = vals[i] >> 8; }
    char path[] = "/tmp/sakmt_dt_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) { CHECK(0, "mkstemp"); return; }
    close(fd);
    for (int pass = 0; pass < 2; pass++) {
        FILE *f = fopen(path, "wb");
        size_t jl = strlen(json), hl = jl;
        unsigned char lb[8];
        for (int i = 0; i < 8; i++) lb[i] = (unsigned char)((hl >> (8 * i)) & 0xFF);
        fwrite(lb, 1, 8, f); fwrite(json, 1, jl, f);
        fwrite(data, 1, pass == 0 ? 16 : 8, f);   /* pass 1 = ملف مقطوع */
        fclose(f);
        sk_store_cfg sc; memset(&sc, 0, sizeof sc);
        sc.ram_budget = 1 << 20; sc.backend = sk_select_backend(NULL);
        sk_store *s = sk_store_open(path, &sc);
        if (pass == 1) { CHECK(s == NULL, "truncated file should be rejected"); if (s) sk_store_close(s); break; }
        CHECK(s != NULL, "open failed");
        if (!s) break;
        sk_tensor t;
        CHECK(sk_store_count(s) == 2, "count=%d", sk_store_count(s));
        CHECK(sk_store_get(s, "a", &t) == 0, "get a");
        const float *a = (const float *)t.data;
        CHECK(a[0] == 1.0f && a[1] == -2.0f && a[2] == 0.5f && a[3] == 0.0f,
              "F16 decode: %g %g %g %g", a[0], a[1], a[2], a[3]);
        CHECK(sk_store_get(s, "b", &t) == 0, "get b");
        const float *b = (const float *)t.data;
        CHECK(b[0] == 1.0f && b[1] == -2.0f && b[2] == 0.5f && b[3] == 0.0f, "BF16 decode");
        CHECK(t.shape[0] == 2 && t.shape[1] == 2, "shape");
        CHECK(sk_store_get(s, "nope", &t) != 0, "missing tensor should fail");
        sk_store_close(s);
    }
    unlink(path);
    CHECK(access(path, F_OK) != 0, "temp file not removed");
}

static void test_dense(void) {
    printf("[dense model (synthetic): GQA 4q/2kv, RoPE, SwiGLU, KV cache]\n");
    sk_config c;
    memset(&c, 0, sizeof c);
    c.dim = 32; c.n_layers = 2; c.n_heads = 4; c.n_kv_heads = 2; c.head_dim = 8;
    c.ffn_dim = 48; c.vocab = 50; c.max_seq = 16; c.rms_eps = 1e-5f; c.rope_theta = 10000.0f;
    TL *l = (TL *)calloc(1, sizeof *l);
    build(&c, l);
    char path[] = "/tmp/sakmt_dense_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) { CHECK(0, "mkstemp"); free_tl(l); return; }
    close(fd);
    CHECK(write_model_file(path, l) == 0, "write model");

    enum { NT = 6 };
    int toks[NT] = {3, 17, 8, 42, 5, 0};
    int kvd = c.n_kv_heads * c.head_dim, V = c.vocab;
    size_t kvn = (size_t)c.n_layers * c.max_seq * kvd;
    double *kc = (double *)calloc(kvn, sizeof(double)), *vc = (double *)calloc(kvn, sizeof(double));
    double *ref = (double *)malloc((size_t)NT * V * sizeof(double));
    for (int t = 0; t < NT; t++) ref_forward(&c, l, toks[t], t, kc, vc, ref + (size_t)t * V, NULL);
    free(kc); free(vc);

    size_t total, largest;
    file_sizes(l, &total, &largest);
    int ntensors = l->n;
    float *lgA = (float *)malloc((size_t)NT * V * sizeof(float));
    float *lgB = (float *)malloc((size_t)NT * V * sizeof(float));
    float *lgC = (float *)malloc((size_t)NT * V * sizeof(float));
    TR *ta = (TR *)calloc(1, sizeof *ta), *tb = (TR *)calloc(1, sizeof *tb), *tcc = (TR *)calloc(1, sizeof *tcc);
    sk_store_stats sa, sb, scc;
    int missA[NT] = {0}, missB[NT] = {0};

    /* A: رامات كفاية لكل حاجة */
    printf("  -- مسار البيانات للـ token 0 (كل الأوزان على الديسك) --\n");
    CHECK(run_engine(&c, path, (size_t)1 << 30, 0, 0, 1, toks, NT, lgA, ta, &sa, NULL, missA) == 0, "run A");
    double eA = max_err(lgA, ref, NT * V);
    printf("  A (RAM كبيرة): max rel err vs reference = %.2e\n", eA);
    CHECK(eA < 2e-3, "engine != reference (%.3e)", eA);
    CHECK(sa.misses == (uint64_t)ntensors, "misses=%llu expected %d", (unsigned long long)sa.misses, ntensors);
    CHECK(sa.evictions == 0, "unexpected evictions");
    CHECK(sa.bytes_read == total, "bytes_read=%llu total=%zu", (unsigned long long)sa.bytes_read, total);
    CHECK(sa.hits_ram + sa.hits_vram + sa.misses == (uint64_t)NT * ntensors, "event count mismatch");
    CHECK(sa.misses == ta->n_miss && sa.hits_ram == ta->n_hit_ram, "trace != stats");
    for (int t = 0; t < NT; t++) printf("    token %d: disk reads = %d\n", t, missA[t]);
    CHECK(missA[0] == ntensors, "token0 should read every tensor once");
    for (int t = 1; t < NT; t++) CHECK(missA[t] == 0, "token %d touched disk (%d)", t, missA[t]);

    /* B: رامات صغيرة جداً → eviction، والناتج لازم يفضل نفسه */
    size_t budB = 2 * largest;
    CHECK(run_engine(&c, path, budB, 0, 0, 0, toks, NT, lgB, tb, &sb, NULL, missB) == 0, "run B");
    printf("  B (RAM=%zu B): misses=%llu evictions=%llu peak_ram=%zu\n", budB,
           (unsigned long long)sb.misses, (unsigned long long)sb.evictions, sb.peak_ram);
    CHECK(memcmp(lgA, lgB, (size_t)NT * V * sizeof(float)) == 0, "output changed with RAM budget!");
    CHECK(sb.evictions > 0, "no evictions with tiny budget");
    CHECK(sb.peak_ram <= budB, "RAM budget exceeded: %zu > %zu", sb.peak_ram, budB);
    CHECK(sb.misses > (uint64_t)ntensors, "no re-reads with tiny budget");
    for (int t = 1; t < NT; t++) CHECK(missB[t] > 0, "token %d had zero disk reads under tiny budget", t);

    /* C: VRAM محاكاة (accounting) مع ترقية بعد استخدامين */
    size_t vb = 20000;
    CHECK(run_engine(&c, path, (size_t)1 << 30, vb, 2, 0, toks, NT, lgC, tcc, &scc, NULL, NULL) == 0, "run C");
    printf("  C (VRAM=%zu B): promotions=%llu vram_hits=%llu peak_vram=%zu\n", vb,
           (unsigned long long)scc.promotions, (unsigned long long)scc.hits_vram, scc.peak_vram);
    CHECK(memcmp(lgA, lgC, (size_t)NT * V * sizeof(float)) == 0, "output changed with VRAM tier!");
    CHECK(scc.promotions > 0 && scc.hits_vram > 0, "no VRAM promotion/hits");
    CHECK(scc.peak_vram <= vb, "VRAM budget exceeded");
    CHECK(scc.misses == (uint64_t)ntensors, "C should read each tensor from disk once");

    free(ta); free(tb); free(tcc); free(lgA); free(lgB); free(lgC); free(ref);
    unlink(path);
    CHECK(access(path, F_OK) != 0, "temp model not removed");
    free_tl(l);
}

static void test_moe(void) {
    printf("[MoE model (synthetic): 6 experts, top-2, router]\n");
    sk_config c;
    memset(&c, 0, sizeof c);
    c.dim = 32; c.n_layers = 2; c.n_heads = 4; c.n_kv_heads = 2; c.head_dim = 8;
    c.vocab = 50; c.max_seq = 16; c.n_experts = 6; c.top_k = 2; c.moe_ffn_dim = 24;
    c.rms_eps = 1e-5f; c.rope_theta = 10000.0f;
    TL *l = (TL *)calloc(1, sizeof *l);
    build(&c, l);
    char path[] = "/tmp/sakmt_moe_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) { CHECK(0, "mkstemp"); free_tl(l); return; }
    close(fd);
    CHECK(write_model_file(path, l) == 0, "write model");

    enum { NT = 5 };
    int toks[NT] = {7, 21, 3, 33, 12};
    int V = c.vocab, kvd = c.n_kv_heads * c.head_dim, K = c.top_k, E = c.n_experts;
    size_t kvn = (size_t)c.n_layers * c.max_seq * kvd;
    double *kc = (double *)calloc(kvn, sizeof(double)), *vc = (double *)calloc(kvn, sizeof(double));
    double *ref = (double *)malloc((size_t)NT * V * sizeof(double));
    int *rsel = (int *)calloc((size_t)NT * c.n_layers * K, sizeof(int));
    for (int t = 0; t < NT; t++)
        ref_forward(&c, l, toks[t], t, kc, vc, ref + (size_t)t * V, rsel + (size_t)t * c.n_layers * K);
    free(kc); free(vc);

    size_t total, largest;
    file_sizes(l, &total, &largest);
    float *lgA = (float *)malloc((size_t)NT * V * sizeof(float));
    float *lgB = (float *)malloc((size_t)NT * V * sizeof(float));
    int *esel = (int *)calloc((size_t)NT * c.n_layers * K, sizeof(int));
    TR *ta = (TR *)calloc(1, sizeof *ta), *tb = (TR *)calloc(1, sizeof *tb);
    sk_store_stats sa, sb;

    CHECK(run_engine(&c, path, (size_t)1 << 30, 0, 0, 0, toks, NT, lgA, ta, &sa, esel, NULL) == 0, "run A");
    double eA = max_err(lgA, ref, NT * V);
    printf("  A: max rel err vs reference = %.2e\n", eA);
    CHECK(eA < 2e-3, "engine != reference (%.3e)", eA);

    int bad_sel = 0;
    for (int t = 0; t < NT; t++) for (int L = 0; L < c.n_layers; L++) for (int j = 0; j < K; j++) {
        int want = rsel[(t * c.n_layers + L) * K + j], found = 0;
        for (int z = 0; z < K; z++) if (esel[(t * c.n_layers + L) * K + z] == want) found = 1;
        if (!found) bad_sel++;
    }
    CHECK(bad_sel == 0, "router picked different experts than reference in %d cases", bad_sel);

    /* الخبراء اللي اتقرت من الديسك = المختارين بس */
    char seen[MAXD] = {0};
    int nseen = 0;
    for (int i = 0; i < NT * c.n_layers * K; i++) {
        int L = (i / K) % c.n_layers, e = rsel[i];
        if (!seen[L * E + e]) { seen[L * E + e] = 1; nseen++; }
    }
    CHECK(ta->n_exp_miss == 3 * nseen, "expert tensors read=%d expected=%d", ta->n_exp_miss, 3 * nseen);
    char nb[SK_NAME_MAX];
    int missing = 0;
    for (int L = 0; L < c.n_layers; L++) for (int e = 0; e < E; e++) {
        if (!seen[L * E + e]) continue;
        const char *suf[3] = {"w_gate", "w_up", "w_down"};
        for (int z = 0; z < 3; z++) {
            NM("layers.%d.exp.%d.%s", L, e, suf[z]);
            int f = 0;
            for (int i = 0; i < ta->n_exp_miss; i++) if (!strcmp(ta->exp_miss[i], nb)) f = 1;
            if (!f) missing++;
        }
    }
    CHECK(missing == 0, "%d selected expert tensors never read", missing);
    printf("  experts read from disk: %d of %d tensors (%d of %d experts across layers)\n",
           ta->n_exp_miss, 3 * E * c.n_layers, nseen, E * c.n_layers);
    CHECK(sa.evictions == 0, "unexpected evictions");

    size_t budB = 2 * largest;
    CHECK(run_engine(&c, path, budB, 0, 0, 0, toks, NT, lgB, tb, &sb, NULL, NULL) == 0, "run B");
    printf("  B (RAM=%zu B): misses=%llu evictions=%llu peak_ram=%zu\n", budB,
           (unsigned long long)sb.misses, (unsigned long long)sb.evictions, sb.peak_ram);
    CHECK(memcmp(lgA, lgB, (size_t)NT * V * sizeof(float)) == 0, "output changed with RAM budget!");
    CHECK(sb.evictions > 0 && sb.peak_ram <= budB, "budget not enforced");

    free(ta); free(tb); free(lgA); free(lgB); free(ref); free(rsel); free(esel);
    unlink(path);
    CHECK(access(path, F_OK) != 0, "temp model not removed");
    free_tl(l);
}

int main(void) {
    sk_register_cpu_ref();
    sk_hw_info hw;
    const sk_backend *be = sk_select_backend(&hw);
    if (!be) { printf("no backend\n"); return 1; }
    be->init((size_t)1 << 30);
    printf("backend=%s avx2=%d avx512=%d neon=%d\n\n", hw.name, hw.has_avx2, hw.has_avx512, hw.has_neon);
    test_dtypes();
    test_dense();
    test_moe();
    if (g_fail) { printf("\n%d CHECK(S) FAILED\n", g_fail); return 1; }
    printf("\nALL MODEL TESTS PASSED\n");
    return 0;
}

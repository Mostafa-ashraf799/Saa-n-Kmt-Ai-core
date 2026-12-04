/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#include "model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct sk_model {
    sk_config c;
    sk_store *st;
    const sk_backend *be;
    float *x, *xn, *q, *k, *v, *att, *tmp, *acc, *gate, *up, *hb, *scores, *rl, *kc, *vc;
    int *sel;
    int gguf, tied;      /* ملف GGUF (أسماء llama) / lm_head = tok_embd */
};

#define ALLOC(p, n) ((p) = (float *)calloc((size_t)(n), sizeof(float)))

sk_model *sk_model_create(const sk_config *c, sk_store *st, const sk_backend *be) {
    if (!c || !st || !be || !be->matmul || !be->rmsnorm) return NULL;
    if (c->dim <= 0 || c->n_layers <= 0 || c->n_heads <= 0 || c->n_kv_heads <= 0 ||
        c->head_dim <= 0 || c->vocab <= 0 || c->max_seq <= 0) return NULL;
    if (c->n_heads % c->n_kv_heads || (c->head_dim & 1)) return NULL;
    if (c->n_experts > 0) {
        if (c->top_k <= 0 || c->top_k > c->n_experts || c->moe_ffn_dim <= 0) return NULL;
    } else if (c->ffn_dim <= 0) return NULL;

    sk_model *m = (sk_model *)calloc(1, sizeof *m);
    if (!m) return NULL;
    m->c = *c; m->st = st; m->be = be;
    m->gguf = sk_store_is_gguf(st);
    if (m->gguf && c->n_experts > 0) { free(m); return NULL; }   /* MoE في GGUF مش مدعوم هنا */
    if (m->gguf && !sk_store_has(st, "output.weight")) m->tied = 1;
    int qd = c->n_heads * c->head_dim, kvd = c->n_kv_heads * c->head_dim;
    int hid = c->n_experts > 0 ? c->moe_ffn_dim : c->ffn_dim;
    int ne = c->n_experts > 0 ? c->n_experts : 1;
    size_t kvn = (size_t)c->n_layers * c->max_seq * kvd;
    ALLOC(m->x, c->dim); ALLOC(m->xn, c->dim); ALLOC(m->tmp, c->dim); ALLOC(m->acc, c->dim);
    ALLOC(m->q, qd); ALLOC(m->att, qd); ALLOC(m->k, kvd); ALLOC(m->v, kvd);
    ALLOC(m->gate, hid); ALLOC(m->up, hid); ALLOC(m->hb, hid);
    ALLOC(m->scores, c->max_seq); ALLOC(m->rl, ne);
    ALLOC(m->kc, kvn); ALLOC(m->vc, kvn);
    m->sel = (int *)calloc((size_t)c->n_layers * (c->top_k > 0 ? c->top_k : 1), sizeof(int));
    if (!m->x || !m->xn || !m->tmp || !m->acc || !m->q || !m->att || !m->k || !m->v ||
        !m->gate || !m->up || !m->hb || !m->scores || !m->rl || !m->kc || !m->vc || !m->sel) {
        sk_model_free(m);
        return NULL;
    }
    return m;
}

void sk_model_free(sk_model *m) {
    if (!m) return;
    free(m->x); free(m->xn); free(m->q); free(m->k); free(m->v); free(m->att);
    free(m->tmp); free(m->acc); free(m->gate); free(m->up); free(m->hb);
    free(m->scores); free(m->rl); free(m->kc); free(m->vc); free(m->sel);
    free(m);
}

int sk_model_selected(const sk_model *m, int layer, int j) {
    return m->sel[layer * m->c.top_k + j];
}

/* الأسماء الداخلية (native) بتتترجم لأسماء llama.cpp لو الملف GGUF */
static const char *resolve(const sk_model *m, const char *name, char *buf) {
    if (!m->gguf) return name;
    if (!strcmp(name, "tok_embd")) return "token_embd.weight";
    if (!strcmp(name, "out_norm")) return "output_norm.weight";
    if (!strcmp(name, "lm_head")) return m->tied ? "token_embd.weight" : "output.weight";
    static const struct { const char *nat, *gg; } map[] = {
        {"attn_norm", "attn_norm"}, {"wq", "attn_q"}, {"wk", "attn_k"}, {"wv", "attn_v"},
        {"wo", "attn_output"}, {"ffn_norm", "ffn_norm"}, {"w_gate", "ffn_gate"},
        {"w_up", "ffn_up"}, {"w_down", "ffn_down"} };
    int l; char rest[32];
    if (sscanf(name, "layers.%d.%31s", &l, rest) == 2)
        for (size_t i = 0; i < sizeof map / sizeof map[0]; i++)
            if (!strcmp(rest, map[i].nat)) { snprintf(buf, SK_NAME_MAX, "blk.%d.%s.weight", l, map[i].gg); return buf; }
    return name;
}

/* y = W x ، الـ tensor بييجي من الـ store (وبالتالي من أي طبقة ذاكرة) */
static int mm(sk_model *m, const char *name, const float *x, float *y, int rows, int cols) {
    sk_tensor t; char nb[SK_NAME_MAX];
    if (sk_store_get(m->st, resolve(m, name, nb), &t)) return -1;
    if (t.shape[0] != rows || t.shape[1] != cols || t.shape[2] != 0) return -1;
    if (t.dtype == SK_DT_F32 && t.nbytes != (size_t)rows * (size_t)cols * sizeof(float)) return -1;
    return m->be->matmul(&t, x, y, rows, cols, 1);
}

static int norm(sk_model *m, const char *name, const float *x, float *y) {
    sk_tensor t; char nb[SK_NAME_MAX];
    if (sk_store_get(m->st, resolve(m, name, nb), &t)) return -1;
    if (t.dtype != SK_DT_F32 || t.nbytes != (size_t)m->c.dim * sizeof(float)) return -1;
    return m->be->rmsnorm(x, (const float *)t.data, y, m->c.dim, m->c.rms_eps);
}

static void rope(float *v, int nheads, int hd, int pos, float theta) {
    for (int h = 0; h < nheads; h++) {
        float *p = v + (size_t)h * hd;
        for (int i = 0; i < hd / 2; i++) {
            double ang = (double)pos * pow((double)theta, -2.0 * i / hd);
            float cs = (float)cos(ang), sn = (float)sin(ang);
            float a = p[2 * i], b = p[2 * i + 1];
            p[2 * i] = a * cs - b * sn;
            p[2 * i + 1] = a * sn + b * cs;
        }
    }
}

/* SwiGLU: out = down( silu(gate x) * (up x) ) */
static int ffn(sk_model *m, const char *pfx, const float *in, float *out, int hid) {
    char nb[SK_NAME_MAX];
    int d = m->c.dim;
    snprintf(nb, sizeof nb, "%s.w_gate", pfx);
    if (mm(m, nb, in, m->gate, hid, d)) return -1;
    snprintf(nb, sizeof nb, "%s.w_up", pfx);
    if (mm(m, nb, in, m->up, hid, d)) return -1;
    for (int i = 0; i < hid; i++) {
        float g = m->gate[i];
        m->hb[i] = g / (1.0f + expf(-g)) * m->up[i];
    }
    snprintf(nb, sizeof nb, "%s.w_down", pfx);
    return mm(m, nb, m->hb, out, d, hid);
}

int sk_forward(sk_model *m, int token, int pos, float *logits) {
    const sk_config *c = &m->c;
    int d = c->dim, hd = c->head_dim, qd = c->n_heads * hd, kvd = c->n_kv_heads * hd;
    char nb[SK_NAME_MAX];
    sk_tensor t;
    if (token < 0 || token >= c->vocab || pos < 0 || pos >= c->max_seq) return -1;

    if (sk_store_get(m->st, resolve(m, "tok_embd", nb), &t)) return -1;
    if (t.shape[0] != c->vocab || t.shape[1] != d || t.shape[2] != 0) return -1;
    {   /* صف واحد بس هو اللي بيتفك، حتى لو الجدول مكمّم */
        size_t rb = sk_row_bytes(t.dtype, d);
        if (!rb || sk_dequant_row(t.dtype, (const unsigned char *)t.data + (size_t)token * rb, m->x, d)) return -1;
    }

    for (int l = 0; l < c->n_layers; l++) {
        snprintf(nb, sizeof nb, "layers.%d.attn_norm", l);
        if (norm(m, nb, m->x, m->xn)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.wq", l); if (mm(m, nb, m->xn, m->q, qd, d)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.wk", l); if (mm(m, nb, m->xn, m->k, kvd, d)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.wv", l); if (mm(m, nb, m->xn, m->v, kvd, d)) return -1;
        rope(m->q, c->n_heads, hd, pos, c->rope_theta);
        rope(m->k, c->n_kv_heads, hd, pos, c->rope_theta);

        float *kl = m->kc + ((size_t)l * c->max_seq) * kvd;
        float *vl = m->vc + ((size_t)l * c->max_seq) * kvd;
        memcpy(kl + (size_t)pos * kvd, m->k, (size_t)kvd * sizeof(float));
        memcpy(vl + (size_t)pos * kvd, m->v, (size_t)kvd * sizeof(float));

        int rep = c->n_heads / c->n_kv_heads;
        float scale = 1.0f / sqrtf((float)hd);
        for (int h = 0; h < c->n_heads; h++) {
            int kvh = h / rep;
            const float *qh = m->q + (size_t)h * hd;
            float *oh = m->att + (size_t)h * hd;
            float mx = -INFINITY, sum = 0.0f;
            for (int p = 0; p <= pos; p++) {
                const float *kp = kl + (size_t)p * kvd + (size_t)kvh * hd;
                float s = 0.0f;
                for (int i = 0; i < hd; i++) s += qh[i] * kp[i];
                s *= scale;
                m->scores[p] = s;
                if (s > mx) mx = s;
            }
            for (int p = 0; p <= pos; p++) { m->scores[p] = expf(m->scores[p] - mx); sum += m->scores[p]; }
            for (int i = 0; i < hd; i++) oh[i] = 0.0f;
            for (int p = 0; p <= pos; p++) {
                const float *vp = vl + (size_t)p * kvd + (size_t)kvh * hd;
                float w = m->scores[p] / sum;
                for (int i = 0; i < hd; i++) oh[i] += w * vp[i];
            }
        }
        snprintf(nb, sizeof nb, "layers.%d.wo", l);
        if (mm(m, nb, m->att, m->tmp, d, qd)) return -1;
        for (int i = 0; i < d; i++) m->x[i] += m->tmp[i];

        snprintf(nb, sizeof nb, "layers.%d.ffn_norm", l);
        if (norm(m, nb, m->x, m->xn)) return -1;

        if (c->n_experts == 0) {
            snprintf(nb, sizeof nb, "layers.%d", l);
            if (ffn(m, nb, m->xn, m->tmp, c->ffn_dim)) return -1;
            for (int i = 0; i < d; i++) m->x[i] += m->tmp[i];
        } else {
            int E = c->n_experts, K = c->top_k;
            int *sel = m->sel + (size_t)l * K;
            snprintf(nb, sizeof nb, "layers.%d.router", l);
            if (mm(m, nb, m->xn, m->rl, E, d)) return -1;
            for (int j = 0; j < K; j++) {
                int best = -1;
                for (int e = 0; e < E; e++) {
                    int used = 0;
                    for (int q2 = 0; q2 < j; q2++) if (sel[q2] == e) used = 1;
                    if (used) continue;
                    if (best < 0 || m->rl[e] > m->rl[best]) best = e;
                }
                sel[j] = best;
            }
            float mxv = m->rl[sel[0]], tot = 0.0f, wt[16];
            if (K > 16) return -1;
            for (int j = 0; j < K; j++) { wt[j] = expf(m->rl[sel[j]] - mxv); tot += wt[j]; }
            for (int i = 0; i < d; i++) m->acc[i] = 0.0f;
            for (int j = 0; j < K; j++) {
                snprintf(nb, sizeof nb, "layers.%d.exp.%d", l, sel[j]);
                if (ffn(m, nb, m->xn, m->tmp, c->moe_ffn_dim)) return -1;
                for (int i = 0; i < d; i++) m->acc[i] += (wt[j] / tot) * m->tmp[i];
            }
            for (int i = 0; i < d; i++) m->x[i] += m->acc[i];
        }
    }
    if (!logits) return 0;      /* prefill: مش محتاجين logits، نوفّر الـ lm_head */
    if (norm(m, "out_norm", m->x, m->xn)) return -1;
    return mm(m, "lm_head", m->xn, logits, c->vocab, d);
}

/* ---------- config من metadata ملف GGUF (llama dense فقط) ---------- */
static int cfg_err(char *err, size_t cap, const char *fmt, const char *a) {
    if (err && cap) snprintf(err, cap, fmt, a ? a : "");
    return -1;
}

static int need_shape(sk_store *st, const char *name, int64_t r, int64_t c, char *err, size_t cap) {
    int64_t sh[4]; int nd;
    if (sk_store_shape(st, name, sh, &nd)) return cfg_err(err, cap, "missing tensor: %s", name);
    if (nd != 2 || sh[0] != r || sh[1] != c) return cfg_err(err, cap, "unexpected shape for tensor: %s", name);
    return 0;
}

int sk_config_from_store(sk_store *st, int max_seq_cap, sk_config *cfg, char *err, size_t errcap) {
    uint64_t u, nh, nkv, dim, nl, ffn, ctx;
    float f;
    char nm[SK_NAME_MAX];
    int64_t sh[4]; int nd;
    if (!st || !cfg) return cfg_err(err, errcap, "bad arguments%s", "");
    if (!sk_store_is_gguf(st)) return cfg_err(err, errcap, "not a GGUF file%s", "");
    const char *arch = sk_store_meta_str(st, "general.architecture");
    if (!arch || strcmp(arch, "llama"))
        return cfg_err(err, errcap, "architecture not supported by the core (only 'llama' dense): %s", arch ? arch : "(none)");
    if (sk_store_meta_has(st, "llama.expert_count") && !sk_store_meta_u64(st, "llama.expert_count", &u) && u > 0)
        return cfg_err(err, errcap, "MoE GGUF is not supported by the core%s", "");
    const char *rs = sk_store_meta_str(st, "llama.rope.scaling.type");
    if ((rs && strcmp(rs, "none")) || sk_store_has(st, "rope_freqs.weight"))
        return cfg_err(err, errcap, "rope scaling is not supported by the core%s", "");
    if (sk_store_has(st, "blk.0.attn_q.bias"))
        return cfg_err(err, errcap, "attention biases are not supported by the core%s", "");
    if (sk_store_meta_u64(st, "llama.embedding_length", &dim) || sk_store_meta_u64(st, "llama.block_count", &nl) ||
        sk_store_meta_u64(st, "llama.attention.head_count", &nh) || sk_store_meta_u64(st, "llama.context_length", &ctx))
        return cfg_err(err, errcap, "missing required llama.* metadata%s", "");
    if (sk_store_meta_u64(st, "llama.attention.head_count_kv", &nkv)) nkv = nh;
    if (dim == 0 || nl == 0 || nh == 0 || nkv == 0 || dim > (1 << 20) || nl > 4096 || nh > 4096 || nkv > nh || nh % nkv)
        return cfg_err(err, errcap, "implausible llama.* metadata%s", "");
    uint64_t hd = dim / nh;
    if (sk_store_meta_u64(st, "llama.attention.key_length", &u)) u = hd;
    uint64_t vl = u;
    if (!sk_store_meta_u64(st, "llama.attention.value_length", &vl) && vl != u)
        return cfg_err(err, errcap, "key_length != value_length is not supported%s", "");
    hd = u;
    if (hd == 0 || (hd & 1) || hd > 4096) return cfg_err(err, errcap, "bad head size%s", "");
    if (!sk_store_meta_u64(st, "llama.rope.dimension_count", &u) && u != hd)
        return cfg_err(err, errcap, "partial rotary dimension is not supported%s", "");
    if (sk_store_shape(st, "token_embd.weight", sh, &nd) || nd != 2 || sh[1] != (int64_t)dim)
        return cfg_err(err, errcap, "missing or bad token_embd.weight%s", "");
    int64_t vocab = sh[0];
    snprintf(nm, sizeof nm, "blk.0.ffn_gate.weight");
    if (sk_store_shape(st, nm, sh, &nd) || nd != 2 || sh[1] != (int64_t)dim)
        return cfg_err(err, errcap, "missing or bad tensor: %s", nm);
    ffn = (uint64_t)sh[0];
    if (!sk_store_meta_u64(st, "llama.feed_forward_length", &u) && u != ffn)
        return cfg_err(err, errcap, "feed_forward_length disagrees with tensors%s", "");
    int64_t qd = (int64_t)(nh * hd), kvd = (int64_t)(nkv * hd);
    for (uint64_t l = 0; l < nl; l++) {
        const struct { const char *n; int64_t r, c; } w[] = {
            {"attn_q", qd, (int64_t)dim}, {"attn_k", kvd, (int64_t)dim}, {"attn_v", kvd, (int64_t)dim},
            {"attn_output", (int64_t)dim, qd}, {"ffn_gate", (int64_t)ffn, (int64_t)dim},
            {"ffn_up", (int64_t)ffn, (int64_t)dim}, {"ffn_down", (int64_t)dim, (int64_t)ffn} };
        for (size_t i = 0; i < sizeof w / sizeof w[0]; i++) {
            snprintf(nm, sizeof nm, "blk.%d.%s.weight", (int)l, w[i].n);
            if (need_shape(st, nm, w[i].r, w[i].c, err, errcap)) return -1;
        }
        const char *norms[2] = {"attn_norm", "ffn_norm"};
        for (int i = 0; i < 2; i++) {
            snprintf(nm, sizeof nm, "blk.%d.%s.weight", (int)l, norms[i]);
            if (sk_store_shape(st, nm, sh, &nd) || nd != 1 || sh[0] != (int64_t)dim)
                return cfg_err(err, errcap, "missing or bad tensor: %s", nm);
        }
    }
    if (sk_store_shape(st, "output_norm.weight", sh, &nd) || nd != 1 || sh[0] != (int64_t)dim)
        return cfg_err(err, errcap, "missing or bad tensor: %s", "output_norm.weight");
    if (sk_store_has(st, "output.weight") && need_shape(st, "output.weight", vocab, (int64_t)dim, err, errcap)) return -1;

    memset(cfg, 0, sizeof *cfg);
    cfg->dim = (int)dim; cfg->n_layers = (int)nl; cfg->n_heads = (int)nh; cfg->n_kv_heads = (int)nkv;
    cfg->head_dim = (int)hd; cfg->ffn_dim = (int)ffn; cfg->vocab = (int)vocab;
    int cap = max_seq_cap > 0 ? max_seq_cap : 2048;
    cfg->max_seq = (int)(ctx < (uint64_t)cap ? ctx : (uint64_t)cap);
    if (cfg->max_seq <= 0) return cfg_err(err, errcap, "context_length is zero%s", "");
    cfg->rms_eps = 1e-5f;
    if (!sk_store_meta_f32(st, "llama.attention.layer_norm_rms_epsilon", &f) && f > 0) cfg->rms_eps = f;
    cfg->rope_theta = 10000.0f;
    if (!sk_store_meta_f32(st, "llama.rope.freq_base", &f) && f > 0) cfg->rope_theta = f;
    return 0;
}

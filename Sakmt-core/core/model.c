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
    float *hn, *rc, *rs, *ff;   /* hn: temp لـ q/k norm ؛ rc/rs: cos/sin للـ rope ؛ ff: rope_freqs */
    float mscale;
    unsigned char *kq, *vq;     /* KV cache مكمّم Q8_0 (لو kv_q8) بدل kc/vc */
    float *ml, *sc, *bias;      /* ml: scratch لـ MLA ؛ sc: درجات اختيار الخبراء ؛ bias: exp_probs_b */
    int *sel;
    int gguf, tied;      /* ملف GGUF (أسماء llama) / lm_head = tok_embd */
};

#define ALLOC(p, n) ((p) = (float *)calloc((size_t)(n), sizeof(float)))

sk_model *sk_model_create(const sk_config *c, sk_store *st, const sk_backend *be) {
    if (!c || !st || !be || !be->matmul || !be->rmsnorm) return NULL;
    if (c->dim <= 0 || c->n_layers <= 0 || c->n_heads <= 0 || c->n_kv_heads <= 0 ||
        c->head_dim <= 0 || c->vocab <= 0 || c->max_seq <= 0) return NULL;
    if (c->n_heads % c->n_kv_heads || (c->head_dim & 1)) return NULL;
    if (c->mla && (c->kv_q8 || !c->kv_lora || !c->qk_rope || !c->qk_nope || !c->v_head || c->qk_nope + c->qk_rope != c->head_dim || (c->qk_rope & 1))) return NULL;
    if (c->n_experts > 0) {
        if (c->top_k <= 0 || c->top_k > c->n_experts || c->moe_ffn_dim <= 0) return NULL;
    } else if (c->ffn_dim <= 0) return NULL;

    sk_model *m = (sk_model *)calloc(1, sizeof *m);
    if (!m) return NULL;
    m->c = *c; m->st = st; m->be = be;
    m->gguf = sk_store_is_gguf(st);
    if (m->gguf && !sk_store_has(st, "output.weight")) m->tied = 1;
    int qd = c->n_heads * c->head_dim, kvd = c->n_kv_heads * c->head_dim;
    int hid = c->ffn_dim;
    if (c->n_experts > 0 && c->moe_ffn_dim > hid) hid = c->moe_ffn_dim;
    if (c->shared_ffn_dim > hid) hid = c->shared_ffn_dim;
    int ne = c->n_experts > 0 ? c->n_experts : 1;
    size_t kvn = (size_t)c->n_layers * c->max_seq * (c->mla == 1 ? (size_t)(c->kv_lora + c->qk_rope) : c->mla == 2 ? (size_t)c->n_heads * c->head_dim : (size_t)kvd);
    ALLOC(m->x, c->dim); ALLOC(m->xn, c->dim); ALLOC(m->tmp, c->dim); ALLOC(m->acc, c->dim);
    ALLOC(m->q, qd); ALLOC(m->att, qd); ALLOC(m->k, kvd); ALLOC(m->v, kvd);
    ALLOC(m->gate, hid); ALLOC(m->up, hid); ALLOC(m->hb, hid);
    ALLOC(m->scores, c->max_seq); ALLOC(m->rl, ne);
    if (c->kv_q8) {
        if (c->head_dim % 32) { free(m); return NULL; }
        size_t qb = (size_t)c->n_layers * c->max_seq * c->n_kv_heads * (c->head_dim / 32) * 34;
        m->kq = (unsigned char *)calloc(qb, 1); m->vq = (unsigned char *)calloc(qb, 1);
        m->kc = (float *)calloc(1, 4); m->vc = (float *)calloc(1, 4);   /* مش بنستخدمهم، بس عشان فحص الـ NULL */
        if (!m->kq || !m->vq) { sk_model_free(m); return NULL; }
    } else { ALLOC(m->kc, kvn); if (c->mla == 1) ALLOC(m->vc, 1); else if (c->mla == 2) ALLOC(m->vc, (size_t)c->n_layers * c->max_seq * c->n_heads * c->v_head); else ALLOC(m->vc, kvn); }
    ALLOC(m->hn, c->head_dim); ALLOC(m->rc, c->head_dim); ALLOC(m->rs, c->head_dim);   /* النص الأول global والتاني للطبقات المحلية */
    m->mscale = 1.0f;
    if (c->rope_ff) {
        sk_tensor ft;
        if (!m->gguf || sk_store_get(st, c->rope_ff == 2 ? "rope_factors_long.weight" : c->rope_ff == 3 ? "rope_factors_short.weight" : "rope_freqs.weight", &ft) || ft.dtype != SK_DT_F32 ||
            ft.nbytes != (size_t)(c->head_dim / 2) * sizeof(float)) { sk_model_free(m); return NULL; }
        m->ff = (float *)malloc(ft.nbytes);
        if (!m->ff) { sk_model_free(m); return NULL; }
        memcpy(m->ff, ft.data, ft.nbytes);
    }
    if (c->mla) {
        size_t mx = (size_t)c->q_lora > (size_t)c->kv_lora ? (size_t)c->q_lora : (size_t)c->kv_lora;
        size_t n = (size_t)c->q_lora + (size_t)c->n_heads * (c->kv_lora + c->qk_rope) + (size_t)(c->kv_lora + c->qk_rope) +
                   (size_t)c->n_heads * c->kv_lora + (size_t)c->n_heads * c->v_head + (size_t)c->n_heads * (c->qk_nope + c->v_head) + mx + 16;
        ALLOC(m->ml, n);
        if (!m->ml) { sk_model_free(m); return NULL; }
    }
    if (c->n_experts > 0) {
        ALLOC(m->sc, c->n_experts);
        if (c->moe_bias) ALLOC(m->bias, c->n_experts);
        if (!m->sc || (c->moe_bias && !m->bias)) { sk_model_free(m); return NULL; }
    }
    m->sel = (int *)calloc((size_t)c->n_layers * (c->top_k > 0 ? c->top_k : 1), sizeof(int));
    if (!m->x || !m->xn || !m->tmp || !m->acc || !m->q || !m->att || !m->k || !m->v ||
        !m->gate || !m->up || !m->hb || !m->scores || !m->rl || !m->kc || !m->vc || !m->sel ||
        !m->hn || !m->rc || !m->rs) {
        sk_model_free(m);
        return NULL;
    }
    return m;
}

void sk_model_free(sk_model *m) {
    if (!m) return;
    free(m->x); free(m->xn); free(m->q); free(m->k); free(m->v); free(m->att);
    free(m->tmp); free(m->acc); free(m->gate); free(m->up); free(m->hb);
    free(m->scores); free(m->rl); free(m->kc); free(m->vc); free(m->kq); free(m->vq); free(m->sel);
    free(m->hn); free(m->rc); free(m->rs); free(m->ff); free(m->ml); free(m->sc); free(m->bias);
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
        {"attn_norm", "attn_norm.weight"}, {"wq", "attn_q.weight"}, {"wk", "attn_k.weight"},
        {"wv", "attn_v.weight"}, {"wo", "attn_output.weight"}, {"ffn_norm", "ffn_norm.weight"},
        {"w_gate", "ffn_gate.weight"}, {"w_up", "ffn_up.weight"}, {"w_down", "ffn_down.weight"},
        {"bq", "attn_q.bias"}, {"bk", "attn_k.bias"}, {"bv", "attn_v.bias"},
        {"q_norm", "attn_q_norm.weight"}, {"k_norm", "attn_k_norm.weight"},
        {"post_attn_norm", "post_attention_norm.weight"}, {"post_ffn_norm", "post_ffw_norm.weight"} };
    int l; char rest[32];
    if (sscanf(name, "layers.%d.%31s", &l, rest) == 2)
        for (size_t i = 0; i < sizeof map / sizeof map[0]; i++)
            if (!strcmp(rest, map[i].nat)) { snprintf(buf, SK_NAME_MAX, "blk.%d.%s", l, map[i].gg); return buf; }
    return name;
}

/* y = W x ، الـ tensor بييجي من الـ store (وبالتالي من أي طبقة ذاكرة) */
static int mmb(sk_model *m, const char *name, const float *x, float *y, int rows, int cols, int batch) {
    sk_tensor t; char nb[SK_NAME_MAX];
    if (sk_store_get(m->st, resolve(m, name, nb), &t)) return -1;
    if (t.shape[0] != rows || t.shape[1] != cols || t.shape[2] != 0) return -1;
    if (t.dtype == SK_DT_F32 && t.nbytes != (size_t)rows * (size_t)cols * sizeof(float)) return -1;
    return m->be->matmul(&t, x, y, rows, cols, batch);
}
static int mm(sk_model *m, const char *name, const float *x, float *y, int rows, int cols) {
    return mmb(m, name, x, y, rows, cols, 1);
}

static int normn(sk_model *m, const char *name, const float *x, float *y, int n) {
    sk_tensor t; char nb[SK_NAME_MAX];
    if (sk_store_get(m->st, resolve(m, name, nb), &t)) return -1;
    if (t.dtype != SK_DT_F32 || t.nbytes != (size_t)n * sizeof(float)) return -1;
    return m->be->rmsnorm(x, (const float *)t.data, y, n, m->c.rms_eps);
}
static int norm(sk_model *m, const char *name, const float *x, float *y) { return normn(m, name, x, y, m->c.dim); }

/* y += bias (F32 فقط، الطول n) */
static int add_bias(sk_model *m, const char *name, float *y, int n) {
    sk_tensor t; char nb[SK_NAME_MAX];
    if (sk_store_get(m->st, resolve(m, name, nb), &t)) return -1;
    if (t.dtype != SK_DT_F32 || t.nbytes != (size_t)n * sizeof(float)) return -1;
    const float *b = (const float *)t.data;
    for (int i = 0; i < n; i++) y[i] += b[i];
    return 0;
}

/* RMSNorm لكل head لوحده (qwen3: q_norm/k_norm) */
static int head_norm(sk_model *m, const char *name, float *v, int nheads, int hd) {
    for (int h = 0; h < nheads; h++) {
        float *p = v + (size_t)h * hd;
        if (normn(m, name, p, m->hn, hd)) return -1;
        memcpy(p, m->hn, (size_t)hd * sizeof(float));
    }
    return 0;
}

/* جدول cos/sin للموضع pos (بيتحسب مرة واحدة لكل token): نفس صيغة ggml rope_yarn
 * (theta/ff → interp → خلط YaRN → mscale) ؛ linear = freq_scale بدون خلط. */
static float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * logf(n_ctx_orig / (n_rot * 2.0f * (float)M_PI)) / (2.0f * logf(base));
}
static int layer_local(const sk_config *c, int l) {
    if (c->swa <= 0) return 0;
    return c->swa_pat > 0 ? (l % c->swa_pat) < c->swa_pat - 1 : (l % 2) == 0;
}
static void rope_fill(const sk_model *m, int pos, float theta, int scaled, int nd, float *rc, float *rs) {
    const sk_config *c = &m->c;
    int hd = nd;
    float fs = scaled && c->rope_freq_scale > 0 ? c->rope_freq_scale : 1.0f;
    float ms = scaled && c->rope_mscale > 0 ? c->rope_mscale : 1.0f;
    float ext = scaled && c->rope_yarn ? 1.0f : 0.0f, c0 = 0, c1 = 0;
    if (ext != 0.0f) {
        float bf = c->rope_beta_fast > 0 ? c->rope_beta_fast : 32.0f, bs = c->rope_beta_slow > 0 ? c->rope_beta_slow : 1.0f;
        int oc = c->rope_orig_ctx > 0 ? c->rope_orig_ctx : c->max_seq;
        c0 = floorf(yarn_corr_dim(hd, oc, bf, theta));
        c1 = ceilf(yarn_corr_dim(hd, oc, bs, theta));
        if (c0 < 0) c0 = 0;
        if (c1 > hd - 1) c1 = (float)(hd - 1);
    }
    for (int i = 0; i < hd / 2; i++) {
        float extrap = (float)((double)pos * pow((double)theta, -2.0 * i / hd));
        if (m->ff && scaled) extrap /= m->ff[i];
        float interp = fs * extrap, th = interp, mscale = ms;
        if (ext != 0.0f) {
            float y = (i - c0) / fmaxf(0.001f, c1 - c0);
            float ramp = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext;
            th = interp * (1.0f - ramp) + extrap * ramp;
            mscale *= 1.0f + 0.1f * logf(1.0f / fs);
        }
        rc[i] = cosf(th) * mscale;
        rs[i] = sinf(th) * mscale;
    }
}
static void rope_table(sk_model *m, int pos) {
    const sk_config *c = &m->c;
    rope_fill(m, pos, c->rope_theta, 1, c->mla ? c->qk_rope : c->head_dim, m->rc, m->rs);
    if (c->rope_theta_swa > 0) rope_fill(m, pos, c->rope_theta_swa, 0, c->head_dim, m->rc + c->head_dim / 2, m->rs + c->head_dim / 2);   /* النص التاني من الجدول (head_dim/2 أول) */
}
static void rope(const sk_model *m, int l, float *v, int nheads) {
    int hd = m->c.head_dim, half = hd / 2;
    int off = (m->c.rope_theta_swa > 0 && layer_local(&m->c, l)) ? half : 0;
    const float *rcv = m->rc + off, *rsv = m->rs + off;
    for (int h = 0; h < nheads; h++) {
        float *p = v + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            int ia = m->c.rope_neox ? i : 2 * i, ib = m->c.rope_neox ? i + half : 2 * i + 1;
            float a = p[ia], b = p[ib];
            p[ia] = a * rcv[i] - b * rsv[i];
            p[ib] = a * rsv[i] + b * rcv[i];
        }
    }
}

static float act(const sk_model *m, float g) {
    if (m->c.act_gelu) {
        const float k = 0.7978845608028654f;   /* sqrt(2/pi) */
        return 0.5f * g * (1.0f + tanhf(k * g * (1.0f + 0.044715f * g * g)));
    }
    return g / (1.0f + expf(-g));
}

/* GLU: out = down( act(gate x) * (up x) )  — act = SiLU أو GELU */
static int ffn_n(sk_model *m, const char *ng, const char *nu, const char *nd, const float *in, float *out, int hid) {
    int d = m->c.dim;
    if (mm(m, ng, in, m->gate, hid, d)) return -1;
    if (mm(m, nu, in, m->up, hid, d)) return -1;
    for (int i = 0; i < hid; i++) m->hb[i] = act(m, m->gate[i]) * m->up[i];
    return mm(m, nd, m->hb, out, d, hid);
}

static int ffn(sk_model *m, const char *pfx, const float *in, float *out, int hid) {
    char nb[SK_NAME_MAX];
    int d = m->c.dim;
    snprintf(nb, sizeof nb, "%s.w_gate", pfx);
    if (mm(m, nb, in, m->gate, hid, d)) return -1;
    snprintf(nb, sizeof nb, "%s.w_up", pfx);
    if (mm(m, nb, in, m->up, hid, d)) return -1;
    for (int i = 0; i < hid; i++) {
        m->hb[i] = act(m, m->gate[i]) * m->up[i];
    }
    snprintf(nb, sizeof nb, "%s.w_down", pfx);
    return mm(m, nb, m->hb, out, d, hid);
}

/* بيكتب K/V بتوع توكن واحد في الـ cache (f32 أو Q8_0) */
static void kv_put(sk_model *m, int l, int pos, const float *k, const float *v) {
    const sk_config *c = &m->c;
    int hd = c->head_dim, kvd = c->n_kv_heads * hd;
    if (m->kq) {
        size_t hbytes = (size_t)(hd / 32) * 34;
        for (int h = 0; h < c->n_kv_heads; h++) {
            size_t off = ((((size_t)l * c->max_seq + pos) * c->n_kv_heads) + h) * hbytes;
            sk_quant_q8_0(k + (size_t)h * hd, m->kq + off, hd);
            sk_quant_q8_0(v + (size_t)h * hd, m->vq + off, hd);
        }
        return;
    }
    memcpy(m->kc + ((size_t)l * c->max_seq + pos) * kvd, k, (size_t)kvd * sizeof(float));
    memcpy(m->vc + ((size_t)l * c->max_seq + pos) * kvd, v, (size_t)kvd * sizeof(float));
}

/* attention لتوكن واحد في الموضع pos على طبقة l (الـ K/V بتاعته لازم تكون اتكتبت في الـ cache) */
static void attend(sk_model *m, int l, int pos, const float *q, float *att) {
    const sk_config *c = &m->c;
    int hd = c->head_dim, kvd = c->n_kv_heads * hd;
    const float *kl = m->kc + ((size_t)l * c->max_seq) * kvd;
    const float *vl = m->vc + ((size_t)l * c->max_seq) * kvd;
    const size_t nb = (size_t)(hd / 32), hbytes = nb * 34;      /* Q8_0: بلوكات head واحد */
    int rep = c->n_heads / c->n_kv_heads;
    float scale = c->attn_scale > 0 ? c->attn_scale : 1.0f / sqrtf((float)hd);
    int p0 = (layer_local(c, l) && pos - c->swa + 1 > 0) ? pos - c->swa + 1 : 0;   /* sliding window على الطبقات المحلية */
    for (int h = 0; h < c->n_heads; h++) {
        int kvh = h / rep;
        const float *qh = q + (size_t)h * hd;
        float *oh = att + (size_t)h * hd;
        float mx = -INFINITY, sum = 0.0f;
        for (int p = p0; p <= pos; p++) {
            float s = 0.0f;
            if (m->kq) {
                const unsigned char *kb = m->kq + ((((size_t)l * c->max_seq + p) * c->n_kv_heads) + kvh) * hbytes;
                for (size_t b = 0; b < nb; b++, kb += 34) {
                    uint16_t hh; memcpy(&hh, kb, 2);
                    float d = sk_f16_to_f32(hh), acc = 0.0f;
                    for (int i = 0; i < 32; i++) acc += qh[b * 32 + i] * (float)(signed char)kb[2 + i];
                    s += d * acc;
                }
            } else {
                const float *kp = kl + (size_t)p * kvd + (size_t)kvh * hd;
                for (int i = 0; i < hd; i++) s += qh[i] * kp[i];
            }
            s *= scale;
            if (c->attn_softcap > 0) s = c->attn_softcap * tanhf(s / c->attn_softcap);
            m->scores[p] = s;
            if (s > mx) mx = s;
        }
        for (int p = p0; p <= pos; p++) { m->scores[p] = expf(m->scores[p] - mx); sum += m->scores[p]; }
        for (int i = 0; i < hd; i++) oh[i] = 0.0f;
        for (int p = p0; p <= pos; p++) {
            float w = m->scores[p] / sum;
            if (m->vq) {
                const unsigned char *vb = m->vq + ((((size_t)l * c->max_seq + p) * c->n_kv_heads) + kvh) * hbytes;
                for (size_t b = 0; b < nb; b++, vb += 34) {
                    uint16_t hh; memcpy(&hh, vb, 2);
                    float wd = w * sk_f16_to_f32(hh);
                    for (int i = 0; i < 32; i++) oh[b * 32 + i] += wd * (float)(signed char)vb[2 + i];
                }
            } else {
                const float *vp = vl + (size_t)p * kvd + (size_t)kvh * hd;
                for (int i = 0; i < hd; i++) oh[i] += w * vp[i];
            }
        }
    }
}

/* ---------- deepseek2: Multi-head Latent Attention (الصيغة المدمجة / absorbed، زي llama.cpp) ----------
 * الـ KV cache لكل توكن = [c (kv_lora) | k_pe (qk_rope)] مشترك بين كل الـ heads. */
static void rope_pairs(const sk_model *m, float *p, int nd) {
    for (int i = 0; i < nd / 2; i++) {
        float a = p[2 * i], b = p[2 * i + 1];
        p[2 * i] = a * m->rc[i] - b * m->rs[i];
        p[2 * i + 1] = a * m->rs[i] + b * m->rc[i];
    }
}
static int mla_attn(sk_model *m, int l, int pos, const float *xn, float *out) {
    const sk_config *c = &m->c;
    int d = c->dim, nh = c->n_heads, dn = c->qk_nope, dr = c->qk_rope, dk = dn + dr, kl = c->kv_lora, dv = c->v_head, ql = c->q_lora;
    int kd = kl + dr;
    char nb[SK_NAME_MAX];
    float *qlat = m->ml, *qa = qlat + ql, *kva = qa + (size_t)nh * kd, *cctx = kva + kd, *vo = cctx + (size_t)nh * kl, *t2 = vo + (size_t)nh * dv;
    float *q = m->q;
    if (ql > 0) {
        snprintf(nb, sizeof nb, "blk.%d.attn_q_a.weight", l);      if (mm(m, nb, xn, qlat, ql, d)) return -1;
        snprintf(nb, sizeof nb, "blk.%d.attn_q_a_norm.weight", l); if (normn(m, nb, qlat, t2, ql)) return -1;
        snprintf(nb, sizeof nb, "blk.%d.attn_q_b.weight", l);      if (mm(m, nb, t2, q, nh * dk, ql)) return -1;
    } else {
        snprintf(nb, sizeof nb, "blk.%d.attn_q.weight", l);        if (mm(m, nb, xn, q, nh * dk, d)) return -1;
    }
    snprintf(nb, sizeof nb, "blk.%d.attn_kv_a_mqa.weight", l);     if (mm(m, nb, xn, kva, kd, d)) return -1;
    snprintf(nb, sizeof nb, "blk.%d.attn_kv_a_norm.weight", l);    if (normn(m, nb, kva, t2, kl)) return -1;
    memcpy(kva, t2, (size_t)kl * sizeof(float));
    rope_pairs(m, kva + kl, dr);
    memcpy(m->kc + ((size_t)l * c->max_seq + pos) * kd, kva, (size_t)kd * sizeof(float));
    for (int h = 0; h < nh; h++) {
        float *qh = q + (size_t)h * dk, *qq = qa + (size_t)h * kd;
        rope_pairs(m, qh + dn, dr);
        snprintf(nb, sizeof nb, "blk.%d.attn_k_b.weight#%d", l, h);
        if (mm(m, nb, qh, qq, kl, dn)) return -1;                  /* q_nope الممتصّ: M_h q_nope */
        memcpy(qq + kl, qh + dn, (size_t)dr * sizeof(float));
    }
    const float *kc = m->kc + ((size_t)l * c->max_seq) * kd;
    float scale = c->attn_scale > 0 ? c->attn_scale : 1.0f / sqrtf((float)dk);
    for (int h = 0; h < nh; h++) {
        const float *qq = qa + (size_t)h * kd;
        float mx = -INFINITY, sum = 0.0f;
        for (int p = 0; p <= pos; p++) {
            const float *kp = kc + (size_t)p * kd;
            float s = 0.0f;
            for (int i = 0; i < kd; i++) s += qq[i] * kp[i];
            s *= scale;
            m->scores[p] = s;
            if (s > mx) mx = s;
        }
        for (int p = 0; p <= pos; p++) { m->scores[p] = expf(m->scores[p] - mx); sum += m->scores[p]; }
        float *ch = cctx + (size_t)h * kl;
        for (int i = 0; i < kl; i++) ch[i] = 0.0f;
        for (int p = 0; p <= pos; p++) {
            float w = m->scores[p] / sum;
            const float *kp = kc + (size_t)p * kd;
            for (int i = 0; i < kl; i++) ch[i] += w * kp[i];
        }
        snprintf(nb, sizeof nb, "blk.%d.attn_v_b.weight#%d", l, h);
        if (mm(m, nb, ch, vo + (size_t)h * dv, dv, kl)) return -1;
    }
    snprintf(nb, sizeof nb, "blk.%d.attn_output.weight", l);
    return mm(m, nb, vo, out, d, nh * dv);
}

/* ملفات deepseek2 القديمة: attn_kv_b مدموج → attention عادي (K/V كاملة لكل head في الـ cache) */
static int mla_attn_legacy(sk_model *m, int l, int pos, const float *xn, float *out) {
    const sk_config *c = &m->c;
    int d = c->dim, nh = c->n_heads, dn = c->qk_nope, dr = c->qk_rope, dk = dn + dr, kl = c->kv_lora, dv = c->v_head, ql = c->q_lora;
    int kd = kl + dr;
    char nb[SK_NAME_MAX];
    float *qlat = m->ml, *qa = qlat + ql, *kva = qa + (size_t)nh * kd, *cctx = kva + kd, *vo = cctx + (size_t)nh * kl, *t2 = vo + (size_t)nh * dv;
    float *kvb = t2 + (ql > kl ? ql : kl);
    float *q = m->q;
    if (ql > 0) {
        snprintf(nb, sizeof nb, "blk.%d.attn_q_a.weight", l);      if (mm(m, nb, xn, qlat, ql, d)) return -1;
        snprintf(nb, sizeof nb, "blk.%d.attn_q_a_norm.weight", l); if (normn(m, nb, qlat, t2, ql)) return -1;
        snprintf(nb, sizeof nb, "blk.%d.attn_q_b.weight", l);      if (mm(m, nb, t2, q, nh * dk, ql)) return -1;
    } else {
        snprintf(nb, sizeof nb, "blk.%d.attn_q.weight", l);        if (mm(m, nb, xn, q, nh * dk, d)) return -1;
    }
    snprintf(nb, sizeof nb, "blk.%d.attn_kv_a_mqa.weight", l);     if (mm(m, nb, xn, kva, kd, d)) return -1;
    snprintf(nb, sizeof nb, "blk.%d.attn_kv_a_norm.weight", l);    if (normn(m, nb, kva, t2, kl)) return -1;
    snprintf(nb, sizeof nb, "blk.%d.attn_kv_b.weight", l);         if (mm(m, nb, t2, kvb, nh * (dn + dv), kl)) return -1;
    rope_pairs(m, kva + kl, dr);
    float *kc = m->kc + ((size_t)l * c->max_seq) * nh * dk, *vc = m->vc + ((size_t)l * c->max_seq) * nh * dv;
    for (int h = 0; h < nh; h++) {
        float *kp = kc + ((size_t)pos * nh + h) * dk;
        memcpy(kp, kvb + (size_t)h * (dn + dv), (size_t)dn * sizeof(float));
        memcpy(kp + dn, kva + kl, (size_t)dr * sizeof(float));
        memcpy(vc + ((size_t)pos * nh + h) * dv, kvb + (size_t)h * (dn + dv) + dn, (size_t)dv * sizeof(float));
        rope_pairs(m, q + (size_t)h * dk + dn, dr);
    }
    float scale = c->attn_scale > 0 ? c->attn_scale : 1.0f / sqrtf((float)dk);
    for (int h = 0; h < nh; h++) {
        const float *qh = q + (size_t)h * dk;
        float mx = -INFINITY, sum = 0.0f;
        for (int p = 0; p <= pos; p++) {
            const float *kp = kc + ((size_t)p * nh + h) * dk;
            float sc = 0.0f;
            for (int i = 0; i < dk; i++) sc += qh[i] * kp[i];
            sc *= scale; m->scores[p] = sc;
            if (sc > mx) mx = sc;
        }
        for (int p = 0; p <= pos; p++) { m->scores[p] = expf(m->scores[p] - mx); sum += m->scores[p]; }
        float *oh = vo + (size_t)h * dv;
        for (int i = 0; i < dv; i++) oh[i] = 0.0f;
        for (int p = 0; p <= pos; p++) {
            float w = m->scores[p] / sum;
            const float *vp = vc + ((size_t)p * nh + h) * dv;
            for (int i = 0; i < dv; i++) oh[i] += w * vp[i];
        }
    }
    snprintf(nb, sizeof nb, "blk.%d.attn_output.weight", l);
    return mm(m, nb, vo, out, d, nh * dv);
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
    if (c->embed_scale > 0) for (int i = 0; i < d; i++) m->x[i] *= c->embed_scale;
    rope_table(m, pos);

    for (int l = 0; l < c->n_layers; l++) {
        snprintf(nb, sizeof nb, "layers.%d.attn_norm", l);
        if (norm(m, nb, m->x, m->xn)) return -1;
        if (c->mla) {
            if ((c->mla == 2 ? mla_attn_legacy(m, l, pos, m->xn, m->tmp) : mla_attn(m, l, pos, m->xn, m->tmp))) return -1;
        } else {
        snprintf(nb, sizeof nb, "layers.%d.wq", l); if (mm(m, nb, m->xn, m->q, qd, d)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.wk", l); if (mm(m, nb, m->xn, m->k, kvd, d)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.wv", l); if (mm(m, nb, m->xn, m->v, kvd, d)) return -1;
        if (c->qkv_bias) {
            snprintf(nb, sizeof nb, "layers.%d.bq", l); if (add_bias(m, nb, m->q, qd)) return -1;
            snprintf(nb, sizeof nb, "layers.%d.bk", l); if (add_bias(m, nb, m->k, kvd)) return -1;
            snprintf(nb, sizeof nb, "layers.%d.bv", l); if (add_bias(m, nb, m->v, kvd)) return -1;
        }
        if (c->qk_norm) {
            snprintf(nb, sizeof nb, "layers.%d.q_norm", l); if (head_norm(m, nb, m->q, c->n_heads, hd)) return -1;
            snprintf(nb, sizeof nb, "layers.%d.k_norm", l); if (head_norm(m, nb, m->k, c->n_kv_heads, hd)) return -1;
        }
        rope(m, l, m->q, c->n_heads);
        rope(m, l, m->k, c->n_kv_heads);

        kv_put(m, l, pos, m->k, m->v);

        attend(m, l, pos, m->q, m->att);
        snprintf(nb, sizeof nb, "layers.%d.wo", l);
        if (mm(m, nb, m->att, m->tmp, d, qd)) return -1;
        if (c->post_norms) {
            snprintf(nb, sizeof nb, "layers.%d.post_attn_norm", l);
            if (norm(m, nb, m->tmp, m->xn)) return -1;
            memcpy(m->tmp, m->xn, (size_t)d * sizeof(float));
        }
        }
        for (int i = 0; i < d; i++) m->x[i] += m->tmp[i];

        snprintf(nb, sizeof nb, "layers.%d.ffn_norm", l);
        if (norm(m, nb, m->x, m->xn)) return -1;

        if (c->n_experts == 0 || l < c->n_dense_lead) {
            snprintf(nb, sizeof nb, "layers.%d", l);
            if (ffn(m, nb, m->xn, m->tmp, c->ffn_dim)) return -1;
            if (c->post_norms) {
                snprintf(nb, sizeof nb, "layers.%d.post_ffn_norm", l);
                if (norm(m, nb, m->tmp, m->xn)) return -1;
                memcpy(m->tmp, m->xn, (size_t)d * sizeof(float));
            }
            for (int i = 0; i < d; i++) m->x[i] += m->tmp[i];
        } else {
            int E = c->n_experts, K = c->top_k;
            int *sel = m->sel + (size_t)l * K;
            if (K > 64) return -1;
            if (m->gguf) snprintf(nb, sizeof nb, "blk.%d.ffn_gate_inp.weight", l);
            else snprintf(nb, sizeof nb, "layers.%d.router", l);
            if (mm(m, nb, m->xn, m->rl, E, d)) return -1;
            float wt[64], tot = 0.0f;
            if (m->gguf) {          /* llama.cpp: softmax (أو sigmoid) على كل الخبراء ثم top-k ثم (اختياري) renormalize ثم scale */
                if (c->moe_sigmoid) {
                    for (int e = 0; e < E; e++) m->rl[e] = 1.0f / (1.0f + expf(-m->rl[e]));
                } else {
                    float mx = m->rl[0], z = 0.0f;
                    for (int e = 1; e < E; e++) if (m->rl[e] > mx) mx = m->rl[e];
                    for (int e = 0; e < E; e++) { m->rl[e] = expf(m->rl[e] - mx); z += m->rl[e]; }
                    for (int e = 0; e < E; e++) m->rl[e] /= z;
                }
            }
            for (int e = 0; e < E; e++) m->sc[e] = m->rl[e];     /* درجات الاختيار (الأوزان نفسها من rl بدون bias) */
            if (m->gguf && c->moe_bias) {
                sk_tensor bt;
                snprintf(nb, sizeof nb, "blk.%d.exp_probs_b.bias", l);
                if (sk_store_get(m->st, nb, &bt) || bt.dtype != SK_DT_F32 || bt.nbytes != (size_t)E * sizeof(float)) return -1;
                for (int e = 0; e < E; e++) m->sc[e] += ((const float *)bt.data)[e];
            }
            if (m->gguf && c->n_group > 1) {      /* deepseek-v3: اختار أحسن group_used مجموعة (مجموع أعلى 2 في كل مجموعة) */
                int G = c->n_group, per = E / G;
                float gs[64]; int keep[64];
                if (G > 64 || per < 2 || c->group_used <= 0 || c->group_used > G) return -1;
                for (int g = 0; g < G; g++) {
                    float b1 = -INFINITY, b2 = -INFINITY;
                    for (int i = 0; i < per; i++) {
                        float v = m->sc[g * per + i];
                        if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) b2 = v;
                    }
                    gs[g] = b1 + b2; keep[g] = 0;
                }
                for (int j = 0; j < c->group_used; j++) {
                    int bg = -1;
                    for (int g = 0; g < G; g++) if (!keep[g] && (bg < 0 || gs[g] > gs[bg])) bg = g;
                    keep[bg] = 1;
                }
                for (int g = 0; g < G; g++) if (!keep[g]) for (int i = 0; i < per; i++) m->sc[g * per + i] = -INFINITY;
            }
            for (int j = 0; j < K; j++) {
                int best = -1;
                for (int e = 0; e < E; e++) {
                    int used = 0;
                    for (int q2 = 0; q2 < j; q2++) if (sel[q2] == e) used = 1;
                    if (used) continue;
                    if (best < 0 || m->sc[e] > m->sc[best]) best = e;
                }
                sel[j] = best;
            }
            if (m->gguf) {
                for (int j = 0; j < K; j++) { wt[j] = m->rl[sel[j]]; tot += wt[j]; }
                if (c->moe_norm) { if (tot < 6.103515625e-5f) tot = 6.103515625e-5f; for (int j = 0; j < K; j++) wt[j] /= tot; }
                if (c->moe_scale != 0.0f && c->moe_scale != 1.0f) for (int j = 0; j < K; j++) wt[j] *= c->moe_scale;
                tot = 1.0f;
            } else {
                float mxv = m->rl[sel[0]];
                for (int j = 0; j < K; j++) { wt[j] = expf(m->rl[sel[j]] - mxv); tot += wt[j]; }
            }
            for (int i = 0; i < d; i++) m->acc[i] = 0.0f;
            for (int j = 0; j < K; j++) {
                if (m->gguf) {
                    char n1[SK_NAME_MAX], n2[SK_NAME_MAX], n3[SK_NAME_MAX];
                    snprintf(n1, sizeof n1, "blk.%d.ffn_gate_exps.weight#%d", l, sel[j]);
                    snprintf(n2, sizeof n2, "blk.%d.ffn_up_exps.weight#%d", l, sel[j]);
                    snprintf(n3, sizeof n3, "blk.%d.ffn_down_exps.weight#%d", l, sel[j]);
                    if (ffn_n(m, n1, n2, n3, m->xn, m->tmp, c->moe_ffn_dim)) return -1;
                } else {
                    snprintf(nb, sizeof nb, "layers.%d.exp.%d", l, sel[j]);
                    if (ffn(m, nb, m->xn, m->tmp, c->moe_ffn_dim)) return -1;
                }
                for (int i = 0; i < d; i++) m->acc[i] += (wt[j] / tot) * m->tmp[i];
            }
            if (m->gguf && c->shared_ffn_dim > 0) {      /* qwen2moe: shared expert × sigmoid(w·x) */
                char n1[SK_NAME_MAX], n2[SK_NAME_MAX], n3[SK_NAME_MAX];
                snprintf(n1, sizeof n1, "blk.%d.ffn_gate_shexp.weight", l);
                snprintf(n2, sizeof n2, "blk.%d.ffn_up_shexp.weight", l);
                snprintf(n3, sizeof n3, "blk.%d.ffn_down_shexp.weight", l);
                float sg = 1.0f;                      /* deepseek: shared expert بدون gate */
                if (c->shared_gated) {
                    snprintf(nb, sizeof nb, "blk.%d.ffn_gate_inp_shexp.weight", l);
                    sk_tensor gt;
                    if (sk_store_get(m->st, nb, &gt) || gt.dtype != SK_DT_F32 || gt.nbytes != (size_t)d * sizeof(float)) return -1;
                    const float *gw = (const float *)gt.data;
                    float dot = 0.0f;
                    for (int i = 0; i < d; i++) dot += gw[i] * m->xn[i];
                    sg = 1.0f / (1.0f + expf(-dot));
                }
                if (ffn_n(m, n1, n2, n3, m->xn, m->tmp, c->shared_ffn_dim)) return -1;
                for (int i = 0; i < d; i++) m->acc[i] += sg * m->tmp[i];
            }
            for (int i = 0; i < d; i++) m->x[i] += m->acc[i];
        }
    }
    if (!logits) return 0;      /* prefill: مش محتاجين logits، نوفّر الـ lm_head */
    if (norm(m, "out_norm", m->x, m->xn)) return -1;
    if (mm(m, "lm_head", m->xn, logits, c->vocab, d)) return -1;
    if (c->final_softcap > 0) for (int i = 0; i < c->vocab; i++) logits[i] = c->final_softcap * tanhf(logits[i] / c->final_softcap);
    return 0;
}

/* ---------- prefill على دفعات ---------- */
#define SK_NB 32
typedef struct { float *x, *xn, *q, *k, *v, *att, *tmp, *gate, *up, *hb, *rc, *rs; } bufs_t;

static int bufs_alloc(const sk_config *c, bufs_t *b) {
    int d = c->dim, hd = c->head_dim, qd = c->n_heads * hd, kvd = c->n_kv_heads * hd, N = SK_NB;
    memset(b, 0, sizeof *b);
    b->x = (float *)calloc((size_t)N * d, 4); b->xn = (float *)calloc((size_t)N * d, 4);
    b->q = (float *)calloc((size_t)N * qd, 4); b->att = (float *)calloc((size_t)N * qd, 4);
    b->k = (float *)calloc((size_t)N * kvd, 4); b->v = (float *)calloc((size_t)N * kvd, 4);
    b->tmp = (float *)calloc((size_t)N * d, 4);
    b->gate = (float *)calloc((size_t)N * c->ffn_dim, 4); b->up = (float *)calloc((size_t)N * c->ffn_dim, 4);
    b->hb = (float *)calloc((size_t)N * c->ffn_dim, 4);
    b->rc = (float *)calloc((size_t)N * hd, 4); b->rs = (float *)calloc((size_t)N * hd, 4);
    if (!b->x || !b->xn || !b->q || !b->att || !b->k || !b->v || !b->tmp || !b->gate || !b->up || !b->hb || !b->rc || !b->rs) return -1;
    return 0;
}
static void bufs_free(bufs_t *b) {
    free(b->x); free(b->xn); free(b->q); free(b->att); free(b->k); free(b->v); free(b->tmp);
    free(b->gate); free(b->up); free(b->hb); free(b->rc); free(b->rs);
}

static int forward_chunk(sk_model *m, bufs_t *B, const int *tok, int cnt, int pos0, float *logits) {
    const sk_config *c = &m->c;
    int d = c->dim, hd = c->head_dim, qd = c->n_heads * hd, kvd = c->n_kv_heads * hd, F = c->ffn_dim;
    char nb[SK_NAME_MAX];
    sk_tensor t;
    if (sk_store_get(m->st, resolve(m, "tok_embd", nb), &t)) return -1;
    if (t.shape[0] != c->vocab || t.shape[1] != d || t.shape[2] != 0) return -1;
    size_t rb = sk_row_bytes(t.dtype, d);
    if (!rb) return -1;
    for (int b = 0; b < cnt; b++) {
        float *x = B->x + (size_t)b * d;
        if (sk_dequant_row(t.dtype, (const unsigned char *)t.data + (size_t)tok[b] * rb, x, d)) return -1;
        if (c->embed_scale > 0) for (int i = 0; i < d; i++) x[i] *= c->embed_scale;
        rope_table(m, pos0 + b);
        memcpy(B->rc + (size_t)b * hd, m->rc, (size_t)hd * 4);
        memcpy(B->rs + (size_t)b * hd, m->rs, (size_t)hd * 4);
    }
    for (int l = 0; l < c->n_layers; l++) {
        snprintf(nb, sizeof nb, "layers.%d.attn_norm", l);
        for (int b = 0; b < cnt; b++) if (norm(m, nb, B->x + (size_t)b * d, B->xn + (size_t)b * d)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.wq", l); if (mmb(m, nb, B->xn, B->q, qd, d, cnt)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.wk", l); if (mmb(m, nb, B->xn, B->k, kvd, d, cnt)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.wv", l); if (mmb(m, nb, B->xn, B->v, kvd, d, cnt)) return -1;
        for (int b = 0; b < cnt; b++) {
            float *q = B->q + (size_t)b * qd, *k = B->k + (size_t)b * kvd, *v = B->v + (size_t)b * kvd;
            if (c->qkv_bias) {
                snprintf(nb, sizeof nb, "layers.%d.bq", l); if (add_bias(m, nb, q, qd)) return -1;
                snprintf(nb, sizeof nb, "layers.%d.bk", l); if (add_bias(m, nb, k, kvd)) return -1;
                snprintf(nb, sizeof nb, "layers.%d.bv", l); if (add_bias(m, nb, v, kvd)) return -1;
            }
            if (c->qk_norm) {
                snprintf(nb, sizeof nb, "layers.%d.q_norm", l); if (head_norm(m, nb, q, c->n_heads, hd)) return -1;
                snprintf(nb, sizeof nb, "layers.%d.k_norm", l); if (head_norm(m, nb, k, c->n_kv_heads, hd)) return -1;
            }
            memcpy(m->rc, B->rc + (size_t)b * hd, (size_t)hd * 4);
            memcpy(m->rs, B->rs + (size_t)b * hd, (size_t)hd * 4);
            rope(m, l, q, c->n_heads);
            rope(m, l, k, c->n_kv_heads);
            kv_put(m, l, pos0 + b, k, v);
        }
        for (int b = 0; b < cnt; b++) attend(m, l, pos0 + b, B->q + (size_t)b * qd, B->att + (size_t)b * qd);
        snprintf(nb, sizeof nb, "layers.%d.wo", l);
        if (mmb(m, nb, B->att, B->tmp, d, qd, cnt)) return -1;
        if (c->post_norms) {
            snprintf(nb, sizeof nb, "layers.%d.post_attn_norm", l);
            for (int b = 0; b < cnt; b++) {
                if (norm(m, nb, B->tmp + (size_t)b * d, B->xn + (size_t)b * d)) return -1;
                memcpy(B->tmp + (size_t)b * d, B->xn + (size_t)b * d, (size_t)d * sizeof(float));
            }
        }
        for (size_t i = 0; i < (size_t)cnt * d; i++) B->x[i] += B->tmp[i];
        snprintf(nb, sizeof nb, "layers.%d.ffn_norm", l);
        for (int b = 0; b < cnt; b++) if (norm(m, nb, B->x + (size_t)b * d, B->xn + (size_t)b * d)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.w_gate", l); if (mmb(m, nb, B->xn, B->gate, F, d, cnt)) return -1;
        snprintf(nb, sizeof nb, "layers.%d.w_up", l);   if (mmb(m, nb, B->xn, B->up, F, d, cnt)) return -1;
        for (size_t i = 0; i < (size_t)cnt * F; i++) B->hb[i] = act(m, B->gate[i]) * B->up[i];
        snprintf(nb, sizeof nb, "layers.%d.w_down", l); if (mmb(m, nb, B->hb, B->tmp, d, F, cnt)) return -1;
        if (c->post_norms) {
            snprintf(nb, sizeof nb, "layers.%d.post_ffn_norm", l);
            for (int b = 0; b < cnt; b++) {
                if (norm(m, nb, B->tmp + (size_t)b * d, B->xn + (size_t)b * d)) return -1;
                memcpy(B->tmp + (size_t)b * d, B->xn + (size_t)b * d, (size_t)d * sizeof(float));
            }
        }
        for (size_t i = 0; i < (size_t)cnt * d; i++) B->x[i] += B->tmp[i];
    }
    if (!logits) return 0;
    float *xl = B->x + (size_t)(cnt - 1) * d;
    if (norm(m, "out_norm", xl, B->xn)) return -1;
    if (mm(m, "lm_head", B->xn, logits, c->vocab, d)) return -1;
    if (c->final_softcap > 0) for (int i = 0; i < c->vocab; i++) logits[i] = c->final_softcap * tanhf(logits[i] / c->final_softcap);
    return 0;
}

int sk_forward_batch(sk_model *m, const int *tokens, int n, int pos0, float *logits) {
    const sk_config *c = &m->c;
    if (!m || !tokens || n <= 0 || pos0 < 0 || pos0 + n > c->max_seq) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c->vocab) return -1;
    if (c->n_experts > 0 || c->mla || n == 1) {  /* MoE / MLA: توكن توكن */
        for (int i = 0; i < n; i++)
            if (sk_forward(m, tokens[i], pos0 + i, i == n - 1 ? logits : NULL)) return -1;
        return 0;
    }
    bufs_t B;
    if (bufs_alloc(c, &B)) { bufs_free(&B); return -1; }
    int rc = 0;
    for (int s = 0; s < n && !rc; s += SK_NB) {
        int cnt = n - s < SK_NB ? n - s : SK_NB;
        rc = forward_chunk(m, &B, tokens + s, cnt, pos0 + s, (s + cnt == n) ? logits : NULL);
    }
    bufs_free(&B);
    return rc;
}


/* ---------- config من metadata ملف GGUF ---------- */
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

static int need_vec(sk_store *st, const char *name, int64_t n, char *err, size_t cap) {
    int64_t sh[4]; int nd;
    if (sk_store_shape(st, name, sh, &nd) || nd != 1 || sh[0] != n) return cfg_err(err, cap, "missing or bad tensor: %s", name);
    return 0;
}

#define KEY(buf, arch, suffix) snprintf(buf, sizeof buf, "%s." suffix, arch)

int sk_config_from_store(sk_store *st, int max_seq_cap, sk_config *cfg, char *err, size_t errcap) {
    uint64_t u, nh, nkv, dim, nl, ffn, ctx;
    float f;
    char nm[SK_NAME_MAX], k[96];
    int64_t sh[4]; int nd;
    if (!st || !cfg) return cfg_err(err, errcap, "bad arguments%s", "");
    if (!sk_store_is_gguf(st)) return cfg_err(err, errcap, "not a GGUF file%s", "");
    const char *arch = sk_store_meta_str(st, "general.architecture");
    int is_q2m = arch && !strcmp(arch, "qwen2moe"), is_q3m = arch && !strcmp(arch, "qwen3moe");
    int is_llama = arch && !strcmp(arch, "llama"), is_q2 = (arch && !strcmp(arch, "qwen2")) || is_q2m,
        is_q3 = (arch && !strcmp(arch, "qwen3")) || is_q3m, is_g2 = arch && !strcmp(arch, "gemma2"), is_g3 = arch && !strcmp(arch, "gemma3"), is_ph3 = arch && !strcmp(arch, "phi3"), is_ds2 = arch && !strcmp(arch, "deepseek2"),
        is_gm = (arch && !strcmp(arch, "gemma")) || is_g2 || is_g3;
    if (!is_llama && !is_q2 && !is_q3 && !is_gm && !is_ph3 && !is_ds2)
        return cfg_err(err, errcap, "architecture not supported by the core (llama/mixtral, qwen2, qwen3, qwen2moe, qwen3moe, gemma, gemma2, gemma3, phi3, deepseek2): %s", arch ? arch : "(none)");
    uint64_t E = 0, KU = 0;
    if (!is_ds2) {
    KEY(k, arch, "expert_count");
    if (sk_store_meta_has(st, k)) sk_store_meta_u64(st, k, &E);
    if ((is_q2m || is_q3m) && E == 0) return cfg_err(err, errcap, "missing %s.expert_count", arch);
    if (E > 0) {
        if (is_gm || is_ph3 || (is_q2 && !is_q2m) || (is_q3 && !is_q3m))
            return cfg_err(err, errcap, "MoE is only supported for llama/mixtral, qwen2moe and qwen3moe%s", "");
        KEY(k, arch, "expert_used_count");
        if (sk_store_meta_u64(st, k, &KU) || KU == 0 || KU > E || KU > 64 || E > 1024)
            return cfg_err(err, errcap, "bad or missing %s.expert_used_count / expert_count", arch);
        KEY(k, arch, "expert_gating_func");
        if (sk_store_meta_has(st, k) && !(sk_store_meta_u64(st, k, &u) == 0 && u == 1))
            return cfg_err(err, errcap, "expert gating function other than softmax is not supported%s", "");
        KEY(k, arch, "expert_group_count");
        if (sk_store_meta_has(st, k) && !sk_store_meta_u64(st, k, &u) && u > 1)
            return cfg_err(err, errcap, "grouped expert routing is not supported%s", "");
    }
    }

    /* rope scaling */
    float fscale = 1.0f, mscale = 1.0f, bfast = 32.0f, bslow = 1.0f;
    int yarn = 0; uint64_t orig_ctx = 0;
    KEY(k, arch, "rope.scaling.type");
    const char *rs = sk_store_meta_str(st, k);
    if (rs && strcmp(rs, "none") && strcmp(rs, "linear") && strcmp(rs, "yarn"))
        return cfg_err(err, errcap, "rope scaling type not supported by the core: %s", rs);
    int rs_none = rs && !strcmp(rs, "none");
    yarn = rs && !strcmp(rs, "yarn");
    KEY(k, arch, "rope.scaling.factor");
    if (!rs_none && !sk_store_meta_f32(st, k, &f) && f > 0) fscale = 1.0f / f;
    KEY(k, arch, "rope.scaling.attn_factor");
    if (!sk_store_meta_f32(st, k, &f) && f > 0) mscale = f;
    KEY(k, arch, "rope.scaling.yarn_beta_fast"); if (!sk_store_meta_f32(st, k, &f) && f > 0) bfast = f;
    KEY(k, arch, "rope.scaling.yarn_beta_slow"); if (!sk_store_meta_f32(st, k, &f) && f > 0) bslow = f;
    KEY(k, arch, "rope.scaling.original_context_length"); sk_store_meta_u64(st, k, &orig_ctx);
    KEY(k, arch, "rope.scaling.yarn_ext_factor");
    if (sk_store_meta_has(st, k)) return cfg_err(err, errcap, "yarn_ext_factor override is not supported by the core%s", "");
    KEY(k, arch, "rope.scaling.yarn_attn_factor");
    if (sk_store_meta_has(st, k)) return cfg_err(err, errcap, "yarn_attn_factor override is not supported by the core%s", "");
    KEY(k, arch, "rope.scaling.yarn_log_multiplier");
    float logm = 0.0f;
    if (sk_store_meta_has(st, k)) {
        if (!is_ds2) return cfg_err(err, errcap, "yarn_log_multiplier is not supported by the core%s", "");
        if (!sk_store_meta_f32(st, k, &f)) logm = f / 0.1f;       /* llama.cpp: القيمة في الملف = 0.1 × mscale_all_dim */
    }

    if (is_ds2) {
        /* ---- deepseek2 (MLA + MoE): ملفات MLA بس (attention.key_length_mla موجود) ---- */
        uint64_t nl2, nh2, dim2, ctx2, kl, ql = 0, dr, kmla, vmla, lead = 0, E2, K2, nsh = 0, nxt = 0, ng = 0, gu = 0, ffe;
        int64_t sh2[4]; int nd2;
        KEY(k, arch, "embedding_length");      int a1 = sk_store_meta_u64(st, k, &dim2);
        KEY(k, arch, "block_count");           int a2 = sk_store_meta_u64(st, k, &nl2);
        KEY(k, arch, "attention.head_count");  int a3 = sk_store_meta_u64(st, k, &nh2);
        KEY(k, arch, "context_length");        int a4 = sk_store_meta_u64(st, k, &ctx2);
        KEY(k, arch, "attention.kv_lora_rank");        int a5 = sk_store_meta_u64(st, k, &kl);
        KEY(k, arch, "rope.dimension_count");          int a6 = sk_store_meta_u64(st, k, &dr);
        KEY(k, arch, "attention.key_length_mla");      int a7 = sk_store_meta_u64(st, k, &kmla);
        KEY(k, arch, "attention.value_length_mla");    int a8 = sk_store_meta_u64(st, k, &vmla);
        KEY(k, arch, "expert_count");                  int a9 = sk_store_meta_u64(st, k, &E2);
        KEY(k, arch, "expert_used_count");             int a10 = sk_store_meta_u64(st, k, &K2);
        if (a1 || a2 || a3 || a4 || a5 || a6 || a9 || a10) return cfg_err(err, errcap, "missing required %s.* metadata", arch);
        int legacy = (a7 || a8);          /* ملف قديم: attn_kv_b مدموج، من غير مفاتيح MLA (attention الصيغة العادية) */
        if (legacy) {
            KEY(k, arch, "attention.key_length");   a7 = sk_store_meta_u64(st, k, &kmla);
            KEY(k, arch, "attention.value_length"); a8 = sk_store_meta_u64(st, k, &vmla);
            if (a7 || a8 || !sk_store_has(st, "blk.0.attn_kv_b.weight"))
                return cfg_err(err, errcap, "deepseek2 file has neither MLA keys nor a legacy attn_kv_b layout%s", "");
        }
        KEY(k, arch, "attention.q_lora_rank");         sk_store_meta_u64(st, k, &ql);
        KEY(k, arch, "leading_dense_block_count");     sk_store_meta_u64(st, k, &lead);
        KEY(k, arch, "expert_shared_count");           sk_store_meta_u64(st, k, &nsh);
        KEY(k, arch, "nextn_predict_layers");          sk_store_meta_u64(st, k, &nxt);
        KEY(k, arch, "expert_group_count");            sk_store_meta_u64(st, k, &ng);
        KEY(k, arch, "expert_group_used_count");       sk_store_meta_u64(st, k, &gu);
        if (nxt >= nl2) return cfg_err(err, errcap, "implausible nextn_predict_layers%s", "");
        nl2 -= nxt;
        if (nl2 == 0 || nl2 > 4096 || nh2 == 0 || nh2 > 4096 || dim2 == 0 || dim2 > (1 << 20) || kl == 0 || kl > 8192 || ql > 16384 ||
            dr == 0 || (dr & 1) || kmla <= dr || kmla > 4096 || vmla == 0 || vmla > 4096 || E2 == 0 || E2 > 1024 || K2 == 0 || K2 > E2 || K2 > 64 || lead > nl2)
            return cfg_err(err, errcap, "implausible %s.* metadata", arch);
        if (ng > 1) {
            if (E2 % ng || ng > 64 || gu == 0 || gu > ng || E2 / ng < 2) return cfg_err(err, errcap, "bad expert_group_count / expert_group_used_count%s", "");
        } else { ng = 0; gu = 0; }
        uint64_t gfn = 1;                        /* 1 = softmax (الافتراضي)، 2 = sigmoid */
        KEY(k, arch, "expert_gating_func");
        if (sk_store_meta_has(st, k) && (sk_store_meta_u64(st, k, &gfn) || (gfn != 1 && gfn != 2)))
            return cfg_err(err, errcap, "expert gating function not supported (only softmax and sigmoid)%s", "");
        uint64_t wnorm = 0; float wscale = 0.0f;
        KEY(k, arch, "expert_weights_norm"); sk_store_meta_u64(st, k, &wnorm);
        KEY(k, arch, "expert_weights_scale"); if (!sk_store_meta_f32(st, k, &f) && f > 0) wscale = f;
        int64_t dn2 = (int64_t)kmla - (int64_t)dr;
        if (sk_store_shape(st, "token_embd.weight", sh2, &nd2) || nd2 != 2 || sh2[1] != (int64_t)dim2)
            return cfg_err(err, errcap, "missing or bad token_embd.weight%s", "");
        int64_t vocab2 = sh2[0];
        int64_t ffn_d = 0, ffn_e = 0, ffn_s = 0;
        if (lead > 0) {
            if (sk_store_shape(st, "blk.0.ffn_gate.weight", sh2, &nd2) || nd2 != 2 || sh2[1] != (int64_t)dim2)
                return cfg_err(err, errcap, "missing or bad tensor: %s", "blk.0.ffn_gate.weight");
            ffn_d = sh2[0];
        }
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_exps.weight#0", (int)lead);
        if (lead >= nl2 || sk_store_shape(st, nm, sh2, &nd2) || nd2 != 2 || sh2[1] != (int64_t)dim2)
            return cfg_err(err, errcap, "missing or bad tensor: %s", nm);
        ffn_e = sh2[0];
        KEY(k, arch, "expert_feed_forward_length");
        if (!sk_store_meta_u64(st, k, &ffe) && (int64_t)ffe != ffn_e) return cfg_err(err, errcap, "expert_feed_forward_length disagrees with tensors%s", "");
        if (nsh > 0) {
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", (int)lead);
            if (sk_store_shape(st, nm, sh2, &nd2) || nd2 != 2 || sh2[1] != (int64_t)dim2) return cfg_err(err, errcap, "missing or bad tensor: %s", nm);
            ffn_s = sh2[0];
        }
        snprintf(nm, sizeof nm, "blk.%d.exp_probs_b.bias", (int)lead);
        int use_bias = sk_store_has(st, nm);
        int64_t qd2 = (int64_t)(nh2 * (uint64_t)kmla), kd2 = (int64_t)(kl + dr), vd2 = (int64_t)(nh2 * vmla);
        for (uint64_t l = 0; l < nl2; l++) {
            const struct { const char *n; int64_t r, c; } w[] = {
                {"attn_kv_a_mqa", kd2, (int64_t)dim2}, {"attn_output", (int64_t)dim2, vd2} };
            for (int i = 0; i < 2; i++) {
                snprintf(nm, sizeof nm, "blk.%d.%s.weight", (int)l, w[i].n);
                if (need_shape(st, nm, w[i].r, w[i].c, err, errcap)) return -1;
            }
            if (ql > 0) {
                snprintf(nm, sizeof nm, "blk.%d.attn_q_a.weight", (int)l);   if (need_shape(st, nm, (int64_t)ql, (int64_t)dim2, err, errcap)) return -1;
                snprintf(nm, sizeof nm, "blk.%d.attn_q_b.weight", (int)l);   if (need_shape(st, nm, qd2, (int64_t)ql, err, errcap)) return -1;
                snprintf(nm, sizeof nm, "blk.%d.attn_q_a_norm.weight", (int)l); if (need_vec(st, nm, (int64_t)ql, err, errcap)) return -1;
            } else {
                snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", (int)l);     if (need_shape(st, nm, qd2, (int64_t)dim2, err, errcap)) return -1;
            }
            snprintf(nm, sizeof nm, "blk.%d.attn_kv_a_norm.weight", (int)l); if (need_vec(st, nm, (int64_t)kl, err, errcap)) return -1;
            snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", (int)l);      if (need_vec(st, nm, (int64_t)dim2, err, errcap)) return -1;
            snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", (int)l);       if (need_vec(st, nm, (int64_t)dim2, err, errcap)) return -1;
            if (legacy) {
                snprintf(nm, sizeof nm, "blk.%d.attn_kv_b.weight", (int)l);
                if (need_shape(st, nm, (int64_t)nh2 * (dn2 + (int64_t)vmla), (int64_t)kl, err, errcap)) return -1;
            }
            for (uint64_t h = 0; h < (legacy ? 0 : nh2); h++) {
                snprintf(nm, sizeof nm, "blk.%d.attn_k_b.weight#%d", (int)l, (int)h); if (need_shape(st, nm, (int64_t)kl, dn2, err, errcap)) return -1;
                snprintf(nm, sizeof nm, "blk.%d.attn_v_b.weight#%d", (int)l, (int)h); if (need_shape(st, nm, (int64_t)vmla, (int64_t)kl, err, errcap)) return -1;
            }
            if (l < lead) {
                const struct { const char *n; int64_t r, c; } x[] = { {"ffn_gate", ffn_d, (int64_t)dim2}, {"ffn_up", ffn_d, (int64_t)dim2}, {"ffn_down", (int64_t)dim2, ffn_d} };
                for (int i = 0; i < 3; i++) {
                    snprintf(nm, sizeof nm, "blk.%d.%s.weight", (int)l, x[i].n);
                    if (need_shape(st, nm, x[i].r, x[i].c, err, errcap)) return -1;
                }
                continue;
            }
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", (int)l);
            if (need_shape(st, nm, (int64_t)E2, (int64_t)dim2, err, errcap)) return -1;
            snprintf(nm, sizeof nm, "blk.%d.exp_probs_b.bias", (int)l);
            if (sk_store_has(st, nm) != use_bias) return cfg_err(err, errcap, "exp_probs_b.bias present only on some layers%s", "");
            if (use_bias && need_vec(st, nm, (int64_t)E2, err, errcap)) return -1;
            for (uint64_t e = 0; e < E2; e++) {
                const struct { const char *n; int64_t r, c; } x[] = {
                    {"ffn_gate_exps", ffn_e, (int64_t)dim2}, {"ffn_up_exps", ffn_e, (int64_t)dim2}, {"ffn_down_exps", (int64_t)dim2, ffn_e} };
                for (int i = 0; i < 3; i++) {
                    snprintf(nm, sizeof nm, "blk.%d.%s.weight#%d", (int)l, x[i].n, (int)e);
                    if (need_shape(st, nm, x[i].r, x[i].c, err, errcap)) return -1;
                }
            }
            if (nsh > 0) {
                const struct { const char *n; int64_t r, c; } x[] = { {"ffn_gate_shexp", ffn_s, (int64_t)dim2}, {"ffn_up_shexp", ffn_s, (int64_t)dim2}, {"ffn_down_shexp", (int64_t)dim2, ffn_s} };
                for (int i = 0; i < 3; i++) {
                    snprintf(nm, sizeof nm, "blk.%d.%s.weight", (int)l, x[i].n);
                    if (need_shape(st, nm, x[i].r, x[i].c, err, errcap)) return -1;
                }
            }
        }
        if (need_vec(st, "output_norm.weight", (int64_t)dim2, err, errcap)) return -1;
        if (sk_store_has(st, "output.weight") && need_shape(st, "output.weight", vocab2, (int64_t)dim2, err, errcap)) return -1;
        memset(cfg, 0, sizeof *cfg);
        cfg->dim = (int)dim2; cfg->n_layers = (int)nl2; cfg->n_heads = (int)nh2; cfg->n_kv_heads = 1;
        cfg->head_dim = (int)kmla; cfg->ffn_dim = (int)ffn_d; cfg->vocab = (int)vocab2;
        int cap2 = max_seq_cap > 0 ? max_seq_cap : 2048;
        cfg->max_seq = (int)(ctx2 < (uint64_t)cap2 ? ctx2 : (uint64_t)cap2);
        if (cfg->max_seq <= 0) return cfg_err(err, errcap, "context_length is zero%s", "");
        cfg->rms_eps = 1e-6f;
        KEY(k, arch, "attention.layer_norm_rms_epsilon"); if (!sk_store_meta_f32(st, k, &f) && f > 0) cfg->rms_eps = f;
        cfg->rope_theta = 10000.0f;
        KEY(k, arch, "rope.freq_base"); if (!sk_store_meta_f32(st, k, &f) && f > 0) cfg->rope_theta = f;
        cfg->rope_neox = 0;
        cfg->mla = legacy ? 2 : 1; cfg->q_lora = (int)ql; cfg->kv_lora = (int)kl; cfg->qk_nope = (int)dn2; cfg->qk_rope = (int)dr; cfg->v_head = (int)vmla;
        cfg->n_dense_lead = (int)lead;
        cfg->n_experts = (int)E2; cfg->top_k = (int)K2; cfg->moe_ffn_dim = (int)ffn_e; cfg->shared_ffn_dim = (int)ffn_s;
        cfg->moe_norm = wnorm ? 1 : 0; cfg->moe_scale = wscale; cfg->moe_sigmoid = gfn == 2; cfg->moe_bias = use_bias;
        cfg->n_group = (int)ng; cfg->group_used = (int)gu; cfg->shared_gated = 0;
        /* rope + مقياس الـ attention: نفس حسابات llama.cpp (get_yarn_attn_factor + deepseek2 graph) */
        float fs2 = fscale, lnf = fs2 > 0 ? logf(1.0f / fs2) : 0.0f, af = mscale, cp;
        if (yarn) {
            float gm_1 = 1.0f / fs2 <= 1.0f ? 1.0f : 1.0f + 0.1f * lnf;
            if (logm != 0.0f && logm != 1.0f) cp = af / (1.0f + 0.1f * lnf);
            else {
                float base = logm != 0.0f ? gm_1 / gm_1 : gm_1;      /* logm == 1: النسبة = 1 */
                cp = base / (1.0f + 0.1f * lnf) * af;
            }
        } else cp = af;
        float org = cp * (1.0f + 0.1f * lnf), ms_kq = org * (1.0f + 0.1f * logm * lnf);
        cfg->attn_scale = ms_kq * ms_kq / sqrtf((float)kmla);
        cfg->rope_freq_scale = fscale; cfg->rope_yarn = yarn; cfg->rope_mscale = cp;
        cfg->rope_beta_fast = bfast; cfg->rope_beta_slow = bslow;
        cfg->rope_orig_ctx = (int)(orig_ctx ? orig_ctx : ctx2);
        return 0;
    }

    int has_q_bias = sk_store_has(st, "blk.0.attn_q.bias");
    if (sk_store_has(st, "blk.0.attn_output.bias") || sk_store_has(st, "blk.0.ffn_down.bias") ||
        sk_store_has(st, "blk.0.ffn_up.bias") || sk_store_has(st, "blk.0.ffn_gate.bias"))
        return cfg_err(err, errcap, "output/FFN biases are not supported by the core%s", "");
    if (is_gm && !is_g2 && !is_g3 && (sk_store_has(st, "blk.0.post_attention_norm.weight") || sk_store_has(st, "blk.0.ffn_post_norm.weight")))
        return cfg_err(err, errcap, "gemma1 file has post-norms (gemma3-style) which are not supported by the core%s", "");

    KEY(k, arch, "embedding_length");      int e1 = sk_store_meta_u64(st, k, &dim);
    KEY(k, arch, "block_count");           int e2 = sk_store_meta_u64(st, k, &nl);
    KEY(k, arch, "attention.head_count");  int e3 = sk_store_meta_u64(st, k, &nh);
    KEY(k, arch, "context_length");        int e4 = sk_store_meta_u64(st, k, &ctx);
    if (e1 || e2 || e3 || e4) return cfg_err(err, errcap, "missing required %s.* metadata", arch);
    KEY(k, arch, "attention.head_count_kv");
    if (sk_store_meta_u64(st, k, &nkv)) nkv = nh;
    if (dim == 0 || nl == 0 || nh == 0 || nkv == 0 || dim > (1 << 20) || nl > 4096 || nh > 4096 || nkv > nh || nh % nkv)
        return cfg_err(err, errcap, "implausible %s.* metadata", arch);
    uint64_t hd = dim / nh;
    KEY(k, arch, "attention.key_length");
    if (sk_store_meta_u64(st, k, &u)) u = hd;
    uint64_t vl = u;
    KEY(k, arch, "attention.value_length");
    if (!sk_store_meta_u64(st, k, &vl) && vl != u)
        return cfg_err(err, errcap, "key_length != value_length is not supported%s", "");
    hd = u;
    if (hd == 0 || (hd & 1) || hd > 4096) return cfg_err(err, errcap, "bad head size%s", "");
    KEY(k, arch, "rope.dimension_count");
    if (!sk_store_meta_u64(st, k, &u) && u != hd)       /* llama.cpp نفسه بيرفضه (أو بيعمل assert) لكل المعماريات المدعومة هنا */
        return cfg_err(err, errcap, "partial rotary dimension is not supported%s", "");
    if (sk_store_shape(st, "token_embd.weight", sh, &nd) || nd != 2 || sh[1] != (int64_t)dim)
        return cfg_err(err, errcap, "missing or bad token_embd.weight%s", "");
    int64_t vocab = sh[0];
    snprintf(nm, sizeof nm, E > 0 ? "blk.0.ffn_gate_exps.weight#0" : "blk.0.ffn_gate.weight");
    if (sk_store_shape(st, nm, sh, &nd) || nd != 2 || sh[1] != (int64_t)dim)
        return cfg_err(err, errcap, "missing or bad tensor: %s", nm);
    ffn = (uint64_t)sh[0];
    if (E > 0 && !is_llama) KEY(k, arch, "expert_feed_forward_length"); else KEY(k, arch, "feed_forward_length");
    if (!sk_store_meta_u64(st, k, &u) && u != ffn)
        return cfg_err(err, errcap, "feed_forward_length disagrees with tensors%s", "");
    uint64_t shffn = 0;
    if (is_q2m) {
        snprintf(nm, sizeof nm, "blk.0.ffn_gate_shexp.weight");
        if (sk_store_shape(st, nm, sh, &nd) || nd != 2 || sh[1] != (int64_t)dim)
            return cfg_err(err, errcap, "missing or bad tensor: %s", nm);
        shffn = (uint64_t)sh[0];
    }
    int has_qkn = sk_store_has(st, "blk.0.attn_q_norm.weight");
    if ((is_q3 || is_g3) && !has_qkn) return cfg_err(err, errcap, "missing tensor: %s", "blk.0.attn_q_norm.weight");
    int64_t qd = (int64_t)(nh * hd), kvd = (int64_t)(nkv * hd);
    for (uint64_t l = 0; l < nl; l++) {
        const struct { const char *n; int64_t r, c; } w[] = {
            {"attn_q", qd, (int64_t)dim}, {"attn_k", kvd, (int64_t)dim}, {"attn_v", kvd, (int64_t)dim},
            {"attn_output", (int64_t)dim, qd}, {"ffn_gate", (int64_t)ffn, (int64_t)dim},
            {"ffn_up", (int64_t)ffn, (int64_t)dim}, {"ffn_down", (int64_t)dim, (int64_t)ffn} };
        for (size_t i = 0; i < (E > 0 ? 4 : sizeof w / sizeof w[0]); i++) {
            snprintf(nm, sizeof nm, "blk.%d.%s.weight", (int)l, w[i].n);
            if (need_shape(st, nm, w[i].r, w[i].c, err, errcap)) return -1;
        }
        if (E > 0) {
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", (int)l);
            if (need_shape(st, nm, (int64_t)E, (int64_t)dim, err, errcap)) return -1;
            for (uint64_t e = 0; e < E; e++) {
                const struct { const char *n; int64_t r, c; } x[] = {
                    {"ffn_gate_exps", (int64_t)ffn, (int64_t)dim}, {"ffn_up_exps", (int64_t)ffn, (int64_t)dim}, {"ffn_down_exps", (int64_t)dim, (int64_t)ffn} };
                for (int i = 0; i < 3; i++) {
                    snprintf(nm, sizeof nm, "blk.%d.%s.weight#%d", (int)l, x[i].n, (int)e);
                    if (need_shape(st, nm, x[i].r, x[i].c, err, errcap)) return -1;
                }
            }
            if (is_q2m) {
                const struct { const char *n; int64_t r, c; } x[] = {
                    {"ffn_gate_shexp", (int64_t)shffn, (int64_t)dim}, {"ffn_up_shexp", (int64_t)shffn, (int64_t)dim}, {"ffn_down_shexp", (int64_t)dim, (int64_t)shffn} };
                for (int i = 0; i < 3; i++) {
                    snprintf(nm, sizeof nm, "blk.%d.%s.weight", (int)l, x[i].n);
                    if (need_shape(st, nm, x[i].r, x[i].c, err, errcap)) return -1;
                }
                snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", (int)l);
                if (need_vec(st, nm, (int64_t)dim, err, errcap)) return -1;
            }
        }
        const char *norms[4] = {"attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"};
        for (int i = 0; i < ((is_g2 || is_g3) ? 4 : 2); i++) {
            snprintf(nm, sizeof nm, "blk.%d.%s.weight", (int)l, norms[i]);
            if (need_vec(st, nm, (int64_t)dim, err, errcap)) return -1;
        }
        if (has_q_bias) {
            const struct { const char *n; int64_t len; } b[] = {{"attn_q", qd}, {"attn_k", kvd}, {"attn_v", kvd}};
            for (int i = 0; i < 3; i++) {
                snprintf(nm, sizeof nm, "blk.%d.%s.bias", (int)l, b[i].n);
                if (need_vec(st, nm, b[i].len, err, errcap)) return -1;
            }
        }
        if (has_qkn) {
            snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", (int)l);
            if (need_vec(st, nm, (int64_t)hd, err, errcap)) return -1;
            snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", (int)l);
            if (need_vec(st, nm, (int64_t)hd, err, errcap)) return -1;
        }
    }
    if (need_vec(st, "output_norm.weight", (int64_t)dim, err, errcap)) return -1;
    if (sk_store_has(st, "output.weight") && need_shape(st, "output.weight", vocab, (int64_t)dim, err, errcap)) return -1;
    int has_ff = sk_store_has(st, "rope_freqs.weight") ? 1 : 0;
    if (has_ff && need_vec(st, "rope_freqs.weight", (int64_t)(hd / 2), err, errcap)) return -1;
    if (!has_ff && is_ph3 && (sk_store_has(st, "rope_factors_long.weight") || sk_store_has(st, "rope_factors_short.weight"))) {
        /* LongRoPE (phi3): llama.cpp بيختار long لو الـ context أكبر من original_context_length وإلا short */
        uint64_t oc = ctx;
        KEY(k, arch, "rope.scaling.original_context_length"); sk_store_meta_u64(st, k, &oc);
        uint64_t cmax = ctx < (uint64_t)(max_seq_cap > 0 ? max_seq_cap : 2048) ? ctx : (uint64_t)(max_seq_cap > 0 ? max_seq_cap : 2048);
        const char *fn = cmax > oc ? "rope_factors_long.weight" : "rope_factors_short.weight";
        if (!sk_store_has(st, fn)) return cfg_err(err, errcap, "missing tensor: %s", fn);
        if (need_vec(st, fn, (int64_t)(hd / 2), err, errcap)) return -1;
        has_ff = cmax > oc ? 2 : 3;
    }

    memset(cfg, 0, sizeof *cfg);
    cfg->dim = (int)dim; cfg->n_layers = (int)nl; cfg->n_heads = (int)nh; cfg->n_kv_heads = (int)nkv;
    cfg->head_dim = (int)hd; cfg->ffn_dim = (int)ffn; cfg->vocab = (int)vocab;
    int cap = max_seq_cap > 0 ? max_seq_cap : 2048;
    cfg->max_seq = (int)(ctx < (uint64_t)cap ? ctx : (uint64_t)cap);
    if (cfg->max_seq <= 0) return cfg_err(err, errcap, "context_length is zero%s", "");
    cfg->rms_eps = 1e-5f;
    KEY(k, arch, "attention.layer_norm_rms_epsilon");
    if (!sk_store_meta_f32(st, k, &f) && f > 0) cfg->rms_eps = f;
    cfg->rope_theta = 10000.0f;
    KEY(k, arch, "rope.freq_base");
    if (!sk_store_meta_f32(st, k, &f) && f > 0) cfg->rope_theta = f;
    cfg->rope_neox = !is_llama;
    cfg->qkv_bias = has_q_bias;
    cfg->qk_norm = has_qkn;
    if (is_g2) {
        cfg->post_norms = 1;
        KEY(k, arch, "attn_logit_softcapping");  if (!sk_store_meta_f32(st, k, &f) && f > 0) cfg->attn_softcap = f;
        KEY(k, arch, "final_logit_softcapping"); if (!sk_store_meta_f32(st, k, &f) && f > 0) cfg->final_softcap = f;
        cfg->swa = 4096;
        KEY(k, arch, "attention.sliding_window"); if (!sk_store_meta_u64(st, k, &u)) cfg->swa = u > 0x7fffffff ? 0x7fffffff : (int)u;
        KEY(k, arch, "rope.freq_base_swa");
        if (!sk_store_meta_f32(st, k, &f) && f != cfg->rope_theta) return cfg_err(err, errcap, "a separate rope base for local layers is not supported%s", "");
        /* llama.cpp: 27B (46 طبقة) بيستخدم 1/sqrt(dim/n_head) بدل 1/sqrt(head_dim) */
        cfg->attn_scale = nl == 46 ? 1.0f / sqrtf((float)(dim / nh)) : 1.0f / sqrtf((float)cfg->head_dim);
    }
    if (is_g3) {
        cfg->post_norms = 1;
        KEY(k, arch, "final_logit_softcapping"); if (!sk_store_meta_f32(st, k, &f) && f > 0) cfg->final_softcap = f;
        KEY(k, arch, "attention.sliding_window");
        if (!sk_store_meta_u64(st, k, &u) && u > 0) {
            cfg->swa = u > 0x7fffffff ? 0x7fffffff : (int)u;
            cfg->swa_pat = 6;
            KEY(k, arch, "attention.sliding_window_pattern");
            if (sk_store_meta_has(st, k)) {
                if (sk_store_meta_u64(st, k, &u) || u == 0 || u > 4096)
                    return cfg_err(err, errcap, "unsupported sliding_window_pattern (only a positive integer is supported)%s", "");
                cfg->swa_pat = (int)u;
            }
            cfg->rope_theta_swa = 10000.0f;
            KEY(k, arch, "rope.freq_base_swa");
            if (!sk_store_meta_f32(st, k, &f) && f > 0) cfg->rope_theta_swa = f;
        }
        if (yarn) return cfg_err(err, errcap, "YaRN rope scaling with gemma3 is not supported%s", "");
        cfg->attn_scale = nl == 62 ? 1.0f / sqrtf((float)(dim / nh)) : 1.0f / sqrtf((float)cfg->head_dim);
    }
    cfg->act_gelu = is_gm;
    cfg->embed_scale = is_gm ? sqrtf((float)dim) : 0.0f;
    cfg->rope_freq_scale = fscale; cfg->rope_yarn = yarn; cfg->rope_mscale = mscale;
    cfg->rope_beta_fast = bfast; cfg->rope_beta_slow = bslow;
    cfg->rope_orig_ctx = (int)(orig_ctx ? orig_ctx : ctx);
    cfg->rope_ff = has_ff;
    if (E > 0) {
        cfg->n_experts = (int)E; cfg->top_k = (int)KU; cfg->moe_ffn_dim = (int)ffn; cfg->shared_ffn_dim = (int)shffn;
        cfg->shared_gated = is_q2m;
        cfg->moe_norm = !is_q2m;                       /* mixtral وqwen3moe بيعملوا renormalize، qwen2moe لأ */
        /* expert_weights_scale: llama.cpp مبيقراهوش لـ llama/qwen2moe/qwen3moe، فإحنا كمان بنتجاهله (moe_scale = 0) */
    }
    return 0;
}

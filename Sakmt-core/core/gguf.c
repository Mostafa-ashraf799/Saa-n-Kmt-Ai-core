/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * قارئ هيدر GGUF v2/v3 (little-endian). كل طول/عدد بيتراجع قبل الحجز
 * عشان ملف تالف أو خبيث ما يقدرش يعمل حجز ضخم أو قراءة برّه الملف. */
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAX_KV   (1 << 22)
#define MAX_T    (1 << 22)
#define MAX_STR  (64u << 20)
#define MAX_ARR  ((uint64_t)1 << 22)

typedef struct { int fd; uint64_t fsize, pos; unsigned char buf[1 << 16]; size_t bp, bl; uint64_t bstart; } rd_t;

static int rd_fill(rd_t *r) {
    if (r->pos >= r->fsize) return -1;
    size_t want = sizeof r->buf;
    if (r->fsize - r->pos < want) want = (size_t)(r->fsize - r->pos);
    ssize_t n = pread(r->fd, r->buf, want, (off_t)r->pos);
    if (n <= 0) return -1;
    r->bstart = r->pos; r->bl = (size_t)n; r->bp = 0;
    return 0;
}
static int rd_bytes(rd_t *r, void *dst, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    if (n > r->fsize - r->pos) return -1;
    while (n) {
        if (r->bp >= r->bl || r->pos != r->bstart + r->bp) { if (rd_fill(r)) return -1; }
        size_t k = r->bl - r->bp; if (k > n) k = n;
        if (d) memcpy(d, r->buf + r->bp, k);
        if (d) d += k;
        r->bp += k; r->pos += k; n -= k;
    }
    return 0;
}
static int rd_skip(rd_t *r, uint64_t n) {
    if (n > r->fsize - r->pos) return -1;
    r->pos += n; return 0;
}
static int rd_u(rd_t *r, int nb, uint64_t *v) {
    unsigned char b[8]; if (rd_bytes(r, b, (size_t)nb)) return -1;
    uint64_t x = 0; for (int i = 0; i < nb; i++) x |= (uint64_t)b[i] << (8 * i);
    *v = x; return 0;
}
static int rd_str(rd_t *r, char **out) {
    uint64_t n; if (rd_u(r, 8, &n) || n > MAX_STR || n > r->fsize - r->pos) return -1;
    char *s = (char *)malloc((size_t)n + 1); if (!s) return -1;
    if (rd_bytes(r, s, (size_t)n)) { free(s); return -1; }
    s[n] = 0; *out = s; return 0;
}
static int scalar_size(int t) {
    switch (t) { case GK_U8: case GK_I8: case GK_BOOL: return 1; case GK_U16: case GK_I16: return 2;
    case GK_U32: case GK_I32: case GK_F32: return 4; case GK_U64: case GK_I64: case GK_F64: return 8; }
    return 0;
}

static int rd_scalar(rd_t *r, int t, sk_gguf_kv *kv) {
    int sz = scalar_size(t); uint64_t u;
    if (!sz || rd_u(r, sz, &u)) return -1;
    kv->type = t;
    if (t == GK_F32) { uint32_t b = (uint32_t)u; float f; memcpy(&f, &b, 4); kv->f = f; kv->u = (uint64_t)(int64_t)f; }
    else if (t == GK_F64) { memcpy(&kv->f, &u, 8); kv->u = (uint64_t)(int64_t)kv->f; }
    else {
        if (t == GK_I8) u = (uint64_t)(int64_t)(int8_t)u;
        else if (t == GK_I16) u = (uint64_t)(int64_t)(int16_t)u;
        else if (t == GK_I32) u = (uint64_t)(int64_t)(int32_t)u;
        kv->u = u;
        kv->f = (t == GK_I8 || t == GK_I16 || t == GK_I32 || t == GK_I64) ? (double)(int64_t)u : (double)u;
    }
    return 0;
}

static int rd_kv(rd_t *r, sk_gguf_kv *kv) {
    uint64_t t;
    memset(kv, 0, sizeof *kv);
    if (rd_str(r, &kv->key)) return -1;
    if (rd_u(r, 4, &t) || t > GK_F64) return -1;
    if (t == GK_STR) { kv->type = GK_STR; return rd_str(r, &kv->str); }
    if (t != GK_ARR) return rd_scalar(r, (int)t, kv);
    uint64_t et, n;
    if (rd_u(r, 4, &et) || rd_u(r, 8, &n) || et > GK_F64 || et == GK_ARR) return -1;
    kv->type = GK_ARR; kv->arr_type = (int)et; kv->arr_n = n;
    if (et == GK_STR) {
        /* كل عنصر طوله 8 بايت على الأقل، فالعدد لازم يكون معقول قبل أي حجز */
        int keep = n <= MAX_ARR && n <= (r->fsize - r->pos) / 8;
        if (keep) { kv->astr = (char **)calloc(n ? (size_t)n : 1, sizeof(char *)); if (!kv->astr) return -1; }
        for (uint64_t i = 0; i < n; i++) {
            if (keep) { if (rd_str(r, &kv->astr[i])) return -1; }
            else { uint64_t l; if (rd_u(r, 8, &l) || rd_skip(r, l)) return -1; }
        }
        return 0;
    }
    int sz = scalar_size((int)et);
    if (!sz || n > (r->fsize - r->pos) / (uint64_t)sz) return -1;
    if (n <= MAX_ARR && et == GK_F32) {
        kv->af = (float *)malloc(n ? (size_t)n * 4 : 1); if (!kv->af) return -1;
        for (uint64_t i = 0; i < n; i++) {
            uint64_t u; if (rd_u(r, 4, &u)) return -1;
            uint32_t b = (uint32_t)u; memcpy(&kv->af[i], &b, 4);
        }
        return 0;
    }
    if (n <= MAX_ARR && et != GK_F64 && et != GK_U64 && et != GK_I64) {
        kv->ai = (int32_t *)malloc(n ? (size_t)n * 4 : 1); if (!kv->ai) return -1;
        for (uint64_t i = 0; i < n; i++) {
            uint64_t u; if (rd_u(r, sz, &u)) return -1;
            if (et == GK_I8) u = (uint64_t)(int64_t)(int8_t)u;
            else if (et == GK_I16) u = (uint64_t)(int64_t)(int16_t)u;
            kv->ai[i] = (int32_t)(uint32_t)u;
        }
        return 0;
    }
    return rd_skip(r, n * (uint64_t)sz);
}

static void seterr(char *err, size_t cap, const char *m) { if (err && cap) snprintf(err, cap, "%s", m); }

void sk_gguf_free(sk_gguf *g) {
    if (!g) return;
    for (int64_t i = 0; i < g->n_kv; i++) {
        sk_gguf_kv *k = &g->kv[i];
        free(k->key); free(k->str); free(k->af); free(k->ai);
        if (k->astr) { for (uint64_t j = 0; j < k->arr_n; j++) free(k->astr[j]); free(k->astr); }
    }
    free(g->kv); free(g->t);
    memset(g, 0, sizeof *g);
}

const sk_gguf_kv *sk_gguf_find(const sk_gguf *g, const char *key) {
    for (int64_t i = 0; i < g->n_kv; i++) if (!strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}

int sk_gguf_load(int fd, uint64_t fsize, sk_gguf *g, char *err, size_t errcap) {
    rd_t *r = (rd_t *)calloc(1, sizeof *r);
    uint64_t magic, ver, nt, nk, align = 32;
    memset(g, 0, sizeof *g);
    if (!r) { seterr(err, errcap, "out of memory"); return -1; }
    r->fd = fd; r->fsize = fsize;
    if (rd_u(r, 4, &magic) || magic != 0x46554747u) { seterr(err, errcap, "not a GGUF file"); goto fail; }
    if (rd_u(r, 4, &ver) || (ver != 2 && ver != 3)) { seterr(err, errcap, "unsupported GGUF version (need 2 or 3)"); goto fail; }
    if (rd_u(r, 8, &nt) || rd_u(r, 8, &nk) || nt > MAX_T || nk > MAX_KV) { seterr(err, errcap, "bad tensor/kv count"); goto fail; }
    g->version = (uint32_t)ver;
    g->kv = (sk_gguf_kv *)calloc(nk ? nk : 1, sizeof *g->kv);
    g->t = (sk_gguf_tensor *)calloc(nt ? nt : 1, sizeof *g->t);
    if (!g->kv || !g->t) { seterr(err, errcap, "out of memory"); goto fail; }
    for (uint64_t i = 0; i < nk; i++) {
        if (rd_kv(r, &g->kv[i])) { g->n_kv = (int64_t)i + 1; seterr(err, errcap, "truncated or invalid metadata"); goto fail; }
        g->n_kv = (int64_t)i + 1;
    }
    for (uint64_t i = 0; i < nt; i++) {
        sk_gguf_tensor *t = &g->t[i]; char *nm = NULL; uint64_t nd, ty, off;
        if (rd_str(r, &nm)) { seterr(err, errcap, "truncated tensor table"); goto fail; }
        if (strlen(nm) >= SK_GGUF_NAME_MAX) { free(nm); seterr(err, errcap, "tensor name too long"); goto fail; }
        snprintf(t->name, sizeof t->name, "%s", nm); free(nm);
        if (rd_u(r, 4, &nd) || nd < 1 || nd > 4) { seterr(err, errcap, "unsupported tensor rank (need 1..4)"); goto fail; }
        t->ndim = (int)nd;
        for (int d = 0; d < t->ndim; d++) {
            uint64_t v; if (rd_u(r, 8, &v) || v == 0 || v > ((uint64_t)1 << 40)) { seterr(err, errcap, "bad tensor dim"); goto fail; }
            t->dims[d] = (int64_t)v;
        }
        if (rd_u(r, 4, &ty) || rd_u(r, 8, &off)) { seterr(err, errcap, "truncated tensor table"); goto fail; }
        t->ggml_type = (int)ty; t->off = off;
        g->n_t = (int64_t)i + 1;
    }
    g->n_t = (int64_t)nt;
    const sk_gguf_kv *a = sk_gguf_find(g, "general.alignment");
    if (a && a->type != GK_STR && a->type != GK_ARR && a->u > 0 && a->u <= (1u << 20) && (a->u & (a->u - 1)) == 0) align = a->u;
    g->data_off = (r->pos + align - 1) / align * align;
    /* ملف vocab-only (من غير tensors) بينتهي عند آخر metadata فعلاً، فالمحاذاة ممكن تعدّي حجم الملف.
     * حدود كل tensor بتتفحص لوحدها في الـ store. */
    if (nt > 0 && g->data_off > fsize) { seterr(err, errcap, "file ends before tensor data"); goto fail; }
    free(r);
    return 0;
fail:
    free(r);
    sk_gguf_free(g);
    return -1;
}

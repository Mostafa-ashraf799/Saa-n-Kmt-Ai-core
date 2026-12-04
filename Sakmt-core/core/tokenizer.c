/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * SentencePiece-BPE (نمط llama): كل حرف UTF-8 رمز مستقل، ثم دمج أعلى score أولاً
 * (التعادل يروح للأقرب لليسار)، والحروف اللي مالهاش token بتتحول لبايتات <0xNN>. */
#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { TT_NORMAL = 1, TT_UNKNOWN = 2, TT_CONTROL = 3, TT_USER = 4, TT_UNUSED = 5, TT_BYTE = 6 };

struct sk_tok {
    int n;
    char **piece;              /* مملوكة لـ store، لا تتحرر هنا */
    const float *score;
    const int32_t *type;
    int *htab; uint32_t hcap;  /* piece -> id (normal/user فقط) */
    int byte_id[256];
    int unk, bos, eos, add_space_prefix;
};

static uint32_t fnv(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 16777619u; }
    return h;
}

static int lookup(const sk_tok *t, const char *s, size_t n) {
    uint32_t h = fnv(s, n) & (t->hcap - 1);
    while (t->htab[h] >= 0) {
        const char *p = t->piece[t->htab[h]];
        if (strlen(p) == n && !memcmp(p, s, n)) return t->htab[h];
        h = (h + 1) & (t->hcap - 1);
    }
    return -1;
}

static int terr(char *err, size_t cap, const char *m) { if (err && cap) snprintf(err, cap, "%s", m); return -1; }

sk_tok *sk_tok_from_store(const sk_store *st, char *err, size_t errcap) {
    const char *model = sk_store_meta_str(st, "tokenizer.ggml.model");
    int64_t n = 0, ns = 0, nt = 0;
    if (!model) { terr(err, errcap, "no tokenizer in this GGUF"); return NULL; }
    if (strcmp(model, "llama")) { terr(err, errcap, "tokenizer model not supported (only 'llama' SentencePiece)"); return NULL; }
    const char *const *toks = sk_store_meta_strs(st, "tokenizer.ggml.tokens", &n);
    const float *sc = sk_store_meta_f32s(st, "tokenizer.ggml.scores", &ns);
    const int32_t *ty = sk_store_meta_i32s(st, "tokenizer.ggml.token_type", &nt);
    if (!toks || n <= 0 || n > (1 << 22)) { terr(err, errcap, "missing tokenizer.ggml.tokens"); return NULL; }
    if (!sc || ns != n) { terr(err, errcap, "tokenizer scores missing or wrong size"); return NULL; }
    if (ty && nt != n) { terr(err, errcap, "tokenizer token_type has wrong size"); return NULL; }
    sk_tok *t = (sk_tok *)calloc(1, sizeof *t);
    if (!t) return NULL;
    t->n = (int)n; t->piece = (char **)toks; t->score = sc; t->type = ty;
    t->unk = -1; t->bos = -1; t->eos = -1; t->add_space_prefix = 1;
    for (int i = 0; i < 256; i++) t->byte_id[i] = -1;
    t->hcap = 16; while (t->hcap < (uint32_t)n * 2u) t->hcap <<= 1;
    t->htab = (int *)malloc((size_t)t->hcap * sizeof(int));
    if (!t->htab) { free(t); return NULL; }
    for (uint32_t i = 0; i < t->hcap; i++) t->htab[i] = -1;
    for (int i = 0; i < t->n; i++) {
        int ty_i = ty ? ty[i] : TT_NORMAL;
        const char *p = toks[i];
        if (ty_i == TT_BYTE) {
            unsigned v;
            if (strlen(p) == 6 && !strncmp(p, "<0x", 3) && p[5] == '>' && sscanf(p + 3, "%2x", &v) == 1 && v < 256) t->byte_id[v] = i;
            continue;
        }
        if (ty_i == TT_UNKNOWN && t->unk < 0) t->unk = i;
        if (ty_i != TT_NORMAL && ty_i != TT_USER) continue;
        uint32_t h = fnv(p, strlen(p)) & (t->hcap - 1);
        int dup = 0;
        while (t->htab[h] >= 0) {
            if (!strcmp(t->piece[t->htab[h]], p)) { dup = 1; break; }
            h = (h + 1) & (t->hcap - 1);
        }
        if (!dup) t->htab[h] = i;       /* أول id بيكسب لو فيه تكرار */
    }
    uint64_t u;
    if (!sk_store_meta_u64(st, "tokenizer.ggml.bos_token_id", &u) && u < (uint64_t)n) t->bos = (int)u;
    if (!sk_store_meta_u64(st, "tokenizer.ggml.eos_token_id", &u) && u < (uint64_t)n) t->eos = (int)u;
    if (!sk_store_meta_u64(st, "tokenizer.ggml.unknown_token_id", &u) && u < (uint64_t)n) t->unk = (int)u;
    if (!sk_store_meta_u64(st, "tokenizer.ggml.add_space_prefix", &u)) t->add_space_prefix = u != 0;
    return t;
}

void sk_tok_free(sk_tok *t) { if (t) { free(t->htab); free(t); } }
int sk_tok_n_vocab(const sk_tok *t) { return t->n; }
int sk_tok_bos(const sk_tok *t) { return t->bos; }
int sk_tok_eos(const sk_tok *t) { return t->eos; }

typedef struct { int prev, next; size_t off, len; int dead; } sym_t;
typedef struct { float score; int left, right; size_t size; } bg_t;

/* heap أقصى: score أعلى أولاً، ولو تساوى فالأقرب لليسار */
static int bg_better(const bg_t *a, const bg_t *b) {
    return a->score > b->score || (a->score == b->score && a->left < b->left);
}
static void heap_push(bg_t **h, size_t *n, size_t *cap, bg_t v) {
    if (*n == *cap) { *cap = *cap ? *cap * 2 : 64; *h = (bg_t *)realloc(*h, *cap * sizeof(bg_t)); }
    size_t i = (*n)++;
    (*h)[i] = v;
    while (i > 0) { size_t p = (i - 1) / 2; if (!bg_better(&(*h)[i], &(*h)[p])) break; bg_t x = (*h)[i]; (*h)[i] = (*h)[p]; (*h)[p] = x; i = p; }
}
static bg_t heap_pop(bg_t *h, size_t *n) {
    bg_t top = h[0]; h[0] = h[--(*n)];
    size_t i = 0;
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, b = i;
        if (l < *n && bg_better(&h[l], &h[b])) b = l;
        if (r < *n && bg_better(&h[r], &h[b])) b = r;
        if (b == i) break;
        bg_t x = h[i]; h[i] = h[b]; h[b] = x; i = b;
    }
    return top;
}

static void try_bigram(const sk_tok *t, const char *buf, sym_t *s, int l, int r, bg_t **h, size_t *hn, size_t *hc) {
    if (l < 0 || r < 0) return;
    int id = lookup(t, buf + s[l].off, s[l].len + s[r].len);
    if (id < 0) return;
    bg_t b = { t->score[id], l, r, s[l].len + s[r].len };
    heap_push(h, hn, hc, b);
}

int sk_tok_encode(const sk_tok *t, const char *text, int add_bos, int *out, int cap) {
    size_t tl = strlen(text);
    /* تجهيز النص: مسافة وهمية في الأول (اختياري) ثم ▁ بدل كل مسافة */
    char *buf = (char *)malloc(tl * 3 + 8);
    if (!buf) return -1;
    size_t bl = 0;
    if (t->add_space_prefix && tl > 0) { memcpy(buf + bl, "\xE2\x96\x81", 3); bl += 3; }   /* نص فاضي = من غير tokens */
    for (size_t i = 0; i < tl; i++) {
        if (text[i] == ' ') { memcpy(buf + bl, "\xE2\x96\x81", 3); bl += 3; }
        else buf[bl++] = text[i];
    }
    sym_t *s = (sym_t *)malloc((bl + 1) * sizeof(sym_t));
    if (!s) { free(buf); return -1; }
    int ns = 0;
    for (size_t i = 0; i < bl; ) {
        unsigned char c = (unsigned char)buf[i];
        size_t l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (i + l > bl) l = bl - i;
        s[ns].off = i; s[ns].len = l; s[ns].dead = 0;
        s[ns].prev = ns - 1; s[ns].next = -1;
        if (ns > 0) s[ns - 1].next = ns;
        ns++; i += l;
    }
    bg_t *heap = NULL; size_t hn = 0, hc = 0;
    for (int i = 1; i < ns; i++) try_bigram(t, buf, s, i - 1, i, &heap, &hn, &hc);
    while (hn) {
        bg_t b = heap_pop(heap, &hn);
        if (s[b.left].dead || s[b.right].dead || s[b.left].len + s[b.right].len != b.size) continue;
        s[b.left].len += s[b.right].len;
        s[b.right].dead = 1;
        s[b.left].next = s[b.right].next;
        if (s[b.right].next >= 0) s[s[b.right].next].prev = b.left;
        try_bigram(t, buf, s, s[b.left].prev, b.left, &heap, &hn, &hc);
        try_bigram(t, buf, s, b.left, s[b.left].next, &heap, &hn, &hc);
    }
    int n = 0, rc = 0;
#define EMIT(id) do { if (n >= cap) { rc = -1; goto done; } out[n++] = (id); } while (0)
    if (add_bos && t->bos >= 0) EMIT(t->bos);
    for (int i = 0; i >= 0 && ns > 0; i = s[i].next) {
        int id = lookup(t, buf + s[i].off, s[i].len);
        if (id >= 0) EMIT(id);
        else for (size_t k = 0; k < s[i].len; k++) {
            int b = t->byte_id[(unsigned char)buf[s[i].off + k]];
            if (b >= 0) EMIT(b);
            else if (t->unk >= 0) EMIT(t->unk);
        }
        if (s[i].next < 0) break;
    }
    rc = n;
done:
    free(heap); free(s); free(buf);
    return rc;
#undef EMIT
}

int sk_tok_piece(const sk_tok *t, int id, char *buf, size_t cap) {
    size_t n = 0;
    if (id < 0 || id >= t->n || !cap) { if (cap) buf[0] = 0; return 0; }
    int ty = t->type ? t->type[id] : TT_NORMAL;
    const char *p = t->piece[id];
    if (ty == TT_BYTE) {
        unsigned v;
        if (strlen(p) == 6 && sscanf(p + 3, "%2x", &v) == 1) { if (cap > 1) buf[n] = (char)v; n = 1; }
    } else if (ty == TT_NORMAL || ty == TT_USER) {
        for (size_t i = 0; p[i]; ) {
            if (!strncmp(p + i, "\xE2\x96\x81", 3)) { if (n + 1 < cap) buf[n] = ' '; n++; i += 3; }
            else { if (n + 1 < cap) buf[n] = p[i]; n++; i++; }
        }
    }
    buf[n < cap - 1 ? n : cap - 1] = 0;
    return (int)n;
}

int sk_tok_decode(const sk_tok *t, const int *ids, int n, char *buf, size_t cap) {
    size_t o = 0; char tmp[512];
    for (int i = 0; i < n; i++) {
        int l = sk_tok_piece(t, ids[i], tmp, sizeof tmp);
        if (l > (int)sizeof tmp - 1) l = (int)sizeof tmp - 1;
        for (int k = 0; k < l; k++) { if (o + 1 < cap) buf[o] = tmp[k]; o++; }
    }
    if (cap) buf[o < cap - 1 ? o : cap - 1] = 0;
    size_t len = o < cap - 1 ? o : cap - 1;
    if (t->add_space_prefix && len > 0 && buf[0] == ' ') { memmove(buf, buf + 1, len); len--; buf[len] = 0; o--; }
    return (int)o;
}

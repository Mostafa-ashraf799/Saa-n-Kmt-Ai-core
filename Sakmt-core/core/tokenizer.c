/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * نوعين tokenizer:
 *  - "llama": SentencePiece-BPE (كل حرف UTF-8 رمز مستقل، دمج أعلى score أولاً، التعادل لليسار،
 *    والحروف اللي مالهاش token بتتحول لبايتات <0xNN>).
 *  - "gpt2": byte-level BPE (gpt-2 / llama3 / qwen2): تقطيع مسبق (pre-tokenizer) ثم تحويل كل بايت
 *    لحرف يونيكود (جدول GPT-2) ثم دمج بالـ merges حسب الـ rank (الأقل أولاً، التعادل لليسار).
 * والنصوص الخاصة (<|im_start|> …) بتتقسم قبل أي حاجة زي ما بيعمل llama.cpp. */
#include "tokenizer.h"
#include "unicode_tab.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { TT_NORMAL = 1, TT_UNKNOWN = 2, TT_CONTROL = 3, TT_USER = 4, TT_UNUSED = 5, TT_BYTE = 6 };
enum { KIND_SPM = 0, KIND_BPE = 1 };
enum { PRE_GPT2 = 0, PRE_LLAMA3 = 1, PRE_QWEN2 = 2, PRE_DSV3 = 3, PRE_DSLLM = 4, PRE_DSCODER = 5 };

struct sk_tok {
    int n;
    char **piece;              /* مملوكة لـ store، لا تتحرر هنا */
    const float *score;
    int8_t *type;              /* نوع كل token (مملوك، بعد تصحيح tokens النهاية المكتوبة غلط) */
    int *htab; uint32_t hcap;  /* piece -> id (normal/user فقط) */
    int byte_id[256];
    int unk, bos, eos, add_space_prefix, add_bos, kind, pre, ignore_merges;
    /* BPE */
    const char *const *merges; int64_t n_merges;
    int *mtab; uint32_t mcap;
    char b2u[256][3];          /* بايت -> UTF-8 (حرف GPT-2) */
    int u2b[512];              /* code point (< 512) -> بايت أو -1 */
    /* special tokens: مرتبة بالأطول أولاً */
    int *spec; int n_spec;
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

/* rank الدمج للزوج "left right" (-1 لو مش موجود) */
static int merge_rank(const sk_tok *t, const char *a, size_t al, const char *b, size_t bl) {
    char sbuf[512], *key = sbuf;
    size_t kl = al + bl + 1;
    if (kl > sizeof sbuf) { key = (char *)malloc(kl); if (!key) return -1; }
    memcpy(key, a, al); key[al] = ' '; memcpy(key + al + 1, b, bl);
    uint32_t h = fnv(key, kl) & (t->mcap - 1);
    int res = -1;
    while (t->mtab[h] >= 0) {
        const char *p = t->merges[t->mtab[h]];
        if (strlen(p) == kl && !memcmp(p, key, kl)) { res = t->mtab[h]; break; }
        h = (h + 1) & (t->mcap - 1);
    }
    if (key != sbuf) free(key);
    return res;
}

static int terr(char *err, size_t cap, const char *m) { if (err && cap) snprintf(err, cap, "%s", m); return -1; }

static int is_eog_text(const char *s) {
    static const char *const eog[] = {"<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<end_of_turn>",
        "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<eos>"};
    for (size_t k = 0; k < sizeof eog / sizeof eog[0]; k++) if (!strcmp(s, eog[k])) return 1;
    return 0;
}

sk_tok *sk_tok_from_store(const sk_store *st, char *err, size_t errcap) {
    const char *model = sk_store_meta_str(st, "tokenizer.ggml.model");
    int64_t n = 0, ns = 0, nt = 0;
    int kind;
    if (!model) { terr(err, errcap, "no tokenizer in this GGUF"); return NULL; }
    if (!strcmp(model, "llama")) kind = KIND_SPM;
    else if (!strcmp(model, "gpt2")) kind = KIND_BPE;
    else { terr(err, errcap, "tokenizer model not supported (only 'llama' SentencePiece and 'gpt2' byte-level BPE)"); return NULL; }
    const char *const *toks = sk_store_meta_strs(st, "tokenizer.ggml.tokens", &n);
    const float *sc = sk_store_meta_f32s(st, "tokenizer.ggml.scores", &ns);
    const int32_t *ty = sk_store_meta_i32s(st, "tokenizer.ggml.token_type", &nt);
    if (!toks || n <= 0 || n > (1 << 22)) { terr(err, errcap, "missing tokenizer.ggml.tokens"); return NULL; }
    if (kind == KIND_SPM && (!sc || ns != n)) { terr(err, errcap, "tokenizer scores missing or wrong size"); return NULL; }
    if (ty && nt != n) { terr(err, errcap, "tokenizer token_type has wrong size"); return NULL; }
    int pre = PRE_GPT2, ignore_merges = 0, add_bos_default = kind == KIND_SPM;
    const char *const *merges = NULL; int64_t nm = 0;
    if (kind == KIND_BPE) {
        const char *p = sk_store_meta_str(st, "tokenizer.ggml.pre");
        if (!p) { terr(err, errcap, "BPE tokenizer without tokenizer.ggml.pre is not supported"); return NULL; }
        if (!strcmp(p, "gpt-2") || !strcmp(p, "phi-2") || !strcmp(p, "mpt") || !strcmp(p, "olmo")) pre = PRE_GPT2;
        else if (!strcmp(p, "llama-bpe") || !strcmp(p, "llama3") || !strcmp(p, "llama-v3") || !strcmp(p, "falcon3")) {
            pre = PRE_LLAMA3; ignore_merges = 1; add_bos_default = 1;
        } else if (!strcmp(p, "qwen2") || !strcmp(p, "deepseek-r1-qwen")) pre = PRE_QWEN2;
        else if (!strcmp(p, "deepseek-v3")) pre = PRE_DSV3;
        else if (!strcmp(p, "deepseek-llm")) pre = PRE_DSLLM;
        else if (!strcmp(p, "deepseek-coder")) pre = PRE_DSCODER;
        else {
            char m[160]; snprintf(m, sizeof m, "pre-tokenizer not supported by the core (gpt-2, llama-bpe, qwen2, deepseek-v3, deepseek-llm, deepseek-coder): %s", p);
            terr(err, errcap, m); return NULL;
        }
        merges = sk_store_meta_strs(st, "tokenizer.ggml.merges", &nm);
        if (!merges || nm <= 0 || nm > (1 << 22)) { terr(err, errcap, "missing tokenizer.ggml.merges"); return NULL; }
    }
    sk_tok *t = (sk_tok *)calloc(1, sizeof *t);
    if (!t) return NULL;
    t->n = (int)n; t->piece = (char **)toks; t->score = sc;
    t->type = (int8_t *)malloc((size_t)n);
    if (!t->type) { free(t); return NULL; }
    for (int64_t i = 0; i < n; i++) t->type[i] = ty ? (int8_t)(ty[i] >= 0 && ty[i] < 127 ? ty[i] : TT_UNUSED) : TT_NORMAL;
    /* زي llama.cpp: tokens النهاية المعروفة بتتعامل كـ control حتى لو الملف كاتبها normal */
    for (int64_t i = 0; i < n; i++)
        if (is_eog_text(toks[i])) t->type[i] = TT_CONTROL;
    t->unk = -1; t->bos = -1; t->eos = -1; t->add_space_prefix = 1;
    t->kind = kind; t->pre = pre; t->ignore_merges = ignore_merges; t->add_bos = add_bos_default;
    t->merges = merges; t->n_merges = nm;
    for (int i = 0; i < 256; i++) t->byte_id[i] = -1;
    t->hcap = 16; while (t->hcap < (uint32_t)n * 2u) t->hcap <<= 1;
    t->htab = (int *)malloc((size_t)t->hcap * sizeof(int));
    if (!t->htab) { free(t->type); free(t); return NULL; }
    for (uint32_t i = 0; i < t->hcap; i++) t->htab[i] = -1;
    for (int i = 0; i < t->n; i++) {
        int ty_i = t->type[i];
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
    if (kind == KIND_BPE) {
        t->mcap = 16; while (t->mcap < (uint32_t)nm * 2u) t->mcap <<= 1;
        t->mtab = (int *)malloc((size_t)t->mcap * sizeof(int));
        if (!t->mtab) { sk_tok_free(t); return NULL; }
        for (uint32_t i = 0; i < t->mcap; i++) t->mtab[i] = -1;
        for (int64_t i = 0; i < nm; i++) {      /* أول rank بيكسب لو فيه تكرار */
            size_t l = strlen(merges[i]);
            uint32_t h = fnv(merges[i], l) & (t->mcap - 1);
            int dup = 0;
            while (t->mtab[h] >= 0) {
                if (!strcmp(merges[t->mtab[h]], merges[i])) { dup = 1; break; }
                h = (h + 1) & (t->mcap - 1);
            }
            if (!dup) t->mtab[h] = (int)i;
        }
        /* جدول بايت <-> حرف يونيكود بتاع GPT-2 */
        for (int i = 0; i < 512; i++) t->u2b[i] = -1;
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            int cp = printable ? b : 256 + extra++;
            if (cp < 0x80) { t->b2u[b][0] = (char)cp; t->b2u[b][1] = 0; }
            else { t->b2u[b][0] = (char)(0xC0 | (cp >> 6)); t->b2u[b][1] = (char)(0x80 | (cp & 0x3F)); t->b2u[b][2] = 0; }
            t->u2b[cp] = b;
        }
    }
    uint64_t u;
    if (!sk_store_meta_u64(st, "tokenizer.ggml.bos_token_id", &u) && u < (uint64_t)n) t->bos = (int)u;
    if (!sk_store_meta_u64(st, "tokenizer.ggml.eos_token_id", &u) && u < (uint64_t)n) t->eos = (int)u;
    if (!sk_store_meta_u64(st, "tokenizer.ggml.unknown_token_id", &u) && u < (uint64_t)n) t->unk = (int)u;
    if (!sk_store_meta_u64(st, "tokenizer.ggml.add_space_prefix", &u)) t->add_space_prefix = u != 0;
    if (!sk_store_meta_u64(st, "tokenizer.ggml.add_bos_token", &u)) t->add_bos = u != 0;
    /* special tokens (control / user-defined / unknown) */
    t->spec = (int *)malloc(sizeof(int) * (size_t)t->n);
    if (!t->spec) { sk_tok_free(t); return NULL; }
    for (int i = 0; i < t->n; i++) {
        int ty_i = t->type[i];
        if ((ty_i == TT_CONTROL || ty_i == TT_USER || ty_i == TT_UNKNOWN) && toks[i][0]) t->spec[t->n_spec++] = i;
    }
    /* ترتيب ثابت: الأطول أولاً، ولو تساوى فالـ id الأصغر */
    for (int i = 1; i < t->n_spec; i++) {
        int x = t->spec[i]; size_t xl = strlen(toks[x]); int j = i - 1;
        while (j >= 0 && (strlen(toks[t->spec[j]]) < xl)) { t->spec[j + 1] = t->spec[j]; j--; }
        t->spec[j + 1] = x;
    }
    return t;
}

void sk_tok_free(sk_tok *t) { if (t) { free(t->type); free(t->htab); free(t->mtab); free(t->spec); free(t); } }
int sk_tok_n_vocab(const sk_tok *t) { return t->n; }
int sk_tok_bos(const sk_tok *t) { return t->bos; }
int sk_tok_eos(const sk_tok *t) { return t->eos; }
int sk_tok_is_eog(const sk_tok *t, int id) {
    return id >= 0 && id < t->n && (id == t->eos || is_eog_text(t->piece[id]));
}
int sk_tok_add_bos(const sk_tok *t) { return t->add_bos; }

typedef struct { int prev, next; size_t off, len; int dead; } sym_t;
typedef struct { float score; int left, right; size_t size; } bg_t;

/* heap أقصى: score أعلى أولاً، ولو تساوى فالأقرب لليسار */
static int bg_better(const bg_t *a, const bg_t *b) {
    return a->score > b->score || (a->score == b->score && a->left < b->left);
}
static int heap_push(bg_t **h, size_t *n, size_t *cap, bg_t v) {
    if (*n == *cap) {
        size_t nc = *cap ? *cap * 2 : 64;
        bg_t *nh = (bg_t *)realloc(*h, nc * sizeof(bg_t));
        if (!nh) return -1;
        *h = nh; *cap = nc;
    }
    size_t i = (*n)++;
    (*h)[i] = v;
    while (i > 0) { size_t p = (i - 1) / 2; if (!bg_better(&(*h)[i], &(*h)[p])) break; bg_t x = (*h)[i]; (*h)[i] = (*h)[p]; (*h)[p] = x; i = p; }
    return 0;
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

static int try_bigram(const sk_tok *t, const char *buf, sym_t *s, int l, int r, bg_t **h, size_t *hn, size_t *hc) {
    if (l < 0 || r < 0) return 0;
    float score;
    if (t->kind == KIND_SPM) {
        int id = lookup(t, buf + s[l].off, s[l].len + s[r].len);
        if (id < 0) return 0;
        score = t->score[id];
    } else {
        int rk = merge_rank(t, buf + s[l].off, s[l].len, buf + s[r].off, s[r].len);
        if (rk < 0) return 0;
        score = -(float)rk;
    }
    bg_t b = { score, l, r, s[l].len + s[r].len };
    return heap_push(h, hn, hc, b);
}

static size_t utf8_len(unsigned char c) {
    return c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
}

/* دمج رموز buf[0..bl) (كل رمز حرف UTF-8) لحد ما مفيش دمج ممكن، وبعدين emit.
 * unk_bytes: لو الرمز مش في الـ vocab (SPM: بايتات <0xNN> ؛ BPE: كل حرف لوحده). */
typedef struct { int *out; int n, cap; } outbuf;
static int emit(outbuf *o, int id) { if (o->n >= o->cap) return -1; o->out[o->n++] = id; return 0; }

static int bpe_run(const sk_tok *t, const char *buf, size_t bl, outbuf *o) {
    if (bl == 0) return 0;
    sym_t *s = (sym_t *)malloc((bl + 1) * sizeof(sym_t));
    if (!s) return -1;
    int ns = 0, rc = 0;
    for (size_t i = 0; i < bl; ) {
        size_t l = utf8_len((unsigned char)buf[i]);
        if (i + l > bl) l = bl - i;
        s[ns].off = i; s[ns].len = l; s[ns].dead = 0;
        s[ns].prev = ns - 1; s[ns].next = -1;
        if (ns > 0) s[ns - 1].next = ns;
        ns++; i += l;
    }
    bg_t *heap = NULL; size_t hn = 0, hc = 0;
    for (int i = 1; i < ns; i++) if (try_bigram(t, buf, s, i - 1, i, &heap, &hn, &hc)) { rc = -1; goto done; }
    while (hn) {
        bg_t b = heap_pop(heap, &hn);
        if (s[b.left].dead || s[b.right].dead || s[b.left].len + s[b.right].len != b.size) continue;
        s[b.left].len += s[b.right].len;
        s[b.right].dead = 1;
        s[b.left].next = s[b.right].next;
        if (s[b.right].next >= 0) s[s[b.right].next].prev = b.left;
        if (try_bigram(t, buf, s, s[b.left].prev, b.left, &heap, &hn, &hc) ||
            try_bigram(t, buf, s, b.left, s[b.left].next, &heap, &hn, &hc)) { rc = -1; goto done; }
    }
    for (int i = 0; i >= 0; i = s[i].next) {
        int id = lookup(t, buf + s[i].off, s[i].len);
        if (id >= 0) { if (emit(o, id)) { rc = -1; goto done; } }
        else if (t->kind == KIND_SPM) {
            for (size_t k = 0; k < s[i].len; k++) {
                int b = t->byte_id[(unsigned char)buf[s[i].off + k]];
                if (b >= 0) { if (emit(o, b)) { rc = -1; goto done; } }
                else if (t->unk >= 0) { if (emit(o, t->unk)) { rc = -1; goto done; } }
            }
        } else {                                  /* BPE: حرف بحرف */
            for (size_t k = 0; k < s[i].len; ) {
                size_t l = utf8_len((unsigned char)buf[s[i].off + k]);
                if (k + l > s[i].len) l = s[i].len - k;
                int cid = lookup(t, buf + s[i].off + k, l);
                if (cid >= 0) { if (emit(o, cid)) { rc = -1; goto done; } }
                else if (t->unk >= 0) { if (emit(o, t->unk)) { rc = -1; goto done; } }
                k += l;
            }
        }
        if (s[i].next < 0) break;
    }
done:
    free(heap); free(s);
    return rc;
}

/* ---------- pre-tokenizer (gpt-2 / llama3 / qwen2) ---------- */
static int in_ranges(const uint32_t (*r)[2], int n, uint32_t c) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (c < r[mid][0]) hi = mid - 1; else if (c > r[mid][1]) lo = mid + 1; else return 1;
    }
    return 0;
}
#define IS_L(c) ((c) < 0x80 ? (((c) | 32) >= 'a' && ((c) | 32) <= 'z') : in_ranges(sk_uni_letter, SK_UNI_LETTER_N, (c)))
#define IS_N(c) ((c) < 0x80 ? ((c) >= '0' && (c) <= '9') : in_ranges(sk_uni_number, SK_UNI_NUMBER_N, (c)))
static int is_ws(uint32_t c) {      /* Unicode White_Space */
    return (c >= 9 && c <= 13) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
#define IS_NL(c) ((c) == '\n' || (c) == '\r')
#define IS_OTHER(c) (!is_ws(c) && !IS_L(c) && !IS_N(c))     /* [^\s\p{L}\p{N}] */

static uint32_t low(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c | 32 : c; }

/* 's 't 're 've 'm 'll 'd  (ci: بدون حساسية لحالة الأحرف) */
static size_t m_contraction(const uint32_t *cp, size_t n, size_t i, int ci) {
    if (cp[i] != '\'' || i + 1 >= n) return 0;
    uint32_t a = ci ? low(cp[i + 1]) : cp[i + 1];
    uint32_t b = i + 2 < n ? (ci ? low(cp[i + 2]) : cp[i + 2]) : 0;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    return 0;
}

/* ` ?X+` بالـ X اللي بيحددها which: 0=L 1=N 2=other */
static int is_cls(uint32_t c, int which) { return which == 0 ? IS_L(c) : which == 1 ? IS_N(c) : IS_OTHER(c); }
static size_t m_space_run(const uint32_t *cp, size_t n, size_t i, int which) {
    size_t j = i;
    if (cp[j] == ' ' && j + 1 < n && is_cls(cp[j + 1], which)) j++;
    if (!is_cls(cp[j], which)) return 0;
    while (j < n && is_cls(cp[j], which)) j++;
    return j - i;
}

/* \s+(?!\S) ثم \s+ */
static size_t m_ws(const uint32_t *cp, size_t n, size_t i) {
    size_t j = i;
    while (j < n && is_ws(cp[j])) j++;
    if (j == i) return 0;
    size_t run = j - i;
    if (j == n) return run;           /* لحد آخر النص */
    return run >= 2 ? run - 1 : run;  /* آخر مسافة بتتساب للـ token اللي بعدها */
}

static size_t pre_match(const sk_tok *t, const uint32_t *cp, size_t n, size_t i) {
    size_t m;
    if (t->pre == PRE_GPT2) {
        if ((m = m_contraction(cp, n, i, 0))) return m;
        if ((m = m_space_run(cp, n, i, 0))) return m;
        if ((m = m_space_run(cp, n, i, 1))) return m;
        if ((m = m_space_run(cp, n, i, 2))) return m;
        return m_ws(cp, n, i);
    }
    if ((m = m_contraction(cp, n, i, 1))) return m;
    /* [^\r\n\p{L}\p{N}]?\p{L}+ */
    {
        size_t j = i;
        if (!IS_NL(cp[j]) && !IS_L(cp[j]) && !IS_N(cp[j]) && j + 1 < n && IS_L(cp[j + 1])) j++;
        if (IS_L(cp[j])) { while (j < n && IS_L(cp[j])) j++; return j - i; }
    }
    /* \p{N}{1,3} (llama3) أو \p{N} (qwen2) */
    if (IS_N(cp[i])) {
        size_t lim = t->pre == PRE_LLAMA3 ? 3 : 1, j = i;
        while (j < n && j - i < lim && IS_N(cp[j])) j++;
        return j - i;
    }
    /* ` ?[^\s\p{L}\p{N}]+[\r\n]*` */
    if ((m = m_space_run(cp, n, i, 2))) {
        size_t j = i + m;
        while (j < n && IS_NL(cp[j])) j++;
        return j - i;
    }
    /* \s*[\r\n]+ : لحد آخر سطر جديد في سلسلة المسافات */
    {
        size_t j = i, last = 0; int found = 0;
        while (j < n && is_ws(cp[j])) { if (IS_NL(cp[j])) { last = j; found = 1; } j++; }
        if (found) return last + 1 - i;
    }
    return m_ws(cp, n, i);
}


/* ---------- deepseek-v3: 3 regex بتتطبّق بالتتابع، كل واحد بيقسّم كل الأجزاء الحالية (زي llama.cpp / HF Split isolated) ---------- */
#define IS_P(c) in_ranges(sk_uni_punct, SK_UNI_PUNCT_N, (c))
#define IS_S(c) in_ranges(sk_uni_symbol, SK_UNI_SYMBOL_N, (c))
#define IS_M(c) in_ranges(sk_uni_mark, SK_UNI_MARK_N, (c))
static int is_ascii_punct_set(uint32_t c) { return c < 0x80 && c && strchr("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", (int)c) != NULL; }

static size_t dsv3_match(int stage, const uint32_t *cp, size_t a, size_t b, size_t i) {
    (void)a;
    if (stage == 0) {                                   /* \p{N}{1,3} */
        size_t j = i;
        while (j < b && j - i < 3 && IS_N(cp[j])) j++;
        return j - i;
    }
    if (stage == 1) {                                   /* [一-龥぀-ゟ゠-ヿ]+ */
        size_t j = i;
        while (j < b && ((cp[j] >= 0x4E00 && cp[j] <= 0x9FA5) || (cp[j] >= 0x3040 && cp[j] <= 0x309F) || (cp[j] >= 0x30A0 && cp[j] <= 0x30FF))) j++;
        return j - i;
    }
    size_t j, m;
    /* [!"#$...~][A-Za-z]+ */
    if (is_ascii_punct_set(cp[i]) && i + 1 < b && cp[i + 1] < 0x80 && IS_L(cp[i + 1])) {
        j = i + 1;
        while (j < b && cp[j] < 0x80 && IS_L(cp[j])) j++;
        return j - i;
    }
    /* [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ */
    if (!IS_NL(cp[i]) && !IS_L(cp[i]) && !IS_P(cp[i]) && !IS_S(cp[i]) && i + 1 < b && (IS_L(cp[i + 1]) || IS_M(cp[i + 1]))) {
        j = i + 1;
        while (j < b && (IS_L(cp[j]) || IS_M(cp[j]))) j++;
        return j - i;
    }
    if (IS_L(cp[i]) || IS_M(cp[i])) {
        j = i;
        while (j < b && (IS_L(cp[j]) || IS_M(cp[j]))) j++;
        return j - i;
    }
    /* ` ?[\p{P}\p{S}]+[\r\n]*` */
    j = i;
    if (cp[j] == ' ' && j + 1 < b && (IS_P(cp[j + 1]) || IS_S(cp[j + 1]))) j++;
    if (IS_P(cp[j]) || IS_S(cp[j])) {
        while (j < b && (IS_P(cp[j]) || IS_S(cp[j]))) j++;
        while (j < b && IS_NL(cp[j])) j++;
        return j - i;
    }
    /* \s*[\r\n]+ */
    {
        size_t k = i, last = 0; int found = 0;
        while (k < b && is_ws(cp[k])) { if (IS_NL(cp[k])) { last = k; found = 1; } k++; }
        if (found) return last + 1 - i;
    }
    /* \s+(?!\S) ثم \s+ */
    j = i;
    while (j < b && is_ws(cp[j])) j++;
    if (j == i) return 0;
    m = j - i;
    if (j == b) return m;
    return m >= 2 ? m - 1 : m;
}

/* ---------- deepseek-llm / deepseek-coder: نفس فكرة التتابع بس بمراحل تانية (زي llama.cpp) ---------- */
static const uint32_t dsllm_letter[][2] = {
    {0x41,0x5A},
    {0x61,0x7A},
    {0xB5,0xB5},
    {0xC0,0xD6},
    {0xD8,0xF6},
    {0xF8,0x1BA},
    {0x1BC,0x1BF},
    {0x1C4,0x293},
    {0x295,0x2AF},
    {0x370,0x373},
    {0x376,0x376},
    {0x377,0x377},
    {0x37B,0x37D},
    {0x37F,0x37F},
    {0x386,0x386},
    {0x388,0x38A},
    {0x38C,0x38C},
    {0x38E,0x3A1},
    {0x3A3,0x3F5},
    {0x3F7,0x481},
    {0x48A,0x52F},
    {0x531,0x556},
    {0x10A0,0x10C5},
    {0x13A0,0x13F5},
    {0x13F8,0x13FD},
    {0x1C90,0x1CBA},
    {0x1CBD,0x1CBF},
    {0x1D00,0x1D2B},
    {0x1D6B,0x1D77},
    {0x1D79,0x1D9A},
    {0x1E00,0x1F15},
    {0x1F18,0x1F1D},
    {0x1F20,0x1F45},
    {0x1F48,0x1F4D},
    {0x1F50,0x1F57},
    {0x1F59,0x1F59},
    {0x1F5B,0x1F5B},
    {0x1F5D,0x1F5D},
    {0x1F5F,0x1F7D},
    {0x1F80,0x1FB4},
    {0x1FB6,0x1FBC},
    {0x1FBE,0x1FBE},
    {0x1FC2,0x1FC4},
    {0x1FC6,0x1FCC},
    {0x1FD0,0x1FD3},
    {0x1FD6,0x1FDB},
    {0x1FE0,0x1FEC},
    {0x1FF2,0x1FF4},
    {0x1FF6,0x1FFC},
    {0x2102,0x2102},
    {0x2107,0x2107},
    {0x210A,0x2113},
    {0x2115,0x2115},
    {0x2119,0x211D},
    {0x2124,0x2124},
    {0x2126,0x2126},
    {0x2128,0x2128},
    {0x212A,0x212D},
    {0x212F,0x2134},
    {0x2139,0x2139},
    {0x213C,0x213F},
    {0x2145,0x2149},
    {0x214E,0x214E},
    {0x2183,0x2183},
    {0x2184,0x2184},
    {0x2C00,0x2C7B},
    {0x2C7E,0x2CE4},
    {0x2CEB,0x2CEE},
    {0x2CF2,0x2CF2},
    {0x2CF3,0x2CF3},
    {0xA640,0xA66D},
    {0xA680,0xA69B},
    {0xA722,0xA76F},
    {0xA771,0xA787},
    {0xA78B,0xA78E},
    {0xAB70,0xABBF},
    {0xFB00,0xFB06},
    {0xFB13,0xFB17},
    {0xFF21,0xFF3A},
    {0xFF41,0xFF5A},
    {0x10400,0x1044F},
    {0x104B0,0x104D3},
    {0x104D8,0x104FB},
    {0x10C80,0x10CB2},
    {0x10CC0,0x10CF2},
    {0x118A0,0x118DF},
    {0x1E900,0x1E943}
};
#define DSLLM_LETTER_N (sizeof dsllm_letter / sizeof dsllm_letter[0])

static int is_cjk_ds(uint32_t c) { return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x0800 && c < 0x4E00) || (c >= 0xAC00 && c <= 0xD7FF); }
static int is_dsllm_punct(uint32_t c) {      /* [!-/:-~！-／：-～‘-‟　-。] */
    return (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x7E) || (c >= 0xFF01 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF5E) ||
           (c >= 0x2018 && c <= 0x201F) || (c >= 0x3000 && c <= 0x3002);
}
static int is_dsllm_letter(uint32_t c) { return in_ranges(dsllm_letter, (int)DSLLM_LETTER_N, c); }
static int ds_cls(int pre, int stage, uint32_t c) {
    if (pre == PRE_DSLLM) return stage == 1 ? is_dsllm_letter(c) : stage == 2 ? is_dsllm_punct(c) : stage == 4 ? is_cjk_ds(c) : stage == 5 ? IS_N(c) : 0;
    return stage == 1 ? IS_L(c) : stage == 2 ? IS_P(c) : stage == 3 ? is_cjk_ds(c) : 0;
}
/* ts = بداية الـ whitespace اللي في آخر الجزء (لمرحلة \s+$ في deepseek-llm) */
static size_t dsx_match(int pre, int stage, const uint32_t *cp, size_t b, size_t i, size_t ts) {
    int llm = pre == PRE_DSLLM;
    if (stage == 0) return IS_NL(cp[i]) ? 1 : 0;                       /* [\r\n] */
    if (llm && stage == 3) return (i >= ts && ts < b) ? b - i : 0;      /* \s+$ */
    if ((llm && (stage == 1 || stage == 2)) || (!llm && (stage == 1 || stage == 2))) {   /* \s?[class]+ */
        size_t j = i;
        /* llama.cpp مابيلزقش المسافة قبل U+3000 في deepseek-llm (متأكد بالمقارنة المباشرة) */
        if (is_ws(cp[j]) && j + 1 < b && ds_cls(pre, stage, cp[j + 1]) && !(llm && cp[j + 1] == 0x3000)) j++;
        if (j >= b || !ds_cls(pre, stage, cp[j])) return 0;
        while (j < b && ds_cls(pre, stage, cp[j])) j++;
        return j - i;
    }
    if (!llm && stage == 4) return IS_N(cp[i]) ? 1 : 0;                 /* \p{N} */
    {                                                                   /* [CJK]+ أو \p{N}+ */
        size_t j = i;
        while (j < b && ds_cls(pre, stage, cp[j])) j++;
        return j - i;
    }
}

/* بيملا seg[] بحدود الأجزاء (بداية كل جزء + n في الآخر) ويرجّع عددها */
static size_t dsv3_split(int pre, const uint32_t *cp, size_t n, size_t *seg) {
    int nst = pre == PRE_DSV3 ? 3 : pre == PRE_DSLLM ? 6 : 5;
    size_t *cur = seg, cnt = 1;
    size_t *tmp = (size_t *)malloc((2 * n + 4) * sizeof(size_t));
    if (!tmp) return 0;
    cur[0] = 0; cur[1] = n;
    for (int stage = 0; stage < nst; stage++) {
        size_t nn = 0;
        for (size_t s = 0; s < cnt; s++) {
            size_t a = cur[s], b = cur[s + 1], i = a, gap = a, ts = b;
            if (pre != PRE_DSV3) while (ts > a && is_ws(cp[ts - 1])) ts--;
            while (i < b) {
                size_t m = pre == PRE_DSV3 ? dsv3_match(stage, cp, a, b, i) : dsx_match(pre, stage, cp, b, i, ts);
                if (m > 0) {
                    if (gap < i) tmp[nn++] = gap;
                    tmp[nn++] = i;
                    i += m; gap = i;
                } else i++;
            }
            if (gap < b) tmp[nn++] = gap;
        }
        tmp[nn] = n;
        memcpy(cur, tmp, (nn + 1) * sizeof(size_t));
        cnt = nn;
    }
    free(tmp);
    return cnt;
}

/* ---------- تحويل النص ---------- */
static int encode_spm_raw(const sk_tok *t, const char *text, size_t tl, int prefix, outbuf *o) {
    if (tl == 0) return 0;
    char *buf = (char *)malloc(tl * 3 + 8);
    if (!buf) return -1;
    size_t bl = 0;
    if (prefix && t->add_space_prefix) { memcpy(buf + bl, "\xE2\x96\x81", 3); bl += 3; }
    for (size_t i = 0; i < tl; i++) {
        if (text[i] == ' ') { memcpy(buf + bl, "\xE2\x96\x81", 3); bl += 3; }
        else buf[bl++] = text[i];
    }
    int rc = bpe_run(t, buf, bl, o);
    free(buf);
    return rc;
}

static int encode_bpe_raw(const sk_tok *t, const char *text, size_t tl, outbuf *o) {
    if (tl == 0) return 0;
    uint32_t *cp = (uint32_t *)malloc((tl + 1) * sizeof(uint32_t));
    size_t *off = (size_t *)malloc((tl + 2) * sizeof(size_t));
    char *mb = (char *)malloc(tl * 2 + 4);
    if (!cp || !off || !mb) { free(cp); free(off); free(mb); return -1; }
    size_t n = 0;
    for (size_t i = 0; i < tl; ) {
        unsigned char c = (unsigned char)text[i];
        size_t l = utf8_len(c);
        uint32_t v = 0xFFFFFFFFu;              /* بايت غير صالح: "other" */
        if (l > 1 && i + l <= tl) {
            int ok = 1;
            v = l == 2 ? c & 0x1F : l == 3 ? c & 0x0F : c & 0x07;
            for (size_t k = 1; k < l; k++) {
                unsigned char cc = (unsigned char)text[i + k];
                if ((cc & 0xC0) != 0x80) { ok = 0; break; }
                v = (v << 6) | (cc & 0x3F);
            }
            if (!ok) { l = 1; v = 0xFFFFFFFFu; }
        } else if (l > 1) l = 1;
        else if (c < 0x80) v = c;
        off[n] = i; cp[n] = v; n++; i += l;
    }
    off[n] = tl;
    int rc = 0;
    size_t *seg = NULL, sn = 0, si = 0;
    if (t->pre >= PRE_DSV3) {
        seg = (size_t *)malloc((2 * n + 4) * sizeof(size_t));
        if (!seg || !(sn = dsv3_split(t->pre, cp, n, seg))) { free(seg); free(cp); free(off); free(mb); return -1; }
    }
    for (size_t i = 0; i < n && !rc; ) {
        size_t m = seg ? seg[si + 1] - seg[si] : pre_match(t, cp, n, i);
        if (seg) si++;
        if (m == 0) m = 1;                      /* أمان: لازم نتقدم */
        size_t b0 = off[i], b1 = off[i + m], ml = 0;
        for (size_t k = b0; k < b1; k++) { const char *u = t->b2u[(unsigned char)text[k]]; mb[ml++] = u[0]; if (u[1]) mb[ml++] = u[1]; }
        int whole = t->ignore_merges ? lookup(t, mb, ml) : -1;
        if (whole >= 0) rc = emit(o, whole);
        else rc = bpe_run(t, mb, ml, o);
        i += m;
    }
    free(cp); free(off); free(mb); free(seg);
    return rc;
}

typedef struct { int is_tok; int tok; size_t off, len; } frag_t;

int sk_tok_encode_ex(const sk_tok *t, const char *text, int add_bos, int parse_special, int *out, int cap) {
    size_t tl = strlen(text);
    outbuf o = { out, 0, cap };
    size_t fcap = 8, fn = 1;
    frag_t *f = (frag_t *)malloc(fcap * sizeof(frag_t));
    if (!f) return -1;
    f[0] = (frag_t){ 0, 0, 0, tl };
    /* تقسيم على الـ special tokens بالترتيب (الأطول أولاً) */
    for (int si = 0; si < t->n_spec; si++) {
        int id = t->spec[si];
        int ty = t->type[id];
        if (!parse_special && (ty == TT_CONTROL || ty == TT_UNKNOWN)) continue;
        const char *sp = t->piece[id]; size_t sl = strlen(sp);
        if (sl > tl) continue;
        for (size_t k = 0; k < fn; k++) {
            while (!f[k].is_tok && f[k].len >= sl) {
                const char *base = text + f[k].off, *hit = NULL;
                size_t span = f[k].len;
                for (size_t p = 0; p + sl <= span; p++) if (base[p] == sp[0] && !memcmp(base + p, sp, sl)) { hit = base + p; break; }
                if (!hit) break;
                size_t left = (size_t)(hit - base), right = span - left - sl;
                if (fn + 2 > fcap) {
                    fcap *= 2;
                    frag_t *nf = (frag_t *)realloc(f, fcap * sizeof(frag_t));
                    if (!nf) { free(f); return -1; }
                    f = nf;
                }
                /* [k] = left, [k+1] = token, [k+2] = right */
                memmove(f + k + 3, f + k + 1, (fn - k - 1) * sizeof(frag_t));
                frag_t base_f = f[k];
                f[k] = (frag_t){ 0, 0, base_f.off, left };
                f[k + 1] = (frag_t){ 1, id, 0, 0 };
                f[k + 2] = (frag_t){ 0, 0, base_f.off + left + sl, right };
                fn += 2;
                k += 2;                       /* كمّل على الجزء اللي على اليمين */
            }
        }
    }
    int rc = 0;
    if (add_bos && t->bos >= 0 && emit(&o, t->bos)) rc = -1;
    int prev_special = 1;                       /* SPM: مسافة وهمية في أول النص وبعد كل special */
    for (size_t k = 0; k < fn && !rc; k++) {
        if (f[k].is_tok) { if (emit(&o, f[k].tok)) rc = -1; prev_special = 1; continue; }
        if (f[k].len == 0) continue;
        if (t->kind == KIND_SPM) rc = encode_spm_raw(t, text + f[k].off, f[k].len, prev_special, &o);
        else rc = encode_bpe_raw(t, text + f[k].off, f[k].len, &o);
        prev_special = 0;
    }
    free(f);
    return rc ? -1 : o.n;
}

int sk_tok_encode(const sk_tok *t, const char *text, int add_bos, int *out, int cap) {
    return sk_tok_encode_ex(t, text, add_bos, 0, out, cap);
}

int sk_tok_piece(const sk_tok *t, int id, char *buf, size_t cap) {
    size_t n = 0;
    if (id < 0 || id >= t->n || !cap) { if (cap) buf[0] = 0; return 0; }
    int ty = t->type[id];
    const char *p = t->piece[id];
    if (ty == TT_USER) {
        for (size_t i = 0; p[i]; i++) { if (n + 1 < cap) buf[n] = p[i]; n++; }
    } else if (ty == TT_BYTE) {
        unsigned v;
        if (strlen(p) == 6 && sscanf(p + 3, "%2x", &v) == 1) { if (cap > 1) buf[n] = (char)v; n = 1; }
    } else if (ty == TT_NORMAL && t->kind == KIND_SPM) {
        for (size_t i = 0; p[i]; ) {
            if (!strncmp(p + i, "\xE2\x96\x81", 3)) { if (n + 1 < cap) buf[n] = ' '; n++; i += 3; }
            else { if (n + 1 < cap) buf[n] = p[i]; n++; i++; }
        }
    } else if (ty == TT_NORMAL) {                       /* BPE: حرف GPT-2 -> بايت */
        for (size_t i = 0; p[i]; ) {
            unsigned char c = (unsigned char)p[i];
            size_t l = utf8_len(c);
            uint32_t v = c;
            if (l == 2 && p[i + 1]) v = ((c & 0x1F) << 6) | ((unsigned char)p[i + 1] & 0x3F);
            else if (l != 1) v = 0xFFFFFFFFu;
            int b = v < 512 ? t->u2b[v] : -1;
            if (b >= 0) { if (n + 1 < cap) buf[n] = (char)b; n++; i += l; }
            else {                                       /* حرف مش من الجدول: انسخه زي ما هو */
                for (size_t k = 0; k < l && p[i + k]; k++) { if (n + 1 < cap) buf[n] = p[i + k]; n++; }
                i += l;
            }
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
    if (t->kind == KIND_SPM && t->add_space_prefix && len > 0 && buf[0] == ' ') { memmove(buf, buf + 1, len); len--; buf[len] = 0; o--; }
    return (int)o;
}

/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#include "store.h"
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* طريقة قراءة الـ tensor من الملف:
 * F32      : قراءة مباشرة
 * F16/BF16 : تحويل لـ f32 وقت التحميل
 * RAW      : بايتات مكمّمة (أو f16/bf16 لمصفوفات) بتفضل كما هي ويفكها الـ backend وقت الحساب */
enum { FD_BAD = -1, FD_F32 = 0, FD_F16 = 1, FD_BF16 = 2, FD_RAW = 3 };

typedef struct {
    char     name[SK_NAME_MAX];
    int      fdt, ndim;
    int64_t  shape[4];
    uint64_t off, nbytes;
    int64_t  numel;
    sk_dtype dt;             /* نوع البيانات في الرامات */
    uint64_t mem;            /* حجمها في الرامات بالبايت */
    void    *data;
    int      tier;
    uint64_t last_use;
    uint32_t hits;
} sk_entry;

struct sk_store {
    char err[160];
    int fd;
    uint64_t base;
    sk_entry *e;
    int n, cap;
    int *idx; uint32_t idx_cap;      /* hash index: FNV-1a + open addressing */
    sk_gguf *g;
    sk_store_cfg cfg;
    uint64_t tick;
    size_t ram_used, vram_used;
    sk_store_stats st;
};

/* ---------- JSON header scanner (مخصوص لـ safetensors) ---------- */
static const char *ws(const char *p, const char *e) {
    while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) p++;
    return p;
}

static const char *parse_str(const char *p, const char *e, char *out, size_t cap) {
    p = ws(p, e);
    if (p >= e || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < e && *p != '"') {
        if (*p == '\\') { p++; if (p >= e) return NULL; }
        if (n + 1 < cap) out[n++] = *p;
        p++;
    }
    if (p >= e) return NULL;
    out[n] = 0;
    return p + 1;
}

static const char *parse_int(const char *p, const char *e, int64_t *v) {
    p = ws(p, e);
    int neg = 0;
    if (p < e && *p == '-') { neg = 1; p++; }
    if (p >= e || *p < '0' || *p > '9') return NULL;
    int64_t x = 0;
    while (p < e && *p >= '0' && *p <= '9') { x = x * 10 + (*p - '0'); p++; }
    *v = neg ? -x : x;
    return p;
}

static const char *skip_value(const char *p, const char *e) {
    char t[1];
    p = ws(p, e);
    if (p >= e) return NULL;
    if (*p == '"') return parse_str(p, e, t, sizeof t);
    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (p < e) {
            if (*p == '"') { p = parse_str(p, e, t, sizeof t); if (!p) return NULL; continue; }
            if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') { depth--; if (depth == 0) return p + 1; }
            p++;
        }
        return NULL;
    }
    while (p < e && *p != ',' && *p != '}' && *p != ']') p++;
    return p;
}

static const char *parse_tensor(const char *p, const char *e, sk_entry *t) {
    char key[32], val[32];
    int got_dt = 0, got_off = 0;
    int64_t o0 = 0, o1 = 0;
    p = ws(p, e);
    if (p >= e || *p != '{') return NULL;
    p++;
    for (;;) {
        p = ws(p, e);
        if (p >= e) return NULL;
        if (*p == '}') { p++; break; }
        if (*p == ',') { p++; continue; }
        p = parse_str(p, e, key, sizeof key);
        if (!p) return NULL;
        p = ws(p, e);
        if (p >= e || *p != ':') return NULL;
        p++;
        if (!strcmp(key, "dtype")) {
            p = parse_str(p, e, val, sizeof val);
            if (!p) return NULL;
            if (!strcmp(val, "F32")) t->fdt = FD_F32;
            else if (!strcmp(val, "F16")) t->fdt = FD_F16;
            else if (!strcmp(val, "BF16")) t->fdt = FD_BF16;
            else t->fdt = FD_BAD;
            got_dt = 1;
        } else if (!strcmp(key, "shape")) {
            p = ws(p, e);
            if (p >= e || *p != '[') return NULL;
            p++;
            t->ndim = 0;
            for (;;) {
                int64_t d;
                p = ws(p, e);
                if (p >= e) return NULL;
                if (*p == ']') { p++; break; }
                if (*p == ',') { p++; continue; }
                p = parse_int(p, e, &d);
                if (!p || t->ndim >= 4) return NULL;
                t->shape[t->ndim++] = d;
            }
        } else if (!strcmp(key, "data_offsets")) {
            p = ws(p, e);
            if (p >= e || *p != '[') return NULL;
            p++;
            p = parse_int(p, e, &o0); if (!p) return NULL;
            p = ws(p, e);
            if (p >= e || *p != ',') return NULL;
            p++;
            p = parse_int(p, e, &o1); if (!p) return NULL;
            p = ws(p, e);
            if (p >= e || *p != ']') return NULL;
            p++;
            got_off = 1;
        } else {
            p = skip_value(p, e);
            if (!p) return NULL;
        }
    }
    if (!got_dt || !got_off || o0 < 0 || o1 < o0) return NULL;
    t->off = (uint64_t)o0;
    t->nbytes = (uint64_t)(o1 - o0);
    t->numel = 1;
    for (int i = 0; i < t->ndim; i++) t->numel *= t->shape[i];
    if (t->fdt != FD_BAD) {
        uint64_t esz = (t->fdt == FD_F32) ? 4 : 2;
        if (t->numel < 0 || (uint64_t)t->numel * esz != t->nbytes) return NULL;
    }
    return p;
}

static int parse_header(sk_store *s, const char *h, size_t n) {
    const char *p = h, *e = h + n;
    char key[SK_NAME_MAX];
    p = ws(p, e);
    if (p >= e || *p != '{') return -1;
    p++;
    for (;;) {
        p = ws(p, e);
        if (p >= e) return -1;
        if (*p == '}') break;
        if (*p == ',') { p++; continue; }
        p = parse_str(p, e, key, sizeof key);
        if (!p) return -1;
        p = ws(p, e);
        if (p >= e || *p != ':') return -1;
        p++;
        if (!strcmp(key, "__metadata__")) {
            p = skip_value(p, e);
            if (!p) return -1;
            continue;
        }
        sk_entry t;
        memset(&t, 0, sizeof t);
        snprintf(t.name, sizeof t.name, "%s", key);
        p = parse_tensor(p, e, &t);
        if (!p) return -1;
        if (s->n == s->cap) {
            int nc = s->cap ? s->cap * 2 : 64;
            sk_entry *ne = (sk_entry *)realloc(s->e, (size_t)nc * sizeof *ne);
            if (!ne) return -1;
            s->e = ne; s->cap = nc;
        }
        t.dt = SK_DT_F32; t.mem = (uint64_t)t.numel * 4;
        s->e[s->n++] = t;
    }
    return 0;
}

/* ---------- قراءة ---------- */
static int read_full(int fd, void *buf, size_t n, uint64_t off) {
    char *p = (char *)buf;
    while (n) {
        ssize_t r = pread(fd, p, n, (off_t)off);
        if (r <= 0) return -1;
        p += r; n -= (size_t)r; off += (uint64_t)r;
    }
    return 0;
}

static size_t entry_bytes(const sk_entry *e) { return (size_t)e->mem; }

static void emit(sk_store *s, sk_ev_kind k, const sk_entry *e) {
    if (!s->cfg.trace) return;
    sk_event ev; ev.kind = k; ev.name = e->name; ev.nbytes = entry_bytes(e);
    s->cfg.trace(&ev, s->cfg.trace_user);
}

static int load_entry(sk_store *s, sk_entry *e) {
    size_t nb = entry_bytes(e);
    void *outv = malloc(nb ? nb : 1);
    float *out = (float *)outv;
    if (!out) return -1;
    uint64_t off = s->base + e->off;
    if (e->fdt == FD_F32 || e->fdt == FD_RAW) {  /* نفترض little-endian (x86 / ARM) */
        if (read_full(s->fd, out, (size_t)e->nbytes, off)) { free(out); return -1; }
    } else {
        unsigned char *raw = (unsigned char *)malloc(e->nbytes ? (size_t)e->nbytes : 1);
        if (!raw) { free(out); return -1; }
        if (read_full(s->fd, raw, (size_t)e->nbytes, off)) { free(raw); free(out); return -1; }
        for (int64_t i = 0; i < e->numel; i++) {
            uint16_t h = (uint16_t)(raw[2 * i] | (raw[2 * i + 1] << 8));
            out[i] = (e->fdt == FD_F16) ? sk_f16_to_f32(h) : sk_bf16_to_f32(h);
        }
        free(raw);
    }
    e->data = out;
    s->st.bytes_read += e->nbytes;
    return 0;
}

static void evict_to_budget(sk_store *s, const sk_entry *keep) {
    while (s->ram_used > s->cfg.ram_budget) {
        sk_entry *v = NULL;
        for (int i = 0; i < s->n; i++) {
            sk_entry *c = &s->e[i];
            if (c == keep || c->tier != SK_TIER_RAM) continue;
            if (!v || c->last_use < v->last_use) v = c;
        }
        if (!v) break;
        free(v->data); v->data = NULL;
        s->ram_used -= entry_bytes(v);
        v->tier = SK_TIER_DISK; v->hits = 0;
        s->st.evictions++;
        emit(s, SK_EV_EVICT, v);
    }
}

static void maybe_promote(sk_store *s, sk_entry *e) {
    size_t b = entry_bytes(e);
    if (s->cfg.promote_after <= 0 || e->tier != SK_TIER_RAM) return;
    if (e->hits < (uint32_t)s->cfg.promote_after) return;
    if (s->vram_used + b > s->cfg.vram_budget) return;
    if (s->cfg.backend && s->cfg.backend->upload) {
        sk_tensor t;
        memset(&t, 0, sizeof t);
        t.data = e->data; t.tier = SK_TIER_RAM; t.dtype = e->dt; t.nbytes = b;
        if (s->cfg.backend->upload(&t) != 0) return;
        /* TODO(GPU backends): upload هيرجّع device handle في t.data؛ ساعتها
         * الـ store لازم يمسك الاتنين (host + device) ويحدد مين اللي بيحرر. */
    }
    s->ram_used -= b; s->vram_used += b;
    e->tier = SK_TIER_VRAM;
    s->st.promotions++;
    emit(s, SK_EV_PROMOTE, e);
}

static uint32_t fnv1a(const char *k) {
    uint32_t h = 2166136261u;
    for (; *k; k++) { h ^= (unsigned char)*k; h *= 16777619u; }
    return h;
}

/* بيبني الفهرس بعد ما الـ entries كلها اتقرت. 0 = تمام، -1 = اسم مكرر أو ذاكرة */
static int build_index(sk_store *s) {
    uint32_t cap = 16;
    while (cap < (uint32_t)s->n * 2u) cap <<= 1;
    s->idx = (int *)malloc((size_t)cap * sizeof(int));
    if (!s->idx) return -1;
    for (uint32_t i = 0; i < cap; i++) s->idx[i] = -1;
    s->idx_cap = cap;
    for (int i = 0; i < s->n; i++) {
        uint32_t h = fnv1a(s->e[i].name) & (cap - 1);
        while (s->idx[h] >= 0) {
            if (!strcmp(s->e[s->idx[h]].name, s->e[i].name)) return -1;
            h = (h + 1) & (cap - 1);
        }
        s->idx[h] = i;
    }
    return 0;
}

static sk_entry *find_entry(sk_store *s, const char *name) {
    if (!s->idx || !name) return NULL;
    uint32_t h = fnv1a(name) & (s->idx_cap - 1);
    while (s->idx[h] >= 0) {
        sk_entry *e = &s->e[s->idx[h]];
        if (!strcmp(e->name, name)) return e;
        h = (h + 1) & (s->idx_cap - 1);
    }
    return NULL;
}

static int ggml_to_dt(int id, sk_dtype *o) {
    switch (id) {
    case 0: *o = SK_DT_F32; return 0;   case 1: *o = SK_DT_F16; return 0;
    case 2: *o = SK_DT_Q4_0; return 0;  case 3: *o = SK_DT_Q4_1; return 0;
    case 6: *o = SK_DT_Q5_0; return 0;  case 7: *o = SK_DT_Q5_1; return 0;
    case 8: *o = SK_DT_Q8_0; return 0;  case 12: *o = SK_DT_Q4_K; return 0;
    case 13: *o = SK_DT_Q5_K; return 0; case 14: *o = SK_DT_Q6_K; return 0;
    case 30: *o = SK_DT_BF16; return 0;
    }
    return -1;
}

/* بيحوّل جدول tensors بتاع GGUF لـ entries. أنواع مش مدعومة بتتعلّم FD_BAD
 * (الفتح بينجح، والـ get لهذا الـ tensor بس هو اللي بيفشل). */
static int entries_from_gguf(sk_store *s, uint64_t fsize) {
    const sk_gguf *g = s->g;
    s->e = (sk_entry *)calloc(g->n_t ? (size_t)g->n_t : 1, sizeof *s->e);
    if (!s->e) return -1;
    s->cap = (int)g->n_t;
    for (int64_t i = 0; i < g->n_t; i++) {
        const sk_gguf_tensor *gt = &g->t[i];
        sk_entry *e = &s->e[s->n++];
        snprintf(e->name, sizeof e->name, "%s", gt->name);
        e->ndim = gt->ndim;
        e->numel = 1;
        for (int d = 0; d < gt->ndim; d++) {          /* ggml: dims[0] = الأعمدة؛ إحنا rows x cols */
            e->shape[d] = gt->dims[gt->ndim - 1 - d];
            if (e->numel > ((int64_t)1 << 50) / gt->dims[d]) return -1;
            e->numel *= gt->dims[d];
        }
        e->off = gt->off;
        sk_dtype dt;
        if (ggml_to_dt(gt->ggml_type, &dt)) { e->fdt = FD_BAD; continue; }
        size_t rb = sk_row_bytes(dt, gt->dims[0]);
        if (!rb) return -1;                            /* الأعمدة مش مضاعف البلوك: الملف تالف */
        e->nbytes = (uint64_t)rb * (uint64_t)(e->numel / gt->dims[0]);
        if (g->data_off + e->off < g->data_off || g->data_off + e->off + e->nbytes > fsize) return -1;
        e->dt = dt; e->mem = e->nbytes; e->fdt = FD_RAW;
        if (dt == SK_DT_F32) e->fdt = FD_F32;
        else if ((dt == SK_DT_F16 || dt == SK_DT_BF16) && gt->ndim == 1) {
            /* نورمز وbiases: بتتستخدم كـ float مباشرة، فنحوّلها وقت التحميل */
            e->fdt = (dt == SK_DT_F16) ? FD_F16 : FD_BF16;
            e->dt = SK_DT_F32; e->mem = (uint64_t)e->numel * 4;
        }
    }
    return 0;
}

sk_store *sk_store_open_ex(const char *path, const sk_store_cfg *cfg, char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    unsigned char lb[8];
    uint64_t hl = 0;
    char *h = NULL;
    off_t fsz;
    if (!path || !cfg) return NULL;
    sk_store *s = (sk_store *)calloc(1, sizeof *s);
    if (!s) return NULL;
    s->cfg = *cfg;
    s->fd = open(path, O_RDONLY);
    if (s->fd < 0) { free(s); return NULL; }
    fsz = lseek(s->fd, 0, SEEK_END);
    if (fsz < 8 || read_full(s->fd, lb, 8, 0)) goto fail;
    if (!memcmp(lb, "GGUF", 4)) {
        s->g = (sk_gguf *)calloc(1, sizeof *s->g);
        if (!s->g || sk_gguf_load(s->fd, (uint64_t)fsz, s->g, s->err, sizeof s->err)) { free(s->g); s->g = NULL; goto fail; }
        s->base = s->g->data_off;
        if (entries_from_gguf(s, (uint64_t)fsz) || build_index(s)) goto fail;
        return s;
    }
    for (int i = 0; i < 8; i++) hl |= (uint64_t)lb[i] << (8 * i);
    if (hl == 0 || hl > (100u << 20) || 8 + hl > (uint64_t)fsz) goto fail;
    h = (char *)malloc((size_t)hl + 1);
    if (!h) goto fail;
    if (read_full(s->fd, h, (size_t)hl, 8)) { free(h); goto fail; }
    h[hl] = 0;
    if (parse_header(s, h, (size_t)hl)) { free(h); goto fail; }
    free(h);
    s->base = 8 + hl;
    for (int i = 0; i < s->n; i++)
        if (s->base + s->e[i].off + s->e[i].nbytes > (uint64_t)fsz) goto fail;
    if (build_index(s)) goto fail;
    return s;
fail:
    if (err && errcap) snprintf(err, errcap, "%s", s->err[0] ? s->err : "cannot open or parse file");
    sk_store_close(s);
    return NULL;
}

sk_store *sk_store_open(const char *path, const sk_store_cfg *cfg) { return sk_store_open_ex(path, cfg, NULL, 0); }

void sk_store_close(sk_store *s) {
    if (!s) return;
    for (int i = 0; i < s->n; i++) free(s->e[i].data);
    free(s->e); free(s->idx);
    if (s->g) { sk_gguf_free(s->g); free(s->g); }
    if (s->fd >= 0) close(s->fd);
    free(s);
}

int sk_store_get(sk_store *s, const char *name, sk_tensor *out) {
    sk_entry *e = find_entry(s, name);
    if (!e || e->fdt == FD_BAD || !out) return -1;
    s->tick++;
    if (e->tier == SK_TIER_VRAM) {
        s->st.hits_vram++; e->hits++; e->last_use = s->tick;
        emit(s, SK_EV_HIT_VRAM, e);
    } else if (e->tier == SK_TIER_RAM) {
        s->st.hits_ram++; e->hits++; e->last_use = s->tick;
        emit(s, SK_EV_HIT_RAM, e);
        maybe_promote(s, e);
    } else {
        if (load_entry(s, e)) return -1;
        e->tier = SK_TIER_RAM; e->hits = 1; e->last_use = s->tick;
        s->ram_used += entry_bytes(e);
        s->st.misses++;
        emit(s, SK_EV_MISS_DISK, e);
        evict_to_budget(s, e);
        maybe_promote(s, e);
    }
    if (s->ram_used > s->st.peak_ram) s->st.peak_ram = s->ram_used;
    if (s->vram_used > s->st.peak_vram) s->st.peak_vram = s->vram_used;
    memset(out, 0, sizeof *out);
    out->data = e->data; out->tier = (sk_tier)e->tier; out->dtype = e->dt;
    for (int i = 0; i < e->ndim && i < 4; i++) out->shape[i] = e->shape[i];
    out->nbytes = entry_bytes(e);
    return 0;
}

int sk_store_count(const sk_store *s) { return s->n; }

sk_store_stats sk_store_get_stats(const sk_store *s) {
    sk_store_stats r = s->st;
    r.ram_used = s->ram_used; r.vram_used = s->vram_used;
    return r;
}

/* ---------- metadata / استعلام عن tensors من غير تحميلها ---------- */
int sk_store_is_gguf(const sk_store *s) { return s && s->g != NULL; }

int sk_store_has(sk_store *s, const char *name) { return find_entry(s, name) != NULL; }

int sk_store_shape(sk_store *s, const char *name, int64_t shape[4], int *ndim) {
    sk_entry *e = find_entry(s, name);
    if (!e) return -1;
    for (int i = 0; i < 4; i++) shape[i] = i < e->ndim ? e->shape[i] : 0;
    if (ndim) *ndim = e->ndim;
    return 0;
}

const char *sk_store_name(const sk_store *s, int i) { return (i >= 0 && i < s->n) ? s->e[i].name : NULL; }

int sk_store_meta_has(const sk_store *s, const char *key) { return s->g && sk_gguf_find(s->g, key) != NULL; }

int sk_store_meta_u64(const sk_store *s, const char *key, uint64_t *v) {
    const sk_gguf_kv *k = s->g ? sk_gguf_find(s->g, key) : NULL;
    if (!k || k->type == GK_STR || k->type == GK_ARR || k->type == GK_F32 || k->type == GK_F64) return -1;
    *v = k->u; return 0;
}

int sk_store_meta_f32(const sk_store *s, const char *key, float *v) {
    const sk_gguf_kv *k = s->g ? sk_gguf_find(s->g, key) : NULL;
    if (!k || k->type == GK_STR || k->type == GK_ARR) return -1;
    *v = (float)k->f; return 0;
}

const char *sk_store_meta_str(const sk_store *s, const char *key) {
    const sk_gguf_kv *k = s->g ? sk_gguf_find(s->g, key) : NULL;
    return (k && k->type == GK_STR) ? k->str : NULL;
}

/* طول مصفوفة metadata (مثلاً tokenizer.ggml.tokens)؛ -1 لو مش مصفوفة */
int64_t sk_store_meta_arr_len(const sk_store *s, const char *key) {
    const sk_gguf_kv *k = s->g ? sk_gguf_find(s->g, key) : NULL;
    return (k && k->type == GK_ARR) ? (int64_t)k->arr_n : -1;
}

const char *const *sk_store_meta_strs(const sk_store *s, const char *key, int64_t *n) {
    const sk_gguf_kv *k = s->g ? sk_gguf_find(s->g, key) : NULL;
    if (!k || k->type != GK_ARR || !k->astr) return NULL;
    if (n) *n = (int64_t)k->arr_n;
    return (const char *const *)k->astr;
}
const float *sk_store_meta_f32s(const sk_store *s, const char *key, int64_t *n) {
    const sk_gguf_kv *k = s->g ? sk_gguf_find(s->g, key) : NULL;
    if (!k || k->type != GK_ARR || !k->af) return NULL;
    if (n) *n = (int64_t)k->arr_n;
    return k->af;
}
const int32_t *sk_store_meta_i32s(const sk_store *s, const char *key, int64_t *n) {
    const sk_gguf_kv *k = s->g ? sk_gguf_find(s->g, key) : NULL;
    if (!k || k->type != GK_ARR || !k->ai) return NULL;
    if (n) *n = (int64_t)k->arr_n;
    return k->ai;
}

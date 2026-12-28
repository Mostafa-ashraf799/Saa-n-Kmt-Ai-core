/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * sk_serve: سيرفر HTTP متوافق مع OpenAI فوق نواة Sakmt.
 *   sk_serve model.gguf [--host 127.0.0.1] [--port 8080] [--api-key KEY] [--ram-mb N] [--vram-mb N] [--ctx N]
 *            [--kv f32|q8] [--threads N] [--template NAME] [--no-batch]
 * Endpoints: GET /health ، GET /v1/models ، POST /v1/chat/completions ، POST /v1/completions (stream وغير stream).
 * طلب واحد في الوقت (الموديل واحد)؛ الـ KV cache بيتعاد استخدامه بين الطلبات اللي ليها نفس البداية.
 * الأمان: الافتراضي بيسمع على 127.0.0.1 بس، ومفيش CORS (--cors ORIGIN لو عايز صفحة ويب تكلمه)، وبيرفض Host غير loopback
 * (ضد DNS rebinding) وPOST من غير Content-Type: application/json (ضد CSRF من صفحات ويب)، والـ API key ممكن من SAKMT_API_KEY.
 * الافتراضي بيسمع على 127.0.0.1 بس. لو فتحته على شبكة (--host 0.0.0.0) استخدم --api-key. */
#define _GNU_SOURCE
#include "../core/sakmt.h"
#include "../core/model.h"
#include "../core/tokenizer.h"
#include "../core/sampler.h"
#include "../core/chat.h"
#include "../core/session.h"
#include <arpa/inet.h>
#include <errno.h>
#include <stdarg.h>
#include <strings.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

/* ---------- JSON بسيط (DOM) ---------- */
enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
typedef struct jv { int t; double n; char *s; struct jv *kid; char **key; int nk; } jv;

static void jfree(jv *v) {
    if (!v) return;
    free(v->s);
    for (int i = 0; i < v->nk; i++) { jfree(&v->kid[i]); free(v->key ? v->key[i] : NULL); }
    free(v->kid); free(v->key);
}
typedef struct { const char *p, *e; int depth; int err; } jp;
static void jws(jp *p) { while (p->p < p->e && (*p->p == ' ' || *p->p == '\t' || *p->p == '\n' || *p->p == '\r')) p->p++; }
static int hex4(jp *p, unsigned *o) {
    if (p->e - p->p < 4) return 0;
    unsigned v = 0;
    for (int i = 0; i < 4; i++) { char c = p->p[i]; v <<= 4; if (c >= '0' && c <= '9') v |= (unsigned)(c - '0'); else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10); else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10); else return 0; }
    p->p += 4; *o = v; return 1;
}
static int put8(char *o, unsigned c) {
    if (c < 0x80) { o[0] = (char)c; return 1; }
    if (c < 0x800) { o[0] = (char)(0xC0 | c >> 6); o[1] = (char)(0x80 | (c & 63)); return 2; }
    if (c < 0x10000) { o[0] = (char)(0xE0 | c >> 12); o[1] = (char)(0x80 | ((c >> 6) & 63)); o[2] = (char)(0x80 | (c & 63)); return 3; }
    o[0] = (char)(0xF0 | c >> 18); o[1] = (char)(0x80 | ((c >> 12) & 63)); o[2] = (char)(0x80 | ((c >> 6) & 63)); o[3] = (char)(0x80 | (c & 63)); return 4;
}
static char *jstr(jp *p) {            /* بعد علامة " الافتتاحية */
    size_t cap = 32, n = 0; char *o = (char *)malloc(cap);
    if (!o) { p->err = 1; return NULL; }
    for (;;) {
        if (p->p >= p->e) { free(o); p->err = 1; return NULL; }
        unsigned char c = (unsigned char)*p->p++;
        if (n + 8 > cap) { cap *= 2; char *t = (char *)realloc(o, cap); if (!t) { free(o); p->err = 1; return NULL; } o = t; }
        if (c == '"') break;
        if (c < 0x20) { free(o); p->err = 1; return NULL; }
        if (c != '\\') { o[n++] = (char)c; continue; }
        if (p->p >= p->e) { free(o); p->err = 1; return NULL; }
        c = (unsigned char)*p->p++;
        switch (c) {
        case '"': case '\\': case '/': o[n++] = (char)c; break;
        case 'b': o[n++] = '\b'; break; case 'f': o[n++] = '\f'; break; case 'n': o[n++] = '\n'; break;
        case 'r': o[n++] = '\r'; break; case 't': o[n++] = '\t'; break;
        case 'u': {
            unsigned u;
            if (!hex4(p, &u)) { free(o); p->err = 1; return NULL; }
            if (u >= 0xD800 && u < 0xDC00) {
                unsigned lo;
                if (p->e - p->p >= 6 && p->p[0] == '\\' && p->p[1] == 'u') { p->p += 2; if (!hex4(p, &lo) || lo < 0xDC00 || lo > 0xDFFF) { free(o); p->err = 1; return NULL; } u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00); }
                else u = 0xFFFD;
            } else if (u >= 0xDC00 && u < 0xE000) u = 0xFFFD;
            n += (size_t)put8(o + n, u);
            break; }
        default: free(o); p->err = 1; return NULL;
        }
    }
    o[n] = 0; return o;
}
static jv jval(jp *p);
static jv jval(jp *p) {
    jv v; memset(&v, 0, sizeof v);
    jws(p);
    if (p->err || p->p >= p->e || p->depth > 32) { p->err = 1; return v; }
    char c = *p->p;
    if (c == '"') { p->p++; v.t = J_STR; v.s = jstr(p); return v; }
    if (c == '{' || c == '[') {
        int obj = c == '{'; p->p++; p->depth++;
        v.t = obj ? J_OBJ : J_ARR;
        int cap = 0;
        jws(p);
        if (p->p < p->e && *p->p == (obj ? '}' : ']')) { p->p++; p->depth--; return v; }
        for (;;) {
            if (v.nk == cap) {
                cap = cap ? cap * 2 : 8;
                jv *k = (jv *)realloc(v.kid, (size_t)cap * sizeof(jv)); if (!k) { p->err = 1; break; } v.kid = k;
                if (obj) { char **ks = (char **)realloc(v.key, (size_t)cap * sizeof(char *)); if (!ks) { p->err = 1; break; } v.key = ks; }
            }
            if (obj) {
                jws(p);
                if (p->p >= p->e || *p->p != '"') { p->err = 1; break; }
                p->p++; v.key[v.nk] = jstr(p); if (!v.key[v.nk]) break;
                jws(p); if (p->p >= p->e || *p->p != ':') { free(v.key[v.nk]); v.key[v.nk] = NULL; p->err = 1; break; }
                p->p++;
            }
            v.kid[v.nk] = jval(p);
            v.nk++;
            if (p->err) break;
            jws(p);
            if (p->p < p->e && *p->p == ',') { p->p++; continue; }
            if (p->p < p->e && *p->p == (obj ? '}' : ']')) { p->p++; break; }
            p->err = 1; break;
        }
        p->depth--; return v;
    }
    if (!strncmp(p->p, "true", (size_t)(p->e - p->p < 4 ? p->e - p->p : 4)) && p->e - p->p >= 4) { p->p += 4; v.t = J_BOOL; v.n = 1; return v; }
    if (p->e - p->p >= 5 && !strncmp(p->p, "false", 5)) { p->p += 5; v.t = J_BOOL; return v; }
    if (p->e - p->p >= 4 && !strncmp(p->p, "null", 4)) { p->p += 4; return v; }
    { char *end; char tmp[64]; size_t k = 0;
      while (p->p + k < p->e && k < 63 && strchr("+-0123456789.eE", p->p[k])) { tmp[k] = p->p[k]; k++; }
      tmp[k] = 0;
      if (!k) { p->err = 1; return v; }
      v.n = strtod(tmp, &end); if (*end) { p->err = 1; return v; }
      p->p += k; v.t = J_NUM; return v; }
}
static const jv *jget(const jv *o, const char *key) {
    if (!o || o->t != J_OBJ) return NULL;
    for (int i = 0; i < o->nk; i++) if (o->key[i] && !strcmp(o->key[i], key)) return &o->kid[i];
    return NULL;
}
static double jnum(const jv *o, const char *key, double def) { const jv *v = jget(o, key); return v && v->t == J_NUM ? v->n : def; }

/* ---------- كتابة JSON/HTTP ---------- */
typedef struct { char *p; size_t n, cap; } buf;
static int bput(buf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) { size_t c = b->cap ? b->cap : 256; while (c < b->n + n + 1) c *= 2; char *t = (char *)realloc(b->p, c); if (!t) return -1; b->p = t; b->cap = c; }
    memcpy(b->p + b->n, s, n); b->n += n; b->p[b->n] = 0; return 0;
}
static int bputs(buf *b, const char *s) { return bput(b, s, strlen(s)); }
static int bprintf(buf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static int bprintf(buf *b, const char *fmt, ...) {
    char t[512]; va_list ap; va_start(ap, fmt); int n = vsnprintf(t, sizeof t, fmt, ap); va_end(ap);
    return n < 0 || n >= (int)sizeof t ? -1 : bput(b, t, (size_t)n);
}
static int utf8_len(const unsigned char *s, size_t n) {   /* طول الحرف الصحيح عند s، أو 0 لو غلط، أو -1 لو ناقص */
    unsigned char c = s[0]; int l = c < 0x80 ? 1 : (c >= 0xC2 && c < 0xE0) ? 2 : (c >= 0xE0 && c < 0xF0) ? 3 : (c >= 0xF0 && c < 0xF5) ? 4 : 0;
    if (!l) return 0;
    for (int i = 1; i < l; i++) { if ((size_t)i >= n) return -1; if ((s[i] & 0xC0) != 0x80) return 0; }
    if (l == 3 && ((c == 0xE0 && s[1] < 0xA0) || (c == 0xED && s[1] >= 0xA0))) return 0;
    if (l == 4 && ((c == 0xF0 && s[1] < 0x90) || (c == 0xF4 && s[1] >= 0x90))) return 0;
    return l;
}
/* بيكتب s كـ JSON string (بين " ") ؛ بايتات UTF-8 الغلط بتتبدل بـ U+FFFD. */
static int jesc(buf *b, const char *s, size_t n) {
    int rc = bputs(b, "\"");
    for (size_t i = 0; i < n && !rc; ) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') { rc = bputs(b, "\\\""); i++; }
        else if (c == '\\') { rc = bputs(b, "\\\\"); i++; }
        else if (c == '\n') { rc = bputs(b, "\\n"); i++; }
        else if (c == '\r') { rc = bputs(b, "\\r"); i++; }
        else if (c == '\t') { rc = bputs(b, "\\t"); i++; }
        else if (c < 0x20) { rc = bprintf(b, "\\u%04x", c); i++; }
        else if (c < 0x80) { rc = bput(b, (const char *)&c, 1); i++; }
        else { int l = utf8_len((const unsigned char *)s + i, n - i); if (l > 0) { rc = bput(b, s + i, (size_t)l); i += (size_t)l; } else { rc = bputs(b, "\xEF\xBF\xBD"); i++; } }
    }
    return rc ? rc : bputs(b, "\"");
}

static int send_all(int fd, const char *p, size_t n) {
    while (n) { ssize_t k = send(fd, p, n, MSG_NOSIGNAL); if (k <= 0) { if (k < 0 && errno == EINTR) continue; return -1; } p += k; n -= (size_t)k; }
    return 0;
}
static const char *g_cors = NULL;           /* بدون --cors: مفيش CORS خالص (المتصفح بيمنع أي صفحة ويب من استخدام السيرفر) */
static int cors_hdr(char *dst, size_t cap) {
    if (!g_cors) { if (cap) dst[0] = 0; return 0; }
    return snprintf(dst, cap, "Access-Control-Allow-Origin: %s\r\nAccess-Control-Allow-Headers: authorization, content-type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nVary: Origin\r\n", g_cors);
}
static void respond(int fd, int code, const char *ctype, const char *body, size_t n) {
    const char *msg = code == 200 ? "OK" : code == 204 ? "No Content" : code == 400 ? "Bad Request" : code == 401 ? "Unauthorized" : code == 404 ? "Not Found" : code == 413 ? "Payload Too Large" : code == 403 ? "Forbidden" : code == 415 ? "Unsupported Media Type" : code == 501 ? "Not Implemented" : code == 500 ? "Internal Server Error" : "Error";
    char h[768], cors[400];
    cors_hdr(cors, sizeof cors);
    int hl = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nX-Content-Type-Options: nosniff\r\n%sConnection: close\r\n\r\n", code, msg, ctype, n, cors);
    if (send_all(fd, h, (size_t)hl) == 0 && n) send_all(fd, body, n);
}
static void jerror(int fd, int code, const char *msg, const char *type) {
    buf b = {0}; bputs(&b, "{\"error\":{\"message\":"); jesc(&b, msg, strlen(msg)); bprintf(&b, ",\"type\":\"%s\"}}", type);
    respond(fd, code, "application/json", b.p ? b.p : "{}", b.n); free(b.p);
}

/* ---------- حالة السيرفر ---------- */
typedef struct {
    sk_session *ses; const sk_config *cfg; sk_tok *tok; const char *tmpl; const char *model_name; const char *api_key;
    uint64_t counter;
} srv_t;

typedef struct { int fd, stream, chat; buf out; buf pend; srv_t *s; char id[48]; long created; int started; const char *model; } req_t;

static int chunk(int fd, const char *p, size_t n) {
    char h[24]; int hl = snprintf(h, sizeof h, "%zx\r\n", n);
    if (send_all(fd, h, (size_t)hl) || send_all(fd, p, n)) return -1;
    return send_all(fd, "\r\n", 2);
}
static int sse(req_t *r, const char *delta_text, size_t n, const char *finish, int first) {
    buf b = {0};
    bputs(&b, "data: {\"id\":\""); bputs(&b, r->id); bprintf(&b, "\",\"object\":\"%s\",\"created\":%ld,\"model\":", r->chat ? "chat.completion.chunk" : "text_completion", r->created);
    jesc(&b, r->model, strlen(r->model)); bputs(&b, ",\"choices\":[{\"index\":0,");
    if (r->chat) {
        bputs(&b, "\"delta\":{");
        if (first) bputs(&b, "\"role\":\"assistant\",\"content\":\"\"");
        else if (delta_text) { bputs(&b, "\"content\":"); jesc(&b, delta_text, n); }
        bputs(&b, "}");
    } else { bputs(&b, "\"text\":"); jesc(&b, delta_text ? delta_text : "", delta_text ? n : 0); }
    bputs(&b, finish ? ",\"finish_reason\":\"" : ",\"finish_reason\":null"); if (finish) { bputs(&b, finish); bputs(&b, "\""); }
    bputs(&b, "}]}\n\n");
    int rc = chunk(r->fd, b.p, b.n); free(b.p); return rc;
}
/* بيحبس البايتات الناقصة في آخر الحرف UTF-8 لحد ما يكمل (علشان الـ JSON يفضل UTF-8 سليم) */
static int on_text(void *ud, const char *p, size_t n) {
    req_t *r = (req_t *)ud;
    if (bput(&r->pend, p, n)) return 1;
    size_t i = 0, keep = r->pend.n;
    while (i < r->pend.n) {
        int l = utf8_len((const unsigned char *)r->pend.p + i, r->pend.n - i);
        if (l < 0) { keep = i; break; }
        i += l > 0 ? (size_t)l : 1;
        keep = i;
    }
    if (keep) {
        if (r->stream) { if (sse(r, r->pend.p, keep, NULL, 0)) return 1; }
        else if (bput(&r->out, r->pend.p, keep)) return 1;
        memmove(r->pend.p, r->pend.p + keep, r->pend.n - keep); r->pend.n -= keep; r->pend.p[r->pend.n] = 0;
    }
    return 0;
}

static void handle_completion(srv_t *S, int fd, const jv *req, int chat) {
    const sk_config *cfg = S->cfg;
    const jv *jm = jget(req, "messages"), *jp_ = jget(req, "prompt");
    int *ids = NULL; int np = 0;
    size_t tcap = 1 << 16; char *text = NULL;
    if (chat) {
        if (!S->tmpl) { jerror(fd, 400, "this model has no usable chat template (start the server with --template NAME)", "invalid_request_error"); return; }
        if (!jm || jm->t != J_ARR || jm->nk < 1 || jm->nk > 512) { jerror(fd, 400, "messages must be a non-empty array", "invalid_request_error"); return; }
        sk_chat_msg *msgs = (sk_chat_msg *)calloc((size_t)jm->nk, sizeof *msgs);
        char **own = (char **)calloc((size_t)jm->nk, sizeof(char *));
        int ok = msgs && own;
        for (int i = 0; ok && i < jm->nk; i++) {
            const jv *m = &jm->kid[i], *role = jget(m, "role"), *c = jget(m, "content");
            if (!role || role->t != J_STR || !c) { ok = 0; break; }
            if (strcmp(role->s, "system") && strcmp(role->s, "user") && strcmp(role->s, "assistant")) { if (!strcmp(role->s, "developer")) { msgs[i].role = "system"; } else { ok = 0; break; } }
            else msgs[i].role = role->s;
            if (c->t == J_STR) msgs[i].content = c->s;
            else if (c->t == J_ARR) {                          /* أجزاء المحتوى: بناخد النصوص بس */
                buf t = {0};
                for (int k = 0; k < c->nk; k++) { const jv *tx = jget(&c->kid[k], "text"); if (tx && tx->t == J_STR) bputs(&t, tx->s); }
                own[i] = t.p ? t.p : strdup(""); msgs[i].content = own[i];
            } else if (c->t == J_NULL) msgs[i].content = "";
            else { ok = 0; break; }
        }
        if (!ok) { jerror(fd, 400, "invalid messages (role must be system/user/assistant, content a string)", "invalid_request_error"); }
        else {
            text = (char *)malloc(tcap);
            int tl = text ? sk_chat_apply(S->tmpl, msgs, jm->nk, 1, text, tcap) : -1;
            while (text && tl >= (int)tcap) { tcap *= 2; char *t = (char *)realloc(text, tcap); if (!t) { tl = -1; break; } text = t; tl = sk_chat_apply(S->tmpl, msgs, jm->nk, 1, text, tcap); }
            if (tl < 0) { jerror(fd, 400, "this message sequence is not supported by the chat template", "invalid_request_error"); free(text); text = NULL; }
            else {
                size_t icap = (size_t)tl + 16; ids = (int *)malloc(icap * sizeof(int));
                np = ids ? sk_tok_encode_ex(S->tok, text, 0, 1, ids, (int)icap) : -1;
                if (np > 0 && sk_tok_add_bos(S->tok) && sk_tok_bos(S->tok) >= 0 && ids[0] != sk_tok_bos(S->tok)) { memmove(ids + 1, ids, (size_t)np * sizeof(int)); ids[0] = sk_tok_bos(S->tok); np++; }
            }
        }
        for (int i = 0; i < jm->nk; i++) free(own[i]);
        free(own); free(msgs);
        if (!ok || !text) { free(text); free(ids); return; }
    } else {
        const char *pr = NULL;
        if (jp_ && jp_->t == J_STR) pr = jp_->s;
        else if (jp_ && jp_->t == J_ARR && jp_->nk == 1 && jp_->kid[0].t == J_STR) pr = jp_->kid[0].s;
        if (!pr) { jerror(fd, 400, "prompt must be a string", "invalid_request_error"); return; }
        size_t icap = strlen(pr) + 8; ids = (int *)malloc(icap * sizeof(int));
        np = ids ? sk_tok_encode_ex(S->tok, pr, sk_tok_add_bos(S->tok), 0, ids, (int)icap) : -1;
    }
    if (np <= 0 || !ids) { free(text); free(ids); jerror(fd, 400, "tokenization failed or empty prompt", "invalid_request_error"); return; }
    if (np + 1 >= cfg->max_seq) { char m[160]; snprintf(m, sizeof m, "prompt has %d tokens, context is %d", np, cfg->max_seq); free(text); free(ids); jerror(fd, 400, m, "context_length_exceeded"); return; }

    int max_new = (int)jnum(req, "max_tokens", jnum(req, "max_completion_tokens", 256));
    if (max_new < 1) max_new = 1;
    if (max_new > cfg->max_seq - np) max_new = cfg->max_seq - np;
    sk_sampler_cfg sc = sk_sampler_default_cfg();
    sc.temperature = (float)jnum(req, "temperature", 1.0);
    sc.top_p = (float)jnum(req, "top_p", 1.0);
    sc.top_k = (int)jnum(req, "top_k", 0);
    sc.min_p = (float)jnum(req, "min_p", 0.0);
    sc.repeat_penalty = (float)jnum(req, "repeat_penalty", 1.0);
    sc.freq_penalty = (float)jnum(req, "frequency_penalty", 0.0);
    sc.presence_penalty = (float)jnum(req, "presence_penalty", 0.0);
    { const jv *sd = jget(req, "seed"); sc.seed = sd && sd->t == J_NUM && sd->n >= 0 ? (uint64_t)sd->n : (uint64_t)time(NULL) * 1000003u + S->counter * 7919u; }
    const char *stops[16]; int ns = 0;
    { const jv *st = jget(req, "stop");
      if (st && st->t == J_STR && st->s[0]) stops[ns++] = st->s;
      else if (st && st->t == J_ARR) for (int i = 0; i < st->nk && ns < 16; i++) if (st->kid[i].t == J_STR && st->kid[i].s[0]) stops[ns++] = st->kid[i].s; }
    sk_sampler *smp = sk_sampler_new(&sc, cfg->vocab);
    int *gen = (int *)malloc((size_t)max_new * sizeof(int));
    if (!smp || !gen) { sk_sampler_free(smp); free(gen); free(text); free(ids); jerror(fd, 500, "out of memory", "server_error"); return; }

    req_t r; memset(&r, 0, sizeof r);
    r.fd = fd; r.chat = chat; r.s = S; r.created = (long)time(NULL); r.model = S->model_name;
    { const jv *sm = jget(req, "stream"); r.stream = sm && sm->t == J_BOOL && sm->n != 0; }
    snprintf(r.id, sizeof r.id, "%s-%llu", chat ? "chatcmpl" : "cmpl", (unsigned long long)++S->counter);
    if (r.stream) {
        char h[768], cors[400];
        cors_hdr(cors, sizeof cors);
        int hl = snprintf(h, sizeof h, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nX-Content-Type-Options: nosniff\r\n%sConnection: close\r\n\r\n", cors);
        if (send_all(fd, h, (size_t)hl)) goto done;
        if (chat && sse(&r, NULL, 0, NULL, 1)) goto done;
    }
    int fin = 0;
    int ng = sk_session_generate(S->ses, ids, np, max_new, smp, stops, ns, on_text, &r, gen, &fin);
    if (ng < 0) {
        if (r.stream) { const char *e = "data: {\"error\":{\"message\":\"generation failed\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n"; chunk(fd, e, strlen(e)); send_all(fd, "0\r\n\r\n", 5); }
        else jerror(fd, 500, "generation failed", "server_error");
        goto done;
    }
    if (fin == 2) goto done;                              /* العميل قفل */
    { const char *fr = fin == 1 ? "stop" : "length";
      if (r.stream) {
          sse(&r, NULL, 0, fr, 0);
          chunk(fd, "data: [DONE]\n\n", 14); send_all(fd, "0\r\n\r\n", 5);
      } else {
          buf b = {0};
          bputs(&b, "{\"id\":\""); bputs(&b, r.id); bprintf(&b, "\",\"object\":\"%s\",\"created\":%ld,\"model\":", chat ? "chat.completion" : "text_completion", r.created);
          jesc(&b, r.model, strlen(r.model)); bputs(&b, ",\"choices\":[{\"index\":0,");
          if (chat) { bputs(&b, "\"message\":{\"role\":\"assistant\",\"content\":"); jesc(&b, r.out.p ? r.out.p : "", r.out.n); bputs(&b, "},"); }
          else { bputs(&b, "\"text\":"); jesc(&b, r.out.p ? r.out.p : "", r.out.n); bputs(&b, ","); }
          bprintf(&b, "\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}", fr, np, ng, np + ng);
          respond(fd, 200, "application/json", b.p, b.n); free(b.p);
      } }
done:
    free(r.out.p); free(r.pend.p); sk_sampler_free(smp); free(gen); free(text); free(ids);
}

/* ---------- قراءة الطلب ---------- */
#define MAX_HDR 16384
#define MAX_BODY (8u << 20)

static int ieq_prefix(const char *s, const char *pre) { return !strncasecmp(s, pre, strlen(pre)); }

/* مقارنة بزمن ثابت (من غير early-exit) للـ API key */
static int ct_eq(const char *a, size_t an, const char *b, size_t bn) {
    unsigned char d = (unsigned char)(an != bn);
    for (size_t i = 0; i < an; i++) d |= (unsigned char)(a[i] ^ b[i < bn ? i : 0]);
    return d == 0;
}
/* recv بمهلة كلية للطلب كله (مش لكل recv): بيمنع slowloris اللي بيعطّل السيرفر (single-thread) بتنقيط بايت كل شوية */
static int g_deadline_s = 20;                 /* SAKMT_REQ_DEADLINE_S بيغيّرها (للاختبار) */
static ssize_t recv_dl(int fd, void *b, size_t n, const struct timespec *dl) {
    struct timespec now; clock_gettime(CLOCK_MONOTONIC, &now);
    long ms = (dl->tv_sec - now.tv_sec) * 1000 + (dl->tv_nsec - now.tv_nsec) / 1000000;
    if (ms <= 0) return -1;
    struct timeval tv = { ms / 1000, (ms % 1000) * 1000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    return recv(fd, b, n, 0);
}
static int g_loopback = 1;
static int host_ok(const char *v) {            /* Host لازم يكون loopback (بيمنع DNS rebinding) */
    while (*v == ' ') v++;
    static const char *ok[] = { "127.0.0.1", "localhost", "[::1]" };
    for (size_t i = 0; i < 3; i++) {
        size_t l = strlen(ok[i]);
        if (!strncasecmp(v, ok[i], l) && (v[l] == ':' || v[l] == '\r' || v[l] == 0 || v[l] == ' ')) return 1;
    }
    return 0;
}

static void serve_one(srv_t *S, int fd) {
    char *rq = (char *)malloc(MAX_HDR + 1);
    if (!rq) return;
    size_t n = 0; char *hend = NULL;
    struct timespec dl; clock_gettime(CLOCK_MONOTONIC, &dl); dl.tv_sec += g_deadline_s;
    while (!hend) {
        if (n >= MAX_HDR) { jerror(fd, 413, "headers too large", "invalid_request_error"); free(rq); return; }
        ssize_t k = recv_dl(fd, rq + n, MAX_HDR - n, &dl);
        if (k <= 0) { free(rq); return; }
        n += (size_t)k; rq[n] = 0;
        if (strlen(rq) < n && !strstr(rq, "\r\n\r\n")) { jerror(fd, 400, "NUL byte in headers", "invalid_request_error"); free(rq); return; }
        hend = strstr(rq, "\r\n\r\n");
    }
    *hend = 0; size_t hlen = (size_t)(hend - rq) + 4;
    char method[16] = {0}, target[512] = {0};
    if (sscanf(rq, "%15s %511s", method, target) != 2) { jerror(fd, 400, "bad request line", "invalid_request_error"); free(rq); return; }
    char *q = strchr(target, '?'); if (q) *q = 0;
    size_t clen = 0; int has_auth_ok = S->api_key == NULL, n_cl = 0, json_ct = 0, host_bad = 0, has_te = 0;
    for (char *l = strstr(rq, "\r\n"); l; l = strstr(l + 2, "\r\n")) {
        const char *h = l + 2;
        if (ieq_prefix(h, "content-length:")) { char *e; if (++n_cl > 1) { jerror(fd, 400, "duplicate Content-Length", "invalid_request_error"); free(rq); return; } unsigned long long v = strtoull(h + 15, &e, 10); if (v > MAX_BODY) { jerror(fd, 413, "body too large", "invalid_request_error"); free(rq); return; } clen = (size_t)v; }
        else if (ieq_prefix(h, "transfer-encoding:")) has_te = 1;
        else if (ieq_prefix(h, "content-type:")) { const char *v = h + 13; while (*v == ' ') v++; if (!strncasecmp(v, "application/json", 16)) json_ct = 1; }
        else if (ieq_prefix(h, "host:") && g_loopback && !host_ok(h + 5)) host_bad = 1;
        else if (ieq_prefix(h, "authorization:") && S->api_key) {
            const char *v = h + 14; while (*v == ' ') v++;
            if (ieq_prefix(v, "bearer ")) { v += 7; while (*v == ' ') v++; size_t kl = strlen(S->api_key), vl = 0; while (v[vl] && v[vl] != '\r' && v[vl] != ' ') vl++; if (ct_eq(v, vl, S->api_key, kl)) has_auth_ok = 1; }
        }
    }
    if (has_te) { jerror(fd, 501, "Transfer-Encoding is not supported", "invalid_request_error"); free(rq); return; }
    if (host_bad) { jerror(fd, 403, "forbidden Host header", "invalid_request_error"); free(rq); return; }
    if (!strcmp(method, "OPTIONS")) { respond(fd, 204, "text/plain", "", 0); free(rq); return; }
    if (!has_auth_ok) { jerror(fd, 401, "invalid or missing API key", "authentication_error"); free(rq); return; }
    if (!strcmp(method, "GET") && !strcmp(target, "/health")) { respond(fd, 200, "application/json", "{\"status\":\"ok\"}", 15); free(rq); return; }
    if (!strcmp(method, "GET") && !strcmp(target, "/v1/models")) {
        buf b = {0}; bputs(&b, "{\"object\":\"list\",\"data\":[{\"id\":"); jesc(&b, S->model_name, strlen(S->model_name)); bputs(&b, ",\"object\":\"model\",\"owned_by\":\"sakmt\"}]}");
        respond(fd, 200, "application/json", b.p, b.n); free(b.p); free(rq); return;
    }
    int chat = !strcmp(target, "/v1/chat/completions"), comp = !strcmp(target, "/v1/completions");
    if (strcmp(method, "POST") || (!chat && !comp)) { jerror(fd, 404, "not found", "invalid_request_error"); free(rq); return; }
    if (!json_ct) { jerror(fd, 415, "Content-Type must be application/json", "invalid_request_error"); free(rq); return; }
    char *body = (char *)malloc(clen + 1);
    if (!body) { jerror(fd, 500, "out of memory", "server_error"); free(rq); return; }
    size_t have = n > hlen ? n - hlen : 0; if (have > clen) have = clen;
    memcpy(body, rq + hlen, have);
    while (have < clen) { ssize_t k = recv_dl(fd, body + have, clen - have, &dl); if (k <= 0) { free(body); free(rq); return; } have += (size_t)k; }
    body[clen] = 0;
    jp p = { body, body + clen, 0, 0 };
    jv root = jval(&p); jws(&p);
    if (p.err || p.p != p.e || root.t != J_OBJ) jerror(fd, 400, "invalid JSON body", "invalid_request_error");
    else handle_completion(S, fd, &root, chat);
    jfree(&root); free(body); free(rq);
}

int main(int argc, char **argv) {
    const char *path = NULL, *host = "127.0.0.1", *tmpl_arg = NULL, *api_key = NULL;
    double vram_mb = 0; int port = 8080, ctx = 2048, kv_q8 = 0, use_batch = 1; double ram_mb = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i]; int more = i + 1 < argc;
        if (!strcmp(a, "--host") && more) host = argv[++i];
        else if (!strcmp(a, "--port") && more) port = atoi(argv[++i]);
        else if (!strcmp(a, "--api-key") && more) api_key = argv[++i];
        else if (!strcmp(a, "--cors") && more) g_cors = argv[++i];
        else if (!strcmp(a, "--ctx") && more) ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--ram-mb") && more) ram_mb = atof(argv[++i]);
        else if (!strcmp(a, "--vram-mb") && more) vram_mb = atof(argv[++i]);
        else if (!strcmp(a, "--template") && more) tmpl_arg = argv[++i];
        else if (!strcmp(a, "--threads") && more) sk_cpu_set_threads(atoi(argv[++i]));
        else if (!strcmp(a, "--kv") && more) { const char *v = argv[++i]; if (!strcmp(v, "q8")) kv_q8 = 1; else if (strcmp(v, "f32")) { fprintf(stderr, "--kv must be f32 or q8\n"); return 2; } }
        else if (!strcmp(a, "--no-batch")) use_batch = 0;
        else if (a[0] != '-' && !path) path = a;
        else { fprintf(stderr, "unknown argument: %s\n", a); return 2; }
    }
    if (!api_key && getenv("SAKMT_API_KEY") && *getenv("SAKMT_API_KEY")) api_key = getenv("SAKMT_API_KEY");   /* أأمن من --api-key (بتظهر في ps) */
    g_loopback = !strcmp(host, "127.0.0.1");
    { const char *d = getenv("SAKMT_REQ_DEADLINE_S"); if (d && atoi(d) > 0) g_deadline_s = atoi(d); }
    if (!path) { fprintf(stderr, "usage: sk_serve model.gguf [--host H] [--port P] [--api-key K] [--ram-mb N] [--vram-mb N] [--ctx N] [--kv f32|q8] [--threads N] [--template NAME] [--no-batch] [--cors ORIGIN]\n"); return 2; }
    signal(SIGPIPE, SIG_IGN);
    sk_register_opencl();
    sk_register_vulkan();
    sk_register_cpu_ref();
    const sk_backend *be = sk_select_backend(NULL);
    if (!be || be->init(vram_mb > 0 ? (size_t)(vram_mb * 1048576.0) : 0)) { fprintf(stderr, "no backend\n"); return 1; }
    sk_store_cfg sc; memset(&sc, 0, sizeof sc);
    sc.ram_budget = ram_mb > 0 ? (size_t)(ram_mb * 1048576.0) : ((size_t)1 << 40); sc.backend = be;
    char err[256];
    sk_store *st = sk_store_open_ex(path, &sc, err, sizeof err);
    if (!st) { fprintf(stderr, "open failed: %s\n", err); return 1; }
    sk_config cfg;
    if (sk_config_from_store(st, ctx, &cfg, err, sizeof err)) { fprintf(stderr, "unsupported model: %s\n", err); return 1; }
    if (kv_q8) { if (cfg.head_dim % 32) { fprintf(stderr, "--kv q8 needs head_dim multiple of 32\n"); return 1; } cfg.kv_q8 = 1; }
    sk_tok *tok = sk_tok_from_store(st, err, sizeof err);
    if (!tok) { fprintf(stderr, "tokenizer: %s\n", err); return 1; }
    if (sk_tok_n_vocab(tok) != cfg.vocab) { fprintf(stderr, "tokenizer size != model vocab\n"); return 1; }
    sk_model *m = sk_model_create(&cfg, st, be);
    if (!m) { fprintf(stderr, "cannot create model\n"); return 1; }
    const char *tmpl = tmpl_arg ? tmpl_arg : sk_store_meta_str(st, "tokenizer.chat_template");
    if (!tmpl || (!tmpl_arg && !sk_chat_detect(tmpl))) { fprintf(stderr, "[warning] no usable chat template: /v1/chat/completions will fail (use --template NAME)\n"); tmpl = NULL; }
    const char *name = strrchr(path, '/'); name = name ? name + 1 : path;
    srv_t S; memset(&S, 0, sizeof S);
    S.ses = sk_session_new(m, &cfg, tok, use_batch); S.cfg = &cfg; S.tok = tok; S.tmpl = tmpl ? tmpl : "chatml"; S.model_name = name; S.api_key = api_key;
    if (!S.ses) { fprintf(stderr, "out of memory\n"); return 1; }
    if (!tmpl) S.tmpl = NULL;

    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &a.sin_addr) != 1) { fprintf(stderr, "bad --host (IPv4 address expected)\n"); return 2; }
    if (bind(ls, (struct sockaddr *)&a, sizeof a) || listen(ls, 16)) { perror("bind/listen"); return 1; }
    socklen_t al = sizeof a; getsockname(ls, (struct sockaddr *)&a, &al);
    printf("listening on http://%s:%d\n", host, ntohs(a.sin_port)); fflush(stdout);
    if (strcmp(host, "127.0.0.1") && !api_key) fprintf(stderr, "[warning] listening beyond localhost without --api-key\n");
    for (;;) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) { if (errno == EINTR) continue; break; }
        struct timeval tv = { 30, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        serve_one(&S, fd);
        /* lingering close: لو لسه في بيانات واردة مقروءتش (مثلاً رفضنا body كبير) close() لوحدها بتبعت RST وبتضيّع الرد عند العميل */
        shutdown(fd, SHUT_WR);
        {
            struct timeval lt = { 0, 200000 }; char junk[4096]; int rounds = 0;
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &lt, sizeof lt);
            while (rounds++ < 256 && recv(fd, junk, sizeof junk, 0) > 0) { }
        }
        close(fd);
    }
    return 0;
}

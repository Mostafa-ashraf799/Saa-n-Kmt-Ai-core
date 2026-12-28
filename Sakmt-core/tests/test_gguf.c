/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * أداة مساعدة لـ tests/test_gguf.py (مش اختبار مستقل):
 *   test_gguf dequant <ggml_type_id> <raw_in> <n_elems> <f32_out>
 *   test_gguf matmul  <ggml_type_id> <raw_w> <rows> <cols> <x_f32> <batch> <y_f32_out>
 *   test_gguf forward <model.gguf> <tok,tok,...> <logits_out> [ram_budget_bytes]
 *   test_gguf config  <model.gguf>            (بيطبع سبب الرفض أو OK)
 *   test_gguf lookup  <model.gguf> <n>        (بيجيب كل tensor باسمه t.<i>)
 *   test_gguf tokenize <model.gguf> <lines.txt> (كل سطر -> سطر ids، مع BOS)
 *   test_gguf detok    <model.gguf> <ids.txt>   (كل سطر ids -> سطر نص)
 *   test_gguf tokenize0 <model.gguf> <corpus.bin> <parse_special> <add_bos>  (نصوص مفصولة بـ NUL -> سطر ids لكل نص)
 *   test_gguf roundtrip0 <model.gguf> <corpus.bin>   (لكل نص: 1 لو decode(encode(x)) == x)
 * الملفات كلها بيولدها البايثون في مجلد مؤقت. */
#include "../core/sakmt.h"
#include "../core/model.h"
#include "../core/tokenizer.h"
#include "../core/sampler.h"
#include "../core/chat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int dt_from_ggml(int id, sk_dtype *o) {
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
static void *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long l = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc(l ? (size_t)l : 1);
    if (fread(b, 1, (size_t)l, f) != (size_t)l) { fclose(f); free(b); return NULL; }
    fclose(f); *n = (size_t)l; return b;
}
static int spit(const char *p, const void *b, size_t n) {
    FILE *f = fopen(p, "wb"); if (!f) return -1;
    size_t w = fwrite(b, 1, n, f); fclose(f); return w == n ? 0 : -1;
}

static int test_ctx(void) { const char *e = getenv("SAKMT_TEST_CTX"); return e && atoi(e) > 0 ? atoi(e) : 64; }

int main(int argc, char **argv) {
    sk_dtype dt; size_t n;
    if (argc >= 6 && !strcmp(argv[1], "dequant")) {
        if (dt_from_ggml(atoi(argv[2]), &dt)) { fprintf(stderr, "bad type\n"); return 2; }
        void *raw = slurp(argv[3], &n); if (!raw) return 2;
        long cnt = atol(argv[4]);
        float *out = malloc((size_t)cnt * 4);
        if (n != sk_row_bytes(dt, cnt) || sk_dequant_row(dt, raw, out, cnt)) { fprintf(stderr, "size/dequant error\n"); free(raw); free(out); return 3; }
        int rc = spit(argv[5], out, (size_t)cnt * 4);
        free(raw); free(out); return rc ? 2 : 0;
    }
    if (argc >= 9 && !strcmp(argv[1], "matmul")) {
        if (dt_from_ggml(atoi(argv[2]), &dt)) return 2;
        size_t nw, nx; void *w = slurp(argv[3], &nw), *x = slurp(argv[6], &nx);
        long rows = atol(argv[4]), cols = atol(argv[5]), batch = atol(argv[7]);
        if (!w || !x) return 2;
        sk_register_opencl();
        sk_register_vulkan();
    sk_register_cpu_ref();
        const sk_backend *be = sk_select_backend(NULL);
        sk_tensor t; memset(&t, 0, sizeof t);
        t.data = w; t.tier = SK_TIER_RAM; t.dtype = dt; t.shape[0] = rows; t.shape[1] = cols; t.nbytes = nw;
        float *y = malloc((size_t)(rows * batch) * 4);
        if (!be || be->init(1 << 20) || be->matmul(&t, x, y, rows, cols, batch)) { fprintf(stderr, "matmul error\n"); free(w); free(x); free(y); return 3; }
        int rc = spit(argv[8], y, (size_t)(rows * batch) * 4) ? 2 : 0;
        free(w); free(x); free(y);
        return rc;
    }
    if (argc >= 12 && !strcmp(argv[1], "sample")) {
        /* sample logits.f32 vocab out.f32 temp top_k top_p min_p repeat freq presence last_n hist_csv [ndraw out_draws.i32]
         * الخرج: التوزيع النهائي (vocab float)، ولو ndraw: ndraw سحبة بنفس الـ sampler (من غير تاريخ جديد) */
        size_t len; float *lg = (float *)slurp(argv[2], &len);
        int V = atoi(argv[3]);
        if (!lg || (size_t)V * 4 != len) return 2;
        sk_sampler_cfg c = sk_sampler_default_cfg();
        c.temperature = (float)atof(argv[5]); c.top_k = atoi(argv[6]); c.top_p = (float)atof(argv[7]); c.min_p = (float)atof(argv[8]);
        c.repeat_penalty = (float)atof(argv[9]); c.freq_penalty = (float)atof(argv[10]); c.presence_penalty = (float)atof(argv[11]);
        c.repeat_last_n = argc > 12 ? atoi(argv[12]) : 0; c.seed = 12345;
        sk_sampler *sp = sk_sampler_new(&c, V);
        if (!sp) return 3;
        if (argc > 13) for (char *p = argv[13]; *p; ) { sk_sampler_accept(sp, (int)strtol(p, &p, 10)); if (*p == ',') p++; }
        float *pr = (float *)malloc((size_t)V * 4);
        if (sk_sampler_probs(sp, lg, pr)) return 4;
        if (spit(argv[4], pr, (size_t)V * 4)) return 2;
        if (argc > 15) {                       /* سحبات متتالية (للاختبار الإحصائي؛ من غير penalties) */
            int nd = atoi(argv[14]); int *d = (int *)malloc((size_t)nd * sizeof(int));
            for (int i = 0; i < nd; i++) d[i] = sk_sampler_sample(sp, lg);
            if (spit(argv[15], d, (size_t)nd * sizeof(int))) return 2;
            free(d);
        }
        sk_sampler_free(sp); free(pr); free(lg);
        return 0;
    }
    if (argc >= 5 && !strcmp(argv[1], "chat")) {
        /* chat <template|name> <add_ass> <convo.bin: role\0content\0 ...> */
        size_t len; char *b = (char *)slurp(argv[4], &len);
        if (!b) return 2;
        b = (char *)realloc(b, len + 1); b[len] = 0;
        sk_chat_msg msgs[64]; int k = 0;
        for (size_t p = 0; p < len && k < 64; ) { msgs[k].role = b + p; p += strlen(b + p) + 1; msgs[k].content = b + p; p += strlen(b + p) + 1; k++; }
        char *out = (char *)malloc(1 << 20);
        int r = sk_chat_apply(argv[2], msgs, k, atoi(argv[3]), out, 1 << 20);
        if (r < 0) { printf("ERR\n"); free(out); free(b); return 0; }
        fwrite(out, 1, (size_t)r, stdout);
        free(out); free(b);
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "stop")) {
        /* stop <stops مفصولة بـ \x1f> <chunks مفصولة بـ \x1f>: بيطبع النص الخارج ثم سطر "STOP" أو "END" */
        const char *stops[16]; int ns = 0; char *sa = strdup(argv[2]), *ca = strdup(argv[3]);
        for (char *p = strtok(sa, "\x1f"); p && ns < 16; p = strtok(NULL, "\x1f")) stops[ns++] = p;
        sk_stop *st = sk_stop_new(stops, ns);
        char out[4096]; int stopped = 0;
        char *save = NULL;
        for (char *p = strtok_r(ca, "\x1f", &save); p && !stopped; p = strtok_r(NULL, "\x1f", &save)) {
            if (sk_stop_feed(st, p, strlen(p), &stopped) < 0) return 2;
            size_t k = sk_stop_take(st, out, sizeof out); fwrite(out, 1, k, stdout);
        }
        if (!stopped) { size_t k = sk_stop_flush(st, out, sizeof out); fwrite(out, 1, k, stdout); }
        printf("\n%s\n", stopped ? "STOP" : "END");
        sk_stop_free(st); free(sa); free(ca);
        return 0;
    }
    if (argc >= 6 && !strcmp(argv[1], "forwardb")) {
        /* forwardb model toks out split [budget]: أول split توكن في دفعة واحدة (بدون logits)، والباقي توكن توكن؛
         * الخرج = logits التوكنات من split للآخر (ولو split == عدد التوكنات: دفعة واحدة وlogits آخر توكن بس) */
        sk_register_opencl();
        sk_register_vulkan();
    sk_register_cpu_ref();
        const sk_backend *be = sk_select_backend(NULL);
        if (!be || be->init((size_t)1 << 30)) return 2;
        sk_store_cfg sc; memset(&sc, 0, sizeof sc);
        sc.ram_budget = argc >= 7 ? (size_t)strtoull(argv[6], NULL, 10) : ((size_t)1 << 40);
        sc.backend = be;
        char err[256];
        sk_store *st = sk_store_open_ex(argv[2], &sc, err, sizeof err);
        if (!st) return 3;
        sk_config cfg;
        if (sk_config_from_store(st, test_ctx(), &cfg, err, sizeof err)) { fprintf(stderr, "config: %s\n", err); return 4; }
        if (getenv("SAKMT_KV_Q8")) cfg.kv_q8 = 1;
        sk_model *m = sk_model_create(&cfg, st, be);
        if (!m) return 5;
        int toks[256], nt = 0, split = atoi(argv[5]);
        for (char *p = argv[3]; *p && nt < 256; ) { toks[nt++] = (int)strtol(p, &p, 10); if (*p == ',') p++; }
        if (split < 1 || split > nt) return 7;
        int rows = split == nt ? 1 : nt - split;
        float *all = malloc((size_t)rows * cfg.vocab * 4);
        int fail = 0;
        if (split == nt) fail = sk_forward_batch(m, toks, nt, 0, all) != 0;
        else {
            fail = sk_forward_batch(m, toks, split, 0, NULL) != 0;
            for (int i = split; i < nt && !fail; i++) fail = sk_forward(m, toks[i], i, all + (size_t)(i - split) * cfg.vocab) != 0;
        }
        sk_store_stats ss = sk_store_get_stats(st);
        printf("misses=%llu evictions=%llu\n", (unsigned long long)ss.misses, (unsigned long long)ss.evictions);
        int rc = fail ? 6 : (spit(argv[4], all, (size_t)rows * cfg.vocab * 4) ? 2 : 0);
        sk_model_free(m); sk_store_close(st); free(all); return rc;
    }
    if (argc >= 4 && !strcmp(argv[1], "q8quant")) {      /* q8quant in.f32 out.q8 : مكمّم ملف floats */
        FILE *f = fopen(argv[2], "rb"); if (!f) return 2;
        fseek(f, 0, SEEK_END); long n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
        float *x = malloc((size_t)n * 4); if (fread(x, 4, (size_t)n, f) != (size_t)n) return 2; fclose(f);
        unsigned char *o = malloc((size_t)(n / 32) * 34); sk_quant_q8_0(x, o, n);
        FILE *g = fopen(argv[3], "wb"); fwrite(o, 1, (size_t)(n / 32) * 34, g); fclose(g);
        free(x); free(o); return 0;
    }
    if (argc >= 5 && !strcmp(argv[1], "forward")) {
        sk_register_opencl();
        sk_register_vulkan();
    sk_register_cpu_ref();
        const sk_backend *be = sk_select_backend(NULL);
        if (!be || be->init((size_t)1 << 30)) return 2;
        sk_store_cfg sc; memset(&sc, 0, sizeof sc);
        sc.ram_budget = argc >= 6 ? (size_t)strtoull(argv[5], NULL, 10) : ((size_t)1 << 40);
        sc.backend = be;
        char err[256];
        sk_store *st = sk_store_open_ex(argv[2], &sc, err, sizeof err);
        if (!st) { fprintf(stderr, "open: %s\n", err); return 3; }
        sk_config cfg;
        if (sk_config_from_store(st, test_ctx(), &cfg, err, sizeof err)) { fprintf(stderr, "config: %s\n", err); sk_store_close(st); return 4; }
        if (getenv("SAKMT_KV_Q8")) cfg.kv_q8 = 1;
        sk_model *m = sk_model_create(&cfg, st, be);
        if (!m) { fprintf(stderr, "model create failed\n"); sk_store_close(st); return 5; }
        int toks[256], nt = 0;
        for (char *p = argv[3]; *p && nt < 256; ) { toks[nt++] = (int)strtol(p, &p, 10); if (*p == ',') p++; }
        float *all = malloc((size_t)nt * cfg.vocab * 4);
        int fail = 0;
        for (int i = 0; i < nt && !fail; i++)
            if (sk_forward(m, toks[i], i, all + (size_t)i * cfg.vocab)) { fprintf(stderr, "forward failed at %d\n", i); fail = 1; }
        sk_store_stats ss = sk_store_get_stats(st);
        long hwm_kb = -1;
        { FILE *sf = fopen("/proc/self/status", "r"); char ln[256];       /* أعلى RSS وصلتله العملية */
          while (sf && fgets(ln, sizeof ln, sf)) if (!strncmp(ln, "VmHWM:", 6)) hwm_kb = atol(ln + 6);
          if (sf) fclose(sf); }
        printf("misses=%llu evictions=%llu hwm_kb=%ld peak_ram=%zu\n", (unsigned long long)ss.misses, (unsigned long long)ss.evictions, hwm_kb, ss.peak_ram);
        int rc = fail ? 6 : (spit(argv[4], all, (size_t)nt * cfg.vocab * 4) ? 2 : 0);
        sk_model_free(m); sk_store_close(st); free(all); return rc;
    }
    if (argc >= 3 && !strcmp(argv[1], "config")) {
        sk_store_cfg sc; memset(&sc, 0, sizeof sc); sc.ram_budget = (size_t)1 << 30;
        char err[256]; sk_config cfg;
        sk_store *st = sk_store_open_ex(argv[2], &sc, err, sizeof err);
        if (!st) { printf("OPEN-FAIL %s\n", err); return 3; }
        if (sk_config_from_store(st, test_ctx(), &cfg, err, sizeof err)) { printf("REJECT %s\n", err); sk_store_close(st); return 4; }
        printf("OK dim=%d layers=%d heads=%d kv=%d vocab=%d ffn=%d\n", cfg.dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.vocab, cfg.ffn_dim);
        sk_store_close(st); return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "lookup")) {
        sk_store_cfg sc; memset(&sc, 0, sizeof sc); sc.ram_budget = (size_t)1 << 30;
        sk_store *st = sk_store_open(argv[2], &sc);
        if (!st) return 3;
        int n = atoi(argv[3]); char nm[64]; int bad = 0;
        if (sk_store_count(st) != n) { fprintf(stderr, "count %d != %d\n", sk_store_count(st), n); bad++; }
        for (int i = n - 1; i >= 0; i--) {          /* ترتيب عكسي عمداً */
            sk_tensor t; snprintf(nm, sizeof nm, "t.%d", i);
            if (sk_store_get(st, nm, &t) || t.dtype != SK_DT_F32 || t.shape[0] != 2 || t.shape[1] != 32 || ((float *)t.data)[0] != (float)i) bad++;
        }
        sk_tensor dummy;
        if (sk_store_get(st, "t.nope", &dummy) == 0) bad++;
        sk_store_close(st);
        return bad ? 5 : 0;
    }
    if (argc >= 4 && (!strcmp(argv[1], "tokenize0") || !strcmp(argv[1], "roundtrip0"))) {
        sk_store_cfg sc; memset(&sc, 0, sizeof sc); sc.ram_budget = (size_t)1 << 30;
        char err[256];
        sk_store *st = sk_store_open_ex(argv[2], &sc, err, sizeof err);
        if (!st) { fprintf(stderr, "open: %s\n", err); return 3; }
        sk_tok *tk = sk_tok_from_store(st, err, sizeof err);
        if (!tk) { fprintf(stderr, "tok: %s\n", err); sk_store_close(st); return 4; }
        size_t len; char *txt = (char *)slurp(argv[3], &len);
        if (!txt) return 2;
        txt = (char *)realloc(txt, len + 1); txt[len] = 0;
        int rt = !strcmp(argv[1], "roundtrip0");
        int ps = argc > 4 ? atoi(argv[4]) : 0, ab = argc > 5 ? atoi(argv[5]) : 0;
        int *ids = (int *)malloc((len + 64) * sizeof(int));
        char *outb = (char *)malloc(len * 600 + 16);
        for (size_t p = 0; p < len; ) {
            size_t l = strlen(txt + p);
            int n = sk_tok_encode_ex(tk, txt + p, rt ? 0 : ab, rt ? 0 : ps, ids, (int)len + 64);
            if (rt) {
                int dl = n < 0 ? -1 : sk_tok_decode(tk, ids, n, outb, len * 600 + 16);
                printf("%d\n", dl == (int)l && !memcmp(outb, txt + p, l));
            } else {
                if (n < 0) printf("ERR");
                for (int i = 0; i < n; i++) printf(i ? " %d" : "%d", ids[i]);
                printf("\n");
            }
            p += l + 1;
        }
        free(ids); free(outb); free(txt); sk_tok_free(tk); sk_store_close(st);
        return 0;
    }
    if (argc >= 4 && (!strcmp(argv[1], "tokenize") || !strcmp(argv[1], "detok"))) {
        sk_store_cfg sc; memset(&sc, 0, sizeof sc); sc.ram_budget = (size_t)1 << 30;
        char err[256];
        sk_store *st = sk_store_open_ex(argv[2], &sc, err, sizeof err);
        if (!st) { fprintf(stderr, "open: %s\n", err); return 3; }
        sk_tok *tk = sk_tok_from_store(st, err, sizeof err);
        if (!tk) { fprintf(stderr, "tok: %s\n", err); sk_store_close(st); return 4; }
        size_t len; char *txt = (char *)slurp(argv[3], &len);
        if (!txt) return 2;
        txt = (char *)realloc(txt, len + 1); txt[len] = 0;
        int tokenize = !strcmp(argv[1], "tokenize");
        int *ids = (int *)malloc((len + 16) * sizeof(int));
        char *outb = (char *)malloc(len * 600 + 16);
        for (char *line = txt; line < txt + len; ) {
            char *nl = strchr(line, '\n'); if (nl) *nl = 0;
            if (tokenize) {
                int n = sk_tok_encode(tk, line, 1, ids, (int)len + 16);
                for (int i = 0; i < n; i++) printf(i ? " %d" : "%d", ids[i]);
                printf("\n");
            } else {
                int n = 0; char *p = line;
                while (*p) { ids[n++] = (int)strtol(p, &p, 10); while (*p == ' ') p++; }
                int l = sk_tok_decode(tk, ids, n, outb, len * 600 + 16);
                fwrite(outb, 1, (size_t)l, stdout); printf("\n");
            }
            line = nl ? nl + 1 : txt + len;
        }
        free(ids); free(outb); free(txt); sk_tok_free(tk); sk_store_close(st);
        return 0;
    }
    fprintf(stderr, "usage error\n");
    return 2;
}

/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * sk_gen: توليد نص / شات من ملف GGUF بنواة Sakmt.
 *   sk_gen model.gguf --prompt "text" [-n 32] [خيارات]
 *   sk_gen model.gguf --chat [--system "..."] [--prompt "رسالة أولى"]   (من غير --prompt: بيقرا سطور من stdin)
 *
 * خيارات: --ram-mb N  --ctx N  --threads N  --kv f32|q8  --ids  --no-batch
 *   sampling: --temp T --top-k K --top-p P --min-p P --repeat-penalty R --repeat-last-n N
 *             --freq-penalty F --presence-penalty P --seed S     (--temp 0 = greedy، وهو الافتراضي)
 *   --stop STR (ممكن يتكرر)   --template NAME|JINJA-SOURCE (غير الـ template بتاع الموديل)
 * في --chat الـ template بيتاخد من tokenizer.chat_template (أو --template) والتوليد بيقف عند token نهاية الدور. */
#define _GNU_SOURCE
#include "../core/sakmt.h"
#include "../core/model.h"
#include "../core/tokenizer.h"
#include "../core/sampler.h"
#include "../core/chat.h"
#include "../core/session.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAX_STOPS 16
#define MAX_MSGS 256

static void usage(void) {
    fprintf(stderr,
        "usage: sk_gen model.gguf (--prompt TEXT | --chat [--system TEXT] [--prompt TEXT])\n"
        "       [-n N] [--ram-mb N] [--vram-mb N] [--vram-mb N] [--ctx N] [--threads N] [--kv f32|q8] [--ids] [--no-batch]\n"
        "       [--temp T] [--top-k K] [--top-p P] [--min-p P] [--repeat-penalty R] [--repeat-last-n N]\n"
        "       [--freq-penalty F] [--presence-penalty P] [--seed S] [--stop STR]... [--template NAME]\n");
}

static int emit_file(void *ud, const char *p, size_t n) { fwrite(p, 1, n, (FILE *)ud); fflush((FILE *)ud); return 0; }

static char *dupstr(const char *s) { size_t n = strlen(s) + 1; char *p = (char *)malloc(n); if (p) memcpy(p, s, n); return p; }

int main(int argc, char **argv) {
    const char *path = NULL, *prompt = NULL, *system_msg = NULL, *tmpl_arg = NULL;
    double vram_mb = 0; int n_gen = 32, ctx = 2048, show_ids = 0, chat = 0, kv_q8 = 0, use_batch = 1;
    double ram_mb = 0;
    sk_sampler_cfg sc_ = sk_sampler_default_cfg();
    const char *stops[MAX_STOPS]; int nstops = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i]; int more = i + 1 < argc;
        if (!strcmp(a, "--prompt") && more) prompt = argv[++i];
        else if (!strcmp(a, "--system") && more) system_msg = argv[++i];
        else if (!strcmp(a, "--template") && more) tmpl_arg = argv[++i];
        else if (!strcmp(a, "--chat")) chat = 1;
        else if (!strcmp(a, "-n") && more) n_gen = atoi(argv[++i]);
        else if (!strcmp(a, "--ctx") && more) ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--ram-mb") && more) ram_mb = atof(argv[++i]);
        else if (!strcmp(a, "--vram-mb") && more) vram_mb = atof(argv[++i]);
        else if (!strcmp(a, "--temp") && more) sc_.temperature = (float)atof(argv[++i]);
        else if (!strcmp(a, "--top-k") && more) sc_.top_k = atoi(argv[++i]);
        else if (!strcmp(a, "--top-p") && more) sc_.top_p = (float)atof(argv[++i]);
        else if (!strcmp(a, "--min-p") && more) sc_.min_p = (float)atof(argv[++i]);
        else if (!strcmp(a, "--repeat-penalty") && more) sc_.repeat_penalty = (float)atof(argv[++i]);
        else if (!strcmp(a, "--repeat-last-n") && more) sc_.repeat_last_n = atoi(argv[++i]);
        else if (!strcmp(a, "--freq-penalty") && more) sc_.freq_penalty = (float)atof(argv[++i]);
        else if (!strcmp(a, "--presence-penalty") && more) sc_.presence_penalty = (float)atof(argv[++i]);
        else if (!strcmp(a, "--seed") && more) sc_.seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(a, "--stop") && more) { if (nstops < MAX_STOPS) stops[nstops++] = argv[++i]; else { fprintf(stderr, "too many --stop\n"); return 2; } }
        else if (!strcmp(a, "--kv") && more) {
            const char *v = argv[++i];
            if (!strcmp(v, "q8")) kv_q8 = 1; else if (!strcmp(v, "f32")) kv_q8 = 0;
            else { fprintf(stderr, "--kv must be f32 or q8\n"); return 2; }
        }
        else if (!strcmp(a, "--threads") && more) sk_cpu_set_threads(atoi(argv[++i]));
        else if (!strcmp(a, "--ids")) show_ids = 1;
        else if (!strcmp(a, "--no-batch")) use_batch = 0;
        else if (a[0] != '-' && !path) path = a;
        else { fprintf(stderr, "unknown argument: %s\n", a); usage(); return 2; }
    }
    if (!path || (!chat && !prompt)) { usage(); return 2; }
    if (n_gen < 1) n_gen = 1;

    sk_register_opencl();
    sk_register_vulkan();
    sk_register_cpu_ref();
    const sk_backend *be = sk_select_backend(NULL);
    if (!be || be->init(vram_mb > 0 ? (size_t)(vram_mb * 1048576.0) : 0)) { fprintf(stderr, "no backend\n"); return 1; }
    sk_store_cfg sc; memset(&sc, 0, sizeof sc);
    sc.ram_budget = ram_mb > 0 ? (size_t)(ram_mb * 1048576.0) : ((size_t)1 << 40);
    sc.backend = be;
    char err[256];
    sk_store *st = sk_store_open_ex(path, &sc, err, sizeof err);
    if (!st) { fprintf(stderr, "open failed: %s\n", err); return 1; }
    sk_config cfg;
    if (sk_config_from_store(st, ctx, &cfg, err, sizeof err)) { fprintf(stderr, "unsupported model: %s\n", err); return 1; }
    if (kv_q8) {
        if (cfg.head_dim % 32) { fprintf(stderr, "--kv q8 needs head_dim multiple of 32 (this model: %d)\n", cfg.head_dim); return 1; }
        cfg.kv_q8 = 1;
    }
    sk_tok *tok = sk_tok_from_store(st, err, sizeof err);
    if (!tok) { fprintf(stderr, "tokenizer: %s\n", err); return 1; }
    if (sk_tok_n_vocab(tok) != cfg.vocab) { fprintf(stderr, "tokenizer size (%d) != model vocab (%d)\n", sk_tok_n_vocab(tok), cfg.vocab); return 1; }
    sk_model *m = sk_model_create(&cfg, st, be);
    if (!m) { fprintf(stderr, "cannot create model\n"); return 1; }
    sk_sampler *smp = sk_sampler_new(&sc_, cfg.vocab);
    if (!smp) { fprintf(stderr, "cannot create sampler\n"); return 1; }

    sk_session *ses = sk_session_new(m, &cfg, tok, use_batch);
    int *gen = (int *)malloc((size_t)n_gen * sizeof(int));
    if (!ses || !gen) { fprintf(stderr, "out of memory\n"); return 1; }

    int rc = 0, hit = 0;
    if (!chat) {
        size_t cap = strlen(prompt) + 8;
        int *ids = (int *)malloc(cap * sizeof(int));
        int np = sk_tok_encode(tok, prompt, sk_tok_add_bos(tok), ids, (int)cap);
        if (np < 0) { fprintf(stderr, "tokenization failed\n"); return 1; }
        if (np == 0) { fprintf(stderr, "empty prompt and no BOS token\n"); return 1; }
        if (np >= cfg.max_seq) { fprintf(stderr, "prompt (%d tokens) does not fit in context (%d)\n", np, cfg.max_seq); return 1; }
        int ng = sk_session_generate(ses, ids, np, n_gen, smp, stops, nstops, emit_file, stdout, gen, &hit);
        if (ng < 0) rc = 1;
        else {
            printf("\n");
            if (show_ids) { fprintf(stderr, "ids:"); for (int i = 0; i < ng; i++) fprintf(stderr, " %d", gen[i]); fprintf(stderr, "\n"); }
        }
        free(ids);
    } else {
        const char *tmpl = tmpl_arg ? tmpl_arg : sk_store_meta_str(st, "tokenizer.chat_template");
        if (!tmpl) { fprintf(stderr, "this model has no tokenizer.chat_template; pass --template NAME (chatml, llama3, gemma, ...)\n"); return 1; }
        if (!tmpl_arg && !sk_chat_detect(tmpl)) { fprintf(stderr, "chat template not recognized by the core; pass --template NAME (chatml, llama2, llama3, gemma, phi3, zephyr, mistral-v1/v3/v7)\n"); return 1; }
        sk_chat_msg msgs[MAX_MSGS]; int nm = 0;
        char *owned[MAX_MSGS]; int nown = 0;
        if (system_msg) { msgs[nm].role = "system"; msgs[nm].content = system_msg; nm++; }
        size_t tcap = 1 << 16;
        char *text = (char *)malloc(tcap);
        char *line = NULL; size_t lcap = 0;
        int first = 1;
        for (;;) {
            const char *user = NULL;
            if (first && prompt) user = prompt;
            else {
                if (isatty(0)) { fputs("> ", stdout); fflush(stdout); }
                ssize_t r = getline(&line, &lcap, stdin);
                if (r < 0) break;
                while (r > 0 && (line[r - 1] == '\n' || line[r - 1] == '\r')) line[--r] = 0;
                if (!r) continue;
                user = line;
            }
            if (nm + 2 > MAX_MSGS) { fprintf(stderr, "conversation too long\n"); break; }
            char *u = dupstr(user); owned[nown++] = u;
            msgs[nm].role = "user"; msgs[nm].content = u; nm++;
            int tl = sk_chat_apply(tmpl, msgs, nm, 1, text, tcap);
            while (tl >= (int)tcap) { tcap *= 2; text = (char *)realloc(text, tcap); tl = sk_chat_apply(tmpl, msgs, nm, 1, text, tcap); }
            if (tl < 0) { fprintf(stderr, "chat template failed (unsupported role order?)\n"); rc = 1; break; }
            size_t icap = (size_t)tl + 16;
            int *ids = (int *)malloc(icap * sizeof(int));
            int np = sk_tok_encode_ex(tok, text, 0, 1, ids, (int)icap);
            if (np <= 0) { fprintf(stderr, "tokenization failed\n"); free(ids); rc = 1; break; }
            /* الـ template مفيهوش BOS: لو الموديل محتاجه (llama2/gemma …) ضيفه في الأول */
            if (sk_tok_add_bos(tok) && sk_tok_bos(tok) >= 0 && ids[0] != sk_tok_bos(tok)) {
                memmove(ids + 1, ids, (size_t)np * sizeof(int)); ids[0] = sk_tok_bos(tok); np++;
            }
            if (np + 1 >= cfg.max_seq) { fprintf(stderr, "conversation (%d tokens) does not fit in context (%d)\n", np, cfg.max_seq); free(ids); rc = 1; break; }
            int budget = cfg.max_seq - np; if (budget > n_gen) budget = n_gen;
            /* نجمّع الرد في buffer علشان نحطه في التاريخ */
            char *rb = NULL; size_t rl = 0;
            FILE *mem = open_memstream(&rb, &rl);
            int ng = mem ? sk_session_generate(ses, ids, np, budget, smp, stops, nstops, emit_file, mem, gen, &hit) : -1;
            if (mem) fclose(mem);
            if (ng < 0) { free(rb); free(ids); rc = 1; break; }
            fwrite(rb, 1, rl, stdout); fputc('\n', stdout); fflush(stdout);
            if (show_ids) { fprintf(stderr, "ids:"); for (int i = 0; i < ng; i++) fprintf(stderr, " %d", gen[i]); fprintf(stderr, "\n"); }
            char *a = (char *)malloc(rl + 1); memcpy(a, rb, rl); a[rl] = 0; free(rb); owned[nown++] = a;
            msgs[nm].role = "assistant"; msgs[nm].content = a; nm++;
            free(ids);
            first = 0;
            if (prompt) break;           /* --prompt مع --chat = دور واحد */
        }
        for (int i = 0; i < nown; i++) free(owned[i]);
        free(text); free(line);
    }
    sk_store_stats ss = sk_store_get_stats(st);
    fprintf(stderr, "[disk reads %.1f MB, peak ram %.1f MB, evictions %llu%s, backend %s]\n", ss.bytes_read / 1048576.0, ss.peak_ram / 1048576.0, (unsigned long long)ss.evictions, kv_q8 ? ", kv q8" : "", be->name);
    free(gen); sk_session_free(ses); sk_sampler_free(smp); sk_model_free(m); sk_tok_free(tok); sk_store_close(st);
    return rc;
}

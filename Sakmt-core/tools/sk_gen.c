/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * sk_gen: توليد نص من ملف GGUF (llama dense) بنواة Sakmt.
 *   sk_gen model.gguf --prompt "text" [-n 32] [--ram-mb N] [--ctx N] [--temp T] [--seed S] [--threads N] [--ids]
 * --temp 0 (الافتراضي) = greedy. --ram-mb بيحدد ميزانية الرامات للأوزان. */
#include "../core/sakmt.h"
#include "../core/model.h"
#include "../core/tokenizer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_s;
static double rnd(void) {            /* xorshift64* */
    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
    return (double)((rng_s * 2685821657736338717ull) >> 11) / 9007199254740992.0;
}

static int sample(const float *lg, int n, float temp) {
    int best = 0;
    for (int i = 1; i < n; i++) if (lg[i] > lg[best]) best = i;
    if (temp <= 0) return best;
    double sum = 0, *p = (double *)malloc((size_t)n * sizeof(double));
    if (!p) return best;
    for (int i = 0; i < n; i++) { p[i] = exp((double)(lg[i] - lg[best]) / temp); sum += p[i]; }
    double r = rnd() * sum, acc = 0; int pick = best;
    for (int i = 0; i < n; i++) { acc += p[i]; if (r < acc) { pick = i; break; } }
    free(p);
    return pick;
}

int main(int argc, char **argv) {
    const char *path = NULL, *prompt = "";
    int n_gen = 32, ctx = 2048, show_ids = 0;
    double ram_mb = 0; float temp = 0; uint64_t seed = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ram-mb") && i + 1 < argc) ram_mb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) sk_cpu_set_threads(atoi(argv[++i]));
        else if (!strcmp(argv[i], "--ids")) show_ids = 1;
        else if (argv[i][0] != '-' && !path) path = argv[i];
        else { fprintf(stderr, "unknown argument: %s\n", argv[i]); return 2; }
    }
    if (!path) { fprintf(stderr, "usage: sk_gen model.gguf --prompt TEXT [-n N] [--ram-mb N] [--ctx N] [--temp T] [--seed S] [--threads N] [--ids]\n"); return 2; }
    rng_s = seed ? seed : 1;

    sk_register_cpu_ref();
    const sk_backend *be = sk_select_backend(NULL);
    if (!be || be->init(0)) { fprintf(stderr, "no backend\n"); return 1; }
    sk_store_cfg sc; memset(&sc, 0, sizeof sc);
    sc.ram_budget = ram_mb > 0 ? (size_t)(ram_mb * 1048576.0) : ((size_t)1 << 40);
    sc.backend = be;
    char err[256];
    sk_store *st = sk_store_open_ex(path, &sc, err, sizeof err);
    if (!st) { fprintf(stderr, "open failed: %s\n", err); return 1; }
    sk_config cfg;
    if (sk_config_from_store(st, ctx, &cfg, err, sizeof err)) { fprintf(stderr, "unsupported model: %s\n", err); return 1; }
    sk_tok *tok = sk_tok_from_store(st, err, sizeof err);
    if (!tok) { fprintf(stderr, "tokenizer: %s\n", err); return 1; }
    if (sk_tok_n_vocab(tok) != cfg.vocab) { fprintf(stderr, "tokenizer size (%d) != model vocab (%d)\n", sk_tok_n_vocab(tok), cfg.vocab); return 1; }
    sk_model *m = sk_model_create(&cfg, st, be);
    if (!m) { fprintf(stderr, "cannot create model\n"); return 1; }

    size_t cap = strlen(prompt) + 8;
    int *ids = (int *)malloc(cap * sizeof(int));
    int np = sk_tok_encode(tok, prompt, 1, ids, (int)cap);
    if (np < 0) { fprintf(stderr, "tokenization failed\n"); return 1; }
    if (np == 0) { fprintf(stderr, "empty prompt and no BOS token\n"); return 1; }
    if (np >= cfg.max_seq) { fprintf(stderr, "prompt (%d tokens) does not fit in context (%d)\n", np, cfg.max_seq); return 1; }

    float *lg = (float *)malloc((size_t)cfg.vocab * sizeof(float));
    int pos = 0, gen[4096], ng = 0;
    for (; pos < np - 1; pos++) if (sk_forward(m, ids[pos], pos, NULL)) { fprintf(stderr, "forward failed\n"); return 1; }
    int cur = ids[np - 1], eos = sk_tok_eos(tok);
    if (n_gen > 4096) n_gen = 4096;
    while (ng < n_gen && pos < cfg.max_seq) {
        if (sk_forward(m, cur, pos, lg)) { fprintf(stderr, "forward failed\n"); return 1; }
        pos++;
        int nx = sample(lg, cfg.vocab, temp);
        if (nx == eos) break;
        gen[ng++] = nx; cur = nx;
    }
    char *txt = (char *)malloc(ng * 512 + 8);
    sk_tok_decode(tok, gen, ng, txt, (size_t)ng * 512 + 8);
    printf("%s\n", txt);
    if (show_ids) { fprintf(stderr, "ids:"); for (int i = 0; i < ng; i++) fprintf(stderr, " %d", gen[i]); fprintf(stderr, "\n"); }
    sk_store_stats ss = sk_store_get_stats(st);
    fprintf(stderr, "[disk reads %.1f MB, peak ram %.1f MB, evictions %llu]\n", ss.bytes_read / 1048576.0, ss.peak_ram / 1048576.0, (unsigned long long)ss.evictions);
    free(txt); free(lg); free(ids); sk_model_free(m); sk_tok_free(tok); sk_store_close(st);
    return 0;
}

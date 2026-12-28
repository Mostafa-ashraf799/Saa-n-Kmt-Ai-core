/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#include "chat.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static const char *const NAMES[] = {"chatml", "llama2", "llama2-sys", "llama2-sys-bos", "llama2-sys-strip", "llama3", "gemma",
                                    "phi3", "zephyr", "mistral-v1", "mistral-v3", "mistral-v3-tekken", "mistral-v7"};

static int has(const char *s, const char *needle) { return strstr(s, needle) != NULL; }

const char *sk_chat_detect(const char *t) {
    if (!t) return NULL;
    for (size_t i = 0; i < sizeof NAMES / sizeof NAMES[0]; i++) if (!strcmp(t, NAMES[i])) return NAMES[i];
    if (has(t, "<|im_start|>")) return (has(t, "<|im_sep|>") || has(t, "<end_of_utterance>")) ? NULL : "chatml";
    if (!strncmp(t, "mistral", 7) || has(t, "[INST]")) {
        if (has(t, "[SYSTEM_PROMPT]")) return "mistral-v7";
        if (has(t, "' [INST] ' + system_message") || has(t, "[AVAILABLE_TOOLS]")) {
            if (has(t, " [INST]")) return "mistral-v1";
            if (has(t, "\"[INST]\"")) return "mistral-v3-tekken";
            return "mistral-v3";
        }
        if (has(t, "content.strip()")) return "llama2-sys-strip";
        if (has(t, "bos_token + '[INST]")) return "llama2-sys-bos";
        if (has(t, "<<SYS>>")) return "llama2-sys";
        return "llama2";
    }
    if (has(t, "<|assistant|>") && has(t, "<|end|>")) return "phi3";
    if (has(t, "[gMASK]<sop>")) return NULL;                       /* chatglm4: مش مدعوم */
    if (has(t, "<|assistant|>") && has(t, "<|user|>")) return NULL;  /* falcon3 / glm-edge: مش مدعومين */
    if (has(t, "<|user|>") && has(t, "<|endoftext|>")) return "zephyr";
    if (has(t, "bos_token + message['role']")) return NULL;         /* monarch */
    if (has(t, "<start_of_turn>")) return "gemma";
    if (has(t, "<|start_header_id|>") && has(t, "<|end_header_id|>")) return "llama3";
    return NULL;
}

typedef struct { char *p; size_t n, cap; size_t total; } sb_t;
static void put(sb_t *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++, b->total++) if (b->n + 1 < b->cap) b->p[b->n++] = s[i];
}
static void puts_(sb_t *b, const char *s) { put(b, s, strlen(s)); }

/* trim بنفس isspace بتاع C */
static void put_trim(sb_t *b, const char *s) {
    size_t n = strlen(s), i = 0;
    while (i < n && isspace((unsigned char)s[i])) i++;
    while (n > i && isspace((unsigned char)s[n - 1])) n--;
    put(b, s + i, n - i);
}
static void put_msg(sb_t *b, const char *s, int trim) { if (trim) put_trim(b, s); else puts_(b, s); }

int sk_chat_apply(const char *name, const sk_chat_msg *m, int n, int add_ass, char *out, size_t cap) {
    sb_t b = { out, 0, cap, 0 };
    const char *t = sk_chat_detect(name);
    if (!t) return -1;
    if (!strcmp(t, "chatml")) {
        for (int i = 0; i < n; i++) { puts_(&b, "<|im_start|>"); puts_(&b, m[i].role); puts_(&b, "\n"); puts_(&b, m[i].content); puts_(&b, "<|im_end|>\n"); }
        if (add_ass) puts_(&b, "<|im_start|>assistant\n");
    } else if (!strcmp(t, "phi3")) {
        for (int i = 0; i < n; i++) { puts_(&b, "<|"); puts_(&b, m[i].role); puts_(&b, "|>\n"); puts_(&b, m[i].content); puts_(&b, "<|end|>\n"); }
        if (add_ass) puts_(&b, "<|assistant|>\n");
    } else if (!strcmp(t, "zephyr")) {
        for (int i = 0; i < n; i++) { puts_(&b, "<|"); puts_(&b, m[i].role); puts_(&b, "|>\n"); puts_(&b, m[i].content); puts_(&b, "<|endoftext|>\n"); }
        if (add_ass) puts_(&b, "<|assistant|>\n");
    } else if (!strcmp(t, "llama3")) {
        for (int i = 0; i < n; i++) {
            puts_(&b, "<|start_header_id|>"); puts_(&b, m[i].role); puts_(&b, "<|end_header_id|>\n\n");
            put_trim(&b, m[i].content); puts_(&b, "<|eot_id|>");
        }
        if (add_ass) puts_(&b, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else if (!strcmp(t, "gemma")) {
        char *sys = (char *)calloc(1, 1); size_t sl = 0;
        for (int i = 0; i < n; i++) {
            if (!strcmp(m[i].role, "system")) {                    /* gemma ما عندوش system: بنلزقها في أول رسالة مستخدم */
                sb_t tmp = { NULL, 0, 0, 0 }; (void)tmp;
                const char *s = m[i].content; size_t len = strlen(s), a = 0;
                while (a < len && isspace((unsigned char)s[a])) a++;
                while (len > a && isspace((unsigned char)s[len - 1])) len--;
                sys = (char *)realloc(sys, sl + (len - a) + 1); memcpy(sys + sl, s + a, len - a); sl += len - a; sys[sl] = 0;
                continue;
            }
            const char *role = !strcmp(m[i].role, "assistant") ? "model" : m[i].role;
            puts_(&b, "<start_of_turn>"); puts_(&b, role); puts_(&b, "\n");
            if (sl && strcmp(role, "model")) { puts_(&b, sys); puts_(&b, "\n\n"); sl = 0; sys[0] = 0; }
            put_trim(&b, m[i].content); puts_(&b, "<end_of_turn>\n");
        }
        free(sys);
        if (add_ass) puts_(&b, "<start_of_turn>model\n");
    } else if (!strcmp(t, "mistral-v7")) {
        for (int i = 0; i < n; i++) {
            if (!strcmp(m[i].role, "system")) { puts_(&b, "[SYSTEM_PROMPT] "); puts_(&b, m[i].content); puts_(&b, "[/SYSTEM_PROMPT]"); }
            else if (!strcmp(m[i].role, "user")) { puts_(&b, "[INST] "); puts_(&b, m[i].content); puts_(&b, "[/INST]"); }
            else { puts_(&b, " "); puts_(&b, m[i].content); puts_(&b, "</s>"); }
        }
    } else if (!strncmp(t, "mistral-v", 9)) {                        /* v1 / v3 / v3-tekken */
        const char *lead = !strcmp(t, "mistral-v1") ? " " : "";
        const char *trail = !strcmp(t, "mistral-v3-tekken") ? "" : " ";
        int trim_asst = !strcmp(t, "mistral-v3"), inside = 0;
        for (int i = 0; i < n; i++) {
            if (!inside) { puts_(&b, lead); puts_(&b, "[INST]"); puts_(&b, trail); inside = 1; }
            if (!strcmp(m[i].role, "system")) { puts_(&b, m[i].content); puts_(&b, "\n\n"); }
            else if (!strcmp(m[i].role, "user")) { puts_(&b, m[i].content); puts_(&b, lead); puts_(&b, "[/INST]"); }
            else { puts_(&b, trail); put_msg(&b, m[i].content, trim_asst); puts_(&b, "</s>"); inside = 0; }
        }
    } else {                                                        /* llama2 وتنويعاته */
        int sys_ok = strcmp(t, "llama2") != 0, bos_in = !strcmp(t, "llama2-sys-bos"), strip = !strcmp(t, "llama2-sys-strip");
        int inside = 1;
        puts_(&b, "[INST] ");
        for (int i = 0; i < n; i++) {
            if (!inside) { inside = 1; puts_(&b, bos_in ? "<s>[INST] " : "[INST] "); }
            if (!strcmp(m[i].role, "system")) {
                if (sys_ok) { puts_(&b, "<<SYS>>\n"); put_msg(&b, m[i].content, strip); puts_(&b, "\n<</SYS>>\n\n"); }
                else { put_msg(&b, m[i].content, strip); puts_(&b, "\n"); }
            } else if (!strcmp(m[i].role, "user")) {
                put_msg(&b, m[i].content, strip); puts_(&b, " [/INST]");
            } else {
                put_msg(&b, m[i].content, strip); puts_(&b, "</s>"); inside = 0;
            }
        }
    }
    if (cap) out[b.n < cap ? b.n : cap - 1] = 0;
    return (int)b.total;
}

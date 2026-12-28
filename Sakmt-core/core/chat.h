/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_CHAT_H
#define SAKMT_CHAT_H
#include <stddef.h>

/* chat templates: مفيش Jinja هنا. بنكتشف نوع الـ template من نص tokenizer.chat_template بنفس قواعد
 * llama.cpp (علامات مميزة جواه)، وبنطبّق الصيغة الجاهزة. المدعوم:
 * chatml, llama2, llama2-sys, llama2-sys-bos, llama2-sys-strip, llama3, gemma, phi3, zephyr,
 * mistral-v1, mistral-v3, mistral-v3-tekken, mistral-v7.
 * الناتج ما بيتضمنش BOS (الـ tokenizer بيضيفه حسب metadata)؛ حوّله لـ tokens بـ parse_special=1. */
typedef struct { const char *role, *content; } sk_chat_msg;

/* اسم الصيغة من اسمها أو من نص الـ template؛ NULL لو مش مدعومة */
const char *sk_chat_detect(const char *tmpl);
/* بيكتب النص في out (مقصوص عند cap-1 وبينتهي بـ 0) وبيرجّع الطول الكامل المطلوب، أو -1 لو الاسم مش معروف */
int sk_chat_apply(const char *name, const sk_chat_msg *msgs, int n, int add_assistant, char *out, size_t cap);
#endif

/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_QUANT_H
#define SAKMT_QUANT_H
#include "backend.h"

/* تخطيط البلوكات مطابق لـ ggml (little-endian). عدد العناصر في البلوك
 * وحجمه بالبايت بيتحدد من النوع. 0 = النوع ده مالوش فك عام (Q4_ROW/I8/MXFP4). */
size_t sk_dt_block_elems(sk_dtype dt);
size_t sk_dt_block_bytes(sk_dtype dt);

/* حجم صف فيه cols عنصر بالبايت؛ 0 لو cols مش مضاعف حجم البلوك أو النوع مش مدعوم */
size_t sk_row_bytes(sk_dtype dt, int64_t cols);

/* فك صف كامل (n عنصر، n مضاعف حجم البلوك) إلى float. 0 = نجاح، -1 = خطأ */
int sk_dequant_row(sk_dtype dt, const void *src, float *dst, int64_t n);

uint16_t sk_f32_to_f16(float f);
/* Q8_0 مطابق لـ ggml: n مضاعف 32، حجم الخرج 34 بايت لكل 32 عنصر */
void sk_quant_q8_0(const float *x, void *dst, int64_t n);

float sk_f16_to_f32(uint16_t h);
float sk_bf16_to_f32(uint16_t h);
#endif

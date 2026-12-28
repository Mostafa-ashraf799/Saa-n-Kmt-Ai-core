/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_H
#define SAKMT_H
#include "backend.h"
#include "quant.h"

/* registry */
const sk_backend *sk_select_backend(sk_hw_info *hw_out);
int sk_backend_count(void);

/* planner: يوزع العناصر (طبقات/خبراء) على الطبقات حسب الحرارة */
typedef struct { size_t nbytes; float heat; } sk_plan_item;
typedef struct { size_t vram_bytes; size_t ram_bytes; } sk_budget;
void sk_plan(const sk_plan_item *items, int n, sk_budget b, sk_tier *out);

/* صيغة Q4_ROW الخاصة بنا (مش صيغة colibri):
 * لكل صف: float scale ثم cols/2 بايت، كل بايت = نبلين (قيمة+8).
 * cols لازم يكون زوجي. القيمة = (nibble-8)*scale */
size_t sk_q4_row_stride(int64_t cols);
void   sk_q4_quantize(const float *src, int64_t rows, int64_t cols,
                      unsigned char *dst);

void sk_register_cpu_ref(void);
const sk_backend *sk_cpu_ref_backend(void);
/* backend OpenCL (GPU / iGPU / accelerator) — بيتحمّل libOpenCL بـ dlopen؛ سجّله قبل cpu_ref ليتاخد أولاً لو فيه جهاز.
 * SAKMT_BACKEND=cpu-ref|opencl بيجبر اختيار بعينه. */
void sk_register_opencl(void);
/* backend Vulkan (compute shader، libvulkan بـ dlopen) — SAKMT_BACKEND=vulkan بيجبره؛ SAKMT_VK_ALLOW_CPU=1 بيسمح بأجهزة CPU (lavapipe). */
void sk_register_vulkan(void);
/* عدد threads الـ matmul في backend الـ CPU (0 = تلقائي: SAKMT_THREADS أو عدد الأنوية) */
void sk_cpu_set_threads(int n);
#endif

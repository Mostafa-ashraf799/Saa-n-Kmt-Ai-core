/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa */
#ifndef SAKMT_STORE_H
#define SAKMT_STORE_H
#include "sakmt.h"

#define SK_NAME_MAX 128

typedef struct sk_store sk_store;

typedef enum {
    SK_EV_HIT_VRAM, SK_EV_HIT_RAM, SK_EV_MISS_DISK, SK_EV_EVICT, SK_EV_PROMOTE
} sk_ev_kind;

typedef struct { sk_ev_kind kind; const char *name; size_t nbytes; } sk_event;
typedef void (*sk_trace_fn)(const sk_event *ev, void *user);

typedef struct {
    size_t ram_budget;          /* bytes (الحجم الفعلي في الرامات: f32 بعد التحويل أو المكمّم كما هو) */
    size_t vram_budget;
    int    promote_after;       /* عدد الاستخدامات قبل الترقية لـ VRAM، 0 = أبداً */
    const sk_backend *backend;
    sk_trace_fn trace;
    void  *trace_user;
    int    no_mmap;             /* 1: اقرأ الأوزان بـ pread في الرامات بدل mmap (برضه SAKMT_NO_MMAP=1) */
} sk_store_cfg;

typedef struct {
    uint64_t hits_vram, hits_ram, misses, evictions, promotions, bytes_read;
    size_t ram_used, vram_used, peak_ram, peak_vram;
} sk_store_stats;

sk_store *sk_store_open(const char *path, const sk_store_cfg *cfg);
/* زي اللي فوق، وبيكتب سبب الفشل في err */
sk_store *sk_store_open_ex(const char *path, const sk_store_cfg *cfg, char *err, size_t errcap);
void      sk_store_close(sk_store *s);
/* بيرجع 0 لو نجح. المؤشر في out->data صالح لحد أول sk_store_get بعده. */
int       sk_store_get(sk_store *s, const char *name, sk_tensor *out);
int       sk_store_count(const sk_store *s);
sk_store_stats sk_store_get_stats(const sk_store *s);

/* mmap: أوزان GGUF (والـ F32 المحاذية) بتتقري بدون نسخ من page cache بتاع الـ OS؛ ميزانية الرامات بتفضل
 * بتتحسب بحجم الـ tensor، و"الإخلاء" = madvise(DONTNEED) فالـ RSS الفعلي بيفضل في حدود الميزانية.
 * الناتج مطابق بايت بايت لمسار pread.
 * GGUF: الأوزان بتفضل مكمّلة في الرامات (nbytes = حجمها المكمّم) وtensor.dtype بيقول النوع.
 * شكل الـ tensor = rows x cols (معكوس ترتيب ggml). ميزانية الرامات بالحجم الفعلي. */
int         sk_store_is_gguf(const sk_store *s);
int         sk_store_has(sk_store *s, const char *name);
int         sk_store_shape(sk_store *s, const char *name, int64_t shape[4], int *ndim);
const char *sk_store_name(const sk_store *s, int i);
int         sk_store_meta_has(const sk_store *s, const char *key);
int         sk_store_meta_u64(const sk_store *s, const char *key, uint64_t *v);
int         sk_store_meta_f32(const sk_store *s, const char *key, float *v);
const char *sk_store_meta_str(const sk_store *s, const char *key);
int64_t     sk_store_meta_arr_len(const sk_store *s, const char *key);
/* مصفوفات metadata محفوظة (strings / f32 / أعداد صحيحة صغيرة)؛ NULL لو المفتاح مش موجود أو نوعه مختلف */
const char *const *sk_store_meta_strs(const sk_store *s, const char *key, int64_t *n);
const float       *sk_store_meta_f32s(const sk_store *s, const char *key, int64_t *n);
const int32_t     *sk_store_meta_i32s(const sk_store *s, const char *key, int64_t *n);
#endif

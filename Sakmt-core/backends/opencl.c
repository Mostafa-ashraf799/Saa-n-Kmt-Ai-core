/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * backend OpenCL ("gpu"): الـ matmul على الأوزان المكمّمة بيتنفذ على الجهاز (GPU / iGPU / accelerator)،
 * والأوزان بتتنسخ لـ buffers على الجهاز بميزانية VRAM (LRU) وبتتحرر لما الـ store يطردها من الرامات.
 *
 * - مفيش dependency وقت البناء: libOpenCL بتتحمّل بـ dlopen وقت التشغيل (والإعلانات اللازمة مكتوبة هنا)،
 *   فلو مفيش مكتبة أو جهاز الـ probe بيفشل والنواة بتكمّل على الـ CPU.
 * - الصيغ المدعومة على الجهاز: F32 / F16 / BF16 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q4_K / Q5_K / Q6_K.
 *   أي صيغة تانية (Q4_ROW، MXFP4 …) بتتحسب على الـ CPU.
 * - الجهاز: GPU أولاً ثم ACCELERATOR (بعض الـ NPUs). أجهزة الـ CPU (pocl مثلاً) بتتتجاهل إلا لو
 *   SAKMT_CL_ALLOW_CPU=1. SAKMT_CL_DEVICE=N بيحدد رقم الجهاز في القائمة المجمّعة.
 * - الـ kernel: work-item لكل صف (بيفك كل block مرة ويحسب الـ batch كله)؛ الأولوية للصحة. الترتيب في الجمع
 *   مختلف عن الـ CPU فالنتايج قريبة جداً (~1e-6 نسبي) مش بايت ببايت. */
#include "../core/sakmt.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------- إعلانات OpenCL الأدنى ---------- */
typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong; typedef cl_ulong cl_bitfield;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue, *cl_mem, *cl_program, *cl_kernel, *cl_event;
#define CL_TRUE 1
#define CL_MEM_READ_WRITE (1u << 0)
#define CL_MEM_READ_ONLY (1u << 2)
#define CL_MEM_COPY_HOST_PTR (1u << 5)
#define CL_DEVICE_TYPE_CPU (1u << 1)
#define CL_DEVICE_TYPE_GPU (1u << 2)
#define CL_DEVICE_TYPE_ACCELERATOR (1u << 3)
#define CL_DEVICE_TYPE_ALL 0xFFFFFFFFu
#define CL_DEVICE_TYPE 0x1000
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE 0x1010
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_PROGRAM_BUILD_LOG 0x1183

static struct {
    void *lib;
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_context (*CreateContext)(const void *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
    cl_mem (*CreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*ReleaseKernel)(cl_kernel);
    cl_int (*ReleaseProgram)(cl_program);
    cl_int (*ReleaseCommandQueue)(cl_command_queue);
    cl_int (*ReleaseContext)(cl_context);
} cl;

static int load_cl(void) {
    if (cl.lib) return 0;
    const char *names[] = {"libOpenCL.so.1", "libOpenCL.so", "libOpenCL.dylib", "OpenCL.dll"};
    void *h = NULL;
    for (size_t i = 0; i < sizeof names / sizeof names[0] && !h; i++) h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!h) return -1;
#define L(f) do { *(void **)&cl.f = dlsym(h, "cl" #f); if (!cl.f) { dlclose(h); memset(&cl, 0, sizeof cl); return -1; } } while (0)
    L(GetPlatformIDs); L(GetDeviceIDs); L(GetDeviceInfo); L(CreateContext); L(CreateCommandQueue); L(CreateProgramWithSource);
    L(BuildProgram); L(GetProgramBuildInfo); L(CreateKernel); L(SetKernelArg); L(EnqueueNDRangeKernel); L(EnqueueReadBuffer);
    L(EnqueueWriteBuffer); L(CreateBuffer); L(ReleaseMemObject); L(Finish); L(ReleaseKernel); L(ReleaseProgram);
    L(ReleaseCommandQueue); L(ReleaseContext);
#undef L
    cl.lib = h;
    return 0;
}

/* ---------- kernel (OpenCL C) ---------- */
#define SK_CL_BATCH 32
static const char *const KSRC[] = {
"#define NB 32\n"
"float h2f(uint h){ uint s=(h>>15)<<31, e=(h>>10)&31u, m=h&1023u, b;\n"
"  if(e==0){ if(m==0) b=s; else { int k=-1; do{k++; m<<=1;}while(!(m&1024u)); b=s|((uint)(127-15-k)<<23)|((m&1023u)<<13);} }\n"
"  else if(e==31) b=s|0x7F800000u|(m<<13); else b=s|((e+112u)<<23)|(m<<13);\n"
"  return as_float(b); }\n"
"float rdh(__global const uchar *p){ return h2f((uint)p[0]|((uint)p[1]<<8)); }\n"
"void smk(int j, __global const uchar *q, uchar *d, uchar *m){\n"
"  if(j<4){ *d=q[j]&63; *m=q[j+4]&63; }\n"
"  else { *d=(uchar)((q[j+4]&0xF)|((q[j-4]>>6)<<4)); *m=(uchar)((q[j+4]>>4)|((q[j]>>6)<<4)); } }\n"
,
"/* dt: 0 Q4_0, 1 Q4_1, 2 Q5_0, 3 Q5_1, 4 Q8_0, 5 Q4_K, 6 Q5_K, 7 Q6_K */\n"
"void deq(int dt, __global const uchar *b, float *y){\n"
" switch(dt){\n"
" case 0:{ float d=rdh(b); __global const uchar *qs=b+2; for(int j=0;j<16;j++){ y[j]=((int)(qs[j]&0xF)-8)*d; y[j+16]=((int)(qs[j]>>4)-8)*d; } break; }\n"
" case 1:{ float d=rdh(b), m=rdh(b+2); __global const uchar *qs=b+4; for(int j=0;j<16;j++){ y[j]=(qs[j]&0xF)*d+m; y[j+16]=(qs[j]>>4)*d+m; } break; }\n"
" case 2:{ float d=rdh(b); uint qh=(uint)b[2]|((uint)b[3]<<8)|((uint)b[4]<<16)|((uint)b[5]<<24); __global const uchar *qs=b+6;\n"
"   for(int j=0;j<16;j++){ int x0=(qs[j]&0xF)|(int)(((qh>>j)&1)<<4); int x1=(qs[j]>>4)|(int)(((qh>>(j+16))&1)<<4); y[j]=(x0-16)*d; y[j+16]=(x1-16)*d; } break; }\n"
" case 3:{ float d=rdh(b), m=rdh(b+2); uint qh=(uint)b[4]|((uint)b[5]<<8)|((uint)b[6]<<16)|((uint)b[7]<<24); __global const uchar *qs=b+8;\n"
"   for(int j=0;j<16;j++){ int x0=(qs[j]&0xF)|(int)(((qh>>j)&1)<<4); int x1=(qs[j]>>4)|(int)(((qh>>(j+16))&1)<<4); y[j]=x0*d+m; y[j+16]=x1*d+m; } break; }\n"
" case 4:{ float d=rdh(b); for(int j=0;j<32;j++) y[j]=(float)((char)b[2+j])*d; break; }\n"
" case 5:{ float d=rdh(b), dmin=rdh(b+2); __global const uchar *sc=b+4, *q=b+16; int is=0;\n"
"   for(int j=0;j<256;j+=64){ uchar s1,m1,s2,m2; smk(is,sc,&s1,&m1); smk(is+1,sc,&s2,&m2);\n"
"     float d1=d*s1, mm1=dmin*m1, d2=d*s2, mm2=dmin*m2;\n"
"     for(int l=0;l<32;l++) y[j+l]=d1*(q[l]&0xF)-mm1; for(int l=0;l<32;l++) y[j+32+l]=d2*(q[l]>>4)-mm2; q+=32; is+=2; } break; }\n"
" case 6:{ float d=rdh(b), dmin=rdh(b+2); __global const uchar *sc=b+4, *qh=b+16, *ql=b+48; int is=0; uint u1=1,u2=2;\n"
"   for(int j=0;j<256;j+=64){ uchar s1,m1,s2,m2; smk(is,sc,&s1,&m1); smk(is+1,sc,&s2,&m2);\n"
"     float d1=d*s1, mm1=dmin*m1, d2=d*s2, mm2=dmin*m2;\n"
"     for(int l=0;l<32;l++) y[j+l]=d1*((ql[l]&0xF)+((qh[l]&u1)?16:0))-mm1;\n"
"     for(int l=0;l<32;l++) y[j+32+l]=d2*((ql[l]>>4)+((qh[l]&u2)?16:0))-mm2; ql+=32; is+=2; u1<<=2; u2<<=2; } break; }\n"
" case 7:{ __global const uchar *ql=b, *qh=b+128; __global const char *sc=(__global const char *)(b+192); float d=rdh(b+208);\n"
"   for(int n=0;n<256;n+=128){ for(int l=0;l<32;l++){ int is=l/16;\n"
"     int q1=((ql[l]&0xF)|(((qh[l]>>0)&3)<<4))-32; int q2=((ql[l+32]&0xF)|(((qh[l]>>2)&3)<<4))-32;\n"
"     int q3=((ql[l]>>4)|(((qh[l]>>4)&3)<<4))-32; int q4=((ql[l+32]>>4)|(((qh[l]>>6)&3)<<4))-32;\n"
"     y[n+l]=d*sc[is]*q1; y[n+l+32]=d*sc[is+2]*q2; y[n+l+64]=d*sc[is+4]*q3; y[n+l+96]=d*sc[is+6]*q4; }\n"
"     ql+=64; qh+=32; sc+=8; } break; }\n"
" } }\n",
"/* dt: 0..7 كتل مكمّمة، 8 F32، 9 F16، 10 BF16. be = عناصر الـ block، bb = بايتات الـ block */\n"
"__kernel void mm(__global const uchar *w, __global const float *x, __global float *y, int rows, int cols, int batch, int dt, int be, int bb, ulong rowbytes){\n"
"  int r=get_global_id(0); if(r>=rows) return;\n"
"  __global const uchar *row=w+(ulong)r*rowbytes;\n"
"  float acc[NB]; for(int b=0;b<NB;b++) acc[b]=0.0f;\n"
"  if(dt>=8){\n"
"    for(int c=0;c<cols;c++){ float v;\n"
"      if(dt==8) v=as_float((uint)row[4*c]|((uint)row[4*c+1]<<8)|((uint)row[4*c+2]<<16)|((uint)row[4*c+3]<<24));\n"
"      else if(dt==9) v=h2f((uint)row[2*c]|((uint)row[2*c+1]<<8));\n"
"      else v=as_float(((uint)row[2*c]|((uint)row[2*c+1]<<8))<<16);\n"
"      for(int b=0;b<batch;b++) acc[b]+=v*x[(ulong)b*cols+c]; }\n"
"  } else {\n"
"    float yb[256];\n"
"    int nblk=cols/be;\n"
"    for(int k=0;k<nblk;k++){ deq(dt,row+(ulong)k*bb,yb);\n"
"      for(int b=0;b<batch;b++){ float s=0.0f; __global const float *xb=x+(ulong)b*cols+(ulong)k*be; for(int i=0;i<be;i++) s+=yb[i]*xb[i]; acc[b]+=s; } }\n"
"  }\n"
"  for(int b=0;b<batch;b++) y[(ulong)b*rows+r]=acc[b];\n"
"}\n"
};
#define KSRC_N ((cl_uint)(sizeof KSRC / sizeof KSRC[0]))

/* ---------- حالة الـ backend ---------- */
typedef struct { const void *key; size_t nbytes; cl_mem buf; unsigned long long used; } cache_t;
static struct {
    int ready;
    cl_context ctx; cl_command_queue q; cl_program prog; cl_kernel k; cl_device_id dev;
    char name[64]; size_t mem_total, budget, max_alloc, used; int unified;
    cache_t *c; int nc, cap; unsigned long long tick;
    cl_mem xb, yb; size_t xcap, ycap;
} G;

static int pick_device(cl_platform_id *pl_out, cl_device_id *dev_out, cl_bitfield *type_out) {
    cl_uint np = 0;
    if (cl.GetPlatformIDs(0, NULL, &np) != 0 || np == 0) return -1;
    cl_platform_id *pl = (cl_platform_id *)calloc(np, sizeof *pl);
    if (!pl) return -1;
    cl.GetPlatformIDs(np, pl, NULL);
    const char *allow = getenv("SAKMT_CL_ALLOW_CPU"), *sel = getenv("SAKMT_CL_DEVICE");
    int want = sel && *sel ? atoi(sel) : -1, idx = 0, found = 0, best_rank = -1;
    for (cl_uint p = 0; p < np; p++) {
        cl_uint nd = 0;
        if (cl.GetDeviceIDs(pl[p], CL_DEVICE_TYPE_ALL, 0, NULL, &nd) != 0 || nd == 0) continue;
        cl_device_id *ds = (cl_device_id *)calloc(nd, sizeof *ds);
        if (!ds) continue;
        cl.GetDeviceIDs(pl[p], CL_DEVICE_TYPE_ALL, nd, ds, NULL);
        for (cl_uint d = 0; d < nd; d++, idx++) {
            cl_bitfield ty = 0;
            cl.GetDeviceInfo(ds[d], CL_DEVICE_TYPE, sizeof ty, &ty, NULL);
            int rank = (ty & CL_DEVICE_TYPE_GPU) ? 3 : (ty & CL_DEVICE_TYPE_ACCELERATOR) ? 2 : (allow && *allow && *allow != '0') || want >= 0 ? 1 : 0;
            if (want >= 0) { if (idx == want) { *pl_out = pl[p]; *dev_out = ds[d]; *type_out = ty; found = 1; } continue; }
            if (rank > best_rank && rank > 0) { best_rank = rank; *pl_out = pl[p]; *dev_out = ds[d]; *type_out = ty; found = 1; }
        }
        free(ds);
    }
    free(pl);
    return found ? 0 : -1;
}

static void cache_drop(int i) {
    cl.ReleaseMemObject(G.c[i].buf);
    G.used -= G.c[i].nbytes;
    G.c[i] = G.c[--G.nc];
}

static int setup(void) {
    if (G.ready) return 0;
    if (load_cl()) return -1;
    cl_platform_id pl; cl_bitfield ty = 0; cl_int e;
    if (pick_device(&pl, &G.dev, &ty)) return -1;
    memset(G.name, 0, sizeof G.name);
    cl.GetDeviceInfo(G.dev, CL_DEVICE_NAME, sizeof G.name - 1, G.name, NULL);
    cl_ulong gm = 0, ma = 0; cl_uint um = 0;
    cl.GetDeviceInfo(G.dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gm, &gm, NULL);
    cl.GetDeviceInfo(G.dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof ma, &ma, NULL);
    cl.GetDeviceInfo(G.dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof um, &um, NULL);
    G.mem_total = (size_t)gm; G.max_alloc = (size_t)ma; G.unified = (int)um || (ty & CL_DEVICE_TYPE_CPU);
    G.ctx = cl.CreateContext(NULL, 1, &G.dev, NULL, NULL, &e);
    if (!G.ctx || e) return -1;
    G.q = cl.CreateCommandQueue(G.ctx, G.dev, 0, &e);
    if (!G.q || e) { cl.ReleaseContext(G.ctx); return -1; }
    G.prog = cl.CreateProgramWithSource(G.ctx, KSRC_N, (const char **)KSRC, NULL, &e);
    if (!G.prog || e || cl.BuildProgram(G.prog, 1, &G.dev, "-cl-std=CL1.2", NULL, NULL) != 0) {
        if (G.prog && getenv("SAKMT_CL_DEBUG")) {
            char log[4096] = {0}; cl.GetProgramBuildInfo(G.prog, G.dev, CL_PROGRAM_BUILD_LOG, sizeof log - 1, log, NULL);
            fprintf(stderr, "[opencl] build failed:\n%s\n", log);
        }
        cl.ReleaseCommandQueue(G.q); cl.ReleaseContext(G.ctx); return -1;
    }
    G.k = cl.CreateKernel(G.prog, "mm", &e);
    if (!G.k || e) { cl.ReleaseProgram(G.prog); cl.ReleaseCommandQueue(G.q); cl.ReleaseContext(G.ctx); return -1; }
    G.ready = 1;
    return 0;
}

static int cl_probe(sk_hw_info *o) {
    if (setup()) return -1;
    snprintf(o->name, sizeof o->name, "opencl:%.50s", G.name);
    o->mem_bytes = G.mem_total; o->is_unified = G.unified;
    return 0;
}

static int cl_init(size_t budget) {
    if (setup()) return -1;
    const char *eb = getenv("SAKMT_CL_BUDGET");            /* بايت؛ لتجارب الذاكرة المحدودة */
    if (eb && *eb) budget = (size_t)strtoull(eb, NULL, 10);
    G.budget = budget ? budget : G.mem_total / 10 * 8;     /* بدون ميزانية: 80% من ذاكرة الجهاز */
    if (G.budget > G.mem_total && G.mem_total) G.budget = G.mem_total;
    return 0;
}

static void cl_shutdown(void) {
    if (!G.ready) return;
    while (G.nc) cache_drop(G.nc - 1);
    free(G.c); G.c = NULL; G.cap = 0;
    if (G.xb) cl.ReleaseMemObject(G.xb);
    if (G.yb) cl.ReleaseMemObject(G.yb);
    cl.ReleaseKernel(G.k); cl.ReleaseProgram(G.prog); cl.ReleaseCommandQueue(G.q); cl.ReleaseContext(G.ctx);
    memset(&G, 0, sizeof G);
}

static void cl_evict(sk_tensor *t) {
    if (!G.ready || !t) return;
    for (int i = 0; i < G.nc; i++) if (G.c[i].key == t->data) { cache_drop(i); return; }
}
static int cl_upload(sk_tensor *t) { (void)t; return 0; }       /* بيتنسخ عند أول استخدام */

static int dev_code(sk_dtype dt) {
    switch (dt) {
    case SK_DT_Q4_0: return 0; case SK_DT_Q4_1: return 1; case SK_DT_Q5_0: return 2; case SK_DT_Q5_1: return 3;
    case SK_DT_Q8_0: return 4; case SK_DT_Q4_K: return 5; case SK_DT_Q5_K: return 6; case SK_DT_Q6_K: return 7;
    case SK_DT_F32: return 8; case SK_DT_F16: return 9; case SK_DT_BF16: return 10;
    default: return -1;
    }
}

static int ensure_io(cl_mem *buf, size_t *cap, size_t need, cl_bitfield flags) {
    if (*cap >= need) return 0;
    if (*buf) cl.ReleaseMemObject(*buf);
    cl_int e; size_t n = need + need / 2;
    *buf = cl.CreateBuffer(G.ctx, flags, n, NULL, &e);
    if (!*buf || e) { *buf = NULL; *cap = 0; return -1; }
    *cap = n; return 0;
}

extern const sk_backend *sk_cpu_ref_backend(void);

static int cl_matmul(const sk_tensor *w, const float *x, float *y, int64_t rows, int64_t cols, int64_t batch) {
    if (!w || !w->data || !x || !y || rows <= 0 || cols <= 0 || batch <= 0) return -1;
    int dt = dev_code(w->dtype);
    size_t rb = w->dtype == SK_DT_F32 ? (size_t)cols * 4 : sk_row_bytes(w->dtype, cols);
    const sk_backend *cpu = sk_cpu_ref_backend();
    if (dt < 0 || !G.ready || !rb || rows > 0x7fffffff || cols > 0x7fffffff) return cpu->matmul(w, x, y, rows, cols, batch);
    size_t need = rb * (size_t)rows;
    if (w->nbytes < need) return -1;

    /* buffer الأوزان: من الـ cache أو نسخة جديدة (لو أكبر من الميزانية/الحد الأقصى: نسخة مؤقتة تتحرر بعد الاستخدام) */
    cl_mem wb = NULL; int temp = 0; cl_int e;
    for (int i = 0; i < G.nc; i++)
        if (G.c[i].key == w->data && G.c[i].nbytes == need) { wb = G.c[i].buf; G.c[i].used = ++G.tick; break; }
    if (!wb) {
        if (need > G.max_alloc) return cpu->matmul(w, x, y, rows, cols, batch);
        int cacheable = need <= G.budget;
        while (cacheable && G.used + need > G.budget && G.nc) {      /* LRU */
            int v = 0;
            for (int i = 1; i < G.nc; i++) if (G.c[i].used < G.c[v].used) v = i;
            cache_drop(v);
        }
        wb = cl.CreateBuffer(G.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, need, (void *)w->data, &e);
        if (!wb || e) return cpu->matmul(w, x, y, rows, cols, batch);
        if (cacheable) {
            if (G.nc == G.cap) {
                int nc2 = G.cap ? G.cap * 2 : 256; cache_t *t = (cache_t *)realloc(G.c, (size_t)nc2 * sizeof *t);
                if (!t) { cl.ReleaseMemObject(wb); return -1; }
                G.c = t; G.cap = nc2;
            }
            G.c[G.nc++] = (cache_t){ w->data, need, wb, ++G.tick };
            G.used += need;
        } else temp = 1;
    }
    int rc = 0;
    for (int64_t b0 = 0; b0 < batch && !rc; b0 += SK_CL_BATCH) {
        int nb = (int)(batch - b0 < SK_CL_BATCH ? batch - b0 : SK_CL_BATCH);
        size_t xn = (size_t)nb * (size_t)cols * 4, yn = (size_t)nb * (size_t)rows * 4;
        if (ensure_io(&G.xb, &G.xcap, xn, CL_MEM_READ_ONLY) || ensure_io(&G.yb, &G.ycap, yn, CL_MEM_READ_WRITE)) { rc = -1; break; }
        int irows = (int)rows, icols = (int)cols, ibatch = nb, idt = dt;
        int be = idt >= 8 ? 1 : (int)sk_dt_block_elems(w->dtype), bb = idt >= 8 ? 0 : (int)sk_dt_block_bytes(w->dtype);
        cl_ulong rbu = (cl_ulong)rb;
        if (cl.EnqueueWriteBuffer(G.q, G.xb, CL_TRUE, 0, xn, x + (size_t)b0 * (size_t)cols, 0, NULL, NULL)) { rc = -1; break; }
        cl.SetKernelArg(G.k, 0, sizeof wb, &wb); cl.SetKernelArg(G.k, 1, sizeof G.xb, &G.xb); cl.SetKernelArg(G.k, 2, sizeof G.yb, &G.yb);
        cl.SetKernelArg(G.k, 3, sizeof irows, &irows); cl.SetKernelArg(G.k, 4, sizeof icols, &icols); cl.SetKernelArg(G.k, 5, sizeof ibatch, &ibatch);
        cl.SetKernelArg(G.k, 6, sizeof idt, &idt); cl.SetKernelArg(G.k, 7, sizeof be, &be); cl.SetKernelArg(G.k, 8, sizeof bb, &bb);
        cl.SetKernelArg(G.k, 9, sizeof rbu, &rbu);
        size_t gsz = ((size_t)rows + 63) / 64 * 64, lsz = 64;
        if (cl.EnqueueNDRangeKernel(G.q, G.k, 1, NULL, &gsz, &lsz, 0, NULL, NULL)) { rc = -1; break; }
        /* y: [batch][rows] متصل، فنقرا الشريحة مباشرة في مكانها */
        if (cl.EnqueueReadBuffer(G.q, G.yb, CL_TRUE, 0, yn, y + (size_t)b0 * (size_t)rows, 0, NULL, NULL)) { rc = -1; break; }
    }
    if (temp) cl.ReleaseMemObject(wb);
    return rc;
}

static int cl_rmsnorm(const float *x, const float *g, float *y, int64_t n, float eps) {
    return sk_cpu_ref_backend()->rmsnorm(x, g, y, n, eps);     /* صغير: أسرع على الـ host من round-trip */
}
static int cl_attention(void *st, const float *q, const float *k, const float *v, float *out) {
    (void)st; (void)q; (void)k; (void)v; (void)out; return -1;
}

static const sk_backend OPENCL = {
    .name = "opencl", .probe = cl_probe, .init = cl_init, .shutdown = cl_shutdown,
    .upload = cl_upload, .evict = cl_evict, .matmul = cl_matmul, .rmsnorm = cl_rmsnorm, .attention = cl_attention,
};

void sk_register_opencl(void) { sk_register_backend(&OPENCL); }

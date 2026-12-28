/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright 2026 Mostafa Ashraf Mostafa Eldoushy / KmtAa
 *
 * backend Vulkan ("vulkan"): نفس فكرة backend الـ OpenCL على compute shader (backends/vk_mm.comp، مترجم لـ SPIR-V
 * في backends/vk_spv.h). الأوزان بتتنسخ لـ buffers على الجهاز بميزانية VRAM (LRU) وبتتحرر لما الـ store يطردها.
 *
 * - مفيش dependency وقت البناء: libvulkan بتتحمّل بـ dlopen والإعلانات الأدنى مكتوبة هنا؛ لو مفيش مكتبة أو جهاز
 *   الـ probe بيفشل والنواة بتكمّل على backend تاني.
 * - الصيغ على الجهاز: F32 / F16 / BF16 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q4_K / Q5_K / Q6_K؛ غيرها على الـ CPU.
 * - الجهاز: discrete ثم integrated ثم virtual. أجهزة الـ CPU (lavapipe/llvmpipe) بتتتجاهل إلا لو SAKMT_VK_ALLOW_CPU=1.
 *   SAKMT_VK_DEVICE=N بيحدد رقم الجهاز. SAKMT_VK_BUDGET=بايت لتجارب الذاكرة المحدودة.
 * - الترتيب في الجمع مختلف عن الـ CPU فالنتايج قريبة جداً (~1e-6 نسبي) مش بايت ببايت. */
#include "../core/sakmt.h"
#include "vk_spv.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------- إعلانات Vulkan الأدنى (64-bit handles للـ non-dispatchable دايماً uint64) ---------- */
typedef int32_t VkResult; typedef uint32_t VkFlags; typedef uint64_t VkDeviceSize;
typedef void *VkInstance, *VkPhysicalDevice, *VkDevice, *VkQueue, *VkCommandBuffer;
typedef uint64_t VkBuffer, VkDeviceMemory, VkShaderModule, VkDescriptorSetLayout, VkPipelineLayout, VkPipeline,
                 VkDescriptorPool, VkDescriptorSet, VkCommandPool;
#define VK_WHOLE_SIZE (~0ULL)
typedef struct { uint32_t sType; const void *pNext; const char *pApplicationName; uint32_t applicationVersion; const char *pEngineName; uint32_t engineVersion, apiVersion; } VkApplicationInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; const VkApplicationInfo *pApplicationInfo; uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames; uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames; } VkInstanceCreateInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t queueFamilyIndex, queueCount; const float *pQueuePriorities; } VkDeviceQueueCreateInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo *pQueueCreateInfos; uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames; uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames; const void *pEnabledFeatures; } VkDeviceCreateInfo;
typedef struct { uint32_t flags, heap; } VkMemoryType;
typedef struct { VkDeviceSize size; VkFlags flags; } VkMemoryHeap;
typedef struct { uint32_t typeCount; VkMemoryType types[32]; uint32_t heapCount; VkMemoryHeap heaps[16]; } VkPhysMemProps;
typedef struct { uint32_t queueFlags, queueCount, timestampValidBits, gran[3]; } VkQueueFamilyProps;
typedef struct { VkDeviceSize size, alignment; uint32_t memoryTypeBits; } VkMemoryRequirements;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; VkDeviceSize size; VkFlags usage; uint32_t sharingMode, qfCount; const uint32_t *pQf; } VkBufferCreateInfo;
typedef struct { uint32_t sType; const void *pNext; VkDeviceSize allocationSize; uint32_t memoryTypeIndex; } VkMemoryAllocateInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; size_t codeSize; const uint32_t *pCode; } VkShaderModuleCreateInfo;
typedef struct { uint32_t binding, descriptorType, descriptorCount, stageFlags; const void *pImmutableSamplers; } VkDescriptorSetLayoutBinding;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t bindingCount; const VkDescriptorSetLayoutBinding *pBindings; } VkDescriptorSetLayoutCreateInfo;
typedef struct { uint32_t stageFlags, offset, size; } VkPushConstantRange;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t setLayoutCount; const VkDescriptorSetLayout *pSetLayouts; uint32_t pushConstantRangeCount; const VkPushConstantRange *pPushConstantRanges; } VkPipelineLayoutCreateInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t stage; VkShaderModule module; const char *pName; const void *pSpecializationInfo; } VkPipelineShaderStageCreateInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout; VkPipeline basePipelineHandle; int32_t basePipelineIndex; } VkComputePipelineCreateInfo;
typedef struct { uint32_t type, descriptorCount; } VkDescriptorPoolSize;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t maxSets, poolSizeCount; const VkDescriptorPoolSize *pPoolSizes; } VkDescriptorPoolCreateInfo;
typedef struct { uint32_t sType; const void *pNext; VkDescriptorPool descriptorPool; uint32_t descriptorSetCount; const VkDescriptorSetLayout *pSetLayouts; } VkDescriptorSetAllocateInfo;
typedef struct { VkBuffer buffer; VkDeviceSize offset, range; } VkDescriptorBufferInfo;
typedef struct { uint32_t sType; const void *pNext; VkDescriptorSet dstSet; uint32_t dstBinding, dstArrayElement, descriptorCount, descriptorType; const void *pImageInfo; const VkDescriptorBufferInfo *pBufferInfo; const void *pTexelBufferView; } VkWriteDescriptorSet;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t queueFamilyIndex; } VkCommandPoolCreateInfo;
typedef struct { uint32_t sType; const void *pNext; VkCommandPool commandPool; uint32_t level, commandBufferCount; } VkCommandBufferAllocateInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; const void *pInheritanceInfo; } VkCommandBufferBeginInfo;
typedef struct { uint32_t sType; const void *pNext; uint32_t waitCount; const void *pWait; const void *pStageMask; uint32_t cbCount; const VkCommandBuffer *pCb; uint32_t sigCount; const void *pSig; } VkSubmitInfo;
typedef struct { VkDeviceSize src, dst, size; } VkBufferCopy;
typedef struct { uint32_t sType; const void *pNext; VkFlags srcAccess, dstAccess; } VkMemoryBarrier;

enum { ST_APP = 0, ST_INSTANCE = 1, ST_DQ = 2, ST_DEVICE = 3, ST_SUBMIT = 4, ST_ALLOC = 5, ST_BUFFER = 12, ST_SHADER = 16, ST_STAGE = 18,
       ST_COMPUTE = 29, ST_PLAYOUT = 30, ST_DSL = 32, ST_DPOOL = 33, ST_DSET = 34, ST_WRITE = 35, ST_CPOOL = 39, ST_CBALLOC = 40, ST_CBBEGIN = 42, ST_MBARRIER = 46 };
#define BUF_SRC 1u
#define BUF_DST 2u
#define BUF_STORAGE 0x20u
#define MEM_LOCAL 1u
#define MEM_HOST 2u
#define MEM_COHERENT 4u

static struct {
    void *lib;
    void *(*GetInstanceProcAddr)(VkInstance, const char *);
    void *(*GetDeviceProcAddr)(VkDevice, const char *);
    VkResult (*CreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
    void (*DestroyInstance)(VkInstance, const void *);
    VkResult (*EnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
    void (*GetPhysicalDeviceProperties)(VkPhysicalDevice, void *);
    void (*GetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysMemProps *);
    void (*GetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProps *);
    VkResult (*CreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
    void (*DestroyDevice)(VkDevice, const void *);
    void (*GetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
    VkResult (*CreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
    void (*DestroyShaderModule)(VkDevice, VkShaderModule, const void *);
    VkResult (*CreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
    void (*DestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void *);
    VkResult (*CreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
    void (*DestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void *);
    VkResult (*CreateComputePipelines)(VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
    void (*DestroyPipeline)(VkDevice, VkPipeline, const void *);
    VkResult (*CreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
    void (*DestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void *);
    VkResult (*AllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
    void (*UpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
    VkResult (*CreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
    void (*DestroyCommandPool)(VkDevice, VkCommandPool, const void *);
    VkResult (*AllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
    VkResult (*ResetCommandBuffer)(VkCommandBuffer, VkFlags);
    VkResult (*BeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
    VkResult (*EndCommandBuffer)(VkCommandBuffer);
    void (*CmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
    void (*CmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
    void (*CmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
    void (*CmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
    void (*CmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
    void (*CmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
    VkResult (*QueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, uint64_t);
    VkResult (*QueueWaitIdle)(VkQueue);
    VkResult (*CreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
    void (*DestroyBuffer)(VkDevice, VkBuffer, const void *);
    void (*GetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
    VkResult (*AllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
    void (*FreeMemory)(VkDevice, VkDeviceMemory, const void *);
    VkResult (*BindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkResult (*MapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
    void (*UnmapMemory)(VkDevice, VkDeviceMemory);
} vk;

static int load_vk(void) {
    if (vk.lib) return 0;
    const char *names[] = {"libvulkan.so.1", "libvulkan.so", "libvulkan.dylib", "libMoltenVK.dylib", "vulkan-1.dll"};
    void *h = NULL;
    for (size_t i = 0; i < sizeof names / sizeof names[0] && !h; i++) h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!h) return -1;
    *(void **)&vk.GetInstanceProcAddr = dlsym(h, "vkGetInstanceProcAddr");
    *(void **)&vk.CreateInstance = dlsym(h, "vkCreateInstance");
    if (!vk.GetInstanceProcAddr || !vk.CreateInstance) { dlclose(h); memset(&vk, 0, sizeof vk); return -1; }
    vk.lib = h;
    return 0;
}

#define IL(f) do { *(void **)&vk.f = vk.GetInstanceProcAddr(inst, "vk" #f); if (!vk.f) return -1; } while (0)
#define DL(f) do { *(void **)&vk.f = vk.GetDeviceProcAddr(dev, "vk" #f); if (!vk.f) return -1; } while (0)
static int load_instance_fns(VkInstance inst) {
    IL(DestroyInstance); IL(EnumeratePhysicalDevices); IL(GetPhysicalDeviceProperties); IL(GetPhysicalDeviceMemoryProperties);
    IL(GetPhysicalDeviceQueueFamilyProperties); IL(CreateDevice); IL(GetDeviceProcAddr);
    return 0;
}
static int load_device_fns(VkDevice dev) {
    DL(DestroyDevice); DL(GetDeviceQueue); DL(CreateShaderModule); DL(DestroyShaderModule); DL(CreateDescriptorSetLayout);
    DL(DestroyDescriptorSetLayout); DL(CreatePipelineLayout); DL(DestroyPipelineLayout); DL(CreateComputePipelines); DL(DestroyPipeline);
    DL(CreateDescriptorPool); DL(DestroyDescriptorPool); DL(AllocateDescriptorSets); DL(UpdateDescriptorSets); DL(CreateCommandPool);
    DL(DestroyCommandPool); DL(AllocateCommandBuffers); DL(ResetCommandBuffer); DL(BeginCommandBuffer); DL(EndCommandBuffer);
    DL(CmdBindPipeline); DL(CmdBindDescriptorSets); DL(CmdPushConstants); DL(CmdDispatch); DL(CmdCopyBuffer); DL(CmdPipelineBarrier);
    DL(QueueSubmit); DL(QueueWaitIdle); DL(CreateBuffer); DL(DestroyBuffer); DL(GetBufferMemoryRequirements); DL(AllocateMemory);
    DL(FreeMemory); DL(BindBufferMemory); DL(MapMemory); DL(UnmapMemory);
    return 0;
}

/* ---------- حالة الـ backend ---------- */
typedef struct { VkBuffer buf; VkDeviceMemory mem; size_t size; void *map; } vbuf;
typedef struct { const void *key; size_t nbytes; vbuf b; unsigned long long used; } cache_t;
static struct {
    int ready;
    VkInstance inst; VkPhysicalDevice pd; VkDevice dev; VkQueue q; uint32_t qf;
    VkShaderModule sm; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkDescriptorPool dpool; VkDescriptorSet dset;
    VkCommandPool cpool; VkCommandBuffer cb;
    VkPhysMemProps mp;
    char name[64]; size_t mem_total, budget, max_range; int unified;
    cache_t *c; int nc, cap; unsigned long long tick; size_t used;
    vbuf xb, yb;
} G;
#define MAX_CACHED 3000      /* maxMemoryAllocationCount على أغلب الأجهزة 4096 */

static int find_mem(uint32_t bits, uint32_t want, uint32_t avoid) {
    int best = -1;
    for (uint32_t i = 0; i < G.mp.typeCount; i++) {
        if (!(bits & (1u << i)) || (G.mp.types[i].flags & want) != want) continue;
        if (G.mp.types[i].flags & avoid) { if (best < 0) best = (int)i; continue; }
        return (int)i;
    }
    return best;
}

static int buf_create(vbuf *o, size_t size, VkFlags usage, uint32_t mem_want, uint32_t mem_avoid, int map) {
    memset(o, 0, sizeof *o);
    VkBufferCreateInfo bi = { ST_BUFFER, NULL, 0, (VkDeviceSize)((size + 3) & ~(size_t)3), usage, 0, 0, NULL };
    if (!bi.size) bi.size = 4;
    if (vk.CreateBuffer(G.dev, &bi, NULL, &o->buf) != 0) return -1;
    VkMemoryRequirements mr; vk.GetBufferMemoryRequirements(G.dev, o->buf, &mr);
    int mt = find_mem(mr.memoryTypeBits, mem_want, mem_avoid);
    VkMemoryAllocateInfo ai = { ST_ALLOC, NULL, mr.size, (uint32_t)(mt < 0 ? 0 : mt) };
    if (mt < 0 || vk.AllocateMemory(G.dev, &ai, NULL, &o->mem) != 0) { vk.DestroyBuffer(G.dev, o->buf, NULL); memset(o, 0, sizeof *o); return -1; }
    if (vk.BindBufferMemory(G.dev, o->buf, o->mem, 0) != 0 || (map && vk.MapMemory(G.dev, o->mem, 0, VK_WHOLE_SIZE, 0, &o->map) != 0)) {
        vk.FreeMemory(G.dev, o->mem, NULL); vk.DestroyBuffer(G.dev, o->buf, NULL); memset(o, 0, sizeof *o); return -1;
    }
    o->size = (size_t)bi.size;
    return 0;
}
static void buf_free(vbuf *b) {
    if (!b->buf) return;
    if (b->map) vk.UnmapMemory(G.dev, b->mem);
    vk.FreeMemory(G.dev, b->mem, NULL); vk.DestroyBuffer(G.dev, b->buf, NULL);
    memset(b, 0, sizeof *b);
}
static void cache_drop(int i) {
    buf_free(&G.c[i].b);
    G.used -= G.c[i].nbytes;
    G.c[i] = G.c[--G.nc];
}

static int submit_wait(void) {
    VkSubmitInfo si; memset(&si, 0, sizeof si);
    si.sType = ST_SUBMIT; si.cbCount = 1; si.pCb = &G.cb;
    if (vk.QueueSubmit(G.q, 1, &si, 0) != 0) return -1;
    return vk.QueueWaitIdle(G.q) == 0 ? 0 : -1;
}

static void teardown(void) {
    if (G.dev) {
        if (G.q) vk.QueueWaitIdle(G.q);
        while (G.nc) cache_drop(G.nc - 1);
        free(G.c);
        buf_free(&G.xb); buf_free(&G.yb);
        if (G.cpool) vk.DestroyCommandPool(G.dev, G.cpool, NULL);
        if (G.dpool) vk.DestroyDescriptorPool(G.dev, G.dpool, NULL);
        if (G.pipe) vk.DestroyPipeline(G.dev, G.pipe, NULL);
        if (G.pl) vk.DestroyPipelineLayout(G.dev, G.pl, NULL);
        if (G.dsl) vk.DestroyDescriptorSetLayout(G.dev, G.dsl, NULL);
        if (G.sm) vk.DestroyShaderModule(G.dev, G.sm, NULL);
        vk.DestroyDevice(G.dev, NULL);
    }
    if (G.inst) vk.DestroyInstance(G.inst, NULL);
    memset(&G, 0, sizeof G);
}

static int setup(void) {
    if (G.ready) return 0;
    if (load_vk()) return -1;
    VkApplicationInfo app = { ST_APP, NULL, "sakmt", 1, "sakmt", 1, 1u << 22 };
    VkInstanceCreateInfo ici = { ST_INSTANCE, NULL, 0, &app, 0, NULL, 0, NULL };
    VkInstance inst = NULL;
    if (vk.CreateInstance(&ici, NULL, &inst) != 0 || !inst) return -1;
    G.inst = inst;
    if (load_instance_fns(inst)) { teardown(); return -1; }
    uint32_t np = 0;
    if (vk.EnumeratePhysicalDevices(inst, &np, NULL) != 0 || !np) { teardown(); return -1; }
    VkPhysicalDevice *pds = (VkPhysicalDevice *)calloc(np, sizeof *pds);
    if (!pds) { teardown(); return -1; }
    vk.EnumeratePhysicalDevices(inst, &np, pds);
    const char *allow = getenv("SAKMT_VK_ALLOW_CPU"), *sel = getenv("SAKMT_VK_DEVICE");
    int want = sel && *sel ? atoi(sel) : -1, best = -1, best_rank = 0;
    unsigned char props[1024];
    for (uint32_t i = 0; i < np; i++) {
        memset(props, 0, sizeof props);
        vk.GetPhysicalDeviceProperties(pds[i], props);
        uint32_t ty; memcpy(&ty, props + 16, 4);
        int rank = ty == 2 ? 4 : ty == 1 ? 3 : ty == 3 ? 2 : ((allow && *allow && *allow != '0') || want >= 0) ? 1 : 0;
        if (want >= 0) { if ((int)i == want) best = (int)i; continue; }
        if (rank > best_rank) { best_rank = rank; best = (int)i; }
    }
    if (best < 0) { free(pds); teardown(); return -1; }
    G.pd = pds[best]; free(pds);
    memset(props, 0, sizeof props);
    vk.GetPhysicalDeviceProperties(G.pd, props);
    uint32_t dtype, maxrange; memcpy(&dtype, props + 16, 4); memcpy(&maxrange, props + 296 + 28, 4);
    snprintf(G.name, sizeof G.name, "%.63s", (const char *)(props + 20));
    G.max_range = maxrange;
    memset(&G.mp, 0, sizeof G.mp);
    vk.GetPhysicalDeviceMemoryProperties(G.pd, &G.mp);
    size_t local = 0; int host_local = 0;
    for (uint32_t i = 0; i < G.mp.typeCount; i++) {
        if (G.mp.types[i].flags & MEM_LOCAL) {
            size_t hs = (size_t)G.mp.heaps[G.mp.types[i].heap].size;
            if (hs > local) local = hs;
            if (G.mp.types[i].flags & MEM_HOST) host_local = 1;
        }
    }
    G.mem_total = local; G.unified = dtype == 1 || dtype == 4 || (host_local && dtype != 2);
    uint32_t nq = 0;
    vk.GetPhysicalDeviceQueueFamilyProperties(G.pd, &nq, NULL);
    VkQueueFamilyProps *qp = (VkQueueFamilyProps *)calloc(nq ? nq : 1, sizeof *qp);
    if (!qp) { teardown(); return -1; }
    vk.GetPhysicalDeviceQueueFamilyProperties(G.pd, &nq, qp);
    int qf = -1;
    for (uint32_t i = 0; i < nq && qf < 0; i++) if ((qp[i].queueFlags & 2u) && qp[i].queueCount) qf = (int)i;
    free(qp);
    if (qf < 0) { teardown(); return -1; }
    G.qf = (uint32_t)qf;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo dq = { ST_DQ, NULL, 0, G.qf, 1, &prio };
    VkDeviceCreateInfo dci = { ST_DEVICE, NULL, 0, 1, &dq, 0, NULL, 0, NULL, NULL };
    if (vk.CreateDevice(G.pd, &dci, NULL, &G.dev) != 0 || !G.dev) { G.dev = NULL; teardown(); return -1; }
    if (load_device_fns(G.dev)) { teardown(); return -1; }
    vk.GetDeviceQueue(G.dev, G.qf, 0, &G.q);

    VkShaderModuleCreateInfo smi = { ST_SHADER, NULL, 0, sizeof SK_VK_SPV, SK_VK_SPV };
    VkDescriptorSetLayoutBinding bd[3];
    for (uint32_t i = 0; i < 3; i++) bd[i] = (VkDescriptorSetLayoutBinding){ i, 7, 1, 0x20, NULL };
    VkDescriptorSetLayoutCreateInfo dli = { ST_DSL, NULL, 0, 3, bd };
    VkPushConstantRange pcr = { 0x20, 0, 7 * 4 };
    if (vk.CreateShaderModule(G.dev, &smi, NULL, &G.sm) != 0 || vk.CreateDescriptorSetLayout(G.dev, &dli, NULL, &G.dsl) != 0) { teardown(); return -1; }
    VkPipelineLayoutCreateInfo pli = { ST_PLAYOUT, NULL, 0, 1, &G.dsl, 1, &pcr };
    if (vk.CreatePipelineLayout(G.dev, &pli, NULL, &G.pl) != 0) { teardown(); return -1; }
    VkComputePipelineCreateInfo cpi; memset(&cpi, 0, sizeof cpi);
    cpi.sType = ST_COMPUTE; cpi.stage = (VkPipelineShaderStageCreateInfo){ ST_STAGE, NULL, 0, 0x20, G.sm, "main", NULL }; cpi.layout = G.pl; cpi.basePipelineIndex = -1;
    if (vk.CreateComputePipelines(G.dev, 0, 1, &cpi, NULL, &G.pipe) != 0) { teardown(); return -1; }
    VkDescriptorPoolSize ps = { 7, 3 };
    VkDescriptorPoolCreateInfo dpi = { ST_DPOOL, NULL, 0, 1, 1, &ps };
    if (vk.CreateDescriptorPool(G.dev, &dpi, NULL, &G.dpool) != 0) { teardown(); return -1; }
    VkDescriptorSetAllocateInfo dsa = { ST_DSET, NULL, G.dpool, 1, &G.dsl };
    if (vk.AllocateDescriptorSets(G.dev, &dsa, &G.dset) != 0) { teardown(); return -1; }
    VkCommandPoolCreateInfo cpci = { ST_CPOOL, NULL, 2, G.qf };
    if (vk.CreateCommandPool(G.dev, &cpci, NULL, &G.cpool) != 0) { teardown(); return -1; }
    VkCommandBufferAllocateInfo cba = { ST_CBALLOC, NULL, G.cpool, 0, 1 };
    if (vk.AllocateCommandBuffers(G.dev, &cba, &G.cb) != 0) { teardown(); return -1; }
    G.ready = 1;
    return 0;
}

static int vk_probe(sk_hw_info *o) {
    if (setup()) return -1;
    snprintf(o->name, sizeof o->name, "vulkan:%.50s", G.name);
    o->mem_bytes = G.mem_total; o->is_unified = G.unified;
    return 0;
}

static int vk_init(size_t budget) {
    if (setup()) return -1;
    const char *eb = getenv("SAKMT_VK_BUDGET");
    if (eb && *eb) budget = (size_t)strtoull(eb, NULL, 10);
    G.budget = budget ? budget : G.mem_total / 10 * 8;
    if (G.budget > G.mem_total && G.mem_total) G.budget = G.mem_total;
    return 0;
}
static void vk_shutdown(void) { if (G.ready) teardown(); }

static void vk_evict(sk_tensor *t) {
    if (!G.ready || !t) return;
    for (int i = 0; i < G.nc; i++) if (G.c[i].key == t->data) { cache_drop(i); return; }
}
static int vk_upload(sk_tensor *t) { (void)t; return 0; }

static int dev_code(sk_dtype dt) {
    switch (dt) {
    case SK_DT_Q4_0: return 0; case SK_DT_Q4_1: return 1; case SK_DT_Q5_0: return 2; case SK_DT_Q5_1: return 3;
    case SK_DT_Q8_0: return 4; case SK_DT_Q4_K: return 5; case SK_DT_Q5_K: return 6; case SK_DT_Q6_K: return 7;
    case SK_DT_F32: return 8; case SK_DT_F16: return 9; case SK_DT_BF16: return 10;
    default: return -1;
    }
}

static int ensure_io(vbuf *b, size_t need) {
    if (b->size >= need) return 0;
    buf_free(b);
    return buf_create(b, need + need / 2, BUF_STORAGE, MEM_HOST | MEM_COHERENT, MEM_LOCAL & 0, 1);
}

/* بيرفع الأوزان لـ buffer على الجهاز (device-local لو متاح) عن طريق staging */
static int upload_weights(vbuf *o, const void *data, size_t n) {
    if (buf_create(o, n, BUF_STORAGE | BUF_DST, MEM_LOCAL, MEM_HOST, 0)) return -1;
    vbuf st;
    if (buf_create(&st, n, BUF_SRC, MEM_HOST | MEM_COHERENT, 0, 1)) { buf_free(o); return -1; }
    memcpy(st.map, data, n);
    VkCommandBufferBeginInfo bi = { ST_CBBEGIN, NULL, 1, NULL };
    VkBufferCopy cp = { 0, 0, n };
    int rc = vk.ResetCommandBuffer(G.cb, 0) || vk.BeginCommandBuffer(G.cb, &bi);
    if (!rc) { vk.CmdCopyBuffer(G.cb, st.buf, o->buf, 1, &cp); rc = vk.EndCommandBuffer(G.cb) || submit_wait(); }
    buf_free(&st);
    if (rc) buf_free(o);
    return rc ? -1 : 0;
}

extern const sk_backend *sk_cpu_ref_backend(void);
#define SK_VK_BATCH 32

static int vk_matmul(const sk_tensor *w, const float *x, float *y, int64_t rows, int64_t cols, int64_t batch) {
    if (!w || !w->data || !x || !y || rows <= 0 || cols <= 0 || batch <= 0) return -1;
    int dt = dev_code(w->dtype);
    size_t rb = w->dtype == SK_DT_F32 ? (size_t)cols * 4 : sk_row_bytes(w->dtype, cols);
    const sk_backend *cpu = sk_cpu_ref_backend();
    if (dt < 0 || !G.ready || !rb || rows > 0x7fffffff || cols > 0x7fffffff || rb > 0x7fffffffu) return cpu->matmul(w, x, y, rows, cols, batch);
    size_t need = rb * (size_t)rows;
    if (w->nbytes < need) return -1;
    if (need > 0x7fffffffu || need > G.max_range) return cpu->matmul(w, x, y, rows, cols, batch);

    vbuf tmp; memset(&tmp, 0, sizeof tmp);
    VkBuffer wb = 0; int temp = 0;
    for (int i = 0; i < G.nc; i++)
        if (G.c[i].key == w->data && G.c[i].nbytes == need) { wb = G.c[i].b.buf; G.c[i].used = ++G.tick; break; }
    if (!wb) {
        int cacheable = need <= G.budget;
        while (cacheable && ((G.used + need > G.budget && G.nc) || G.nc >= MAX_CACHED)) {      /* LRU */
            int v = 0;
            for (int i = 1; i < G.nc; i++) if (G.c[i].used < G.c[v].used) v = i;
            cache_drop(v);
        }
        if (upload_weights(&tmp, w->data, need)) return cpu->matmul(w, x, y, rows, cols, batch);
        wb = tmp.buf;
        if (cacheable) {
            if (G.nc == G.cap) {
                int nc2 = G.cap ? G.cap * 2 : 256; cache_t *t = (cache_t *)realloc(G.c, (size_t)nc2 * sizeof *t);
                if (!t) { buf_free(&tmp); return -1; }
                G.c = t; G.cap = nc2;
            }
            G.c[G.nc++] = (cache_t){ w->data, need, tmp, ++G.tick };
            G.used += need;
        } else temp = 1;
    }
    int rc = 0;
    for (int64_t b0 = 0; b0 < batch && !rc; b0 += SK_VK_BATCH) {
        int nb = (int)(batch - b0 < SK_VK_BATCH ? batch - b0 : SK_VK_BATCH);
        size_t xn = (size_t)nb * (size_t)cols * 4, yn = (size_t)nb * (size_t)rows * 4;
        if (ensure_io(&G.xb, xn) || ensure_io(&G.yb, yn)) { rc = -1; break; }
        memcpy(G.xb.map, x + (size_t)b0 * (size_t)cols, xn);
        VkDescriptorBufferInfo di[3] = { { wb, 0, VK_WHOLE_SIZE }, { G.xb.buf, 0, VK_WHOLE_SIZE }, { G.yb.buf, 0, VK_WHOLE_SIZE } };
        VkWriteDescriptorSet wr[3];
        for (uint32_t i = 0; i < 3; i++) wr[i] = (VkWriteDescriptorSet){ ST_WRITE, NULL, G.dset, i, 0, 1, 7, NULL, &di[i], NULL };
        vk.UpdateDescriptorSets(G.dev, 3, wr, 0, NULL);
        uint32_t pc[7] = { (uint32_t)rows, (uint32_t)cols, (uint32_t)nb, (uint32_t)dt,
                           dt >= 8 ? 1u : (uint32_t)sk_dt_block_elems(w->dtype), dt >= 8 ? 0u : (uint32_t)sk_dt_block_bytes(w->dtype), (uint32_t)rb };
        VkCommandBufferBeginInfo bi = { ST_CBBEGIN, NULL, 1, NULL };
        VkMemoryBarrier mb = { ST_MBARRIER, NULL, 0x40u, 0x2000u };       /* shader write -> host read */
        if (vk.ResetCommandBuffer(G.cb, 0) || vk.BeginCommandBuffer(G.cb, &bi)) { rc = -1; break; }
        vk.CmdBindPipeline(G.cb, 1, G.pipe);
        vk.CmdBindDescriptorSets(G.cb, 1, G.pl, 0, 1, &G.dset, 0, NULL);
        vk.CmdPushConstants(G.cb, G.pl, 0x20, 0, sizeof pc, pc);
        vk.CmdDispatch(G.cb, ((uint32_t)rows + 63u) / 64u, 1, 1);
        vk.CmdPipelineBarrier(G.cb, 0x800u, 0x4000u, 0, 1, &mb, 0, NULL, 0, NULL);
        if (vk.EndCommandBuffer(G.cb) || submit_wait()) { rc = -1; break; }
        memcpy(y + (size_t)b0 * (size_t)rows, G.yb.map, yn);
    }
    if (temp) buf_free(&tmp);
    return rc;
}

static int vk_rmsnorm(const float *x, const float *g, float *y, int64_t n, float eps) {
    return sk_cpu_ref_backend()->rmsnorm(x, g, y, n, eps);
}
static int vk_attention(void *st, const float *q, const float *k, const float *v, float *out) {
    (void)st; (void)q; (void)k; (void)v; (void)out; return -1;
}

static const sk_backend VULKAN = {
    .name = "vulkan", .probe = vk_probe, .init = vk_init, .shutdown = vk_shutdown,
    .upload = vk_upload, .evict = vk_evict, .matmul = vk_matmul, .rmsnorm = vk_rmsnorm, .attention = vk_attention,
};

void sk_register_vulkan(void) { sk_register_backend(&VULKAN); }

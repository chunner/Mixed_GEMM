#include <emmintrin.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>
#include <time.h>

#include <linux/limits.h>
#include <sys/stat.h>

#include "driver/device.h"
#include "log.h"
#include "memory.h"
#include "pci.h"
#include "xmmult_mixed.h"
#include "xmmult_mixed_hw.h"

typedef __uint128_t MEM_TYPE;

// #define MAX_N 64
// #define MAX_K 3072
// #define MAX_M 3072
#define MAX_A 64 * 3072 * 4 // 768 KB
#define MAX_B 3072 * 3072 * 4 // 9 MB
#define MAX_B_CACHE XMMULT_MIXED_BCACHE_CAPACITY_BYTES // device-side cache pool for packed B slots
#define MAX_C 64 * 3072 * 4 // 768 KB

static size_t align_up_size(size_t value, size_t align) {
    if (align == 0) {
        return value;
    }
    size_t mask = align - 1;
    return (value + mask) & ~mask;
}

static int is_valid_bslot(const XMmult_mixed *InstancePtr, int slot_id) {
    return slot_id >= 0 && slot_id < InstancePtr->bcache_slot_count;
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ULL + (uint64_t) ts.tv_nsec;
}

static void profile_stats_clear(XMmult_mixed_ProfileStats *stats) {
    if (stats == NULL) {
        return;
    }
    memset(stats, 0, sizeof(*stats));
}

static void profile_stats_commit(XMmult_mixed *InstancePtr, const XMmult_mixed_ProfileStats *call_stats) {
    XMmult_mixed_ProfileStats *agg;
    if (InstancePtr == NULL || call_stats == NULL) {
        return;
    }

    agg = &InstancePtr->profile_stats;
    agg->exec_count += 1;
    agg->exec_bslot_count += call_stats->last_used_bslot ? 1 : 0;
    agg->total_ns += call_stats->last_total_ns;
    agg->copy_a_ns += call_stats->last_copy_a_ns;
    agg->copy_b_ns += call_stats->last_copy_b_ns;
    agg->wait_idle_ns += call_stats->last_wait_idle_ns;
    agg->program_regs_ns += call_stats->last_program_regs_ns;
    agg->kernel_wait_ns += call_stats->last_kernel_wait_ns;
    agg->copy_c_ns += call_stats->last_copy_c_ns;

    agg->last_total_ns = call_stats->last_total_ns;
    agg->last_copy_a_ns = call_stats->last_copy_a_ns;
    agg->last_copy_b_ns = call_stats->last_copy_b_ns;
    agg->last_wait_idle_ns = call_stats->last_wait_idle_ns;
    agg->last_program_regs_ns = call_stats->last_program_regs_ns;
    agg->last_kernel_wait_ns = call_stats->last_kernel_wait_ns;
    agg->last_copy_c_ns = call_stats->last_copy_c_ns;
    agg->last_a_size = call_stats->last_a_size;
    agg->last_b_size = call_stats->last_b_size;
    agg->last_c_size = call_stats->last_c_size;
    agg->last_m = call_stats->last_m;
    agg->last_n = call_stats->last_n;
    agg->last_k = call_stats->last_k;
    agg->last_mode = call_stats->last_mode;
    agg->last_used_bslot = call_stats->last_used_bslot;
}

static int xmmult_mixed_execute_core(
    XMmult_mixed *InstancePtr,
    const uintptr_t A,
    u64 B_phy_addr,
    const uintptr_t C,
    const int M,
    const int N,
    const int K,
    const int mode,
    const size_t A_size,
    const size_t C_size,
    XMmult_mixed_ProfileStats *call_stats
) {
    uint64_t t0;

    if (A_size > 0) {
        t0 = monotonic_ns();
        memcpy((void *) InstancePtr->dma_A.virt, (void *) A, A_size);
        if (call_stats != NULL) {
            call_stats->last_copy_a_ns = monotonic_ns() - t0;
        }
    }

    t0 = monotonic_ns();
    while (!XMmult_mixed_IsIdle(InstancePtr));
    if (call_stats != NULL) {
        call_stats->last_wait_idle_ns = monotonic_ns() - t0;
    }

    t0 = monotonic_ns();
    XMmult_mixed_Set_A_mem(InstancePtr, InstancePtr->dma_A.phy);
    XMmult_mixed_Set_B_mem(InstancePtr, B_phy_addr);
    XMmult_mixed_Set_C_mem(InstancePtr, InstancePtr->dma_C.phy);
    XMmult_mixed_Set_M(InstancePtr, M);
    XMmult_mixed_Set_N(InstancePtr, N);
    XMmult_mixed_Set_K(InstancePtr, K);
    XMmult_mixed_Set_mode(InstancePtr, mode);
    _mm_mfence();

    XMmult_mixed_Start(InstancePtr);
    _mm_mfence();
    if (call_stats != NULL) {
        call_stats->last_program_regs_ns = monotonic_ns() - t0;
    }

    t0 = monotonic_ns();
    while (!XMmult_mixed_IsDone(InstancePtr));
    if (call_stats != NULL) {
        call_stats->last_kernel_wait_ns = monotonic_ns() - t0;
    }
    _mm_mfence();

    if (C_size > 0) {
        t0 = monotonic_ns();
        memcpy((void *) C, (void *) InstancePtr->dma_C.virt, C_size);
        if (call_stats != NULL) {
            call_stats->last_copy_c_ns = monotonic_ns() - t0;
        }
    }

    _mm_mfence();
    return 0;
}

int is_device_iommu_enabled(const char *pci_addr) {
    char path[256];
    struct stat st;

    // 构造路径: /sys/bus/pci/devices/0000:3b:00.0/iommu_group
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/iommu_group", pci_addr);

    // 检查该符号链接是否存在
    if (lstat(path, &st) == 0) {
        // 文件存在，说明该设备在 IOMMU 组中
        return 1;
    }
    
    return 0;
}

XMmult_mixed *xmmult_mixed_device_init(const char *pci_addr) {
    ixy_log_init("xmmult_mixed.log");

    if (is_device_iommu_enabled(pci_addr) == 1) {
        int vfio_fd = vfio_init(pci_addr);
        if (vfio_fd != -1) {
            info("IOMMU/VFIO mode enabled. Container FD: %d", vfio_fd);
            set_vfio_container(vfio_fd);
        }
    } else {
        remove_driver(pci_addr);
        info("No IOMMU group found for device %s. Running in Legacy (Hugepages) mode.", pci_addr);
    }

    XMmult_mixed *InstancePtr = calloc(1, sizeof(XMmult_mixed));
    InstancePtr->Control_BaseAddress = (u64) pci_map_resource(pci_addr);
    InstancePtr->dma_A = memory_allocate_dma(MAX_A, 1);
    InstancePtr->dma_B = memory_allocate_dma(MAX_B, 1);
    InstancePtr->dma_B_cache = memory_allocate_dma(MAX_B_CACHE, 1);
    InstancePtr->dma_C = memory_allocate_dma(MAX_C, 1); 

    InstancePtr->IsReady = XIL_COMPONENT_IS_READY;
    InstancePtr->bcache_next_offset = 0;
    InstancePtr->bcache_slot_count = 0;
    memset(InstancePtr->bcache_slot_offset, 0, sizeof(InstancePtr->bcache_slot_offset));
    memset(InstancePtr->bcache_slot_size, 0, sizeof(InstancePtr->bcache_slot_size));
    memset(InstancePtr->bcache_slot_loaded, 0, sizeof(InstancePtr->bcache_slot_loaded));
    profile_stats_clear(&InstancePtr->profile_stats);
    XMmult_mixed_InterruptGlobalDisable(InstancePtr);
    XMmult_mixed_DisableAutoRestart(InstancePtr);
    _mm_mfence();
    return InstancePtr;
}
int xmmult_mixed_execute(XMmult_mixed *InstancePtr, const uintptr_t A, const uintptr_t B, const uintptr_t C,
    const int M, const int N, const int K, const int mode,
    const size_t A_size, const size_t B_size, const size_t C_size) {
    XMmult_mixed_ProfileStats call_stats;
    uint64_t t_total;

    // Avoid per-call logging in the hot path unless explicitly enabled.
#ifdef XMMULT_MIXED_TRACE_EXECUTE
    info("xmmult_mixed_execute called with M=%d, N=%d, K=%d, mode=%d", M, N, K, mode);
#endif

    profile_stats_clear(&call_stats);
    call_stats.last_m = (u32) M;
    call_stats.last_n = (u32) N;
    call_stats.last_k = (u32) K;
    call_stats.last_mode = (u32) mode;
    call_stats.last_a_size = (u64) A_size;
    call_stats.last_b_size = (u64) B_size;
    call_stats.last_c_size = (u64) C_size;
    call_stats.last_used_bslot = 0;
    t_total = monotonic_ns();

    // Copy data to device memory.
    // Passing A_size/B_size == 0 can be used by future callers to reuse the corresponding DMA buffer.
    if (B_size > 0) {
        uint64_t t0 = monotonic_ns();
        memcpy((void *) InstancePtr->dma_B.virt, (void *) B, B_size);
        call_stats.last_copy_b_ns = monotonic_ns() - t0;
    }

    {
        int rc = xmmult_mixed_execute_core(
            InstancePtr,
            A,
            InstancePtr->dma_B.phy,
            C,
            M,
            N,
            K,
            mode,
            A_size,
            C_size,
            &call_stats
        );
        call_stats.last_total_ns = monotonic_ns() - t_total;
        profile_stats_commit(InstancePtr, &call_stats);
        return rc;
    }
}

void xmmult_mixed_profile_reset(XMmult_mixed *InstancePtr) {
    if (InstancePtr == NULL) {
        return;
    }
    profile_stats_clear(&InstancePtr->profile_stats);
}

int xmmult_mixed_bcache_reset(XMmult_mixed *InstancePtr) {
    if (InstancePtr == NULL) {
        return -1;
    }
    InstancePtr->bcache_next_offset = 0;
    InstancePtr->bcache_slot_count = 0;
    memset(InstancePtr->bcache_slot_offset, 0, sizeof(InstancePtr->bcache_slot_offset));
    memset(InstancePtr->bcache_slot_size, 0, sizeof(InstancePtr->bcache_slot_size));
    memset(InstancePtr->bcache_slot_loaded, 0, sizeof(InstancePtr->bcache_slot_loaded));
    return 0;
}

int xmmult_mixed_bcache_alloc_slot(XMmult_mixed *InstancePtr, const size_t B_size, const size_t align) {
    if (InstancePtr == NULL || B_size == 0) {
        return -1;
    }
    if (InstancePtr->bcache_slot_count >= XMMULT_MIXED_BCACHE_MAX_SLOTS) {
        return -1;
    }

    size_t aligned_offset = align_up_size(InstancePtr->bcache_next_offset, align == 0 ? 64 : align);
    if (aligned_offset + B_size > MAX_B_CACHE) {
        return -1;
    }

    int slot_id = InstancePtr->bcache_slot_count++;
    InstancePtr->bcache_slot_offset[slot_id] = aligned_offset;
    InstancePtr->bcache_slot_size[slot_id] = B_size;
    InstancePtr->bcache_slot_loaded[slot_id] = 0;
    InstancePtr->bcache_next_offset = aligned_offset + B_size;
    return slot_id;
}

int xmmult_mixed_bcache_load_slot(XMmult_mixed *InstancePtr, const int slot_id, const uintptr_t B, const size_t B_size) {
    if (InstancePtr == NULL || B == 0) {
        return -1;
    }
    if (!is_valid_bslot(InstancePtr, slot_id)) {
        return -1;
    }
    if (B_size > InstancePtr->bcache_slot_size[slot_id]) {
        return -1;
    }

    size_t offset = InstancePtr->bcache_slot_offset[slot_id];
    memcpy((void *) ((uintptr_t) InstancePtr->dma_B_cache.virt + offset), (void *) B, B_size);
    InstancePtr->bcache_slot_loaded[slot_id] = 1;
    InstancePtr->profile_stats.bcache_load_count += 1;
    _mm_mfence();
    return 0;
}

int xmmult_mixed_execute_bslot(XMmult_mixed *InstancePtr, const uintptr_t A, const int slot_id, const uintptr_t C,
    const int M, const int N, const int K, const int mode,
    const size_t A_size, const size_t C_size) {
    XMmult_mixed_ProfileStats call_stats;
    uint64_t t_total;

    if (InstancePtr == NULL) {
        return -1;
    }
    if (!is_valid_bslot(InstancePtr, slot_id)) {
        return -1;
    }
    if (InstancePtr->bcache_slot_loaded[slot_id] == 0) {
        return -1;
    }

    profile_stats_clear(&call_stats);
    call_stats.last_m = (u32) M;
    call_stats.last_n = (u32) N;
    call_stats.last_k = (u32) K;
    call_stats.last_mode = (u32) mode;
    call_stats.last_a_size = (u64) A_size;
    call_stats.last_b_size = (u64) InstancePtr->bcache_slot_size[slot_id];
    call_stats.last_c_size = (u64) C_size;
    call_stats.last_used_bslot = 1;
    t_total = monotonic_ns();

    {
        u64 b_phy = InstancePtr->dma_B_cache.phy + InstancePtr->bcache_slot_offset[slot_id];
        int rc = xmmult_mixed_execute_core(
            InstancePtr,
            A,
            b_phy,
            C,
            M,
            N,
            K,
            mode,
            A_size,
            C_size,
            &call_stats
        );
        call_stats.last_total_ns = monotonic_ns() - t_total;
        profile_stats_commit(InstancePtr, &call_stats);
        return rc;
    }
}

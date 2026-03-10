// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2024.2 (64-bit)
// Tool Version Limit: 2024.11
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2024 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
#ifndef XMMULT_MIXED_H
#define XMMULT_MIXED_H

#ifdef __cplusplus
extern "C" {
#endif

    /***************************** Include Files *********************************/
#ifndef __linux__
#include "xil_types.h"
#include "xil_assert.h"
#include "xstatus.h"
#include "xil_io.h"
#else
#include <stdint.h>
#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stddef.h>
#endif
#include "xmmult_mixed_hw.h"
#include "memory.h"

// Device-side B cache configuration (host DMA memory, no HLS changes required).
// DistilBERT all transformer linear weights typically fit well within this range in INT8/INT4,
// and FP16 usually fits with headroom as well.
#define XMMULT_MIXED_BCACHE_MAX_SLOTS 512
#define XMMULT_MIXED_BCACHE_CAPACITY_BYTES (256UL * 1024UL * 1024UL)

/**************************** Type Definitions ******************************/
#ifdef __linux__
    typedef uint8_t u8;
    typedef uint16_t u16;
    typedef uint32_t u32;
    typedef uint64_t u64;
#else
    typedef struct {
#ifdef SDT
        char *Name;
#else
        u16 DeviceId;
#endif
        u64 Control_BaseAddress;
    } XMmult_mixed_Config;
#endif

    // typedef struct {
    //     u64 Control_BaseAddress;
    //     u32 IsReady;
    // } XMmult_mixed;
    typedef struct {
        u64 exec_count;
        u64 exec_bslot_count;
        u64 bcache_load_count;
        u64 total_ns;
        u64 copy_a_ns;
        u64 copy_b_ns;
        u64 wait_idle_ns;
        u64 program_regs_ns;
        u64 kernel_wait_ns;
        u64 copy_c_ns;
        u64 last_total_ns;
        u64 last_copy_a_ns;
        u64 last_copy_b_ns;
        u64 last_wait_idle_ns;
        u64 last_program_regs_ns;
        u64 last_kernel_wait_ns;
        u64 last_copy_c_ns;
        u64 last_a_size;
        u64 last_b_size;
        u64 last_c_size;
        u32 last_m;
        u32 last_n;
        u32 last_k;
        u32 last_mode;
        u32 last_used_bslot;
    } XMmult_mixed_ProfileStats;

    typedef struct {
        u64 Control_BaseAddress;
        u32 IsReady;
        struct dma_memory dma_A;
        struct dma_memory dma_B;
        struct dma_memory dma_B_cache;
        struct dma_memory dma_C;
        size_t bcache_next_offset;
        int bcache_slot_count;
        size_t bcache_slot_offset[XMMULT_MIXED_BCACHE_MAX_SLOTS];
        size_t bcache_slot_size[XMMULT_MIXED_BCACHE_MAX_SLOTS];
        u8 bcache_slot_loaded[XMMULT_MIXED_BCACHE_MAX_SLOTS];
        XMmult_mixed_ProfileStats profile_stats;
    } XMmult_mixed;

    typedef u32 word_type;

    /***************** Macros (Inline Functions) Definitions *********************/
#ifndef __linux__
#define XMmult_mixed_WriteReg(BaseAddress, RegOffset, Data) \
    Xil_Out32((BaseAddress) + (RegOffset), (u32)(Data))
#define XMmult_mixed_ReadReg(BaseAddress, RegOffset) \
    Xil_In32((BaseAddress) + (RegOffset))
#else
#define XMmult_mixed_WriteReg(BaseAddress, RegOffset, Data) \
    *(volatile u32*)((BaseAddress) + (RegOffset)) = (u32)(Data)
#define XMmult_mixed_ReadReg(BaseAddress, RegOffset) \
    *(volatile u32*)((BaseAddress) + (RegOffset))

#define Xil_AssertVoid(expr)    assert(expr)
#define Xil_AssertNonvoid(expr) assert(expr)

#define XST_SUCCESS             0
#define XST_DEVICE_NOT_FOUND    2
#define XST_OPEN_DEVICE_FAILED  3
#define XIL_COMPONENT_IS_READY  1
#endif

/************************** Function Prototypes *****************************/
#ifndef __linux__
#ifdef SDT
    int XMmult_mixed_Initialize(XMmult_mixed *InstancePtr, UINTPTR BaseAddress);
    XMmult_mixed_Config *XMmult_mixed_LookupConfig(UINTPTR BaseAddress);
#else
    int XMmult_mixed_Initialize(XMmult_mixed *InstancePtr, u16 DeviceId);
    XMmult_mixed_Config *XMmult_mixed_LookupConfig(u16 DeviceId);
#endif
    int XMmult_mixed_CfgInitialize(XMmult_mixed *InstancePtr, XMmult_mixed_Config *ConfigPtr);
#else
    int XMmult_mixed_Initialize(XMmult_mixed *InstancePtr, const char *InstanceName);
    int XMmult_mixed_Release(XMmult_mixed *InstancePtr);
#endif

    void XMmult_mixed_Start(XMmult_mixed *InstancePtr);
    u32 XMmult_mixed_IsDone(XMmult_mixed *InstancePtr);
    u32 XMmult_mixed_IsIdle(XMmult_mixed *InstancePtr);
    u32 XMmult_mixed_IsReady(XMmult_mixed *InstancePtr);
    void XMmult_mixed_EnableAutoRestart(XMmult_mixed *InstancePtr);
    void XMmult_mixed_DisableAutoRestart(XMmult_mixed *InstancePtr);

    void XMmult_mixed_Set_A_mem(XMmult_mixed *InstancePtr, u64 Data);
    u64 XMmult_mixed_Get_A_mem(XMmult_mixed *InstancePtr);
    void XMmult_mixed_Set_B_mem(XMmult_mixed *InstancePtr, u64 Data);
    u64 XMmult_mixed_Get_B_mem(XMmult_mixed *InstancePtr);
    void XMmult_mixed_Set_C_mem(XMmult_mixed *InstancePtr, u64 Data);
    u64 XMmult_mixed_Get_C_mem(XMmult_mixed *InstancePtr);
    void XMmult_mixed_Set_N(XMmult_mixed *InstancePtr, u32 Data);
    u32 XMmult_mixed_Get_N(XMmult_mixed *InstancePtr);
    void XMmult_mixed_Set_K(XMmult_mixed *InstancePtr, u32 Data);
    u32 XMmult_mixed_Get_K(XMmult_mixed *InstancePtr);
    void XMmult_mixed_Set_M(XMmult_mixed *InstancePtr, u32 Data);
    u32 XMmult_mixed_Get_M(XMmult_mixed *InstancePtr);
    void XMmult_mixed_Set_mode(XMmult_mixed *InstancePtr, u32 Data);
    u32 XMmult_mixed_Get_mode(XMmult_mixed *InstancePtr);
    // void XMmult_mixed_Set_update_A(XMmult_mixed *InstancePtr, u32 Data);
    // u32 XMmult_mixed_Get_update_A(XMmult_mixed *InstancePtr);

    void XMmult_mixed_InterruptGlobalEnable(XMmult_mixed *InstancePtr);
    void XMmult_mixed_InterruptGlobalDisable(XMmult_mixed *InstancePtr);
    void XMmult_mixed_InterruptEnable(XMmult_mixed *InstancePtr, u32 Mask);
    void XMmult_mixed_InterruptDisable(XMmult_mixed *InstancePtr, u32 Mask);
    void XMmult_mixed_InterruptClear(XMmult_mixed *InstancePtr, u32 Mask);
    u32 XMmult_mixed_InterruptGetEnabled(XMmult_mixed *InstancePtr);
    u32 XMmult_mixed_InterruptGetStatus(XMmult_mixed *InstancePtr);
    XMmult_mixed *xmmult_mixed_device_init(const char *pci_addr);
    int xmmult_mixed_execute(XMmult_mixed *InstancePtr, const uintptr_t A, const uintptr_t B, const uintptr_t C,
        const int M, const int N, const int K, const int mode,
        const size_t A_size, const size_t B_size, const size_t C_size);
    int xmmult_mixed_bcache_reset(XMmult_mixed *InstancePtr);
    int xmmult_mixed_bcache_alloc_slot(XMmult_mixed *InstancePtr, const size_t B_size, const size_t align);
    int xmmult_mixed_bcache_load_slot(XMmult_mixed *InstancePtr, const int slot_id, const uintptr_t B, const size_t B_size);
    int xmmult_mixed_execute_bslot(XMmult_mixed *InstancePtr, const uintptr_t A, const int slot_id, const uintptr_t C,
        const int M, const int N, const int K, const int mode,
        const size_t A_size, const size_t C_size);
    void xmmult_mixed_profile_reset(XMmult_mixed *InstancePtr);

#ifdef __cplusplus
}
#endif

#endif

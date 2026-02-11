/**
 * @file kernel_gemm.hpp
 * @brief Mixed-Precision GEMM Accelerator — 类型与常数定义
 *
 * 目标器件: Xilinx XCVU37P (UltraScale+ HBM)
 *   DSP48E2: 9024 | BRAM36K: 2016 (~8.86 MB) | URAM: 960 (~33.75 MB)
 *
 * ───────────────────────────────────────────────────────────
 * Host 端数据布局约定 (⚠ 必读)
 * ───────────────────────────────────────────────────────────
 *
 * 设 P = pack_factor (FP16:2, INT8:4, INT4:8), K_words = K / P.
 *
 * ■ in_A — A_packed[M][K_words], row-major
 *   每个 word 打包 A 同一行的 K 方向连续 P 个标量:
 *   A_packed[i][kw] = pack( A[i][kw*P+0], ..., A[i][kw*P+(P-1)] )
 *   → Host 直接将 row-major A 按行连续打包即可 (自然打包).
 *
 * ■ in_B — BT_packed[N][K_words], row-major
 *   每个 word 打包 B 同一列的 K 方向连续 P 个标量:
 *   BT_packed[j][kw] = pack( B[kw*P+0][j], ..., B[kw*P+(P-1)][j] )
 *   Host 只需: 转置 B(K×N) → BT(N×K), 然后按行连续打包即可.
 *   与 A 的打包方式完全对称, 无需 word 级转置.
 *
 * ■ out_C — C[M][N], row-major, 每元素 32-bit
 *   FP16: float 位表示 | INT8/INT4: int32 累加结果
 *
 * ■ 对齐: K_words 和 N 须为 AXI_PACK(16) 的整数倍.
 * ───────────────────────────────────────────────────────────
 */

#ifndef KERNEL_GEMM_HPP
#define KERNEL_GEMM_HPP

#include <hls_stream.h>
#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_half.h>
#include <string.h>   // for memset in init
#include <stdint.h>

// =========================================================
// 硬件架构常数配置
// =========================================================

// AXI 总线宽度 512-bit (64 Bytes)，适配 UltraScale+ DDR/HBM
#define AXI_WIDTH_BITS 512
#define AXI_WIDTH_BYTES 64

// 矩阵分块 (Tiling) 参数
// 每个 buffer slot 是 32-bit (mem_t)
// 实际的分块大小:
//   TILE_M x TILE_K 个 mem_t words 用于 A
//   TILE_K x TILE_N 个 mem_t words 用于 B
// 每个 mem_t 按精度不同打包不同数量的元素:
//   FP16: 2 elements/word  -> effective K per tile = TILE_K * 2
//   INT8: 4 elements/word  -> effective K per tile = TILE_K * 4
//   INT4: 8 elements/word  -> effective K per tile = TILE_K * 8
// 同样的片上 buffer bit 预算，低精度处理更多数据
//
// Buffer BRAM 占用估算 (当前配置):
//   buff_A: 32x32 x 32bit = 32 Kbit ≈ 1 BRAM36K
//   buff_B: 32x32 x 32bit = 32 Kbit ≈ 1 BRAM36K
//   buff_C: 32x32 x 32bit = 32 Kbit ≈ 1 BRAM36K
//   双缓冲 A/B: 共 ≈ 6 BRAM36K → XCVU37P 2016 个 BRAM 中仅 0.3%
//   可根据需要增大 TILE 尺寸以提升计算密度
#define TILE_M 32
#define TILE_N 32
#define TILE_K 32  // in units of mem_t words

// Compute unroll 因子: 决定同时处理多少个 K 维度的 word
// 完全展开可获最高吞吐，但需 TILE_K * pack_factor 个乘法器
// 设定为 TILE_K 表示 K-loop 完全展开 (XCVU37P DSP 充足)
#define COMPUTE_K_UNROLL TILE_K

// Pack factors: how many scalar elements fit in one 32-bit mem_t
#define PACK_FP16 2
#define PACK_INT8 4
#define PACK_INT4 8

// AXI pack factor: how many mem_t (32-bit) fit in one axi_t (512-bit)
#define AXI_PACK 16  // 512 / 32

// =========================================================
// 数据类型定义
// =========================================================

// AXI 接口通用大位宽类型
typedef ap_uint<AXI_WIDTH_BITS> axi_t;

// 基本存储单元: 32-bit unsigned, 用于打包不同精度数据
typedef ap_uint<32> mem_t;

// 精度模式枚举
enum PrecisionMode {
    MODE_FP16 = 0,
    MODE_INT8 = 1,
    MODE_INT4 = 2
};

// =========================================================
// 内联工具: float ←→ mem_t 位级转换
// 用于 FP16 模式下以 FP32 精度进行片上累加
// =========================================================
static inline mem_t float_to_mem(float f) {
    #pragma HLS INLINE
    union { float f; unsigned int u; } cvt;
    cvt.f = f;
    return (mem_t)cvt.u;
}

static inline float mem_to_float(mem_t m) {
    #pragma HLS INLINE
    union { float f; unsigned int u; } cvt;
    cvt.u = (unsigned int)m;
    return cvt.f;
}

// =========================================================
// 函数原型
// =========================================================

extern "C" {
    void mmult_fast_mixed(
        const axi_t *in_A,    // A_packed[M][K_words], K 方向打包 (见文件头注释)
        const axi_t *in_B,    // BT_packed[N][K_words], 转置后按行打包 (Host 只需转置+行打包)
        axi_t *out_C,         // C[M][N], row-major, 每元素 32-bit
        int M,                // 行数 (batch size, 须 > 0)
        int N,                // 列数 (输出维度, 须对齐到 AXI_PACK=16)
        int K,                // 标量 K 维度 (须为 pack_factor 整数倍)
        int mode              // 精度模式: 0=FP16, 1=INT8, 2=INT4
    );
}

#endif // KERNEL_GEMM_HPP
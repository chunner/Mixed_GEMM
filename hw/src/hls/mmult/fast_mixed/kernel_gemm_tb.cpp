/**
 * @file kernel_gemm_tb.cpp
 * @brief Mixed-Precision GEMM Accelerator — C-Simulation Testbench
 *
 * 测试策略:
 *   1. 对 FP16 / INT8 / INT4 三种精度分别运行 GEMM
 *   2. Host 端生成随机矩阵 A[M×K] 和 B[K×N]
 *   3. 按 HLS 内核约定打包 A 和 B (B 使用转置后按行打包)
 *   4. 调用 mmult_fast_mixed 内核
 *   5. 软件参考计算 golden result, 与内核输出逐元素比较
 *   6. 报告最大误差, 超阈值则 FAIL
 *
 * 编译 (Vitis HLS csim 自动执行, 无需手动):
 *   g++ -std=c++14 -I$XILINX_HLS/include kernel_gemm.cpp kernel_gemm_tb.cpp -o tb
 */

#include "kernel_gemm.hpp"
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cassert>
#include <iomanip>

// =========================================================
// 测试矩阵尺寸 (须满足对齐要求)
// =========================================================
// M: 任意正整数
// N: 须为 AXI_PACK(16) 的整数倍
// K: 须为 pack_factor 的整数倍, 且 K/pack_factor 须为 AXI_PACK 整数倍
//
// 使用较小尺寸以加快 csim 速度, 同时覆盖多 tile 场景
static const int TEST_M = 64;   // > TILE_M(32), 测试 M 维度多 tile
static const int TEST_N = 128;   // > TILE_N(32), 须对齐到 16
static const int TEST_K = 256;  // 标量 K 维度 (各精度下 K_words 不同)

// =========================================================
// 辅助: 向上取整到 align 的整数倍
// =========================================================
static inline int align_up(int val, int align) {
    return ((val + align - 1) / align) * align;
}

// =========================================================
// 辅助: half ←→ uint16_t 位级转换
// =========================================================
static inline uint16_t half_to_bits(half h) {
    // union { half h; uint16_t u; } cvt;
    // cvt.h = h;
    // return cvt.u;
    uint16_t u;
    std::memcpy(&u, &h, sizeof(h));
    return u;

}

static inline half bits_to_half_tb(uint16_t u) {
    // union { uint16_t u; half h; } cvt;
    // cvt.u = u;
    // return cvt.h;
    half h;
    std::memcpy(&h, &u, sizeof(u));
    return h;
}

// =========================================================
// 辅助: float ←→ uint32_t 位级转换
// =========================================================
static inline uint32_t float_to_u32(float f) {
    union { float f; uint32_t u; } cvt;
    cvt.f = f;
    return cvt.u;
}

static inline float u32_to_float(uint32_t u) {
    union { float f; uint32_t u; } cvt;
    cvt.u = u;
    return cvt.f;
}

// =========================================================
// 辅助: 4-bit 有符号裁剪
// =========================================================
static inline int8_t clamp_int4(int val) {
    if (val > 7) return 7;
    if (val < -8) return -8;
    return (int8_t)val;
}

// =========================================================
// 将 mem_t (32-bit word) 数组打包到 axi_t (512-bit word) 数组
// =========================================================
static void pack_mem_to_axi(const uint32_t *mem_buf, axi_t *axi_buf, int num_mem_words) {
    int num_axi_words = num_mem_words / AXI_PACK;
    for (int i = 0; i < num_axi_words; i++) {
        axi_t wide = 0;
        for (int s = 0; s < AXI_PACK; s++) {
            wide.range(s * 32 + 31, s * 32) = mem_buf[i * AXI_PACK + s];
        }
        axi_buf[i] = wide;
    }
}

// =========================================================
// 将 axi_t 数组解包到 mem_t (uint32_t) 数组
// =========================================================
static void unpack_axi_to_mem(const axi_t *axi_buf, uint32_t *mem_buf, int num_mem_words) {
    int num_axi_words = num_mem_words / AXI_PACK;
    for (int i = 0; i < num_axi_words; i++) {
        for (int s = 0; s < AXI_PACK; s++) {
            mem_buf[i * AXI_PACK + s] = (uint32_t)axi_buf[i].range(s * 32 + 31, s * 32);
        }
    }
}

// =============================================================================
//  FP16 测试
// =============================================================================
static int test_fp16(int M, int N, int K) {
    std::cout << "\n========== TEST FP16 ==========\n";
    std::cout << "  M=" << M << " N=" << N << " K=" << K << "\n";

    const int P   = PACK_FP16;           // 2
    int K_words   = K / P;
    int K_words_a = align_up(K_words, AXI_PACK);  // A: K_words 对齐
    int K_words_b = align_up(K_words, AXI_PACK);  // B: 同样对齐
    int N_aligned = align_up(N, AXI_PACK);

    // --- 生成随机标量矩阵 ---
    float *A_scalar = new float[M * K];
    float *B_scalar = new float[K * N];
    for (int i = 0; i < M * K; i++) A_scalar[i] = (float)(rand() % 11 - 5) * 0.5f;
    for (int i = 0; i < K * N; i++) B_scalar[i] = (float)(rand() % 11 - 5) * 0.5f;

    // --- 打包 A: A_packed[M][K_words_a] ---
    int A_mem_size = M * K_words_a;
    uint32_t *A_packed = new uint32_t[A_mem_size]();
    for (int i = 0; i < M; i++) {
        for (int kw = 0; kw < K_words; kw++) {
            uint32_t word = 0;
            for (int p = 0; p < P; p++) {
                int k_idx = kw * P + p;
                half h = (half)A_scalar[i * K + k_idx];
                word |= ((uint32_t)half_to_bits(h)) << (p * 16);
            }
            A_packed[i * K_words_a + kw] = word;
        }
    }

    // --- 打包 B: BT_packed[N_aligned][K_words_b] ---
    //     Host 端: 转置 B → BT(N×K), 然后按行连续打包
    int B_mem_size = N_aligned * K_words_b;
    uint32_t *BT_packed = new uint32_t[B_mem_size]();
    for (int j = 0; j < N; j++) {
        for (int kw = 0; kw < K_words; kw++) {
            uint32_t word = 0;
            for (int p = 0; p < P; p++) {
                int k_idx = kw * P + p;
                half h = (half)B_scalar[k_idx * N + j];
                word |= ((uint32_t)half_to_bits(h)) << (p * 16);
            }
            BT_packed[j * K_words_b + kw] = word;
        }
    }

    // --- 打包为 AXI 宽度 ---
    int A_axi_size = A_mem_size / AXI_PACK;
    int B_axi_size = B_mem_size / AXI_PACK;
    int C_mem_size = M * N_aligned;
    int C_axi_size = C_mem_size / AXI_PACK;

    axi_t *axi_A = new axi_t[A_axi_size];
    axi_t *axi_B = new axi_t[B_axi_size];
    axi_t *axi_C = new axi_t[C_axi_size]();

    pack_mem_to_axi(A_packed, axi_A, A_mem_size);
    pack_mem_to_axi(BT_packed, axi_B, B_mem_size);

    // --- 调用 HLS 内核 ---
    mmult_fast_mixed(axi_A, axi_B, axi_C, M, N_aligned, K, MODE_FP16);

    // --- 解包结果 ---
    uint32_t *C_result = new uint32_t[C_mem_size]();
    unpack_axi_to_mem(axi_C, C_result, C_mem_size);

    // --- 软件参考计算 & 对比 ---
    float max_err = 0.0f;
    int err_count = 0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            // Golden: 在 FP32 下模拟 half 精度乘, FP32 累加
            float golden = 0.0f;
            for (int k = 0; k < K; k++) {
                half ha = (half)A_scalar[i * K + k];
                half hb = (half)B_scalar[k * N + j];
                golden += (float)ha * (float)hb;
            }
            float hw_val = u32_to_float(C_result[i * N_aligned + j]);
            float err = std::fabs(hw_val - golden);
            if (err > max_err) max_err = err;
            // FP16 精度有限, 允许一定误差
            float tol = std::fabs(golden) * 0.01f + 1e-3f;  // 1% 相对 + 绝对
            if (err > tol) {
                if (err_count < 5) {
                    std::cout << "  MISMATCH [" << i << "][" << j << "]: "
                              << "hw=" << hw_val << " golden=" << golden
                              << " err=" << err << "\n";
                }
                err_count++;
            }
        }
    }

    std::cout << "  Max error: " << max_err << "\n";
    std::cout << "  Mismatches: " << err_count << " / " << (M * N) << "\n";

    delete[] A_scalar; delete[] B_scalar;
    delete[] A_packed; delete[] BT_packed;
    delete[] axi_A; delete[] axi_B; delete[] axi_C;
    delete[] C_result;

    if (err_count > 0) {
        std::cout << "  >>> FP16 TEST FAILED <<<\n";
        return 1;
    }
    std::cout << "  >>> FP16 TEST PASSED <<<\n";
    return 0;
}

// =============================================================================
//  INT8 测试
// =============================================================================
static int test_int8(int M, int N, int K) {
    std::cout << "\n========== TEST INT8 ==========\n";
    std::cout << "  M=" << M << " N=" << N << " K=" << K << "\n";

    const int P   = PACK_INT8;           // 4
    int K_words   = K / P;
    int K_words_a = align_up(K_words, AXI_PACK);
    int K_words_b = align_up(K_words, AXI_PACK);
    int N_aligned = align_up(N, AXI_PACK);

    // --- 生成随机标量矩阵 (int8 范围 -128..127) ---
    int8_t *A_scalar = new int8_t[M * K];
    int8_t *B_scalar = new int8_t[K * N];
    for (int i = 0; i < M * K; i++) A_scalar[i] = (int8_t)(rand() % 256 - 128);
    for (int i = 0; i < K * N; i++) B_scalar[i] = (int8_t)(rand() % 256 - 128);

    // --- 打包 A: A_packed[M][K_words_a] ---
    int A_mem_size = M * K_words_a;
    uint32_t *A_packed = new uint32_t[A_mem_size]();
    for (int i = 0; i < M; i++) {
        for (int kw = 0; kw < K_words; kw++) {
            uint32_t word = 0;
            for (int p = 0; p < P; p++) {
                int k_idx = kw * P + p;
                uint8_t byte_val = (uint8_t)A_scalar[i * K + k_idx];
                word |= ((uint32_t)byte_val) << (p * 8);
            }
            A_packed[i * K_words_a + kw] = word;
        }
    }

    // --- 打包 B: BT_packed[N_aligned][K_words_b] ---
    int B_mem_size = N_aligned * K_words_b;
    uint32_t *BT_packed = new uint32_t[B_mem_size]();
    for (int j = 0; j < N; j++) {
        for (int kw = 0; kw < K_words; kw++) {
            uint32_t word = 0;
            for (int p = 0; p < P; p++) {
                int k_idx = kw * P + p;
                uint8_t byte_val = (uint8_t)B_scalar[k_idx * N + j];
                word |= ((uint32_t)byte_val) << (p * 8);
            }
            BT_packed[j * K_words_b + kw] = word;
        }
    }

    // --- 打包为 AXI 宽度 ---
    int A_axi_size = A_mem_size / AXI_PACK;
    int B_axi_size = B_mem_size / AXI_PACK;
    int C_mem_size = M * N_aligned;
    int C_axi_size = C_mem_size / AXI_PACK;

    axi_t *axi_A = new axi_t[A_axi_size];
    axi_t *axi_B = new axi_t[B_axi_size];
    axi_t *axi_C = new axi_t[C_axi_size]();

    pack_mem_to_axi(A_packed, axi_A, A_mem_size);
    pack_mem_to_axi(BT_packed, axi_B, B_mem_size);

    // --- 调用 HLS 内核 ---
    mmult_fast_mixed(axi_A, axi_B, axi_C, M, N_aligned, K, MODE_INT8);

    // --- 解包结果 ---
    uint32_t *C_result = new uint32_t[C_mem_size]();
    unpack_axi_to_mem(axi_C, C_result, C_mem_size);

    // --- 软件参考计算 & 对比 ---
    int err_count = 0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t golden = 0;
            for (int k = 0; k < K; k++) {
                golden += (int32_t)A_scalar[i * K + k] * (int32_t)B_scalar[k * N + j];
            }
            int32_t hw_val = (int32_t)C_result[i * N_aligned + j];
            if (hw_val != golden) {
                if (err_count < 5) {
                    std::cout << "  MISMATCH [" << i << "][" << j << "]: "
                              << "hw=" << hw_val << " golden=" << golden << "\n";
                }
                err_count++;
            }
        }
    }

    std::cout << "  Mismatches: " << err_count << " / " << (M * N) << "\n";

    delete[] A_scalar; delete[] B_scalar;
    delete[] A_packed; delete[] BT_packed;
    delete[] axi_A; delete[] axi_B; delete[] axi_C;
    delete[] C_result;

    if (err_count > 0) {
        std::cout << "  >>> INT8 TEST FAILED <<<\n";
        return 1;
    }
    std::cout << "  >>> INT8 TEST PASSED <<<\n";
    return 0;
}

// =============================================================================
//  INT4 测试
// =============================================================================
static int test_int4(int M, int N, int K) {
    std::cout << "\n========== TEST INT4 ==========\n";
    std::cout << "  M=" << M << " N=" << N << " K=" << K << "\n";

    const int P   = PACK_INT4;           // 8
    int K_words   = K / P;
    int K_words_a = align_up(K_words, AXI_PACK);
    int K_words_b = align_up(K_words, AXI_PACK);
    int N_aligned = align_up(N, AXI_PACK);

    // --- 生成随机标量矩阵 (int4 范围 -8..7) ---
    int8_t *A_scalar = new int8_t[M * K];
    int8_t *B_scalar = new int8_t[K * N];
    for (int i = 0; i < M * K; i++) A_scalar[i] = clamp_int4(rand() % 16 - 8);
    for (int i = 0; i < K * N; i++) B_scalar[i] = clamp_int4(rand() % 16 - 8);

    // --- 打包 A: A_packed[M][K_words_a] ---
    int A_mem_size = M * K_words_a;
    uint32_t *A_packed = new uint32_t[A_mem_size]();
    for (int i = 0; i < M; i++) {
        for (int kw = 0; kw < K_words; kw++) {
            uint32_t word = 0;
            for (int p = 0; p < P; p++) {
                int k_idx = kw * P + p;
                uint32_t nibble = (uint32_t)(A_scalar[i * K + k_idx] & 0xF);
                word |= nibble << (p * 4);
            }
            A_packed[i * K_words_a + kw] = word;
        }
    }

    // --- 打包 B: BT_packed[N_aligned][K_words_b] ---
    int B_mem_size = N_aligned * K_words_b;
    uint32_t *BT_packed = new uint32_t[B_mem_size]();
    for (int j = 0; j < N; j++) {
        for (int kw = 0; kw < K_words; kw++) {
            uint32_t word = 0;
            for (int p = 0; p < P; p++) {
                int k_idx = kw * P + p;
                uint32_t nibble = (uint32_t)(B_scalar[k_idx * N + j] & 0xF);
                word |= nibble << (p * 4);
            }
            BT_packed[j * K_words_b + kw] = word;
        }
    }

    // --- 打包为 AXI 宽度 ---
    int A_axi_size = A_mem_size / AXI_PACK;
    int B_axi_size = B_mem_size / AXI_PACK;
    int C_mem_size = M * N_aligned;
    int C_axi_size = C_mem_size / AXI_PACK;

    axi_t *axi_A = new axi_t[A_axi_size];
    axi_t *axi_B = new axi_t[B_axi_size];
    axi_t *axi_C = new axi_t[C_axi_size]();

    pack_mem_to_axi(A_packed, axi_A, A_mem_size);
    pack_mem_to_axi(BT_packed, axi_B, B_mem_size);

    // --- 调用 HLS 内核 ---
    mmult_fast_mixed(axi_A, axi_B, axi_C, M, N_aligned, K, MODE_INT4);

    // --- 解包结果 ---
    uint32_t *C_result = new uint32_t[C_mem_size]();
    unpack_axi_to_mem(axi_C, C_result, C_mem_size);

    // --- 软件参考计算 & 对比 ---
    int err_count = 0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t golden = 0;
            for (int k = 0; k < K; k++) {
                golden += (int32_t)A_scalar[i * K + k] * (int32_t)B_scalar[k * N + j];
            }
            int32_t hw_val = (int32_t)C_result[i * N_aligned + j];
            if (hw_val != golden) {
                if (err_count < 5) {
                    std::cout << "  MISMATCH [" << i << "][" << j << "]: "
                              << "hw=" << hw_val << " golden=" << golden << "\n";
                }
                err_count++;
            }
        }
    }

    std::cout << "  Mismatches: " << err_count << " / " << (M * N) << "\n";

    delete[] A_scalar; delete[] B_scalar;
    delete[] A_packed; delete[] BT_packed;
    delete[] axi_A; delete[] axi_B; delete[] axi_C;
    delete[] C_result;

    if (err_count > 0) {
        std::cout << "  >>> INT4 TEST FAILED <<<\n";
        return 1;
    }
    std::cout << "  >>> INT4 TEST PASSED <<<\n";
    return 0;
}

// =============================================================================
//  main — 运行全部精度测试
// =============================================================================
int main() {
    std::cout << "======================================\n";
    std::cout << " Mixed-Precision GEMM — C Simulation\n";
    std::cout << "======================================\n";
    std::cout << "  TILE_M=" << TILE_M << " TILE_N=" << TILE_N
              << " TILE_K=" << TILE_K << " AXI_PACK=" << AXI_PACK << "\n";

    srand(42);  // 固定种子, 保证可复现

    int fail = 0;

    fail += test_fp16(TEST_M, TEST_N, TEST_K);
    fail += test_int8(TEST_M, TEST_N, TEST_K);
    fail += test_int4(TEST_M, TEST_N, TEST_K);

    std::cout << "\n======================================\n";
    if (fail) {
        std::cout << " OVERALL: " << fail << " test(s) FAILED\n";
    } else {
        std::cout << " OVERALL: ALL TESTS PASSED\n";
    }
    std::cout << "======================================\n";

    return fail;
}

#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <iomanip>
#include "ap_int.h"
#include "hls_half.h"
#include "mmult_accel.hpp"

//================================================================
// 引入 DUT (Device Under Test) 定义
//================================================================
// 确保这里的类型定义与 HLS 源代码一致
#define MODE_INT8 0
#define MODE_INT4 1
#define MODE_FP16 2
#define MODE_FP32 3

//================================================================
// 辅助函数：软件参考模型 (Golden Reference)
//================================================================
template <typename T_IN, typename T_OUT>
void mmult_sw(const std::vector<T_IN> &A, const std::vector<T_IN> &B, std::vector<T_OUT> &C, 
              int N, int K, int M) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < M; ++j) {
            T_OUT sum = 0;
            for (int k = 0; k < K; ++k) {
                sum += (T_OUT)A[i * K + k] * (T_OUT)B[k * M + j];
            }
            C[i * M + j] = sum;
        }
    }
}

//================================================================
// 打包与解包工具 (模拟 Host 端的 Data Layout)
//================================================================

// FP32: 4 elements per 128-bit
void pack_fp32(const std::vector<float> &in, std::vector<MEM_TYPE> &out, int rows, int cols) {
    int total_elems = rows * cols;
    out.resize((total_elems + 3) / 4); 
    for (int i = 0; i < out.size(); i++) {
        MEM_TYPE packet = 0;
        for (int k = 0; k < 4; k++) {
            int idx = i * 4 + k;
            if (idx < total_elems) {
                float val = in[idx];
                uint32_t bits = *(uint32_t*)&val; // Bit cast
                packet.range((k + 1) * 32 - 1, k * 32) = bits;
            }
        }
        out[i] = packet;
    }
}

// FP16: 8 elements per 128-bit
void pack_fp16(const std::vector<half> &in, std::vector<MEM_TYPE> &out, int rows, int cols) {
    int total_elems = rows * cols;
    out.resize((total_elems + 7) / 8);
    for (int i = 0; i < out.size(); i++) {
        MEM_TYPE packet = 0;
        for (int k = 0; k < 8; k++) {
            int idx = i * 8 + k;
            if (idx < total_elems) {
                half val = in[idx];
                uint16_t bits = *(uint16_t*)&val; // Bit cast via HLS half library
                packet.range((k + 1) * 16 - 1, k * 16) = bits;
            }
        }
        out[i] = packet;
    }
}

// Int8: 16 elements per 128-bit
void pack_int8(const std::vector<int8_t> &in, std::vector<MEM_TYPE> &out, int rows, int cols) {
    int total_elems = rows * cols;
    out.resize((total_elems + 15) / 16);
    for (int i = 0; i < out.size(); i++) {
        MEM_TYPE packet = 0;
        for (int k = 0; k < 16; k++) {
            int idx = i * 16 + k;
            if (idx < total_elems) {
                int8_t val = in[idx];
                packet.range((k + 1) * 8 - 1, k * 8) = val;
            }
        }
        out[i] = packet;
    }
}

// Int4: 32 elements per 128-bit
void pack_int4(const std::vector<int8_t> &in, std::vector<MEM_TYPE> &out, int rows, int cols) {
    int total_elems = rows * cols;
    out.resize((total_elems + 31) / 32);
    for (int i = 0; i < out.size(); i++) {
        MEM_TYPE packet = 0;
        for (int k = 0; k < 32; k++) {
            int idx = i * 32 + k;
            if (idx < total_elems) {
                int8_t val = in[idx]; // Assume value is already in range [-8, 7]
                packet.range((k + 1) * 4 - 1, k * 4) = (val & 0xF);
            }
        }
        out[i] = packet;
    }
}

// 通用输出解包：HLS 输出总是打包在 128-bit 包中，每包 4 个 32-bit (float 或 int32)
template <typename T_OUT>
void unpack_result(const std::vector<MEM_TYPE> &in, std::vector<T_OUT> &out, int N, int M) {
    int total_elems = N * M;
    out.resize(total_elems);
    // 输出总是以 32-bit 为单位 (不管是 float 还是 int32 累加器)
    // 128-bit 包里有 4 个结果
    for (int i = 0; i < (total_elems + 3) / 4; i++) {
        MEM_TYPE packet = in[i];
        for (int k = 0; k < 4; k++) {
            int idx = i * 4 + k;
            if (idx < total_elems) {
                uint32_t bits = packet.range((k + 1) * 32 - 1, k * 32);
                T_OUT val;
                if (std::is_same<T_OUT, float>::value) {
                     val = *(float*)&bits;
                } else {
                     val = (T_OUT)(int32_t)bits;
                }
                out[idx] = val;
            }
        }
    }
}

//================================================================
// 验证逻辑
//================================================================
bool check_float(std::vector<float> &ref, std::vector<float> &dut, float epsilon=1e-2) {
    int err_cnt = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        float diff = std::abs(ref[i] - dut[i]);
        // 相对误差处理
        float max_abs = std::max(std::abs(ref[i]), std::abs(dut[i]));
        if (diff > epsilon && (diff / (max_abs + 1e-9)) > epsilon) {
            if (err_cnt < 10) 
                std::cout << "Mismatch at " << i << ": Ref=" << ref[i] << " DUT=" << dut[i] << std::endl;
            err_cnt++;
        }
    }
    return err_cnt == 0;
}

bool check_int(std::vector<int32_t> &ref, std::vector<int32_t> &dut) {
    int err_cnt = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i] != dut[i]) {
             if (err_cnt < 10) 
                std::cout << "Mismatch at " << i << ": Ref=" << ref[i] << " DUT=" << dut[i] << std::endl;
            err_cnt++;
        }
    }
    return err_cnt == 0;
}

//================================================================
// 主测试流程
//================================================================
int main() {
    // 维度定义：为了避免对齐问题，全部使用 32 的倍数
    // 满足 K % 32 == 0 即可同时满足 FP32(4), FP16(8), INT8(16), INT4(32) 的对齐要求
    const int N = 32;
    const int K = 128; 
    const int M = 64;

    std::cout << "=================================================" << std::endl;
    std::cout << "Running Mixed Precision Matrix Mult Testbench" << std::endl;
    std::cout << "Dimensions: N=" << N << " K=" << K << " M=" << M << std::endl;
    std::cout << "=================================================" << std::endl;

    std::vector<MEM_TYPE> A_hw, B_hw, C_hw;
    C_hw.resize((N * M + 3) / 4); // 预分配输出空间

    bool all_pass = true;

    //---------------------------------------------------------
    // Test 1: FP32
    //---------------------------------------------------------
    {
        std::cout << "[Test 1] Testing FP32 Mode..." << std::endl;
        std::vector<float> A_sw(N * K);
        std::vector<float> B_sw(K * M);
        std::vector<float> C_sw(N * M);
        std::vector<float> C_dut_unpacked;

        // 生成随机数据
        for(auto &x : A_sw) x = (float)(rand() % 100) / 10.0f;
        for(auto &x : B_sw) x = (float)(rand() % 100) / 10.0f;

        // 软件计算
        mmult_sw(A_sw, B_sw, C_sw, N, K, M);

        // 硬件输入打包
        pack_fp32(A_sw, A_hw, N, K);
        pack_fp32(B_sw, B_hw, K, M); // 注意：假设B是 Row-Major [K][M]

        // 调用硬件
        mmult_mixed(A_hw.data(), B_hw.data(), C_hw.data(), N, K, M, MODE_FP32, 1);

        // 硬件输出解包
        unpack_result(C_hw, C_dut_unpacked, N, M);

        // 验证
        if(check_float(C_sw, C_dut_unpacked)) std::cout << "  -> PASS" << std::endl;
        else { std::cout << "  -> FAIL" << std::endl; all_pass = false; }
    }

    //---------------------------------------------------------
    // Test 2: FP16
    //---------------------------------------------------------
    {
        std::cout << "[Test 2] Testing FP16 Mode..." << std::endl;
        std::vector<half> A_sw(N * K);
        std::vector<half> B_sw(K * M);
        std::vector<float> C_sw(N * M); // 累加器是 float
        std::vector<float> C_dut_unpacked;

        for(int i=0; i<N*K; i++) A_sw[i] = (half)((rand() % 20) - 10);
        for(int i=0; i<K*M; i++) B_sw[i] = (half)((rand() % 20) - 10);

        mmult_sw(A_sw, B_sw, C_sw, N, K, M);

        pack_fp16(A_sw, A_hw, N, K);
        pack_fp16(B_sw, B_hw, K, M);

        mmult_mixed(A_hw.data(), B_hw.data(), C_hw.data(), N, K, M, MODE_FP16, 1);
        unpack_result(C_hw, C_dut_unpacked, N, M);

        if(check_float(C_sw, C_dut_unpacked)) std::cout << "  -> PASS" << std::endl;
        else { std::cout << "  -> FAIL" << std::endl; all_pass = false; }
    }

    //---------------------------------------------------------
    // Test 3: INT8
    //---------------------------------------------------------
    {
        std::cout << "[Test 3] Testing INT8 Mode..." << std::endl;
        std::vector<int8_t> A_sw(N * K);
        std::vector<int8_t> B_sw(K * M);
        std::vector<int32_t> C_sw(N * M);
        std::vector<int32_t> C_dut_unpacked;

        for(auto &x : A_sw) x = (int8_t)((rand() % 64) - 32);
        for(auto &x : B_sw) x = (int8_t)((rand() % 64) - 32);

        mmult_sw(A_sw, B_sw, C_sw, N, K, M);

        pack_int8(A_sw, A_hw, N, K);
        pack_int8(B_sw, B_hw, K, M);

        mmult_mixed(A_hw.data(), B_hw.data(), C_hw.data(), N, K, M, MODE_INT8, 1);
        unpack_result(C_hw, C_dut_unpacked, N, M);

        if(check_int(C_sw, C_dut_unpacked)) std::cout << "  -> PASS" << std::endl;
        else { std::cout << "  -> FAIL" << std::endl; all_pass = false; }
    }

    //---------------------------------------------------------
    // Test 4: INT4
    //---------------------------------------------------------
    {
        std::cout << "[Test 4] Testing INT4 Mode..." << std::endl;
        std::vector<int8_t> A_sw(N * K);
        std::vector<int8_t> B_sw(K * M);
        std::vector<int32_t> C_sw(N * M);
        std::vector<int32_t> C_dut_unpacked;

        // INT4 Range: -8 to 7
        for(auto &x : A_sw) x = (int8_t)((rand() % 16) - 8);
        for(auto &x : B_sw) x = (int8_t)((rand() % 16) - 8);

        mmult_sw(A_sw, B_sw, C_sw, N, K, M);

        pack_int4(A_sw, A_hw, N, K);
        pack_int4(B_sw, B_hw, K, M);

        mmult_mixed(A_hw.data(), B_hw.data(), C_hw.data(), N, K, M, MODE_INT4, 1);
        unpack_result(C_hw, C_dut_unpacked, N, M);

        if(check_int(C_sw, C_dut_unpacked)) std::cout << "  -> PASS" << std::endl;
        else { std::cout << "  -> FAIL" << std::endl; all_pass = false; }
    }

    std::cout << "=================================================" << std::endl;
    if (all_pass) std::cout << "ALL TESTS PASSED!" << std::endl;
    else std::cout << "SOME TESTS FAILED." << std::endl;
    std::cout << "=================================================" << std::endl;

    return all_pass ? 0 : 1;
}
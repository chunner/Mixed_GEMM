#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "log.h"
#include "memory.h"
#include "half.h"
#include "driver/xmmult_mixed.h"

// ================= 配置区域 =================
// const char *pci_addr = "0000:d8:00.0";
char pci_addr[20] = "0000:d8:00.0"; // CI 环境下自动传入地址
const char *log_filename = "test_results.log";
FILE *log_fp = NULL;

#define M 64
#define K 768 
#define N 768 

#define MODE_FP16 0
#define MODE_INT8 1
#define MODE_INT4 2
#define MODE_FP32 3

// ================= 类型定义与辅助函数 =================

typedef enum {
    DTYPE_INT8,
    DTYPE_INT32,
    DTYPE_FLOAT,
    DTYPE_HALF
} DataType;

typedef struct {
    double sw_ms;
    double hw_ms;
} TimeStats;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double ns_to_ms(uint64_t ns) {
    return (double)ns / 1000000.0;
}

static void log_time_stats(const char *name, TimeStats stats) {
    if (log_fp) {
        fprintf(log_fp, "[Timing] %s: SW=%.3f ms, HW=%.3f ms, Speedup=%.3fx\n",
                name,
                stats.sw_ms,
                stats.hw_ms,
                (stats.hw_ms > 0.0) ? (stats.sw_ms / stats.hw_ms) : 0.0);
    }
    printf("[Timing] %s: SW=%.3f ms, HW=%.3f ms, Speedup=%.3fx\n",
           name,
           stats.sw_ms,
           stats.hw_ms,
           (stats.hw_ms > 0.0) ? (stats.sw_ms / stats.hw_ms) : 0.0);
}

// 通用矩阵打印函数 (只输出到日志文件)
void print_matrix_to_log(const char *name, void *data, int rows, int cols, DataType type) {
    if (!log_fp) return;
    
    fprintf(log_fp, "Matrix %s (%dx%d):\n", name, rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            switch (type) {
                case DTYPE_INT8:
                    fprintf(log_fp, "%4d ", ((int8_t*)data)[i * cols + j]);
                    break;
                case DTYPE_INT32:
                    fprintf(log_fp, "%8d ", ((int32_t*)data)[i * cols + j]);
                    break;
                case DTYPE_FLOAT:
                    fprintf(log_fp, "%8.4f ", ((float*)data)[i * cols + j]);
                    break;
                case DTYPE_HALF:
                    fprintf(log_fp, "%8.4f ", half_to_float(((half*)data)[i * cols + j]));
                    break;
            }
        }
        fprintf(log_fp, "\n");
    }
    fprintf(log_fp, "\n");
}

// 通用结果比对函数
// epsilon: 浮点数允许的误差，整数传 0 即可
int compare_matrices(void *sw, void *hw, int rows, int cols, DataType type, float epsilon) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int idx = i * cols + j;
            int mismatch = 0;
            float val_sw = 0, val_hw = 0;

            if (type == DTYPE_INT32) {
                int32_t s = ((int32_t*)sw)[idx];
                int32_t h = ((int32_t*)hw)[idx];
                if (s != h) {
                    mismatch = 1;
                    fprintf(log_fp, "[Error] Mismatch at [%d][%d]: SW=%d, HW=%d\n", i, j, s, h);
                }
            } else if (type == DTYPE_FLOAT) {
                val_sw = ((float*)sw)[idx];
                val_hw = ((float*)hw)[idx];
                if (fabs(val_sw - val_hw) > epsilon) mismatch = 1;
            } 
            
            if (mismatch && type == DTYPE_FLOAT) {
                fprintf(log_fp, "[Error] Mismatch at [%d][%d]: SW=%f, HW=%f, Diff=%f\n", 
                        i, j, val_sw, val_hw, val_sw - val_hw);
            }

            if (mismatch) return -1; // 遇到错误立即返回，或者 error++ 继续统计
        }
    }
    return 0;
}

// ================= INT4 专用辅助逻辑 =================
#define INT4_PER_WORD 8
#define INT8_PER_WORD 4
#define FP16_PER_WORD 2

static inline void store_int4_to_word(uint32_t *word_ptr, int linear_index, int8_t vsigned) {
    if (vsigned > 7) vsigned = 7;
    if (vsigned < -8) vsigned = -8;

    int word_idx = linear_index / INT4_PER_WORD;
    int pos_in_word = linear_index % INT4_PER_WORD;
    int shift = pos_in_word * 4;
    uint32_t word = word_ptr[word_idx];
    word &= ~((uint32_t)0xF << shift);
    word |= ((uint32_t)(vsigned & 0xF) << shift);
    word_ptr[word_idx] = word;
}

static inline void store_int8_to_word(uint32_t *word_ptr, int linear_index, int8_t v) {
    int word_idx = linear_index / INT8_PER_WORD;
    int pos_in_word = linear_index % INT8_PER_WORD;
    int shift = pos_in_word * 8;
    uint32_t word = word_ptr[word_idx];
    word &= ~((uint32_t)0xFF << shift);
    word |= ((uint32_t)((uint8_t)v) << shift);
    word_ptr[word_idx] = word;
}

static inline void store_half_to_word(uint32_t *word_ptr, int linear_index, half v) {
    int word_idx = linear_index / FP16_PER_WORD;
    int pos_in_word = linear_index % FP16_PER_WORD;
    int shift = pos_in_word * 16;
    uint16_t bits = (uint16_t)v;
    uint32_t word = word_ptr[word_idx];
    word &= ~((uint32_t)0xFFFF << shift);
    word |= ((uint32_t)bits << shift);
    word_ptr[word_idx] = word;
}

// ================= 测试用例实现 =================

XMmult_mixed *InstancePtr = NULL;

int test_mmult_mixed_int8() {
    printf("Testing INT8 mode... ");
    fprintf(log_fp, "========== TEST INT8 START ==========\n");

    TimeStats t = {0};
    int ret = -1;

    size_t a_elems = (size_t)M * K;
    size_t b_elems = (size_t)K * N;
    size_t c_elems = (size_t)M * N;
    size_t a_words = (a_elems + INT8_PER_WORD - 1) / INT8_PER_WORD;
    size_t b_words = (b_elems + INT8_PER_WORD - 1) / INT8_PER_WORD;

    int8_t *A_ref = (int8_t *)malloc(a_elems * sizeof(int8_t));
    int8_t *B_ref = (int8_t *)malloc(b_elems * sizeof(int8_t));
    int32_t *C_hw = (int32_t *)malloc(c_elems * sizeof(int32_t));
    int32_t *C_sw = (int32_t *)malloc(c_elems * sizeof(int32_t));
    uint32_t *A_packed = (uint32_t *)calloc(a_words, sizeof(uint32_t));
    uint32_t *BT_packed = (uint32_t *)calloc(b_words, sizeof(uint32_t));
    if (!A_ref || !B_ref || !C_hw || !C_sw || !A_packed || !BT_packed) {
        fprintf(log_fp, "[Error] INT8 malloc/calloc failed.\n");
        printf("FAIL (malloc/calloc)\n");
        goto cleanup;
    }

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            int idx = i * K + j;
            A_ref[idx] = (rand() % 256) - 128;
            store_int8_to_word(A_packed, idx, A_ref[idx]);
        }
    }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            int idx = i * N + j;
            B_ref[idx] = (rand() % 256) - 128;
            // Pack B^T in row-major order: BT[j][i] = B[i][j]
            store_int8_to_word(BT_packed, j * K + i, B_ref[idx]);
        }
    }

    uint64_t sw_start = now_ns();
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int c_idx = i * N + j;
            C_sw[c_idx] = 0;
            for (int k = 0; k < K; k++) C_sw[c_idx] += A_ref[i * K + k] * B_ref[k * N + j];
        }
    }
    uint64_t sw_end = now_ns();
    t.sw_ms = ns_to_ms(sw_end - sw_start);

    uint64_t hw_start = now_ns();
    xmmult_mixed_execute(InstancePtr, (uintptr_t)A_packed, (uintptr_t)BT_packed, (uintptr_t)C_hw,
                         M, N, K, MODE_INT8,
                         a_elems, b_elems, c_elems * sizeof(int32_t));
    uint64_t hw_end = now_ns();
    t.hw_ms = ns_to_ms(hw_end - hw_start);

    print_matrix_to_log("A_REF (INT8)", A_ref, M, K, DTYPE_INT8);
    print_matrix_to_log("B_REF (INT8)", B_ref, K, N, DTYPE_INT8);
    print_matrix_to_log("C_SW", C_sw, M, N, DTYPE_INT32);
    print_matrix_to_log("C_HW", C_hw, M, N, DTYPE_INT32);
    log_time_stats("INT8", t);

    if (compare_matrices(C_sw, C_hw, M, N, DTYPE_INT32, 0) == 0) {
        printf("PASS\n");
        ret = 0;
    } else {
        printf("FAIL (See log)\n");
    }
cleanup:
    free(A_ref);
    free(B_ref);
    free(C_hw);
    free(C_sw);
    free(A_packed);
    free(BT_packed);
    return ret;
}

int test_mmult_mixed_int4() {
    printf("Testing INT4 mode... ");
    fprintf(log_fp, "========== TEST INT4 START ==========\n");

    TimeStats t = {0};
    int ret = -1;
    
    // 32-bit packing for int4: one word stores 8 int4 values.
    // A: row-major directly packed as A_packed[M][K/8].
    // B: transpose-first layout packed as BT_packed[N][K/8].
    size_t a_elems = (size_t)M * K;
    size_t b_elems = (size_t)K * N;
    size_t c_elems = (size_t)M * N;
    size_t a_words = (a_elems + INT4_PER_WORD - 1) / INT4_PER_WORD;
    size_t b_words = (b_elems + INT4_PER_WORD - 1) / INT4_PER_WORD;

    int8_t *A_ref = (int8_t *)malloc(a_elems * sizeof(int8_t));
    int8_t *B_ref = (int8_t *)malloc(b_elems * sizeof(int8_t));
    int32_t *C_hw = (int32_t *)malloc(c_elems * sizeof(int32_t));
    int32_t *C_sw = (int32_t *)malloc(c_elems * sizeof(int32_t));
    uint32_t *A_packed = (uint32_t *)calloc(a_words, sizeof(uint32_t));
    uint32_t *BT_packed = (uint32_t *)calloc(b_words, sizeof(uint32_t));
    if (!A_ref || !B_ref || !C_hw || !C_sw || !A_packed || !BT_packed) {
        fprintf(log_fp, "[Error] INT4 malloc/calloc failed.\n");
        printf("FAIL (malloc/calloc)\n");
        goto cleanup_int4;
    }

    // Init Data and Pack
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            int idx = i * K + j;
            A_ref[idx] = (rand() % 16) - 8;
            store_int4_to_word(A_packed, idx, A_ref[idx]);
        }
    }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            int idx = i * N + j;
            B_ref[idx] = (rand() % 16) - 8;
            // Pack B^T in row-major order: BT[j][i] = B[i][j]
            store_int4_to_word(BT_packed, j * K + i, B_ref[idx]);
        }
    }

    // Software Compute
    uint64_t sw_start = now_ns();
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int c_idx = i * N + j;
            C_sw[c_idx] = 0;
            for (int k = 0; k < K; k++) C_sw[c_idx] += A_ref[i * K + k] * B_ref[k * N + j];
        }
    }
    uint64_t sw_end = now_ns();
    t.sw_ms = ns_to_ms(sw_end - sw_start);

    // Hardware Compute
    uint64_t hw_start = now_ns();
    xmmult_mixed_execute(InstancePtr, (uintptr_t)A_packed, (uintptr_t)BT_packed, (uintptr_t)C_hw, 
                         M, N, K, MODE_INT4,
                         a_elems / 2, b_elems / 2, c_elems * sizeof(int32_t));
    uint64_t hw_end = now_ns();
    t.hw_ms = ns_to_ms(hw_end - hw_start);

    // Log & Compare (Log reference unpacked int8 matrices for readability)
    print_matrix_to_log("A_REF (INT4 unrolled)", A_ref, M, K, DTYPE_INT8);
    print_matrix_to_log("B_REF (INT4 unrolled)", B_ref, K, N, DTYPE_INT8);
    print_matrix_to_log("C_SW", C_sw, M, N, DTYPE_INT32);
    print_matrix_to_log("C_HW", C_hw, M, N, DTYPE_INT32);
    log_time_stats("INT4", t);

    if (compare_matrices(C_sw, C_hw, M, N, DTYPE_INT32, 0) == 0) {
        printf("PASS\n");
        ret = 0;
    } else {
        printf("FAIL (See log)\n");
    }
cleanup_int4:
    free(A_ref);
    free(B_ref);
    free(C_hw);
    free(C_sw);
    free(A_packed);
    free(BT_packed);
    return ret;
}

int test_mmult_mixed_fp16() {
    printf("Testing FP16 mode... ");
    fprintf(log_fp, "========== TEST FP16 START ==========\n");

    TimeStats t = {0};
    int ret = -1;

    size_t a_elems = (size_t)M * K;
    size_t b_elems = (size_t)K * N;
    size_t c_elems = (size_t)M * N;
    size_t a_words = (a_elems + FP16_PER_WORD - 1) / FP16_PER_WORD;
    size_t b_words = (b_elems + FP16_PER_WORD - 1) / FP16_PER_WORD;

    half *A_ref = (half *)malloc(a_elems * sizeof(half));
    half *B_ref = (half *)malloc(b_elems * sizeof(half));
    float *C_hw = (float *)malloc(c_elems * sizeof(float));
    float *C_sw = (float *)malloc(c_elems * sizeof(float));
    uint32_t *A_packed = (uint32_t *)calloc(a_words, sizeof(uint32_t));
    uint32_t *BT_packed = (uint32_t *)calloc(b_words, sizeof(uint32_t));
    if (!A_ref || !B_ref || !C_hw || !C_sw || !A_packed || !BT_packed) {
        fprintf(log_fp, "[Error] FP16 malloc/calloc failed.\n");
        printf("FAIL (malloc/calloc)\n");
        goto cleanup_fp16;
    }

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            int idx = i * K + j;
            float v = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
            A_ref[idx] = float_to_half(v);
            store_half_to_word(A_packed, idx, A_ref[idx]);
        }
    }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            int idx = i * N + j;
            float v = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
            B_ref[idx] = float_to_half(v);
            // Pack B^T in row-major order: BT[j][i] = B[i][j]
            store_half_to_word(BT_packed, j * K + i, B_ref[idx]);
        }
    }

    uint64_t sw_start = now_ns();
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int c_idx = i * N + j;
            C_sw[c_idx] = 0.0f;
            for (int k = 0; k < K; k++) {
                C_sw[c_idx] += half_to_float(A_ref[i * K + k]) * half_to_float(B_ref[k * N + j]);
            }
        }
    }
    uint64_t sw_end = now_ns();
    t.sw_ms = ns_to_ms(sw_end - sw_start);

    uint64_t hw_start = now_ns();
    xmmult_mixed_execute(InstancePtr, (uintptr_t)A_packed, (uintptr_t)BT_packed, (uintptr_t)C_hw,
                         M, N, K, MODE_FP16,
                         a_elems * sizeof(half), b_elems * sizeof(half), c_elems * sizeof(float));
    uint64_t hw_end = now_ns();
    t.hw_ms = ns_to_ms(hw_end - hw_start);

    print_matrix_to_log("A_REF (FP16)", A_ref, M, K, DTYPE_HALF);
    print_matrix_to_log("B_REF (FP16)", B_ref, K, N, DTYPE_HALF);
    print_matrix_to_log("C_SW", C_sw, M, N, DTYPE_FLOAT);
    print_matrix_to_log("C_HW", C_hw, M, N, DTYPE_FLOAT);
    log_time_stats("FP16", t);

    if (compare_matrices(C_sw, C_hw, M, N, DTYPE_FLOAT, 0.01f) == 0) {
        printf("PASS\n");
        ret = 0;
    } else {
        printf("FAIL (See log)\n");
    }
cleanup_fp16:
    free(A_ref);
    free(B_ref);
    free(C_hw);
    free(C_sw);
    free(A_packed);
    free(BT_packed);
    return ret;
}

// int test_mmult_mixed_fp32() {
//     printf("Testing FP32 mode... ");
//     fprintf(log_fp, "========== TEST FP32 START ==========\n");

//     float A[M][K], B[K][N], C_hw[M][N], C_sw[M][N];

//     for (int i = 0; i < M * K; i++) ((float*)A)[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
//     for (int i = 0; i < K * N; i++) ((float*)B)[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;

//     // Software Compute
//     for (int i = 0; i < M; i++) {
//         for (int j = 0; j < N; j++) {
//             C_sw[i][j] = 0.0f;
//             for (int k = 0; k < K; k++) C_sw[i][j] += A[i][k] * B[k][j];
//         }
//     }

//     // Hardware Compute
//     xmmult_mixed_execute(InstancePtr, (uintptr_t *)A, (uintptr_t *)B, (uintptr_t *)C_hw,
//                          M, N, K, MODE_FP32,
//                          M * K * sizeof(float), K * N * sizeof(float), M * N * sizeof(float));

//     // Log & Compare
//     print_matrix_to_log("A", A, M, K, DTYPE_FLOAT);
//     print_matrix_to_log("B", B, K, N, DTYPE_FLOAT);
//     print_matrix_to_log("C_SW", C_sw, M, N, DTYPE_FLOAT);
//     print_matrix_to_log("C_HW", C_hw, M, N, DTYPE_FLOAT);

//     if (compare_matrices(C_sw, C_hw, M, N, DTYPE_FLOAT, 0.0001f) == 0) {
//         printf("PASS\n");
//         return 0;
//     } else {
//         printf("FAIL (See log)\n");
//         return -1;
//     }
// }

// ================= 主函数 =================

int main(int argc, char **argv) {
    // 1. 初始化日志
    log_fp = fopen(log_filename, "w");
    if (!log_fp) {
        printf("Error: Could not open log file %s\n", log_filename);
        return -1;
    }
    printf("Test started. Detailed matrix data will be written to '%s'.\n", log_filename);

    // 2. 初始化硬件
    if (argc > 1) {
        snprintf(pci_addr, sizeof(pci_addr), "%s", argv[1]);
    }


    InstancePtr = xmmult_mixed_device_init(pci_addr);
    if (!InstancePtr) {
        printf("Failed to initialize device at %s\n", pci_addr);
        fclose(log_fp);
        return -1;
    }

    // 3. 执行测试
    int error_count = 0;
    srand(42);
    
    if (test_mmult_mixed_int8() != 0) error_count++;
    if (test_mmult_mixed_int4() != 0) error_count++;
    if (test_mmult_mixed_fp16() != 0) error_count++;
    // if (test_mmult_mixed_fp32() != 0) error_count++;

    // 4. 总结
    printf("--------------------------------------------------\n");
    if (error_count == 0) {
        printf("ALL TESTS PASSED.\n");
    } else {
        printf("TOTAL ERRORS: %d\n", error_count);
    }

    // 5. 清理
    fclose(log_fp);
    return error_count;
}

#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_half.h>
#include <hls_stream.h>
#include <stdint.h>

//================================================================
// 配置参数
//================================================================
#define MAX_N 64
#define MAX_K 3072
#define MAX_M 3072

#define BLOCK_M 64
const int TILE_SIZE = 16;

//================================================================
// 数据类型定义
//================================================================
// 统一使用 128-bit 接口读取内存 (AXI Data Width)
typedef ap_uint<128> MEM_TYPE;

// 统一存储容器扩展为 32-bit, 能够容纳: 1xFP32, 2xFP16, 4xInt8, 8xInt4
typedef ap_uint<32> STORAGE_TYPE; 

// 模式定义
#define MODE_INT8 0
#define MODE_INT4 1
#define MODE_FP16 2
#define MODE_FP32 3

extern "C"
{
    /**
     * @brief 全精度支持矩阵乘法加速器 (Int4/Int8/FP16/FP32)
     * 注意：为了保证内存对齐，N, K, M 最好是 (128bit / 数据位宽) 的倍数
     * N: rows of A and C (numbers of elements)
     * K: cols of A and rows of B (numbers of elements)
     * M: cols of B and C (numbers of elements)
     * mode: 0 - Int8, 1 - Int4, 2 - FP16, 3 - FP32
     */
    void mmult_mixed(const MEM_TYPE *A_mem, const MEM_TYPE *B_mem, MEM_TYPE *C_mem,
                         int N, int K, int M, int mode, int update_A)
    {
        // AXI 接口定义
        #pragma HLS INTERFACE m_axi port = A_mem offset = slave bundle = gmemA depth = 4096 latency=64
        #pragma HLS INTERFACE m_axi port = B_mem offset = slave bundle = gmemB depth = 4096 latency=64
        #pragma HLS INTERFACE m_axi port = C_mem offset = slave bundle = gmemC depth = 4096 latency=64
        
        // 控制接口
        #pragma HLS INTERFACE s_axilite port = A_mem bundle = control
        #pragma HLS INTERFACE s_axilite port = B_mem bundle = control
        #pragma HLS INTERFACE s_axilite port = C_mem bundle = control
        #pragma HLS INTERFACE s_axilite port = N bundle = control
        #pragma HLS INTERFACE s_axilite port = K bundle = control
        #pragma HLS INTERFACE s_axilite port = M bundle = control
        #pragma HLS INTERFACE s_axilite port = mode bundle = control
        #pragma HLS INTERFACE s_axilite port = update_A bundle = control
        #pragma HLS INTERFACE s_axilite port = return bundle = control

        //============================================================
        // 统一 BRAM 资源：A 矩阵 (32-bit width)
        //============================================================
        static STORAGE_TYPE A_bram[MAX_N][MAX_K];
        #pragma HLS BIND_STORAGE variable=A_bram type=ram_2p impl=uram 
        #pragma HLS ARRAY_PARTITION variable=A_bram dim=2 factor=4 cyclic

        // 计算压缩比 (Elements per 32-bit word)
        int elems_per_word;
        if (mode == MODE_INT4) elems_per_word = 8;       // 32 / 4
        else if (mode == MODE_INT8) elems_per_word = 4;  // 32 / 8
        else if (mode == MODE_FP16) elems_per_word = 2;  // 32 / 16
        else elems_per_word = 1;                         // 32 / 32 (FP32)

        int effective_K = (K + elems_per_word - 1) / elems_per_word;    // real K in BRAM (32-bit words)
        int effective_M = (M + elems_per_word - 1) / elems_per_word;    // real M in BRAM (32-bit words)

        // 加载 A 矩阵
        if (update_A) {
            load_A_row:
            for (int i = 0; i < N; i++) {
                // 32-bit word 总数 = effective_K
                // 128-bit word 总数 = ceil(effective_K / 4)
                int words128 = (effective_K + 3) >> 2;
            
                load_A_128:
                for (int w = 0; w < words128; w++) {
                    #pragma HLS PIPELINE II=1
                    MEM_TYPE w128 = A_mem[(i * words128) + w];
                
                    unpack4:
                    for (int lane = 0; lane < 4; lane++) {
                        #pragma HLS UNROLL
                        int k = (w << 2) + lane;
                        if (k < effective_K) {
                            STORAGE_TYPE w32 = w128.range(32 * lane + 31, 32 * lane);
                            A_bram[i][k] = w32;
                        }
                    }
                }
            }
        }

        //============================================================
        // 外部循环：Block M
        //============================================================
        int Block_M_elements = BLOCK_M * elems_per_word;
        outer_j_block:
        for (int j_block = 0; j_block < M; j_block += Block_M_elements) {
            int current_block_M = ((j_block + Block_M_elements) <= M) ? Block_M_elements : (M - j_block); // M elements in current block (number of elements)
            int effective_current_block_M = (current_block_M+ elems_per_word - 1) / elems_per_word; // real M in BRAM (number of 32-bit words)

            // B 矩阵 Block 缓存 (32-bit width)
            static STORAGE_TYPE B_bram[MAX_K][BLOCK_M];
            #pragma HLS BIND_STORAGE variable=B_bram type=ram_2p impl=bram

            // 加载 B Block
            load_B_k:
            for (int k = 0; k < K; k++) {
                load_B_j:
                for (int j = 0; j < effective_current_block_M; j++) {
                    #pragma HLS PIPELINE II=1

                    int b_idx_linear = (k * effective_M) + (j_block / elems_per_word + j); 
                    int global_idx = b_idx_linear >> 2; // div 4 (128-bit words)
                    int sub_idx = b_idx_linear & 3;   // mod 4
                    MEM_TYPE w128 = B_mem[global_idx];
                    STORAGE_TYPE w32 = w128.range((sub_idx + 1) * 32 - 1, sub_idx * 32);
                    B_bram[k][j] = w32;
                }
            }

            //============================================================
            // Tiled Computation
            //============================================================
            tile_i:
            for (int i0 = 0; i0 < N; i0 += TILE_SIZE) {
                tile_j:
                for (int j0 = 0; j0 < current_block_M; j0 += TILE_SIZE) {
                    // 累加器：FP32 和 FP16 累加到 float (32-bit) 以保持精度
                    // Int8/Int4 累加到 int32
                    float localC_fp[TILE_SIZE][TILE_SIZE];
                    int32_t localC_int[TILE_SIZE][TILE_SIZE];
                    #pragma HLS ARRAY_PARTITION variable=localC_fp dim=0 complete
                    #pragma HLS ARRAY_PARTITION variable=localC_int dim=0 complete

                    // 初始化
                    init_c:
                    for (int ii = 0; ii < TILE_SIZE; ii++) {
                        #pragma HLS UNROLL
                        for (int jj = 0; jj < TILE_SIZE; jj++) {
                             #pragma HLS UNROLL
                             localC_fp[ii][jj] = 0.0f;
                             localC_int[ii][jj] = 0;
                        }
                    }
                    if (mode == MODE_INT4) {
                        ap_int<4> localA[TILE_SIZE][TILE_SIZE];
                        ap_int<4> localB[TILE_SIZE][TILE_SIZE];
                        #pragma HLS ARRAY_PARTITION variable=localA dim=0 complete
                        #pragma HLS ARRAY_PARTITION variable=localB dim=0 complete
                        // K dimension loop
                        k_loop_INT4:
                        for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {
                            loadA_INT4:
                            for (int ii = 0; ii < TILE_SIZE; ii++) {
                                for (int kk = 0; kk < TILE_SIZE; kk+=elems_per_word) {
                                    #pragma HLS PIPELINE II=1
                                    int phys_k_idx = (k0 + kk) >> 3; // div 8
                                    STORAGE_TYPE raw_a = A_bram[i0 + ii][phys_k_idx];
                                    localA[ii][kk] = raw_a.range(3, 0);
                                    localA[ii][kk + 1] = raw_a.range(7, 4);
                                    localA[ii][kk + 2] = raw_a.range(11, 8);
                                    localA[ii][kk + 3] = raw_a.range(15, 12);
                                    localA[ii][kk + 4] = raw_a.range(19, 16);
                                    localA[ii][kk + 5] = raw_a.range(23, 20);
                                    localA[ii][kk + 6] = raw_a.range(27, 24);
                                    localA[ii][kk + 7] = raw_a.range(31, 28);
                                }
                            }
                            loadB_INT4:
                            for (int kk = 0; kk < TILE_SIZE; kk++) {
                                for (int jj = 0; jj < TILE_SIZE; jj+=elems_per_word) {
                                    #pragma HLS PIPELINE II=1
                                    int phys_j_idx = (j0 + jj) >> 3; // div 8
                                    STORAGE_TYPE raw_b = B_bram[k0 + kk][phys_j_idx];
                                    localB[kk][jj] = raw_b.range(3, 0);
                                    localB[kk][jj + 1] = raw_b.range(7, 4);
                                    localB[kk][jj + 2] = raw_b.range(11, 8);
                                    localB[kk][jj + 3] = raw_b.range(15, 12);
                                    localB[kk][jj + 4] = raw_b.range(19, 16);
                                    localB[kk][jj + 5] = raw_b.range(23, 20);
                                    localB[kk][jj + 6] = raw_b.range(27, 24);
                                    localB[kk][jj + 7] = raw_b.range(31, 28);
                                }
                            }
                            compute_INT4:
                            for (int kk = 0; kk < TILE_SIZE; kk++) {
                                #pragma HLS PIPELINE II=1
                                for (int ii = 0; ii < TILE_SIZE; ii++) {
                                    #pragma HLS UNROLL
                                    // pre-load and cast A value to output type once per interation
                                    int32_t a_val = (int32_t)(localA[ii][kk]);
                                    for (int jj = 0; jj < TILE_SIZE; jj++) {
                                        #pragma HLS UNROLL
                                        int32_t b_val = (int32_t) (localB[kk][jj]);
                                        localC_int[ii][jj] += a_val * b_val;
                                    }
                                }
                            }
                        }
                    } else if (mode == MODE_INT8) {
                        int8_t localA[TILE_SIZE][TILE_SIZE];
                        int8_t localB[TILE_SIZE][TILE_SIZE];
                        #pragma HLS ARRAY_PARTITION variable=localA dim=0 complete
                        #pragma HLS ARRAY_PARTITION variable=localB dim=0 complete
                        // K dimension loop
                        k_loop_INT8:
                        for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {
                            loadA_INT8:
                            for (int ii = 0; ii < TILE_SIZE; ii++) {
                                for (int kk = 0; kk < TILE_SIZE; kk+=elems_per_word) {
                                    #pragma HLS PIPELINE II=1
                                    int phys_k_idx = (k0 + kk) >> 2; // div 4
                                    STORAGE_TYPE raw_a = A_bram[i0 + ii][phys_k_idx];
                                    localA[ii][kk] = raw_a.range(7, 0);
                                    localA[ii][kk + 1] = raw_a.range(15, 8);
                                    localA[ii][kk + 2] = raw_a.range(23, 16);
                                    localA[ii][kk + 3] = raw_a.range(31, 24);
                                }
                            }
                            loadB_INT8:
                            for (int kk = 0; kk < TILE_SIZE; kk++) {
                                for (int jj = 0; jj < TILE_SIZE; jj+=elems_per_word) {
                                    #pragma HLS PIPELINE II=1
                                    int phys_j_idx = (j0 + jj) >> 2; // div 4
                                    STORAGE_TYPE raw_b = B_bram[k0 + kk][phys_j_idx];
                                    localB[kk][jj] = raw_b.range(7, 0);
                                    localB[kk][jj + 1] = raw_b.range(15, 8);
                                    localB[kk][jj + 2] = raw_b.range(23, 16);
                                    localB[kk][jj + 3] = raw_b.range(31, 24);
                                }
                            }
                            compute_INT8:
                            for (int kk = 0; kk < TILE_SIZE; kk++) {
                                #pragma HLS PIPELINE II=1
                                for (int ii = 0; ii < TILE_SIZE; ii++) {
                                    #pragma HLS UNROLL
                                    // pre-load and cast A value to output type once per interation
                                    int32_t a_val = (int32_t)(localA[ii][kk]);
                                    for (int jj = 0; jj < TILE_SIZE; jj++) {
                                        #pragma HLS UNROLL
                                        int32_t b_val = (int32_t) (localB[kk][jj]);
                                        localC_int[ii][jj] += a_val * b_val;
                                    }
                                }
                            }
                        }
                    } else if (mode == MODE_FP16) {
                        half localA[TILE_SIZE][TILE_SIZE];
                        half localB[TILE_SIZE][TILE_SIZE];
                        #pragma HLS ARRAY_PARTITION variable=localA dim=0 complete
                        #pragma HLS ARRAY_PARTITION variable=localB dim=0 complete
                        // K dimension loop
                        k_loop_FP16:
                        for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {
                            loadA_FP16:
                            for (int ii = 0; ii < TILE_SIZE; ii++) {
                                for (int kk = 0; kk < TILE_SIZE; kk+=elems_per_word) {
                                    #pragma HLS PIPELINE II=1
                                    int phys_k_idx = (k0 + kk) >> 1; // div 2
                                    STORAGE_TYPE raw_a = A_bram[i0 + ii][phys_k_idx];
                                    ap_uint<16> bits_a0 = raw_a.range(15, 0);
                                    ap_uint<16> bits_a1 = raw_a.range(31, 16);
                                    localA[ii][kk] = *(half*)&bits_a0;
                                    localA[ii][kk + 1] = *(half*)&bits_a1;
                                }
                            }
                            loadB_FP16:
                            for (int kk = 0; kk < TILE_SIZE; kk++) {
                                for (int jj = 0; jj < TILE_SIZE; jj+=elems_per_word) {
                                    #pragma HLS PIPELINE II=1
                                    int phys_j_idx = (j0 + jj) >> 1; // div 2
                                    STORAGE_TYPE raw_b = B_bram[k0 + kk][phys_j_idx];
                                    ap_uint<16> bits_b0 = raw_b.range(15, 0);
                                    ap_uint<16> bits_b1 = raw_b.range(31, 16);
                                    localB[kk][jj] = *(half*)&bits_b0;
                                    localB[kk][jj + 1] = *(half*)&bits_b1;
                                }
                            }
                            compute_FP16:
                            for (int kk = 0; kk < TILE_SIZE; kk++) {
                                #pragma HLS PIPELINE II=1
                                for (int ii = 0; ii < TILE_SIZE; ii++) {
                                    #pragma HLS UNROLL
                                    // pre-load and cast A value to output type once per interation
                                    float a_val = (float) (localA[ii][kk]);
                                    for (int jj = 0; jj < TILE_SIZE; jj++) {
                                        #pragma HLS UNROLL
                                        float b_val = (float) (localB[kk][jj]);
                                        localC_fp[ii][jj] += a_val * b_val;
                                    }
                                }
                            }
                        }

                    } else { // FP32
                        float localA[TILE_SIZE][TILE_SIZE];
                        float localB[TILE_SIZE][TILE_SIZE];
                        #pragma HLS ARRAY_PARTITION variable=localA dim=0 complete
                        #pragma HLS ARRAY_PARTITION variable=localB dim=0 complete
                        // K dimension loop
                        k_loop_FP32:
                        for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {
                        loadA_FP32:
                            for (int ii = 0; ii < TILE_SIZE; ii++) {
                                for (int kk = 0; kk < TILE_SIZE; kk += elems_per_word) {
                                    #pragma HLS PIPELINE II=1
                                    int phys_k_idx = (k0 + kk); // div 1
                                    STORAGE_TYPE raw_a = A_bram[i0 + ii][phys_k_idx];
                                    localA[ii][kk] = *(float *) &raw_a;
                                }
                            }
                        loadB_FP32:
                            for (int kk = 0; kk < TILE_SIZE; kk++) {
                                for (int jj = 0; jj < TILE_SIZE; jj += elems_per_word) {
                                    #pragma HLS PIPELINE II=1
                                    int phys_j_idx = (j0 + jj); // div 1
                                    STORAGE_TYPE raw_b = B_bram[k0 + kk][phys_j_idx];
                                    localB[kk][jj] = *(float *) &raw_b;
                                }
                            }
                        compute_FP32:
                            for (int kk = 0; kk < TILE_SIZE; kk++) {
                                #pragma HLS UNROLL  
                                for (int ii = 0; ii < TILE_SIZE; ii++) {
                                    #pragma HLS PIPELINE II=1
                                    // pre-load and cast A value to output type once per interation
                                    float a_val = localA[ii][kk];
                                    for (int jj = 0; jj < TILE_SIZE; jj++) {
                                        #pragma HLS UNROLL
                                        float b_val = localB[kk][jj];
                                        localC_fp[ii][jj] += a_val * b_val;
                                    }
                                }
                            }
                        }

                    }

                    // 回写结果 (需要根据 mode 决定写回 float 还是 int)
                    writeC:
                    for (int ii = 0; ii < TILE_SIZE; ii++) {
                        for (int jj = 0; jj < TILE_SIZE; jj+=4) { // 4 elements per 128-bit write
                            #pragma HLS PIPELINE II=1
                            int global_i = i0 + ii;
                            int global_j = j_block + j0 + jj;
                            
                            if (global_i < N && global_j < M) {
                                int out_idx = global_i * M + global_j;
                                if (mode == MODE_FP32 || mode == MODE_FP16) {
                                    MEM_TYPE out_word;
                                    for (int sub = 0; sub < 4; sub++) {
                                        #pragma HLS UNROLL
                                        int curr_j = global_j + sub;
                                        float c_val = (curr_j < M) ? localC_fp[ii][jj + sub] : 0.0f;
                                        ap_uint<32> bits = *(ap_uint<32>*)&c_val;
                                        out_word.range((sub + 1) * 32 - 1, sub * 32) = bits;
                                    }
                                    int global_out_idx = out_idx >> 2; // div 4
                                    C_mem[global_out_idx] = out_word;
                                } else if (mode == MODE_INT8 || mode == MODE_INT4) {
                                    MEM_TYPE out_word;
                                    for (int sub = 0; sub < 4; sub++) {
                                        #pragma HLS UNROLL
                                        int curr_j = global_j + sub;
                                        int32_t c_val = (curr_j < M) ? localC_int[ii][jj + sub] : 0;
                                        ap_uint<32> bits = *(ap_uint<32>*)&c_val;
                                        out_word.range((sub + 1) * 32 - 1, sub * 32) = bits;
                                    }
                                    int global_out_idx = out_idx >> 2; // div 4
                                    C_mem[global_out_idx] = out_word;
                                }
                            }
                        }
                    }
                } // end tile_j
            } // end tile_i
        } 
    }
}
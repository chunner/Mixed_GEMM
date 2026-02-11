/**
 * @file kernel_gemm.cpp
 * @brief Mixed-Precision GEMM Accelerator — HLS Kernel Implementation
 *
 * 计算: C[M×N] = A[M×K] × B[K×N]
 * 精度: FP16 / INT8 / INT4 (运行时 mode 参数选择)
 * 目标: Xilinx XCVU37P (UltraScale+ HBM)
 *
 * ───────────────────────────────────────────────────────────
 * Host 端数据布局约定 (mem_t = 32-bit word 为基本单元)
 * ───────────────────────────────────────────────────────────
 *
 * pack_factor (P):  FP16=2, INT8=4, INT4=8
 * K_words = K / P   (K 必须是 P 的整数倍)
 *
 * ■ 矩阵 A — row-major, K 方向打包 (自然打包)
 *   形状: A_packed[M][K_words]
 *   A_packed[i][kw] = pack( A[i][kw*P], A[i][kw*P+1], ..., A[i][kw*P+(P-1)] )
 *   线性地址 (mem_t): i * K_words + kw
 *   → Host 直接将 row-major 的 A 按行连续打包即可.
 *
 * ■ 矩阵 B — 转置后按行打包 (Host 操作简单!)
 *   形状: BT_packed[N][K_words]
 *   BT_packed[j][kw] = pack( B[kw*P][j], B[kw*P+1][j], ..., B[kw*P+(P-1)][j] )
 *   线性地址 (mem_t): j * K_words + kw
 *   → 每个 word 打包的是 同一列(j) 的 K 方向连续 P 个标量元素.
 *   → Host 只需两步:
 *       (1) 转置 B(K×N) → BT(N×K)
 *       (2) 对 BT 按行连续打包 → BT_packed[N][K_words]  (自然打包)
 *     无需 word 级转置, 打包方式与 A 完全对称.
 *
 * ■ 矩阵 C — row-major, 每元素 32-bit (不打包)
 *   形状: C[M][N]
 *   FP16: 每个 32-bit word 存储 float 位表示
 *   INT8/INT4: 每个 32-bit word 存储 int32 累加结果
 *
 * ■ AXI 对齐要求: K_words 和 N 均须为 AXI_PACK(16) 的整数倍.
 *
 * ───────────────────────────────────────────────────────────
 * 微架构
 * ───────────────────────────────────────────────────────────
 * - 片上 buffer bit 预算: TILE_M × TILE_K × 32-bit
 *   低精度 → pack 更多标量 → 单 tile 覆盖更多 K → 更少迭代 → 更低延迟
 * - K-loop DATAFLOW: load_A || load_B → compute, PIPO 双缓冲
 * - Compute: K 完全展开, II=1, FP16 用 float32 累加
 * - 三路独立 AXI bundle (gmem_a / gmem_b / gmem_c)
 */

#include "kernel_gemm.hpp"

// =========================================================
// 辅助: 获取 pack factor
// =========================================================
static inline int get_pack_factor(int mode) {
    #pragma HLS INLINE
    switch (mode) {
    case MODE_INT4: return PACK_INT4;
    case MODE_INT8: return PACK_INT8;
    default:        return PACK_FP16;
    }
}

// =========================================================
// PE: INT4 — 单 word 内 8 对 4-bit 有符号乘累加
//   a_vec[31:0] = { a7, a6, ..., a0 },  各 4-bit signed
//   b_vec[31:0] = { b7, b6, ..., b0 },  各 4-bit signed
//   acc += Σ (ai × bi),  i=0..7,  累加到 int32
// =========================================================
static void pe_int4(mem_t a_vec, mem_t b_vec, ap_int<32> &acc) {
    #pragma HLS INLINE
    pe_int4_loop: for (int p = 0; p < PACK_INT4; p++) {
        #pragma HLS UNROLL
        ap_int<4> a_elem = a_vec.range(p * 4 + 3, p * 4);
        ap_int<4> b_elem = b_vec.range(p * 4 + 3, p * 4);
        acc += (ap_int<32>)a_elem * (ap_int<32>)b_elem;
    }
}

// =========================================================
// PE: INT8 — 单 word 内 4 对 8-bit 有符号乘累加
//   a_vec[31:0] = { a3, a2, a1, a0 },  各 8-bit signed
//   b_vec[31:0] = { b3, b2, b1, b0 },  各 8-bit signed
//   acc += Σ (ai × bi),  i=0..3,  累加到 int32
// =========================================================
static void pe_int8(mem_t a_vec, mem_t b_vec, ap_int<32> &acc) {
    #pragma HLS INLINE
    pe_int8_loop: for (int p = 0; p < PACK_INT8; p++) {
        #pragma HLS UNROLL
        ap_int<8> a_elem = a_vec.range(p * 8 + 7, p * 8);
        ap_int<8> b_elem = b_vec.range(p * 8 + 7, p * 8);
        acc += (ap_int<32>)a_elem * (ap_int<32>)b_elem;
    }
}

// =========================================================
// PE: FP16 — 单 word 内 2 对 16-bit 浮点乘累加
//   a_vec[31:0] = { a1[15:0], a0[15:0] },  各 IEEE 754 half
//   b_vec[31:0] = { b1[15:0], b0[15:0] },  各 IEEE 754 half
//   acc += Σ (float(ai) × float(bi)),  i=0..1
//   累加在 float (FP32) 精度下进行, 避免 half 精度累积误差.
//   使用 union 做 ap_uint<16>→half 位级转换, 保证 co-sim 与 synthesis 一致.
// =========================================================
static inline half bits_to_half(ap_uint<16> bits) {
    // #pragma HLS INLINE
    // union { uint16_t u; half h; } cvt;
    // cvt.u = (uint16_t)bits;
    // return cvt.h;
    #pragma HLS INLINE
    uint16_t u = (uint16_t)bits;
    half h;
    memcpy(&h, &u, sizeof(u));
    return h;
}

static void pe_fp16(mem_t a_vec, mem_t b_vec, float &acc) {
    #pragma HLS INLINE
    pe_fp16_loop: for (int p = 0; p < PACK_FP16; p++) {
        #pragma HLS UNROLL
        ap_uint<16> a_raw = a_vec.range(p * 16 + 15, p * 16);
        ap_uint<16> b_raw = b_vec.range(p * 16 + 15, p * 16);
        // 安全的位级转换: ap_uint<16> -> half
        half a_elem = bits_to_half(a_raw);
        half b_elem = bits_to_half(b_raw);
        // 在 float 精度下累加，避免 half 精度累积误差
        acc += (float)a_elem * (float)b_elem;
    }
}

// =========================================================
// 核心模块 1: Load A tile
//
// Host 内存布局:
//   A_packed[M][K_words], row-major, K 方向打包
//   mem_t 地址: row * K_words + kw
//   AXI 地址:   mem_t_addr / AXI_PACK
//
// 本函数加载 A 的一个 TILE_M × TILE_K 的子块到 local_A.
// 超出 M_total 的行补零 (边界保护).
// =========================================================
static void load_A(
    const axi_t *in_A,
    mem_t local_A[TILE_M][TILE_K],
    int M_offset,
    int K_word_offset,   // offset in mem_t words along K
    int K_words_total,   // total K dimension in mem_t words
    int M_total
) {
    #pragma HLS INLINE off
    const int beats_per_row = TILE_K / AXI_PACK;

    load_A_row: for (int i = 0; i < TILE_M; i++) {
        #pragma HLS LOOP_TRIPCOUNT min=32 max=32
        int global_row = M_offset + i;
        if (global_row >= M_total) {
            load_A_zero: for (int kk = 0; kk < TILE_K; kk++) {
                #pragma HLS PIPELINE II=1
                local_A[i][kk] = 0;
            }
        } else {
            int mem_t_base = global_row * K_words_total + K_word_offset;
            int axi_base = mem_t_base / AXI_PACK;
            load_A_beat: for (int b = 0; b < beats_per_row; b++) {
                #pragma HLS PIPELINE II=1
                axi_t wide = in_A[axi_base + b];
                load_A_unpack: for (int s = 0; s < AXI_PACK; s++) {
                    #pragma HLS UNROLL
                    int idx = b * AXI_PACK + s;
                    local_A[i][idx] = wide.range(s * 32 + 31, s * 32);
                }
            }
        }
    }
}

// =========================================================
// 核心模块 2: Load B tile
//
// Host 内存布局 (转置后按行打包):
//   BT_packed[N][K_words], row-major
//   BT_packed[j][kw] = pack( B[kw*P][j], B[kw*P+1][j], ..., B[kw*P+(P-1)][j] )
//   mem_t 地址: j * K_words + kw
//   AXI 地址:   mem_t_addr / AXI_PACK
//
//   同一行 (j) 的 K_words 个 word 在内存中连续存储,
//   AXI burst 沿 K 方向读取, 保证带宽利用率.
//
// Host 端只需: 转置 B(K×N) → BT(N×K), 然后按行连续打包即可.
//   与 A 的打包方式完全对称, 无需 word 级转置.
//
// 本函数加载 B 的一个 TILE_K × TILE_N 的子块到 local_B.
// 超出 N_total 的列补零 (边界保护).
// =========================================================
static void load_B(
    const axi_t *in_B,
    mem_t local_B[TILE_K][TILE_N],
    int K_word_offset,
    int N_offset,
    int K_words_total,
    int N_total
) {
    #pragma HLS INLINE off
    const int beats_per_row = TILE_K / AXI_PACK;

    load_B_col: for (int n = 0; n < TILE_N; n++) {
        #pragma HLS LOOP_TRIPCOUNT min=32 max=32
        int global_n = N_offset + n;
        if (global_n >= N_total) {
            load_B_zero: for (int kk = 0; kk < TILE_K; kk++) {
                #pragma HLS PIPELINE II=1
                local_B[kk][n] = 0;
            }
        } else {
            int mem_t_base = global_n * K_words_total + K_word_offset;
            int axi_base = mem_t_base / AXI_PACK;
            load_B_beat: for (int b = 0; b < beats_per_row; b++) {
                #pragma HLS PIPELINE II=1
                axi_t wide = in_B[axi_base + b];
                load_B_unpack: for (int s = 0; s < AXI_PACK; s++) {
                    #pragma HLS UNROLL
                    int idx = b * AXI_PACK + s;
                    local_B[idx][n] = wide.range(s * 32 + 31, s * 32);
                }
            }
        }
    }
}

// =========================================================
// 核心模块 3: Compute — Tiled MAC Engine
//
// 逻辑: C[i][j] += Σ_k PE( A[i][k], B[k][j] )
//   K-loop 完全展开 (TILE_K=32), j-loop Pipeline II=1
//   即每周期输出一个 (i,j) 的完整 TILE_K 路累加结果.
//
// DSP 消耗估算 (XCVU37P 有 9024 个 DSP48E2):
//   INT4: 32×8 = 256 个 4-bit 乘 → ~32 DSP
//   INT8: 32×4 = 128 个 8-bit 乘 → ~128 DSP
//   FP16: 32×2 = 64  个 FP16 乘 → ~192 DSP (~3 DSP/乘)
//
// 数组分区:
//   local_A: dim=2 complete — 并行读取 TILE_K 个 A word
//   local_B: dim=1 complete — 并行读取 TILE_K 个 B word
//   local_B: dim=2 cyclic(4) — 缓解 j-loop bank conflict
//   local_C: dim=2 cyclic(4) — 缓解 j-loop bank conflict
// =========================================================
static void compute(
    mem_t local_A[TILE_M][TILE_K],
    mem_t local_B[TILE_K][TILE_N],
    mem_t local_C[TILE_M][TILE_N],
    int mode
) {
    #pragma HLS INLINE off

    // K 维度完全分区: 允许单周期读取所有 K word
    #pragma HLS ARRAY_PARTITION variable=local_A complete dim=2
    #pragma HLS ARRAY_PARTITION variable=local_B complete dim=1
    // N 维度 cyclic 分区: 避免 j-loop 的 bank conflict
    #pragma HLS ARRAY_PARTITION variable=local_B cyclic factor=4 dim=2
    #pragma HLS ARRAY_PARTITION variable=local_C cyclic factor=4 dim=2

    if (mode == MODE_INT4) {
        compute_i4: for (int i = 0; i < TILE_M; i++) {
            #pragma HLS LOOP_TRIPCOUNT min=32 max=32
            compute_j4: for (int j = 0; j < TILE_N; j++) {
                #pragma HLS PIPELINE II=1
                #pragma HLS LOOP_TRIPCOUNT min=32 max=32
                ap_int<32> acc = (ap_int<32>)local_C[i][j];
                compute_k4: for (int k = 0; k < TILE_K; k++) {
                    #pragma HLS UNROLL
                    pe_int4(local_A[i][k], local_B[k][j], acc);
                }
                local_C[i][j] = (mem_t)acc;
            }
        }
    } else if (mode == MODE_INT8) {
        compute_i8: for (int i = 0; i < TILE_M; i++) {
            #pragma HLS LOOP_TRIPCOUNT min=32 max=32
            compute_j8: for (int j = 0; j < TILE_N; j++) {
                #pragma HLS PIPELINE II=1
                #pragma HLS LOOP_TRIPCOUNT min=32 max=32
                ap_int<32> acc = (ap_int<32>)local_C[i][j];
                compute_k8: for (int k = 0; k < TILE_K; k++) {
                    #pragma HLS UNROLL
                    pe_int8(local_A[i][k], local_B[k][j], acc);
                }
                local_C[i][j] = (mem_t)acc;
            }
        }
    } else { // FP16
        compute_i16: for (int i = 0; i < TILE_M; i++) {
            #pragma HLS LOOP_TRIPCOUNT min=32 max=32
            compute_j16: for (int j = 0; j < TILE_N; j++) {
                #pragma HLS PIPELINE II=1
                #pragma HLS LOOP_TRIPCOUNT min=32 max=32
                // FP32 累加: mem_t 的 32bit 存储 float 的位表示
                float acc = mem_to_float(local_C[i][j]);
                compute_k16: for (int k = 0; k < TILE_K; k++) {
                    #pragma HLS UNROLL
                    pe_fp16(local_A[i][k], local_B[k][j], acc);
                }
                local_C[i][j] = float_to_mem(acc);
            }
        }
    }
}

// =========================================================
// 核心模块 4: Store C tile
//
// 将片上 local_C[TILE_M][TILE_N] 写回 Host 内存.
// C 布局: C[M][N], row-major, 每元素 32-bit (不打包).
//   mem_t 地址: row * N + col
// 超出 M_total 的行跳过 (边界保护).
// =========================================================
static void store_C(
    axi_t *out_C,
    mem_t local_C[TILE_M][TILE_N],
    int M_offset,
    int N_offset,
    int N_words_total,
    int M_total
) {
    #pragma HLS INLINE off
    const int beats_per_row = TILE_N / AXI_PACK;

    store_C_row: for (int i = 0; i < TILE_M; i++) {
        #pragma HLS LOOP_TRIPCOUNT min=32 max=32
        int global_row = M_offset + i;
        if (global_row >= M_total) continue;

        int mem_t_base = global_row * N_words_total + N_offset;
        int axi_base = mem_t_base / AXI_PACK;

        store_C_beat: for (int b = 0; b < beats_per_row; b++) {
            #pragma HLS PIPELINE II=1
            axi_t wide = 0;
            store_C_pack: for (int s = 0; s < AXI_PACK; s++) {
                #pragma HLS UNROLL
                int idx = b * AXI_PACK + s;
                wide.range(s * 32 + 31, s * 32) = local_C[i][idx];
            }
            out_C[axi_base + b] = wide;
        }
    }
}

// =========================================================
// 顶层函数: mmult_fast_mixed
//
// ■ 功能: C[M×N] = A[M×K] × B[K×N]
//
// ■ 参数:
//   in_A  — A_packed[M][K_words],  K 方向打包 (见文件头注释)
//   in_B  — BT_packed[N][K_words], 转置后按行打包 (Host 只需转置+行打包)
//   out_C — C[M][N],              row-major, 每元素 32-bit
//   M     — 行数 (batch size)
//   N     — 列数 (输出维度)
//   K     — 标量 K 维度 
//   mode  — 0=FP16, 1=INT8, 2=INT4
//
// ■ 参数约束 (⚠ 违反将导致结果错误):
//
//   设 P = pack_factor:  FP16→2, INT8→4, INT4→8
//   设 K_words = K / P
//
//   (1) K 须为 P 的整数倍, 即 K % P == 0
//   (2) K_words 须为 TILE_K(32) 的整数倍, 即 (K / P) % 32 == 0
//       → 等价于:  FP16: K % 64 == 0
//                  INT8: K % 128 == 0
//                  INT4: K % 256 == 0
//       原因: load_A / load_B 每次固定读取 TILE_K 个 word,
//             若 K_words 不是 TILE_K 的整数倍, 最后一个 tile 会越行读取,
//             导致数据错乱.
//   (3) N 须为 TILE_N(32) 的整数倍, 即 N % 32 == 0
//       原因: store_C 每行固定写 TILE_N/AXI_PACK 个 beat,
//             load_B 按 N 方向逐列迭代, N 不对齐会越界.
//             (满足此条件自动满足 AXI_PACK=16 的对齐要求)
//   (4) M 无对齐要求 (load_A / store_C 内部已做边界保护)
//
//   总结 — 各精度下的最小合法 K 值:
//     FP16: K_min = 64   (K_words = 32 = TILE_K)
//     INT8: K_min = 128  (K_words = 32 = TILE_K)
//     INT4: K_min = 256  (K_words = 32 = TILE_K)
//
// ■ 低精度延迟优势:
//   INT4: K_words=K/8 → 单 tile 有效 K = TILE_K×8 → 最少 K 迭代
//   INT8: K_words=K/4 → 单 tile 有效 K = TILE_K×4
//   FP16: K_words=K/2 → 单 tile 有效 K = TILE_K×2
//
// ■ DATAFLOW 架构 (K-loop 内):
//   load_A(gmem_a) ─┐
//                   ├→ compute → 累加到 buff_C
//   load_B(gmem_b) ─┘
//   buff_A/B: PIPO 双缓冲, load[k+1] 与 compute[k] 重叠
//   buff_C:   跨 K 迭代累加, 不参与 PIPO
//
// ■ Tiling: 外层 M→N 循环遍历 output tile,
//          内层 K 循环累加, 完成后 store_C 写回.
// =========================================================
extern "C" {
    void mmult_fast_mixed(
        const axi_t *in_A,
        const axi_t *in_B,
        axi_t *out_C,
        int M, int N, int K, int mode
    ) {
        // ----- AXI Master 接口 -----
        // [v2] 增大 burst 长度和 outstanding 请求数，提升带宽利用率
        #pragma HLS INTERFACE m_axi port=in_A  offset=slave bundle=gmem_a depth=4096 \
            latency=64 max_read_burst_length=64 num_read_outstanding=16
        #pragma HLS INTERFACE m_axi port=in_B  offset=slave bundle=gmem_b depth=4096 \
            latency=64 max_read_burst_length=64 num_read_outstanding=16
        #pragma HLS INTERFACE m_axi port=out_C offset=slave bundle=gmem_c depth=4096 \
            latency=64 max_write_burst_length=64 num_write_outstanding=16

        // ----- AXI-Lite 控制 -----
        #pragma HLS INTERFACE s_axilite port=in_A  bundle=control
        #pragma HLS INTERFACE s_axilite port=in_B  bundle=control
        #pragma HLS INTERFACE s_axilite port=out_C bundle=control
        #pragma HLS INTERFACE s_axilite port=M    bundle=control
        #pragma HLS INTERFACE s_axilite port=N    bundle=control
        #pragma HLS INTERFACE s_axilite port=K    bundle=control
        #pragma HLS INTERFACE s_axilite port=mode bundle=control
        #pragma HLS INTERFACE s_axilite port=return bundle=control

        // 计算 K 维度在 mem_t word 空间中的大小
        int pack = get_pack_factor(mode);
        int K_words = K / pack;  // 前提: K 能被 pack 整除

        // buff_C: Output 累加缓冲 — 跨 K 迭代使用, 不参与 DATAFLOW PIPO
        mem_t buff_C[TILE_M][TILE_N];
        #pragma HLS BIND_STORAGE variable=buff_C type=ram_2p impl=bram

        // Output tile 循环
        loop_M: for (int m = 0; m < M; m += TILE_M) {
            #pragma HLS LOOP_TRIPCOUNT min=1 max=2
            loop_N: for (int n = 0; n < N; n += TILE_N) {
                #pragma HLS LOOP_TRIPCOUNT min=1 max=96
                // 初始化 C 累加缓冲 (每个 output tile 一次)
                init_C_row: for (int i = 0; i < TILE_M; i++) {
                    init_C_col: for (int j = 0; j < TILE_N; j++) {
                        #pragma HLS PIPELINE II=1
                        buff_C[i][j] = 0;
                    }
                }

                // ========== K 维度累加 — 使用 DATAFLOW ==========
                // buff_A / buff_B 在 loop 内声明:
                //   DATAFLOW 自动创建 PIPO, 允许 load[k+1] 与 compute[k] 重叠
                // buff_C 在 loop 外声明:
                //   仅被 compute 访问, 安全跨迭代累加
                loop_K: for (int kw = 0; kw < K_words; kw += TILE_K) {
                    #pragma HLS LOOP_TRIPCOUNT min=1 max=96
                    #pragma HLS DATAFLOW

                    // -- 每次迭代创建新的局部 A/B buffer --
                    mem_t buff_A[TILE_M][TILE_K];
                    mem_t buff_B[TILE_K][TILE_N];
                    #pragma HLS BIND_STORAGE variable=buff_A type=ram_2p impl=bram
                    #pragma HLS BIND_STORAGE variable=buff_B type=ram_2p impl=bram

                    // Task 1 & 2: 并行加载 (不同 AXI bundle)
                    load_A(in_A, buff_A, m, kw, K_words, M);
                    load_B(in_B, buff_B, kw, n, K_words, N);

                    // Task 3: 计算, 累加到 buff_C
                    compute(buff_A, buff_B, buff_C, mode);
                }

                // 写回完整的 output tile
                store_C(out_C, buff_C, m, n, N, M);
            }
        }
    }
} // extern "C"
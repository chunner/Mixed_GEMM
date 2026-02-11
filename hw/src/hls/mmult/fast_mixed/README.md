# Mixed-Precision GEMM Accelerator

运行时可选 **FP16 / INT8 / INT4** 三种精度的通用矩阵乘法 (GEMM) HLS 加速器。

$$C_{M \times N} = A_{M \times K} \times B_{K \times N}$$

目标器件: **Xilinx XCVU37P** (UltraScale+ HBM)

---

## 目录

- [设计思路](#设计思路)
  - [定比特预算 Tile](#定比特预算-tile)
  - [Processing Element (PE)](#processing-element-pe)
  - [Dataflow 流水线](#dataflow-流水线)
- [Host 端数据布局](#host-端数据布局)
  - [矩阵 A — 自然打包](#矩阵-a--自然打包)
  - [矩阵 B — 转置后按行打包](#矩阵-b--转置后按行打包)
  - [矩阵 C — 不打包](#矩阵-c--不打包)
  - [对齐要求](#对齐要求)
- [微架构](#微架构)
- [资源估算](#资源估算)
- [文件说明](#文件说明)
- [构建与仿真](#构建与仿真)

---

## 设计思路

### 定比特预算 Tile

所有精度模式共用相同尺寸的片上缓冲区:

| 缓冲区 | 形状 | 大小 |
|--------|------|------|
| `buff_A` | `TILE_M × TILE_K` | 32 × 32 × 32bit = 32 Kbit |
| `buff_B` | `TILE_K × TILE_N` | 32 × 32 × 32bit = 32 Kbit |
| `buff_C` | `TILE_M × TILE_N` | 32 × 32 × 32bit = 32 Kbit |

每个 32-bit `mem_t` word 按精度不同打包不同数量的标量元素:

| 精度 | Bits/元素 | 元素/word (P) | 单 tile 有效 K | K-loop 迭代次数 (K=1024) |
|------|-----------|---------------|----------------|--------------------------|
| FP16 | 16        | 2             | 64             | 8                        |
| INT8 | 8         | 4             | 128            | 4                        |
| INT4 | 4         | 8             | 256            | 2                        |

**核心优势**: 低精度在相同 buffer 大小下处理 2–4× 的 K 维度数据, 所需 K-loop 迭代成比例减少, 直接降低计算延迟。

### Processing Element (PE)

每个 PE 处理一对 `mem_t × mem_t` (32-bit × 32-bit), 内部所有乘累加完全展开:

| PE 类型 | 每周期乘累加数 | 累加精度 |
|---------|---------------|---------|
| INT4    | 8             | INT32   |
| INT8    | 4             | INT32   |
| FP16    | 2             | FP32   |

FP16 模式在 FP32 精度下做片上累加, 避免 half 精度的累积舍入误差。

### Dataflow 流水线

K-loop 采用 `#pragma HLS DATAFLOW`, 实现三级任务并行:

```
load_A(gmem_a) ─┐
                 ├→ compute → 累加到 buff_C
load_B(gmem_b) ─┘
```

- `buff_A` / `buff_B`: PIPO 双缓冲, `load[k+1]` 与 `compute[k]` 时间重叠
- `buff_C`: 跨 K 迭代累加, 不参与 PIPO
- 三路独立 AXI bundle (`gmem_a` / `gmem_b` / `gmem_c`), 消除端口竞争

---

## Host 端数据布局

设 `P = pack_factor` (FP16: 2, INT8: 4, INT4: 8), `K_words = K / P`。

### 矩阵 A — 自然打包

形状: `A_packed[M][K_words]`, row-major

```
A_packed[i][kw] = pack( A[i][kw*P+0], A[i][kw*P+1], ..., A[i][kw*P+(P-1)] )
```

Host 直接将 row-major 的 A 按行连续打包即可, 无需额外处理。

### 矩阵 B — 转置后按行打包

形状: `BT_packed[N][K_words]`, row-major

```
BT_packed[j][kw] = pack( B[kw*P+0][j], B[kw*P+1][j], ..., B[kw*P+(P-1)][j] )
```

Host 端只需两步:
1. **转置** B(K×N) → BT(N×K)
2. **按行连续打包** BT → BT\_packed\[N\]\[K\_words\] (自然打包, 与 A 完全对称)

无需 word 级转置或按列收集等复杂预处理。

### 矩阵 C — 不打包

形状: `C[M][N]`, row-major, 每元素 32-bit

- FP16: 每个 word 存储 `float` 位表示 (FP32 累加结果)
- INT8 / INT4: 每个 word 存储 `int32` 累加结果

### 对齐要求

| 维度 | 要求 |
|------|------|
| `K_words` = K / P | 须为 `AXI_PACK` (16) 的整数倍 |
| `N` | 须为 `AXI_PACK` (16) 的整数倍 |
| `M` | 无对齐要求 (边界自动补零) |

---

## 微架构

```
┌─────────────────────────────────────────────────────┐
│  loop_M × loop_N (遍历 output tiles)                 │
│  ┌───────────────────────────────────────────────┐   │
│  │  init_C (清零 buff_C)                          │   │
│  │  loop_K (K 维度累加, DATAFLOW)                 │   │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐     │   │
│  │  │ load_A   │  │ load_B   │  │ compute  │     │   │
│  │  │ gmem_a   │→ │ gmem_b   │→ │ PE array │     │   │
│  │  │ →buff_A  │  │ →buff_B  │  │ →buff_C  │     │   │
│  │  └──────────┘  └──────────┘  └──────────┘     │   │
│  │  store_C (buff_C → gmem_c)                     │   │
│  └───────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
```

- **Compute 内循环**: K 完全展开 (`TILE_K=32`), j-loop `PIPELINE II=1`
- **数组分区**:
  - `local_A`: dim=2 complete (并行读取所有 K word)
  - `local_B`: dim=1 complete + dim=2 cyclic(4)
  - `local_C`: dim=2 cyclic(4)

---

## 资源估算

### DSP 消耗 (XCVU37P: 9024 DSP48E2)

| 精度 | 乘法器数量 (TILE_K=32) | 估算 DSP |
|------|----------------------|---------|
| INT4 | 32 × 8 = 256 个 4-bit 乘 | ~32 |
| INT8 | 32 × 4 = 128 个 8-bit 乘 | ~128 |
| FP16 | 32 × 2 = 64 个 FP16 乘   | ~192 |

### BRAM 消耗 (XCVU37P: 2016 BRAM36K)

| 缓冲区 | BRAM36K | 说明 |
|--------|---------|------|
| buff_A × 2 (PIPO) | ~2 | 双缓冲 |
| buff_B × 2 (PIPO) | ~2 | 双缓冲 |
| buff_C | ~1 | 累加缓冲 |
| **合计** | **~5** | 占 XCVU37P 的 0.25% |

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `kernel_gemm.hpp` | 类型定义、常数配置、内联工具函数 |
| `kernel_gemm.cpp` | HLS 内核实现 (load_A, load_B, compute, store_C, 顶层) |
| `kernel_gemm_tb.cpp` | C-Simulation Testbench (FP16/INT8/INT4 全覆盖) |
| `script.tcl` | Vitis HLS 构建脚本 (csim → csynth → export) |

---

## 构建与仿真

### 使用 Vitis HLS

```bash
cd <本目录>
vitis_hls -f script.tcl
```

脚本自动执行:
1. **C Simulation** (`csim_design`): 编译并运行 testbench, 验证三种精度的功能正确性
2. **C Synthesis** (`csynth_design`): 生成 RTL, 报告资源与时序
3. **IP Export** (`export_design`): 导出为 Vivado IP Catalog 格式

### Testbench 覆盖

测试矩阵尺寸 `M=48, N=64, K=128` (跨多个 tile), 对每种精度:

1. 生成随机标量矩阵 A 和 B
2. 按 HLS 内核约定打包 (A 自然打包, B 转置后按行打包)
3. 调用 `mmult_fast_mixed` 内核
4. 软件参考计算 golden result
5. 逐元素对比 (INT 精确匹配, FP16 允许 1% 相对误差)

### C/RTL Co-simulation (可选)

取消 `script.tcl` 中相关行的注释即可启用, 但运行时间较长:

```tcl
config_cosim -tool xsim
cosim_design
```

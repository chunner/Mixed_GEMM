############################################################
# Vivado HLS / Vitis HLS Build Script
# Mixed-Precision GEMM Accelerator (FP16 / INT8 / INT4)
#
# Target: XCVU37P (UltraScale+ HBM)
# Clock:  250 MHz (4 ns)
############################################################

# ─── 项目配置 ───
open_project mmult_fast_mixed
set_top mmult_fast_mixed

# ─── 源文件 ───
add_files kernel_gemm.cpp
add_files kernel_gemm.hpp
add_files -tb kernel_gemm_tb.cpp

# ─── Solution 配置 ───
open_solution solution1 -flow_target vivado
set_part {xcvu37p_CIV-fsvh2892-2-e}

# 时钟: 4ns (250 MHz)
# 目的: 强制 HLS 插入流水线寄存器, 将组合逻辑路径切分为更短的段,
#       保证后端实现 (Place & Route) 能收敛时序.
create_clock -period 4 -name default

# ─── Step 1: C Simulation ───
# 编译并运行 testbench, 验证功能正确性 (FP16/INT8/INT4)
csim_design -quiet

# ─── Step 2: C Synthesis ───
# 生成 RTL (Verilog/VHDL), 报告资源与时序估计
csynth_design

# ─── Step 3: C/RTL Co-simulation (可选) ───
# 运行耗时较长, 按需取消注释
#config_cosim -tool xsim
#cosim_design

# ─── Step 4: IP 导出 ───
# 打包为 Vivado IP Catalog 格式, 供 Block Design 集成
export_design -format ip_catalog

exit

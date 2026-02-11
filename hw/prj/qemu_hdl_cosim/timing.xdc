# ===========================================================
# 跨时钟域约束
# ===========================================================
# sys_clk (100 MHz PCIe 参考时钟) 与 XDMA 输出的 AXI 时钟 (250 MHz)
# 来自不同时钟源 (外部晶振 vs GT 内部 PLL), 物理上异步.
#
# 注意: Block Design 自动生成的时钟名并非固定字符串,
#       使用 -of_objects 匹配 BD 中 xdma_0 axi_aclk 输出网络,
#       确保无论 IP 版本如何都能正确找到时钟.
# ===========================================================
set_clock_groups -asynchronous \
    -group [get_clocks sys_clk] \
    -group [get_clocks -of_objects [get_nets -hierarchical -filter {NAME =~ */xdma_0/axi_aclk}]]

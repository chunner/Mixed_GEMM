# ===========================================================
# 跨时钟域约束
# ===========================================================
# 目标:
# 1) 声明 sys_clk 与 XDMA 相关用户时钟的异步关系，避免无意义跨域收敛
# 2) 仅对 XDMA PCIe IP 内部 CDC 首级同步器入口打 false-path
# ===========================================================

set sys_clk_obj [get_clocks -quiet sys_clk]
set xdma_axi_clk_obj [get_clocks -quiet -of_objects [get_nets -hierarchical -filter {NAME =~ */xdma_0/axi_aclk}]]
set pipe_clk_obj [get_clocks -quiet pipe_clk]
set gty_txout_clk_obj [get_clocks -quiet -regexp {^GTYE4_CHANNEL_TXOUTCLK.*$}]

if {[llength $sys_clk_obj] > 0 && [llength $xdma_axi_clk_obj] > 0} {
  set_clock_groups -asynchronous -group $sys_clk_obj -group $xdma_axi_clk_obj
}

if {[llength $sys_clk_obj] > 0 && [llength $pipe_clk_obj] > 0} {
  set_clock_groups -asynchronous -group $sys_clk_obj -group $pipe_clk_obj
}

if {[llength $sys_clk_obj] > 0 && [llength $gty_txout_clk_obj] > 0} {
  set_clock_groups -asynchronous -group $sys_clk_obj -group $gty_txout_clk_obj
}

# XDMA PCIe IP 内部 CDC 首级同步器（capture 侧 sync_reg[0]/D）：
# 仅屏蔽进入同步器首级的路径，不影响同步器后的时序分析。
set xdma_sync_stage0_d_pins [get_pins -quiet -hierarchical -filter {NAME =~ */xdma_0/inst/pcie4c_ip_i/inst/*sync_vec[*].sync_cell_i/sync_reg[0]/D}]
if {[llength $xdma_sync_stage0_d_pins] > 0} {
  set xdma_cdc_src_clks [concat $pipe_clk_obj $gty_txout_clk_obj $xdma_axi_clk_obj $sys_clk_obj]
  if {[llength $xdma_cdc_src_clks] > 0} {
    set_false_path -from $xdma_cdc_src_clks -to $xdma_sync_stage0_d_pins
  }
}

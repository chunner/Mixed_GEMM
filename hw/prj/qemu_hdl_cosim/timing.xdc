# 解决跨时钟域
set_clock_groups -asynchronous \
    -group [get_clocks sys_clk] \
    -group [get_clocks xdma_0_axi_aclk]

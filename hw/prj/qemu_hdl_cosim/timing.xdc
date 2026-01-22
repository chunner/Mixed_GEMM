# 解决跨时钟域
set_clock_groups -asynchronous \
    -group [get_clocks sys_clk] \
    -group [get_clocks -of_objects [get_pins -hierarchical -filter {NAME =~ *xdma*axi_aclk}]]
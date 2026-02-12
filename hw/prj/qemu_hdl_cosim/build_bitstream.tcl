# build_bitstream.tcl

# 1. 打开工程 (请将 proj_opae_fim.xpr 替换为你实际的工程文件名)
open_project ./proj_opae_fim/proj_opae_fim.xpr

# 2. 更新编译顺序 (可选，保险起见)
update_compile_order -fileset sources_1

# 并发控制：默认保守，必要时可通过环境变量覆盖
set num_jobs 4
if {[info exists ::env(VIVADO_JOBS)] && [string is integer -strict $::env(VIVADO_JOBS)] && $::env(VIVADO_JOBS) > 0} {
    set num_jobs $::env(VIVADO_JOBS)
}
set_param general.maxThreads $num_jobs
puts "Vivado jobs/threads set to $num_jobs"

# 3. 启动综合 (Synthesis)
puts "Starting Synthesis..."
reset_run synth_1
launch_runs synth_1 -jobs $num_jobs
wait_on_run synth_1

# 检查综合是否成功
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    puts "ERROR: Synthesis failed."
    exit 1
}

# 4. 启动实现 (Implementation) 并生成 Bitstream
# -to_step write_bitstream 会让它跑完布局布线后自动生成 .bit 文件
puts "Starting Implementation and Bitstream Generation..."
reset_run impl_1
# ---------------------------------------------------------------------
# 【新增部分】修改实现策略
# ---------------------------------------------------------------------
# 针对你微小的时序违例，Performance_Explore 是最有效的标准策略
# 它会让 Vivado 尝试多种不同的算法组合来优化关键路径
set_property strategy Performance_Explore [get_runs impl_1]
# 【备选方案】如果上面的策略跑完还是不过，下次可以尝试更强力的 "ExtraTimingOpt"：
# set_property strategy Performance_ExtraTimingOpt [get_runs impl_1]
# ---------------------------------------------------------------------
launch_runs impl_1 -to_step write_bitstream -jobs $num_jobs
wait_on_run impl_1
# 检查实现是否成功
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "ERROR: Implementation failed."
    exit 1
}

puts "Build Complete! Bitstream generated successfully."

# 5. 退出
exit

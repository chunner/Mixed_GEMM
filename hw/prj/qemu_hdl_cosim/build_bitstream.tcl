# build_bitstream.tcl

# 1. 打开工程 (请将 proj_opae_fim.xpr 替换为你实际的工程文件名)
open_project ./proj_opae_fim/proj_opae_fim.xpr

# 2. 更新编译顺序 (可选，保险起见)
update_compile_order -fileset sources_1

# 3. 启动综合 (Synthesis)
# -jobs 16 表示使用16个线程编译，根据你服务器的CPU核心数调整，越高越快
puts "Starting Synthesis..."
reset_run synth_1
launch_runs synth_1 -jobs 48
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
launch_runs impl_1 -to_step write_bitstream -jobs 48
wait_on_run impl_1

# 检查实现是否成功
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "ERROR: Implementation failed."
    exit 1
}

puts "Build Complete! Bitstream generated successfully."

# 5. 退出
exit
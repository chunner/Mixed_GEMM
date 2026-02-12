# ==============================================================================
# Vivado 重建工程并生成 Bitstream 脚本
# 适用场景：源文件是 bd.tcl (通常由 write_bd_tcl 生成)
# ==============================================================================

# --- 1. 配置区域 (必须修改) ---
set project_name    "proj_opae_fim"       ;# 生成的新工程名
set project_dir     "./${project_name}"         ;# 工程存放目录
set script_bd       "../../src/ipi/cosim_mmult_accel_mixed_xdma_v2.bd.tcl"        ;# 你的 bd.tcl 路径
set constraints_files [list "./xdma.xdc"] 
# 你的约束文件路径 (如果没有留空或注释掉)


# 关键：必须指定芯片型号 (例如: xc7z020clg400-1 或 xczu9eg-ffvb1156-2-e)
set target_part     "xcvu37p_CIV-fsvh2892-2-e" 
# 如果你有开发板名称 (Board Part)，也可以设置，否则留空
# set board_part      "digilentinc.com:zedboard:part0:1.0"

set num_jobs         1;# 编译核数 (默认保守，避免内存耗尽)
if {[info exists ::env(VIVADO_JOBS)] && [string is integer -strict $::env(VIVADO_JOBS)] && $::env(VIVADO_JOBS) > 0} {
    set num_jobs $::env(VIVADO_JOBS)
}
set_param general.maxThreads $num_jobs
puts "INFO: Vivado jobs/threads set to $num_jobs"

# --- 2. 创建工程 ---
puts "INFO: Creating Project: ${project_name}..."
create_project -force $project_name $project_dir -part $target_part

# 如果定义了 Board Part，设置它
if {[info exists board_part]} {
    set_property board_part $board_part [current_project]
}

source ./add_cosim_ip_path.tcl
set_property ip_repo_paths [lappend AFU_IP_PATH [get_property ip_repo_paths [current_fileset]]] [current_project]
update_ip_catalog


# --- 3. 重建 Block Design ---
puts "INFO: Sourcing BD Tcl script: $script_bd"
if {![file exists $script_bd]} {
    error "ERROR: Could not find bd.tcl at $script_bd"
}

# 运行 bd.tcl，它会自动创建 BD 并添加 IP
source $script_bd

# 获取生成的 BD 对象 (通常 bd.tcl 会创建一个 design_1)
set bd_design [current_bd_design]

# set bd_file   [get_files *.bd]
set bd_name [get_property NAME [current_bd_design]]
set bd_file [get_files -quiet "${bd_name}.bd"]
generate_target all $bd_file
export_ip_user_files -of_objects $bd_file -no_script -sync -force -quiet
make_wrapper -files $bd_file -top

puts "INFO: BD Re-created: [get_property NAME $bd_design]"

# --- 4. 添加约束文件 (XDC) ---
# Bitstream 生成必须要有物理管脚约束，否则虽然能跑完但无法上板
# if {[file exists $constraints_file]} {
#     puts "INFO: Adding constraints file..."
#     add_files -fileset constrs_1 -norecurse $constraints_file
# } else {
#     puts "WARNING: No constraints file found. Bitstream might not function on board."
# }
set has_constraints 0
foreach xdc $constraints_files {
    if {[file exists $xdc]} {
        add_files -fileset constrs_1 -norecurse $xdc
        set has_constraints 1
    } else {
        puts "WARNING: constraints file not found: $xdc"
    }
}
if {!$has_constraints} {
    puts "WARNING: No constraints file found. Bitstream might not function on board."
}

# --- 5. 生成 Wrapper 和 Output Products ---
puts "INFO: Generating Output Products & Wrapper..."

# 生成 BD 的综合产物
generate_target all $bd_file

# 导出 IP 仿真库
export_ip_user_files -of_objects $bd_file -no_script -sync -force -quiet

# 创建 HDL Wrapper
set wrapper_files [make_wrapper -files $bd_file -top -quiet]

# 某些版本/场景下 make_wrapper 返回空，改用工程文件集兜底检索
if {$wrapper_files eq ""} {
    set wrapper_files [get_files -quiet -all -regexp {.*_wrapper\.(v|vhd)$}]
}
if {$wrapper_files ne ""} {
    add_files -norecurse $wrapper_files
    puts "INFO: Wrapper added: $wrapper_files"
} else {
    error "ERROR: Could not find generated wrapper file."
}

# 更新编译顺序
update_compile_order -fileset sources_1

# --- 6. 运行综合 (Synthesis) ---
puts "INFO: Launching Synthesis..."
launch_runs synth_1 -jobs $num_jobs
wait_on_run synth_1

if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    error "ERROR: Synthesis failed. Check messages."
}

# --- 7. 运行实现 (Implementation) & Bitstream ---
puts "INFO: Launching Implementation..."
# 时序收敛优先策略: 默认实现在跨时钟复杂设计上通常不够激进
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
set timing_impl_tcl [file normalize "./timing_impl.tcl"]
if {[file exists $timing_impl_tcl]} {
    set_property STEPS.OPT_DESIGN.TCL.PRE $timing_impl_tcl [get_runs impl_1]
    puts "INFO: Implementation pre-hook set: $timing_impl_tcl"
} else {
    puts "WARNING: timing_impl.tcl not found, skip extra CDC constraints."
}
launch_runs impl_1 -to_step write_bitstream -jobs $num_jobs
wait_on_run impl_1

if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    error "ERROR: Implementation failed. Check messages."
}

# --- 8. 导出 XSA (Hardware Handoff) ---
puts "INFO: Exporting XSA..."
set xsa_path "${project_dir}/${project_name}.xsa"
write_hw_platform -fixed -include_bit -force -file $xsa_path

puts "========================================================"
puts "SUCCESS: Build Complete."
puts "Bitstream: [get_property DIRECTORY [get_runs impl_1]]"
puts "XSA: $xsa_path"
puts "========================================================"

# 关闭工程
close_project

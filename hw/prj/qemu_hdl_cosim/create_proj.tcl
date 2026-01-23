# create_project proj_opae_fim ./proj_opae_fim -part xc7a200tfbg676-2 -f
# set_property board_part xilinx.com:ac701:part0:1.4 [current_project]
create_project proj_opae_fim ./proj_opae_fim -part xcvu37p_CIV-fsvh2892-2-e -f


#    ../../../../rspwfpgas-mat-mul_-sa/MatMul_SA/solution1/impl/ip/
# ../../src/qemu_hdl_cosim/sim_ip/QEMUPCIeBridge
set_property ip_repo_paths {../../src/qemu_hdl_cosim/sim_ip/QEMUPCIeBridge} [current_project]
update_ip_catalog

source [lindex $argv 1]
set_property ip_repo_paths [lappend AFU_IP_PATH [get_property ip_repo_paths [current_fileset]]] [current_project]
update_ip_catalog


# add_files -norecurse ../../src/hdl/virtio_csr.v


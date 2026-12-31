# Package Lab 7's hand-written RTL AXI4 kernel (gemv_w4a8_kernel_rtl + Lab 3 gemv_w4a8) as a
# Vitis RTL Kernel (.xo) compatible with Alveo U50 (v++ -l) and run_on_u50.py (XRT / pyxrt).
#
# Invoked by build_u50_rtl_xclbin.sh:
#   vivado -mode batch -source package_rtl_xo.tcl -tclargs <work_dir> <repo_root> <part>
set work_dir  [lindex $argv 0]
set repo_root [lindex $argv 1]
set part      [lindex $argv 2]

set ip_dir "$work_dir/rtl_ip"
set xo_out "$work_dir/gemv_w4a8_kernel_rtl.xo"
file delete -force $ip_dir $xo_out
file mkdir $ip_dir

create_project -in_memory -part $part
add_files [list \
    "$repo_root/labs/lab03_gemv/rtl/gemv_w4a8.sv" \
    "$repo_root/labs/lab07_axi_kernel/rtl/gemv_w4a8_kernel_rtl.sv" \
]
update_compile_order -fileset sources_1

ipx::package_project -root_dir $ip_dir -vendor fpga101 -library kernel -taxonomy /KernelIP \
    -import_files -set_current false
ipx::unload_core "$ip_dir/component.xml"
ipx::edit_ip_in_project -upgrade true -name tmp_edit -directory $ip_dir "$ip_dir/component.xml"

set core [ipx::current_core]
set_property sdx_kernel true $core
set_property sdx_kernel_type rtl $core
set_property name gemv_w4a8_kernel $core

# Associate AXI interfaces with ap_clk
foreach bus {s_axi_control m_axi_gmem0 m_axi_gmem1} {
    ipx::associate_bus_interfaces -busif $bus -clock ap_clk $core
}

# Register map matching Vitis HLS gemv_w4a8_kernel identically (so run_on_u50.py works unchanged)
set reg_blk [ipx::get_address_blocks reg0 -of_objects [ipx::get_memory_maps s_axi_control -of_objects $core]]
foreach {rname roff rsize} {
    CTRL   0x000 32
    GIE    0x004 32
    IER    0x008 32
    ISR    0x00c 32
    wmem   0x010 64
    act    0x01c 64
    y      0x028 64
    base   0x034 32
    beats  0x03c 32
    rows   0x044 32
    kb     0x04c 32
    gb     0x054 32
} {
    set r [ipx::add_register $rname $reg_blk]
    set_property address_offset $roff $r
    set_property size $rsize $r
}

# Bind pointer registers to their AXI4 master ports
set_property value m_axi_gmem0 [ipx::add_register_parameter ASSOCIATED_BUSIF [ipx::get_registers wmem -of_objects $reg_blk]]
set_property value m_axi_gmem1 [ipx::add_register_parameter ASSOCIATED_BUSIF [ipx::get_registers act  -of_objects $reg_blk]]
set_property value m_axi_gmem1 [ipx::add_register_parameter ASSOCIATED_BUSIF [ipx::get_registers y    -of_objects $reg_blk]]

ipx::update_checksums $core
ipx::check_integrity -kernel $core
ipx::save_core $core
close_project

package_xo -xo_path $xo_out -kernel_name gemv_w4a8_kernel -ip_directory $ip_dir -ctrl_protocol ap_ctrl_hs -force
puts "PACKAGED RTL XO: $xo_out"

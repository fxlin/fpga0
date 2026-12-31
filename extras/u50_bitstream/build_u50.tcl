# Build a JTAG-loadable U50 bitstream: XDMA (PCIe gen3 x16, AXI-Lite BAR) -> llm_accel_axil.
# Requires: Vivado 2025.2 with Alveo U50 device support installed and a (free) Vivado-for-Alveo
# license. Run: vivado -mode batch -source build_u50.tcl   [-tclargs <jobs>]
# NEVER RUN YET (no machine with xcu50 support at the time of writing): expect a shakedown.

set jobs [expr {$argc > 0 ? [lindex $argv 0] : 8}]
set part xcu50-fsvh2104-2-e
set root [file normalize [file dirname [info script]]/../..]

create_project -force u50_llm ./build/u50_llm -part $part
# the au50 board part automates PCIe lane/refclk pins; fall back to bare part if absent
if {[llength [get_board_parts -quiet *au50*]]} {
    set_property board_part [lindex [get_board_parts *au50*] end] [current_project]
} else {
    puts "WARNING: au50 board part not installed; PCIe pin constraints must be added by hand"
}

add_files [list \
    $root/labs/lab03_gemv/rtl/gemv_w4a8.sv \
    $root/extras/f2_axil_bram/rtl/llm_accel_axil.sv ]

# Block design: XDMA in AXI-Lite-master mode (register access only, no DMA channels used)
create_bd_design top
set xdma [create_bd_cell -type ip -vlnv xilinx.com:ip:xdma xdma_0]
set_property -dict [list \
    CONFIG.pcie_blk_locn {PCIE4C_X1Y0} \
    CONFIG.pl_link_cap_max_link_width {X16} \
    CONFIG.pl_link_cap_max_link_speed {8.0_GT/s} \
    CONFIG.axilite_master_en {true} \
    CONFIG.axilite_master_size {64} \
    CONFIG.xdma_axi_intf_mm {AXI_Memory_Mapped} ] $xdma

# our accelerator comes in as an RTL module reference
create_bd_cell -type module -reference llm_accel_axil accel_0
connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI_LITE] [get_bd_intf_pins accel_0/s_axil]
connect_bd_net [get_bd_pins xdma_0/axi_aclk]   [get_bd_pins accel_0/clk]

# active-low shell reset -> our active-high rst
set inv [create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic rst_inv]
set_property -dict [list CONFIG.C_OPERATION {not} CONFIG.C_SIZE {1}] $inv
connect_bd_net [get_bd_pins xdma_0/axi_aresetn] [get_bd_pins rst_inv/Op1]
connect_bd_net [get_bd_pins rst_inv/Res]        [get_bd_pins accel_0/rst]

# PCIe refclk + reset + lanes to board interfaces (board part) or external ports
if {[llength [get_board_parts -quiet *au50*]]} {
    apply_bd_automation -rule xilinx.com:bd_rule:xdma \
        -config {accel_mode {false} link_speed {8.0_GT/s} lane_width {X16}} $xdma
} else {
    make_bd_intf_pins_external [get_bd_intf_pins xdma_0/pcie_mgt]
    make_bd_pins_external      [get_bd_pins xdma_0/sys_rst_n]
}

assign_bd_address
validate_bd_design
make_wrapper -files [get_files top.bd] -top -import
set_property top top_wrapper [current_fileset]

launch_runs synth_1 -jobs $jobs;  wait_on_runs synth_1
launch_runs impl_1 -to_step write_bitstream -jobs $jobs;  wait_on_runs impl_1

set rpt [get_property DIRECTORY [get_runs impl_1]]
puts "RESULT bitstream=[glob -nocomplain $rpt/*.bit] (program via hw_manager over the U50 maintenance/JTAG port)"

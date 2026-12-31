# Package Lab 9's 4-PC 512-bit HBM W4A8 GEMV RTL kernel (gemv_hbm_kernel) as a Vitis 2022.1
# RTL .xo compatible with Alveo U50 (v++ -l) and u50/bench_u50.py (XRT / pyxrt).
set work_dir  [lindex $argv 0]
set repo_root [lindex $argv 1]
set part      [lindex $argv 2]

set kernel   gemv_hbm_kernel
set lab_dir  "$repo_root/labs/lab09_hbm_gemv"
set pkg_dir  "$work_dir/packaged"
set tmp_proj "$work_dir/tmp_proj"
set xo_out   "$work_dir/$kernel.xo"

file delete -force $pkg_dir $tmp_proj $xo_out

create_project -force kpack $tmp_proj -part $part
add_files -norecurse [list \
    "$lab_dir/rtl/gemv_row_bank.sv" \
    "$lab_dir/rtl/axi_rd_dma_512.sv" \
    "$lab_dir/rtl/gemv_hbm_core.sv" \
    "$lab_dir/rtl/gemv_hbm_u50_top.sv" \
    "$lab_dir/u50/gemv_hbm_kernel.v" \
]
foreach f [get_files -filter {NAME =~ *.sv}] { set_property file_type SystemVerilog $f }
set_property top $kernel [current_fileset]
update_compile_order -fileset sources_1

# Elaborate first and fail loudly on any syntax issue or blackbox before a 30+ min v++ link.
synth_design -rtl -rtl_skip_ip -rtl_skip_constraints -top $kernel -part $part -name rtl_check
set blackboxes [get_cells -quiet -hier -filter {IS_BLACKBOX == 1}]
if {[llength $blackboxes] > 0} {
    puts "BLACKBOX_FOUND: $blackboxes"
    puts "PACKAGE_XO_FAILED"
    exit 1
}
puts "ELABORATION_OK [llength [get_cells -quiet -hier]] cells, no black boxes"
close_design

ipx::package_project -root_dir $pkg_dir -vendor xilinx.com -library RTLKernel \
    -taxonomy /KernelIP -import_files -set_current false
ipx::unload_core "$pkg_dir/component.xml"
ipx::edit_ip_in_project -upgrade true -name tmp_edit -directory $pkg_dir "$pkg_dir/component.xml"

set core [ipx::current_core]
set_property core_revision   1     $core
set_property sdx_kernel      true  $core
set_property sdx_kernel_type rtl   $core
set_property supported_families { \
    virtexuplusHBM Production \
    virtexuplus    Production \
    kintexuplus    Production \
    zynquplus      Production \
} $core

foreach bus {s_axi_control m_axi_io m_axi_w0 m_axi_w1 m_axi_w2 m_axi_w3} {
    ipx::associate_bus_interfaces -busif $bus -clock ap_clk $core
}

set clkif [ipx::get_bus_interfaces ap_clk -of_objects $core]
if {[llength [ipx::get_bus_parameters ASSOCIATED_RESET -of_objects $clkif]] == 0} {
    ipx::add_bus_parameter ASSOCIATED_RESET $clkif
}
set_property value ap_rst_n [ipx::get_bus_parameters ASSOCIATED_RESET -of_objects $clkif]

ipx::create_xgui_files $core
ipx::update_checksums   $core
ipx::check_integrity -kernel $core
ipx::save_core $core
close_project -delete

package_xo -xo_path $xo_out -kernel_name $kernel -ip_directory $pkg_dir \
    -kernel_xml "$lab_dir/u50/kernel.xml" -force

if {[file exists $xo_out]} {
    puts "PACKAGE_XO_OK [file size $xo_out] bytes"
} else {
    puts "PACKAGE_XO_FAILED"
    exit 1
}

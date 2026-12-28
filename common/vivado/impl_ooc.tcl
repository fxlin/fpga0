# Out-of-context synthesis + place & route of one module, with timing and utilization reports.
#
#   vivado -mode batch -nojournal -nolog -source impl_ooc.tcl \
#          -tclargs <top> <part> <clock_period_ns> <out_dir> "<GEN=VAL,...>" <file.sv> [more.sv ...]
#
# "Out of context" (OOC) means: implement this module on its own, as if it were a block inside
# a bigger design. Its ports don't go to FPGA pins, so no pin constraints and no I/O buffers are
# needed. It's the standard way to measure what a single block costs and how fast it can clock.
# Usually called through labs/*/run_impl.sh, which fills in the arguments.

if {[llength $argv] < 6} {
    puts "usage: -tclargs <top> <part> <period_ns> <out_dir> <generics> <files...>"
    exit 1
}
lassign $argv top part period outdir generics
set files [lrange $argv 5 end]
file mkdir $outdir

# ---------------------------------------------------------------- read + synthesize
foreach f $files { read_verilog -sv $f }
set gargs {}
foreach g [split $generics ","] {
    set g [string trim $g]
    if {$g ne ""} { lappend gargs -generic $g }
}
# extra synthesis options, e.g. SYNTH_OPTS="-max_dsp 0" (no DSPs: LUT multipliers)
set extra {}
if {[info exists ::env(SYNTH_OPTS)]} { set extra $::env(SYNTH_OPTS) }
synth_design -top $top -part $part -mode out_of_context {*}$gargs {*}$extra

# One clock on the port named clk (or ap_clk for Vitis/AXI kernels). Period in ns: 4.0 = 250 MHz.
set clk_port [get_ports -quiet clk]
if {[llength $clk_port] == 0} { set clk_port [get_ports ap_clk] }
create_clock -name clk -period $period $clk_port
report_utilization -file $outdir/util_post_synth.rpt

# ---------------------------------------------------------------- implement
opt_design
place_design
phys_opt_design
route_design

# ---------------------------------------------------------------- reports
report_utilization                       -file $outdir/util.rpt
report_utilization -hierarchical         -file $outdir/util_hier.rpt
report_timing_summary -max_paths 10      -file $outdir/timing_summary.rpt
report_timing -max_paths 5 -nworst 1 -path_type full -input_pins -file $outdir/critical_paths.rpt
write_checkpoint -force $outdir/routed.dcp

# ---------------------------------------------------------------- one-line summary
# Timing: the worst setup path. A design with no register-to-register path (Lab 4's ROM: port ->
# block RAM -> port) has no constrained path at all, so WNS and Fmax are reported as n/a.
set paths [get_timing_paths -max_paths 1 -nworst 1 -setup]
if {[llength $paths] > 0 && [get_property SLACK [lindex $paths 0]] ne ""} {
    set wns_v [get_property SLACK [lindex $paths 0]]
    set wns   [format "%.3fns" $wns_v]
    set fmax  [format "%.0fMHz" [expr {1000.0 / ($period - $wns_v)}]]
    set crit  [get_property STARTPOINT_PIN [lindex $paths 0]]
} else {
    set wns "n/a"; set fmax "n/a"; set crit "none"
}
# Resources: the same numbers util.rpt shows, read from its tables. Counting cells instead would
# disagree with the report: a DSP48E2 is a macro of 8 sub-cells, and two small LUTs that share one
# physical LUT6 count once in "CLB LUTs".
set util [report_utilization -return_string]
proc util_row {util name} {
    if {[regexp -line "^\\|\\s*$name\\s*\\|\\s*(\[0-9.\]+)\\s*\\|" $util -> v]} { return $v }
    return 0
}
set luts   [util_row $util "CLB LUTs"]
set ffs    [util_row $util "CLB Registers"]
set dsps   [util_row $util "DSPs"]
set bram   [util_row $util "Block RAM Tile"]
set uram   [util_row $util "URAM"]
set lutram [util_row $util "LUT as Memory"]
puts [format "RESULT top=%s part=%s generics=%s period=%.3fns WNS=%s Fmax=%s LUT=%s FF=%s DSP=%s BRAM36=%s URAM=%s LUTRAM=%s crit_start=%s" \
          $top $part $generics $period $wns $fmax $luts $ffs $dsps $bram $uram $lutram $crit]

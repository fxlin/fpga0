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

# One clock on the port named clk. Period in ns: 4.0 = 250 MHz, 3.333 = 300 MHz, 2.5 = 400 MHz.
create_clock -name clk -period $period [get_ports clk]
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
set wns  [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]
set fmax [expr {1000.0 / ($period - $wns)}]
proc count {pattern} { return [llength [get_cells -quiet -hierarchical -filter "REF_NAME =~ $pattern"]] }
set luts   [count "LUT*"]
set ffs    [expr {[count "FD*"]}]
set dsps   [count "DSP*"]
set bram   [expr {[count "RAMB36*"] + 0.5 * [count "RAMB18*"]}]
set uram   [count "URAM*"]
set lutram [expr {[count "RAM16*"] + [count "RAM32*"] + [count "RAM64*"] + [count "SRL*"]}]
set crit   [get_property STARTPOINT_PIN [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]
puts [format "RESULT top=%s part=%s generics=%s period=%.3fns WNS=%.3fns Fmax=%.0fMHz LUT=%d FF=%d DSP=%d BRAM36=%.1f URAM=%d LUTRAM=%d crit_start=%s" \
          $top $part $generics $period $wns $fmax $luts $ffs $dsps $bram $uram $lutram $crit]

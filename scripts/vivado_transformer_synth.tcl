# Boardless synthesis of transformer_top (or, with the optional 6th argument,
# transformer_generate_top = transformer_top + on-chip generation loop) for a
# real packed checkpoint.
# Usage:
#   vivado -mode batch -source scripts/vivado_transformer_synth.tcl \
#     -tclargs build/transformer/tiny_stories/context16_one_token \
#              build/vivado_transformer 10.0 4 8 [transformer_top|transformer_generate_top] [batch]
# mem dir comes from python/transformer_sim.py / pack_transformer.py (build/gpt/<run>).

set root [file normalize [file join [file dirname [info script]] ".."]]
set mem_dir [file normalize [lindex $argv 0]]
set out [file normalize [file join $root [lindex $argv 1]]]
set period [lindex $argv 2]
if {$period eq ""} { set period 10.0 }
set lanes [lindex $argv 3]
if {$lanes eq ""} { set lanes 4 }
set cache_bits [lindex $argv 4]
if {$cache_bits eq ""} { set cache_bits 8 }
set top_module [lindex $argv 5]
if {$top_module eq ""} { set top_module transformer_top }
# prompt batching (BATCH tokens per core start, needs ROWS >= 2 in top_params.json); default 1
set batch [lindex $argv 6]
if {$batch eq ""} { set batch 1 }
if {$top_module ni {transformer_top transformer_generate_top}} {
    error "top module must be transformer_top or transformer_generate_top, got $top_module"
}
file mkdir $out

set project_dir [file join $out vivado_project]
create_project -force transformer_u250 $project_dir -part xcu250-figd2104-2L-e
set rtl_files {
    matvec_stream.sv rmsnorm_unit.sv attention_unit.sv
    argmax_unit.sv op_sequencer.sv transformer_top.sv
    generate_ctrl.sv transformer_generate_top.sv
}
set sources {}
foreach name $rtl_files { lappend sources [file join $root rtl $name] }
add_files -norecurse $sources
set_property top $top_module [get_filesets sources_1]
# arithmetic constants written by pack_transformer.py (top_params.json)
set fd [open [file join $mem_dir top_params.json] r]
set txt [read $fd]
close $fd
foreach key {NORM_SCALE SCORE_DIV SILU_SHIFT} {
    if {![regexp "\"$key\": *(\[0-9\]+)" $txt -> top($key)]} { error "missing $key in top_params.json" }
}
# ROWS (output rows per matvec cycle) is written by pack_transformer.py --rows; absent = 1
if {![regexp "\"ROWS\": *(\[0-9\]+)" $txt -> top(ROWS)]} { set top(ROWS) 1 }
set generics [list DIM=64 HIDDEN=172 N_LAYERS=5 N_HEADS=8 N_KV_HEADS=4 \
    VOCAB=512 SEQ=16 LANES=$lanes CACHE_BITS=$cache_bits \
    "W_PREFIX=\"$mem_dir/w.lane\"" \
    "MULT_FILE=\"$mem_dir/multiplier.mem\"" \
    "SHIFT_FILE=\"$mem_dir/shift.mem\"" \
    "EMBED_FILE=\"$mem_dir/embedding.mem\"" \
    "ROPE_COS_FILE=\"$mem_dir/rope_cos.mem\"" \
    "ROPE_SIN_FILE=\"$mem_dir/rope_sin.mem\"" \
    "SILU_FILE=\"$mem_dir/silu.mem\"" \
    "EXP_FILE=\"$mem_dir/exp.mem\"" \
    NORM_SCALE=$top(NORM_SCALE) SCORE_DIV=$top(SCORE_DIV) SILU_SHIFT=$top(SILU_SHIFT) \
    ROWS=$top(ROWS) BATCH=$batch]
set_property generic $generics [get_filesets sources_1]
set xdc_template [file join $root constraints/u250/transformer_virtual_clock.xdc]
set xdc_fd [open $xdc_template r]
set xdc_text [read $xdc_fd]
close $xdc_fd
set xdc_text [string map [list "10.000" $period] $xdc_text]
set xdc_path [file join $out transformer_clock.xdc]
set xdc_fd [open $xdc_path w]
puts -nonewline $xdc_fd $xdc_text
close $xdc_fd
add_files -fileset constrs_1 -norecurse $xdc_path
launch_runs synth_1 -jobs 1
wait_on_run synth_1
open_run synth_1
report_utilization -hierarchical -file [file join $out utilization_synth.rpt]
report_timing_summary -file [file join $out timing_synth.rpt]
write_checkpoint -force [file join $out transformer_synth.dcp]
puts "Wrote transformer synthesis reports to $out"

# Vivado Batch Build Script for uart_scroll_display on Nexys A7-100T
# Run from indic-translator-fpga/fpga/:
#   vivado -mode batch -source build.tcl

set proj_name "uart_scroll_proj"
set proj_dir  "./vivado_proj"
set out_dir   "./out"
file mkdir $out_dir

create_project $proj_name $proj_dir -part xc7a100tcsg324-1 -force

add_files ./rtl/uart_scroll_display.v
add_files -fileset constrs_1 ./constraints/nexys_a7.xdc
set_property top uart_scroll_display [current_fileset]

launch_runs synth_1 -jobs 4
wait_on_run synth_1

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

open_run impl_1
report_timing_summary -file $out_dir/timing_summary.rpt
report_utilization    -file $out_dir/utilization.rpt

file copy -force $proj_dir/${proj_name}.runs/impl_1/uart_scroll_display.bit $out_dir/uart_scroll_display.bit
puts "=== BITSTREAM WRITTEN TO $out_dir/uart_scroll_display.bit ==="

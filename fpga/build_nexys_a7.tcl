# Vivado Batch TCL Build Script for Nexys A7-100T Edge AI Translator
# Run from project root:
#   vivado -mode batch -source fpga/build_nexys_a7.tcl

set proj_name "nexys_a7_translator"
set proj_dir  "fpga/vivado_proj"
set part_name "xc7a100tcsg324-1"

create_project $proj_name $proj_dir -part $part_name -force

# Add RTL sources
add_files [glob rtl/*.sv]
set_property file_type SystemVerilog [get_files *.sv]

# Add LUT memory initialization files
add_files export/exp_lut.mem
add_files export/rsqrt_lut.mem

# Add XDC constraints
add_files -fileset constrs_1 fpga/Nexys-A7-100T-Master.xdc

# Set top module
set_property top nexys_a7_top [current_fileset]
set_property verilog_define {SYNTHESIS=1} [current_fileset]

# Generate Clocking Wizard IP (100 MHz -> 200 MHz for MIG IDELAYCTRL)
create_ip -name clk_wiz -vendor xilinx.com -library ip -module_name clk_wiz_0
set_property -dict [list \
    CONFIG.PRIM_IN_FREQ {100.000} \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {200.000} \
    CONFIG.RESET_TYPE {ACTIVE_LOW} \
    CONFIG.RESET_PORT {resetn} \
] [get_ips clk_wiz_0]
generate_target all [get_ips clk_wiz_0]

# Generate MIG 7-Series IP for Nexys A7-100T DDR2 (MT47H64M16HR-25E, 64-bit AXI4)
# Note: Place Digilent's mig_a.prj (from Digilent vivado-boards repo) in fpga/mig_a.prj
# or configure mig_7series_0 once in Vivado IP Catalog GUI.
if {[file exists "fpga/mig_a.prj"]} {
    create_ip -name mig_7series -vendor xilinx.com -library ip -module_name mig_7series_0
    set_property -dict [list CONFIG.XML_INPUT_FILE [file normalize "fpga/mig_a.prj"]] [get_ips mig_7series_0]
    generate_target all [get_ips mig_7series_0]
} else {
    puts "WARNING: fpga/mig_a.prj not found. Generate mig_7series_0 in Vivado IP Catalog for Nexys A7 DDR2 before impl."
}

# Synthesis
launch_runs synth_1 -jobs 4
wait_on_run synth_1

# Implementation & Bitstream
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

# Reports
open_run impl_1
report_utilization -file $proj_dir/utilization.rpt
report_timing_summary -file $proj_dir/timing_summary.rpt

file copy -force $proj_dir/${proj_name}.runs/impl_1/nexys_a7_top.bit fpga/nexys_a7_translator.bit
puts "=== BITSTREAM GENERATED: fpga/nexys_a7_translator.bit ==="

# Vivado xsim batch simulation script
# Run from project root: vivado -mode batch -source tb/run_sim.tcl

set rtl_files [list \
    rtl/accel_pkg.sv \
    rtl/uart_rx.sv \
    rtl/uart_tx.sv \
    rtl/seven_seg_ctrl.sv \
    rtl/systolic_pe.sv \
    rtl/systolic_array_8x8.sv \
    rtl/requant_unit.sv \
    rtl/rmsnorm_unit.sv \
    rtl/softmax_unit.sv \
    rtl/kv_cache_bram.sv \
    rtl/axi_ddr2_master.sv \
    rtl/cmd_parser.sv \
    rtl/transformer_core.sv \
]

proc run_tb {tb_name rtl_list} {
    puts "=== Running $tb_name ==="
    exec xvlog -sv {*}$rtl_list tb/${tb_name}.sv
    exec xelab -debug typical $tb_name -s sim_${tb_name}
    set out [exec xsim sim_${tb_name} -runall]
    puts $out
}

run_tb tb_systolic      $rtl_files
run_tb tb_rmsnorm       $rtl_files
run_tb tb_softmax       $rtl_files
run_tb tb_uart_cmd      $rtl_files
run_tb tb_full_pipeline $rtl_files
puts "=== ALL SIMULATIONS FINISHED ==="

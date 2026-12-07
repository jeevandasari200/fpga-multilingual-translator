# Vivado xsim script for tb_uart_scroll_display
# Run from indic-translator-fpga/fpga/:
#   vivado -mode batch -source run_sim.tcl

exec xvlog ./rtl/uart_scroll_display.v ./tb/tb_uart_scroll_display.v
exec xelab -debug typical tb_uart_scroll_display -s sim_uart_scroll
set out [exec xsim sim_uart_scroll -runall]
puts $out

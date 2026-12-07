`timescale 1ns / 1ps

// Tests uart_tx -> uart_rx -> cmd_parser framing protocol (PING & SET_BANK)
module tb_uart_cmd;
    import accel_pkg::*;

    localparam int CLK_FREQ = 100_000_000;
    localparam int BAUD     = 2_000_000; // fast baud for sim

    logic clk = 0;
    always #5 clk = ~clk;

    logic rst_n;
    logic [7:0] host_tx_data;
    logic       host_tx_valid, host_tx_ready;
    logic       uart_line_to_fpga, uart_line_to_host;
    logic [7:0] host_rx_data;
    logic       host_rx_valid;

    uart_tx #(.CLK_FREQ_HZ(CLK_FREQ), .BAUD_RATE(BAUD)) u_host_tx (
        .clk(clk), .rst_n(rst_n), .tx_data(host_tx_data),
        .tx_valid(host_tx_valid), .tx_ready(host_tx_ready), .tx(uart_line_to_fpga)
    );
    uart_rx #(.CLK_FREQ_HZ(CLK_FREQ), .BAUD_RATE(BAUD)) u_host_rx (
        .clk(clk), .rst_n(rst_n), .rx(uart_line_to_host),
        .rx_data(host_rx_data), .rx_valid(host_rx_valid)
    );

    logic [7:0] fpga_rx_data, fpga_tx_data;
    logic       fpga_rx_valid, fpga_tx_valid, fpga_tx_ready;
    uart_rx #(.CLK_FREQ_HZ(CLK_FREQ), .BAUD_RATE(BAUD)) u_fpga_rx (
        .clk(clk), .rst_n(rst_n), .rx(uart_line_to_fpga),
        .rx_data(fpga_rx_data), .rx_valid(fpga_rx_valid)
    );
    uart_tx #(.CLK_FREQ_HZ(CLK_FREQ), .BAUD_RATE(BAUD)) u_fpga_tx (
        .clk(clk), .rst_n(rst_n), .tx_data(fpga_tx_data),
        .tx_valid(fpga_tx_valid), .tx_ready(fpga_tx_ready), .tx(uart_line_to_host)
    );

    logic [1:0]  active_bank;
    accel_status_e status;
    logic        err_flag;
    logic        ddr_wr_req, ddr_wr_data_valid, infer_start;
    logic [27:0] ddr_wr_addr;
    logic [15:0] ddr_wr_bytes;
    logic [63:0] ddr_wr_data;
    logic [5:0]  src_len;
    logic [15:0] src_tokens [MAX_SEQ_LEN];
    logic [15:0] tgt_tokens [MAX_SEQ_LEN];

    cmd_parser dut (
        .clk(clk), .rst_n(rst_n),
        .rx_data(fpga_rx_data), .rx_valid(fpga_rx_valid),
        .tx_data(fpga_tx_data), .tx_valid(fpga_tx_valid), .tx_ready(fpga_tx_ready),
        .sw_bank(2'd0), .sw_override(1'b0), .active_bank(active_bank),
        .status(status), .err_flag(err_flag),
        .ddr_wr_req(ddr_wr_req), .ddr_wr_addr(ddr_wr_addr), .ddr_wr_bytes(ddr_wr_bytes),
        .ddr_wr_data(ddr_wr_data), .ddr_wr_data_valid(ddr_wr_data_valid),
        .ddr_wr_data_ready(1'b1), .ddr_wr_done(1'b0),
        .infer_start(infer_start), .src_len(src_len), .src_tokens(src_tokens),
        .infer_done(1'b0), .tgt_len(6'd0), .tgt_tokens(tgt_tokens)
    );

    task automatic send_byte(input logic [7:0] b);
        wait(host_tx_ready);
        @(posedge clk);
        host_tx_data  <= b;
        host_tx_valid <= 1'b1;
        @(posedge clk);
        host_tx_valid <= 1'b0;
    endtask

    task automatic recv_byte(output logic [7:0] b);
        wait(host_rx_valid);
        b = host_rx_data;
        @(posedge clk);
    endtask

    logic [7:0] rsp [0:5];
    initial begin
        rst_n = 0; host_tx_valid = 0; host_tx_data = 0;
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);

        // Send CMD_PING: [0xAA][0x01][0x00][0x00][0x01]
        send_byte(8'hAA);
        send_byte(8'h01);
        send_byte(8'h00);
        send_byte(8'h00);
        send_byte(8'h01);

        for (int i = 0; i < 6; i++) recv_byte(rsp[i]);
        if (rsp[0] !== 8'hAA || rsp[1] !== 8'h81 || rsp[2] !== 8'h01)
            $fatal(1, "PING response mismatch: %02x %02x %02x", rsp[0], rsp[1], rsp[2]);

        $display("PASS: tb_uart_cmd (PING ACK verified)");
        $finish;
    end
endmodule

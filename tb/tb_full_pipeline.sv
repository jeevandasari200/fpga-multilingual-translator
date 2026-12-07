`timescale 1ns / 1ps

// Full-Pipeline Testbench with Behavioral AXI4 DDR2 Memory Slave
module tb_full_pipeline;
    import accel_pkg::*;

    localparam int CLK_FREQ = 100_000_000;
    localparam int BAUD     = 2_000_000;
    localparam int MEM_SIZE = 4 * 1024 * 1024; // 4 MB behavioral DDR2 bank

    logic clk = 0;
    always #5 clk = ~clk;

    logic        rst_n;
    logic        infer_start, infer_done;
    logic [5:0]  src_len, tgt_len;
    logic [15:0] src_tokens [MAX_SEQ_LEN];
    logic [15:0] tgt_tokens [MAX_SEQ_LEN];

    logic        ddr_rd_req, ddr_rd_busy, ddr_rd_valid, ddr_rd_done;
    logic [27:0] ddr_rd_addr;
    logic [15:0] ddr_rd_bytes;
    logic [63:0] ddr_rd_data;

    // AXI4 wires
    logic [3:0]  axi_awid, axi_arid, axi_bid, axi_rid;
    logic [27:0] axi_awaddr, axi_araddr;
    logic [7:0]  axi_awlen, axi_arlen;
    logic [2:0]  axi_awsize, axi_arsize;
    logic [1:0]  axi_awburst, axi_arburst;
    logic        axi_awvalid, axi_awready, axi_wlast, axi_wvalid, axi_wready;
    logic [63:0] axi_wdata, axi_rdata;
    logic [7:0]  axi_wstrb;
    logic [1:0]  axi_bresp, axi_rresp;
    logic        axi_bvalid, axi_bready, axi_arvalid, axi_arready;
    logic        axi_rlast, axi_rvalid, axi_rready;

    transformer_core #(
        .EXP_LUT_FILE   ("export/exp_lut.mem"),
        .RSQRT_LUT_FILE ("export/rsqrt_lut.mem")
    ) u_core (
        .clk(clk), .rst_n(rst_n),
        .start(infer_start), .bank_id(2'd0),
        .src_len(src_len), .src_tokens(src_tokens),
        .done(infer_done), .tgt_len(tgt_len), .tgt_tokens(tgt_tokens),
        .ddr_rd_req(ddr_rd_req), .ddr_rd_addr(ddr_rd_addr), .ddr_rd_bytes(ddr_rd_bytes),
        .ddr_rd_busy(ddr_rd_busy), .ddr_rd_data(ddr_rd_data),
        .ddr_rd_valid(ddr_rd_valid), .ddr_rd_done(ddr_rd_done)
    );

    axi_ddr2_master u_axi (
        .clk(clk), .rst_n(rst_n),
        .rd_req(ddr_rd_req), .rd_addr(ddr_rd_addr), .rd_bytes(ddr_rd_bytes),
        .rd_busy(ddr_rd_busy), .rd_data(ddr_rd_data), .rd_valid(ddr_rd_valid), .rd_done(ddr_rd_done),
        .wr_req(1'b0), .wr_addr(28'd0), .wr_bytes(16'd0), .wr_data(64'd0),
        .wr_data_valid(1'b0), .wr_data_ready(), .wr_done(),
        .m_axi_awid(axi_awid), .m_axi_awaddr(axi_awaddr), .m_axi_awlen(axi_awlen),
        .m_axi_awsize(axi_awsize), .m_axi_awburst(axi_awburst), .m_axi_awvalid(axi_awvalid),
        .m_axi_awready(axi_awready), .m_axi_wdata(axi_wdata), .m_axi_wstrb(axi_wstrb),
        .m_axi_wlast(axi_wlast), .m_axi_wvalid(axi_wvalid), .m_axi_wready(axi_wready),
        .m_axi_bid(axi_bid), .m_axi_bresp(axi_bresp), .m_axi_bvalid(axi_bvalid), .m_axi_bready(axi_bready),
        .m_axi_arid(axi_arid), .m_axi_araddr(axi_araddr), .m_axi_arlen(axi_arlen),
        .m_axi_arsize(axi_arsize), .m_axi_arburst(axi_arburst), .m_axi_arvalid(axi_arvalid),
        .m_axi_arready(axi_arready), .m_axi_rid(axi_rid), .m_axi_rdata(axi_rdata),
        .m_axi_rresp(axi_rresp), .m_axi_rlast(axi_rlast), .m_axi_rvalid(axi_rvalid), .m_axi_rready(axi_rready)
    );

    // Behavioral AXI4 Read-Only Slave preloaded with weights_ddr2.mem
    logic [7:0] ddr_mem [0:MEM_SIZE-1];
    initial begin
        $readmemh("export/weights_ddr2.mem", ddr_mem);
    end

    assign axi_awready = 1'b1;
    assign axi_wready  = 1'b1;
    assign axi_bvalid  = 1'b0;
    assign axi_bid     = 4'd0;
    assign axi_bresp   = 2'b00;
    assign axi_rid     = 4'd0;
    assign axi_rresp   = 2'b00;

    typedef enum logic [0:0] {S_IDLE, S_BURST} axi_s_e;
    axi_s_e axi_s;
    logic [27:0] ar_addr_q;
    logic [7:0]  ar_rem_q;

    assign axi_arready = (axi_s == S_IDLE);
    assign axi_rvalid  = (axi_s == S_BURST);
    assign axi_rlast   = (axi_s == S_BURST) && (ar_rem_q == 8'd0);

    always_comb begin
        for (int b = 0; b < 8; b++)
            axi_rdata[b*8 +: 8] = ddr_mem[(ar_addr_q + b) % MEM_SIZE];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            axi_s     <= S_IDLE;
            ar_addr_q <= '0;
            ar_rem_q  <= '0;
        end else begin
            case (axi_s)
                S_IDLE: if (axi_arvalid) begin
                    ar_addr_q <= axi_araddr;
                    ar_rem_q  <= axi_arlen;
                    axi_s     <= S_BURST;
                end
                S_BURST: if (axi_rready) begin
                    if (ar_rem_q == 8'd0)
                        axi_s <= S_IDLE;
                    else begin
                        ar_addr_q <= ar_addr_q + 28'd8;
                        ar_rem_q  <= ar_rem_q - 8'd1;
                    end
                end
            endcase
        end
    end

    initial begin
        rst_n = 0; infer_start = 0;
        src_len = 6'd5;
        src_tokens[0] = 16'd4;
        src_tokens[1] = 16'd12;
        src_tokens[2] = 16'd45;
        src_tokens[3] = 16'd78;
        src_tokens[4] = 16'd3;
        for (int i = 5; i < MAX_SEQ_LEN; i++) src_tokens[i] = 16'd0;

        repeat (5) @(posedge clk);
        rst_n = 1;
        @(posedge clk);
        infer_start = 1;
        @(posedge clk);
        infer_start = 0;

        wait(infer_done);
        @(posedge clk);
        $display("PASS: tb_full_pipeline completed, tgt_len=%0d, first_tok=%0d", tgt_len, tgt_tokens[0]);
        $finish;
    end
endmodule

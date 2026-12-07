`timescale 1ns / 1ps

// AXI4 Burst Read/Write Master for MIG 7-Series DDR2 (64-bit data bus, 28-bit byte addr)
// Provides a simple request/stream interface to transformer_core and cmd_parser.
module axi_ddr2_master #(
    parameter int ADDR_W = 28,
    parameter int DATA_W = 64 // 8 bytes per beat
)(
    input  logic              clk,
    input  logic              rst_n,

    // Read request interface
    input  logic              rd_req,
    input  logic [ADDR_W-1:0] rd_addr,      // 8-byte aligned
    input  logic [15:0]       rd_bytes,     // multiple of 8 bytes (up to 64KB)
    output logic              rd_busy,
    output logic [DATA_W-1:0] rd_data,
    output logic              rd_valid,
    output logic              rd_done,

    // Write request interface (for loading weights into DDR2 over UART)
    input  logic              wr_req,
    input  logic [ADDR_W-1:0] wr_addr,      // 8-byte aligned
    input  logic [15:0]       wr_bytes,     // multiple of 8 bytes
    input  logic [DATA_W-1:0] wr_data,
    input  logic              wr_data_valid,
    output logic              wr_data_ready,
    output logic              wr_done,

    // AXI4 Master Interface
    output logic [3:0]        m_axi_awid,
    output logic [ADDR_W-1:0] m_axi_awaddr,
    output logic [7:0]        m_axi_awlen,
    output logic [2:0]        m_axi_awsize,
    output logic [1:0]        m_axi_awburst,
    output logic              m_axi_awvalid,
    input  logic              m_axi_awready,

    output logic [DATA_W-1:0] m_axi_wdata,
    output logic [DATA_W/8-1:0] m_axi_wstrb,
    output logic              m_axi_wlast,
    output logic              m_axi_wvalid,
    input  logic              m_axi_wready,

    input  logic [3:0]        m_axi_bid,
    input  logic [1:0]        m_axi_bresp,
    input  logic              m_axi_bvalid,
    output logic              m_axi_bready,

    output logic [3:0]        m_axi_arid,
    output logic [ADDR_W-1:0] m_axi_araddr,
    output logic [7:0]        m_axi_arlen,
    output logic [2:0]        m_axi_arsize,
    output logic [1:0]        m_axi_arburst,
    output logic              m_axi_arvalid,
    input  logic              m_axi_arready,

    input  logic [3:0]        m_axi_rid,
    input  logic [DATA_W-1:0] m_axi_rdata,
    input  logic [1:0]        m_axi_rresp,
    input  logic              m_axi_rlast,
    input  logic              m_axi_rvalid,
    output logic              m_axi_rready
);
    localparam int BYTES_PER_BEAT = DATA_W / 8; // 8
    localparam int MAX_BURST_BEATS = 64;        // 512 bytes per AXI burst (well within 4KB boundary)

    assign m_axi_awid    = 4'd0;
    assign m_axi_awsize  = 3'b011; // 8 bytes
    assign m_axi_awburst = 2'b01;  // INCR
    assign m_axi_wstrb   = {(DATA_W/8){1'b1}};
    assign m_axi_arid    = 4'd0;
    assign m_axi_arsize  = 3'b011; // 8 bytes
    assign m_axi_arburst = 2'b01;  // INCR

    // -------------------------------------------------------------------------
    // Read Channel FSM
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {RD_IDLE, RD_AR, RD_DATA, RD_DONE} rd_state_e;
    rd_state_e rd_state;

    logic [ADDR_W-1:0] r_cur_addr;
    logic [15:0]       r_beats_rem;
    logic [7:0]        r_burst_beats; // 1..64

    assign rd_busy      = (rd_state != RD_IDLE);
    assign m_axi_rready = (rd_state == RD_DATA);
    assign rd_data      = m_axi_rdata;
    assign rd_valid     = (rd_state == RD_DATA) && m_axi_rvalid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_state      <= RD_IDLE;
            m_axi_arvalid <= 1'b0;
            m_axi_araddr  <= '0;
            m_axi_arlen   <= '0;
            r_cur_addr    <= '0;
            r_beats_rem   <= '0;
            r_burst_beats <= '0;
            rd_done       <= 1'b0;
        end else begin
            rd_done <= 1'b0;
            case (rd_state)
                RD_IDLE: begin
                    if (rd_req && rd_bytes > 0) begin
                        r_cur_addr  <= rd_addr;
                        r_beats_rem <= (rd_bytes + BYTES_PER_BEAT - 1) >> 3;
                        rd_state    <= RD_AR;
                    end
                end

                RD_AR: begin
                    logic [7:0] beats;
                    beats = (r_beats_rem > MAX_BURST_BEATS) ? 8'(MAX_BURST_BEATS) : r_beats_rem[7:0];
                    m_axi_araddr  <= r_cur_addr;
                    m_axi_arlen   <= beats - 8'd1;
                    m_axi_arvalid <= 1'b1;
                    r_burst_beats <= beats;
                    if (m_axi_arvalid && m_axi_arready) begin
                        m_axi_arvalid <= 1'b0;
                        rd_state      <= RD_DATA;
                    end
                end

                RD_DATA: begin
                    if (m_axi_rvalid && m_axi_rready && m_axi_rlast) begin
                        if (r_beats_rem <= {8'd0, r_burst_beats}) begin
                            rd_state <= RD_DONE;
                        end else begin
                            r_beats_rem <= r_beats_rem - {8'd0, r_burst_beats};
                            r_cur_addr  <= r_cur_addr + ({16'd0, r_burst_beats} << 3);
                            rd_state    <= RD_AR;
                        end
                    end
                end

                RD_DONE: begin
                    rd_done  <= 1'b1;
                    rd_state <= RD_IDLE;
                end
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Write Channel FSM
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {WR_IDLE, WR_AW, WR_DATA, WR_B, WR_DONE} wr_state_e;
    wr_state_e wr_state;

    logic [ADDR_W-1:0] w_cur_addr;
    logic [15:0]       w_beats_rem;
    logic [7:0]        w_burst_beats;
    logic [7:0]        w_beat_cnt;

    assign wr_data_ready = (wr_state == WR_DATA) && m_axi_wready;
    assign m_axi_wvalid  = (wr_state == WR_DATA) && wr_data_valid;
    assign m_axi_wdata   = wr_data;
    assign m_axi_wlast   = (wr_state == WR_DATA) && (w_beat_cnt == w_burst_beats - 8'd1);
    assign m_axi_bready  = (wr_state == WR_B);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state      <= WR_IDLE;
            m_axi_awvalid <= 1'b0;
            m_axi_awaddr  <= '0;
            m_axi_awlen   <= '0;
            w_cur_addr    <= '0;
            w_beats_rem   <= '0;
            w_burst_beats <= '0;
            w_beat_cnt    <= '0;
            wr_done       <= 1'b0;
        end else begin
            wr_done <= 1'b0;
            case (wr_state)
                WR_IDLE: begin
                    if (wr_req && wr_bytes > 0) begin
                        w_cur_addr  <= wr_addr;
                        w_beats_rem <= (wr_bytes + BYTES_PER_BEAT - 1) >> 3;
                        wr_state    <= WR_AW;
                    end
                end

                WR_AW: begin
                    logic [7:0] beats;
                    beats = (w_beats_rem > MAX_BURST_BEATS) ? 8'(MAX_BURST_BEATS) : w_beats_rem[7:0];
                    m_axi_awaddr  <= w_cur_addr;
                    m_axi_awlen   <= beats - 8'd1;
                    m_axi_awvalid <= 1'b1;
                    w_burst_beats <= beats;
                    w_beat_cnt    <= 8'd0;
                    if (m_axi_awvalid && m_axi_awready) begin
                        m_axi_awvalid <= 1'b0;
                        wr_state      <= WR_DATA;
                    end
                end

                WR_DATA: begin
                    if (m_axi_wvalid && m_axi_wready) begin
                        if (w_beat_cnt == w_burst_beats - 8'd1) begin
                            wr_state <= WR_B;
                        end else begin
                            w_beat_cnt <= w_beat_cnt + 1'b1;
                        end
                    end
                end

                WR_B: begin
                    if (m_axi_bvalid) begin
                        if (w_beats_rem <= {8'd0, w_burst_beats}) begin
                            wr_state <= WR_DONE;
                        end else begin
                            w_beats_rem <= w_beats_rem - {8'd0, w_burst_beats};
                            w_cur_addr  <= w_cur_addr + ({16'd0, w_burst_beats} << 3);
                            wr_state    <= WR_AW;
                        end
                    end
                end

                WR_DONE: begin
                    wr_done  <= 1'b1;
                    wr_state <= WR_IDLE;
                end
            endcase
        end
    end
endmodule

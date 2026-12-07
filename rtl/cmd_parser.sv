`timescale 1ns / 1ps

// UART Framing Command Parser & Responder
// Frame format: [0xAA][CMD][LEN_L][LEN_H][PAYLOAD...][CHK]
// CHK = XOR of CMD, LEN_L, LEN_H, and all PAYLOAD bytes.
module cmd_parser (
    input  logic       clk,
    input  logic       rst_n,

    // UART byte streams
    input  logic [7:0] rx_data,
    input  logic       rx_valid,
    output logic [7:0] tx_data,
    output logic       tx_valid,
    input  logic       tx_ready,

    // Language bank & status
    input  logic [1:0] sw_bank,
    input  logic       sw_override,
    output logic [1:0] active_bank,
    output accel_pkg::accel_status_e status,
    output logic       err_flag,

    // DDR2 weight-load stream (to axi_ddr2_master write port)
    output logic        ddr_wr_req,
    output logic [27:0] ddr_wr_addr,
    output logic [15:0] ddr_wr_bytes,
    output logic [63:0] ddr_wr_data,
    output logic        ddr_wr_data_valid,
    input  logic        ddr_wr_data_ready,
    input  logic        ddr_wr_done,

    // Transformer core control
    output logic        infer_start,
    output logic [5:0]  src_len,
    output logic [15:0] src_tokens [accel_pkg::MAX_SEQ_LEN],
    input  logic        infer_done,
    input  logic [5:0]  tgt_len,
    input  logic [15:0] tgt_tokens [accel_pkg::MAX_SEQ_LEN]
);
    import accel_pkg::*;

    typedef enum logic [3:0] {
        RX_SYNC,
        RX_CMD,
        RX_LEN_L,
        RX_LEN_H,
        RX_PAYLOAD,
        RX_CHK,
        EXEC_CMD,
        WAIT_DDR_WR,
        WAIT_INFER,
        TX_HDR_START,
        TX_HDR_CMD,
        TX_HDR_LEN_L,
        TX_HDR_LEN_H,
        TX_PAYLOAD,
        TX_CHK
    } state_e;
    state_e state;

    logic [7:0]  cmd_reg;
    logic [15:0] len_reg;
    logic [15:0] pay_cnt;
    logic [7:0]  chk_calc;
    logic [1:0]  uart_bank;

    // Small 4KB payload buffer for DDR2 weight chunks or token packets
    logic [7:0]  pay_buf [0:4103];
    logic [15:0] wr_byte_idx;
    logic [15:0] wr_total_bytes;

    // TX response buffer
    logic [7:0]  rsp_cmd;
    logic [15:0] rsp_len;
    logic [7:0]  rsp_buf [0:67];
    logic [15:0] tx_idx;
    logic [7:0]  tx_chk;

    assign active_bank = sw_override ? sw_bank : uart_bank;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= RX_SYNC;
            cmd_reg           <= '0;
            len_reg           <= '0;
            pay_cnt           <= '0;
            chk_calc          <= '0;
            uart_bank         <= 2'd0;
            status            <= ST_IDLE;
            err_flag          <= 1'b0;
            ddr_wr_req        <= 1'b0;
            ddr_wr_addr       <= '0;
            ddr_wr_bytes      <= '0;
            ddr_wr_data       <= '0;
            ddr_wr_data_valid <= 1'b0;
            infer_start       <= 1'b0;
            src_len           <= '0;
            tx_valid          <= 1'b0;
            tx_data           <= '0;
            wr_byte_idx       <= '0;
            wr_total_bytes    <= '0;
            for (int i = 0; i < MAX_SEQ_LEN; i++) src_tokens[i] <= 16'd0;
        end else begin
            ddr_wr_req  <= 1'b0;
            infer_start <= 1'b0;
            tx_valid    <= 1'b0;

            case (state)
                RX_SYNC: begin
                    if (rx_valid && rx_data == FRAME_START) begin
                        chk_calc <= 8'd0;
                        state    <= RX_CMD;
                    end
                end

                RX_CMD: begin
                    if (rx_valid) begin
                        cmd_reg  <= rx_data;
                        chk_calc <= chk_calc ^ rx_data;
                        state    <= RX_LEN_L;
                    end
                end

                RX_LEN_L: begin
                    if (rx_valid) begin
                        len_reg[7:0] <= rx_data;
                        chk_calc     <= chk_calc ^ rx_data;
                        state        <= RX_LEN_H;
                    end
                end

                RX_LEN_H: begin
                    if (rx_valid) begin
                        len_reg[15:8] <= rx_data;
                        chk_calc      <= chk_calc ^ rx_data;
                        pay_cnt       <= 16'd0;
                        if ({rx_data, len_reg[7:0]} == 16'd0)
                            state <= RX_CHK;
                        else
                            state <= RX_PAYLOAD;
                    end
                end

                RX_PAYLOAD: begin
                    if (rx_valid) begin
                        if (pay_cnt < 16'd4104)
                            pay_buf[pay_cnt] <= rx_data;
                        chk_calc <= chk_calc ^ rx_data;
                        if (pay_cnt == len_reg - 16'd1)
                            state <= RX_CHK;
                        else
                            pay_cnt <= pay_cnt + 16'd1;
                    end
                end

                RX_CHK: begin
                    if (rx_valid) begin
                        if (rx_data == chk_calc) begin
                            err_flag <= 1'b0;
                            state    <= EXEC_CMD;
                        end else begin
                            err_flag <= 1'b1;
                            status   <= ST_ERROR;
                            rsp_cmd  <= RSP_NACK;
                            rsp_len  <= 16'd1;
                            rsp_buf[0] <= 8'h01; // checksum error
                            state    <= TX_HDR_START;
                        end
                    end
                end

                EXEC_CMD: begin
                    case (cmd_reg)
                        CMD_PING: begin
                            rsp_cmd    <= cmd_reg | RSP_ACK_MASK;
                            rsp_len    <= 16'd1;
                            rsp_buf[0] <= {5'd0, status};
                            state      <= TX_HDR_START;
                        end

                        CMD_SET_BANK: begin
                            uart_bank <= pay_buf[0][1:0];
                            rsp_cmd   <= cmd_reg | RSP_ACK_MASK;
                            rsp_len   <= 16'd0;
                            state     <= TX_HDR_START;
                        end

                        CMD_LOAD_WEIGHTS: begin
                            // Payload: [addr0..3 LE] + data bytes (multiple of 8)
                            status         <= ST_LOADING;
                            ddr_wr_addr    <= {pay_buf[3][3:0], pay_buf[2], pay_buf[1], pay_buf[0]};
                            wr_total_bytes <= len_reg - 16'd4;
                            ddr_wr_bytes   <= len_reg - 16'd4;
                            ddr_wr_req     <= 1'b1;
                            wr_byte_idx    <= 16'd4;
                            state          <= WAIT_DDR_WR;
                        end

                        CMD_TRANSLATE: begin
                            logic [5:0] n_tok;
                            n_tok   = pay_buf[0][5:0];
                            src_len <= (n_tok > MAX_SEQ_LEN[5:0]) ? MAX_SEQ_LEN[5:0] : n_tok;
                            for (int i = 0; i < MAX_SEQ_LEN; i++) begin
                                if (i < n_tok)
                                    src_tokens[i] <= {pay_buf[1 + 2*i + 1], pay_buf[1 + 2*i]};
                                else
                                    src_tokens[i] <= TOK_PAD;
                            end
                            status      <= ST_ENCODE;
                            infer_start <= 1'b1;
                            state       <= WAIT_INFER;
                        end

                        default: begin
                            rsp_cmd    <= RSP_NACK;
                            rsp_len    <= 16'd1;
                            rsp_buf[0] <= 8'h02; // unknown cmd
                            state      <= TX_HDR_START;
                        end
                    endcase
                end

                WAIT_DDR_WR: begin
                    if (wr_byte_idx < (wr_total_bytes + 16'd4)) begin
                        ddr_wr_data_valid <= 1'b1;
                        ddr_wr_data <= {
                            pay_buf[wr_byte_idx + 7], pay_buf[wr_byte_idx + 6],
                            pay_buf[wr_byte_idx + 5], pay_buf[wr_byte_idx + 4],
                            pay_buf[wr_byte_idx + 3], pay_buf[wr_byte_idx + 2],
                            pay_buf[wr_byte_idx + 1], pay_buf[wr_byte_idx + 0]
                        };
                        if (ddr_wr_data_valid && ddr_wr_data_ready) begin
                            wr_byte_idx <= wr_byte_idx + 16'd8;
                            if (wr_byte_idx + 16'd8 >= (wr_total_bytes + 16'd4))
                                ddr_wr_data_valid <= 1'b0;
                        end
                    end else begin
                        ddr_wr_data_valid <= 1'b0;
                    end

                    if (ddr_wr_done) begin
                        status  <= ST_IDLE;
                        rsp_cmd <= CMD_LOAD_WEIGHTS | RSP_ACK_MASK;
                        rsp_len <= 16'd0;
                        state   <= TX_HDR_START;
                    end
                end

                WAIT_INFER: begin
                    status <= ST_DECODE;
                    if (infer_done) begin
                        status     <= ST_DONE;
                        rsp_cmd    <= CMD_TRANSLATE | RSP_ACK_MASK;
                        rsp_len    <= {9'd0, tgt_len, 1'b0} + 16'd1;
                        rsp_buf[0] <= {2'd0, tgt_len};
                        for (int i = 0; i < MAX_SEQ_LEN; i++) begin
                            rsp_buf[1 + 2*i]     <= tgt_tokens[i][7:0];
                            rsp_buf[1 + 2*i + 1] <= tgt_tokens[i][15:8];
                        end
                        state <= TX_HDR_START;
                    end
                end

                TX_HDR_START: if (tx_ready) begin
                    tx_data  <= FRAME_START;
                    tx_valid <= 1'b1;
                    tx_chk   <= 8'd0;
                    state    <= TX_HDR_CMD;
                end

                TX_HDR_CMD: if (tx_ready && !tx_valid) begin
                    tx_data  <= rsp_cmd;
                    tx_valid <= 1'b1;
                    tx_chk   <= tx_chk ^ rsp_cmd;
                    state    <= TX_HDR_LEN_L;
                end

                TX_HDR_LEN_L: if (tx_ready && !tx_valid) begin
                    tx_data  <= rsp_len[7:0];
                    tx_valid <= 1'b1;
                    tx_chk   <= tx_chk ^ rsp_len[7:0];
                    state    <= TX_HDR_LEN_H;
                end

                TX_HDR_LEN_H: if (tx_ready && !tx_valid) begin
                    tx_data  <= rsp_len[15:8];
                    tx_valid <= 1'b1;
                    tx_chk   <= tx_chk ^ rsp_len[15:8];
                    tx_idx   <= 16'd0;
                    state    <= (rsp_len == 16'd0) ? TX_CHK : TX_PAYLOAD;
                end

                TX_PAYLOAD: if (tx_ready && !tx_valid) begin
                    tx_data  <= rsp_buf[tx_idx];
                    tx_valid <= 1'b1;
                    tx_chk   <= tx_chk ^ rsp_buf[tx_idx];
                    if (tx_idx == rsp_len - 16'd1)
                        state <= TX_CHK;
                    else
                        tx_idx <= tx_idx + 16'd1;
                end

                TX_CHK: if (tx_ready && !tx_valid) begin
                    tx_data  <= tx_chk;
                    tx_valid <= 1'b1;
                    state    <= RX_SYNC;
                end
            endcase
        end
    end
endmodule

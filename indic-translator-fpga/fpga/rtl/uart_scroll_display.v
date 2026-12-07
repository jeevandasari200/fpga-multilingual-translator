`timescale 1ns / 1ps

// UART Receiver + 64-byte Frame Buffer + Scrolling 8-Digit 7-Segment Display
// Target: Digilent Nexys A7-100T (100 MHz clock, 115200 baud 8N1)
// Frame format: 0x02 (STX) + up to 64 printable ASCII bytes + 0x0A (LF)
module uart_scroll_display #(
    parameter integer CLK_FREQ_HZ   = 100_000_000,
    parameter integer BAUD_RATE     = 115_200,
    parameter integer SCROLL_CLKS   = 35_000_000   // ~0.35 s per scroll step @ 100 MHz
)(
    input  wire       CLK100MHZ,
    input  wire       CPU_RESETN,   // active-low reset
    input  wire       UART_TXD_IN,  // PC -> FPGA UART RX
    output reg  [6:0] SEG,          // {CG, CF, CE, CD, CC, CB, CA} active-low
    output wire       DP,           // active-low (off)
    output reg  [7:0] AN,           // AN[7]=leftmost .. AN[0]=rightmost, active-low
    output reg        LED0,         // blinks/toggles on each byte received
    output wire       LED1          // ON while a message is shown
);
    localparam integer CLKS_PER_BIT = CLK_FREQ_HZ / BAUD_RATE; // 868 @ 100MHz, 115200
    localparam integer HALF_BIT     = CLKS_PER_BIT / 2;        // 434

    assign DP = 1'b1; // decimal point off

    // -------------------------------------------------------------------------
    // 1. 2-Flop Input Synchronizer for UART_TXD_IN
    // -------------------------------------------------------------------------
    reg uart_sync1, uart_sync2;
    always @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN) begin
            uart_sync1 <= 1'b1;
            uart_sync2 <= 1'b1;
        end else begin
            uart_sync1 <= UART_TXD_IN;
            uart_sync2 <= uart_sync1;
        end
    end

    // -------------------------------------------------------------------------
    // 2. UART 8N1 Receiver (868 clocks/bit)
    // -------------------------------------------------------------------------
    localparam [1:0] RX_IDLE  = 2'd0,
                     RX_START = 2'd1,
                     RX_DATA  = 2'd2,
                     RX_STOP  = 2'd3;

    reg [1:0]  rx_state;
    reg [10:0] rx_clk_cnt;
    reg [2:0]  rx_bit_idx;
    reg [7:0]  rx_shift;
    reg [7:0]  rx_byte;
    reg        rx_valid;

    always @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN) begin
            rx_state   <= RX_IDLE;
            rx_clk_cnt <= 11'd0;
            rx_bit_idx <= 3'd0;
            rx_shift   <= 8'd0;
            rx_byte    <= 8'd0;
            rx_valid   <= 1'b0;
        end else begin
            rx_valid <= 1'b0;
            case (rx_state)
                RX_IDLE: begin
                    rx_clk_cnt <= 11'd0;
                    rx_bit_idx <= 3'd0;
                    if (uart_sync2 == 1'b0)
                        rx_state <= RX_START;
                end

                RX_START: begin
                    if (rx_clk_cnt == HALF_BIT - 1) begin
                        if (uart_sync2 == 1'b0) begin
                            rx_clk_cnt <= 11'd0;
                            rx_state   <= RX_DATA;
                        end else begin
                            rx_state <= RX_IDLE;
                        end
                    end else begin
                        rx_clk_cnt <= rx_clk_cnt + 11'd1;
                    end
                end

                RX_DATA: begin
                    if (rx_clk_cnt == CLKS_PER_BIT - 1) begin
                        rx_clk_cnt           <= 11'd0;
                        rx_shift[rx_bit_idx] <= uart_sync2;
                        if (rx_bit_idx == 3'd7)
                            rx_state <= RX_STOP;
                        else
                            rx_bit_idx <= rx_bit_idx + 3'd1;
                    end else begin
                        rx_clk_cnt <= rx_clk_cnt + 11'd1;
                    end
                end

                RX_STOP: begin
                    if (rx_clk_cnt == CLKS_PER_BIT - 1) begin
                        rx_byte  <= rx_shift;
                        rx_valid <= uart_sync2; // valid only if stop bit is high
                        rx_state <= RX_IDLE;
                    end else begin
                        rx_clk_cnt <= rx_clk_cnt + 11'd1;
                    end
                end
            endcase
        end
    end

    // LED0 toggles on each valid byte received
    always @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN)
            LED0 <= 1'b0;
        else if (rx_valid)
            LED0 <= ~LED0;
    end

    // -------------------------------------------------------------------------
    // 3. Frame Parser & 64-Byte Text Buffer
    // -------------------------------------------------------------------------
    localparam [0:0] FR_WAIT_STX = 1'b0,
                     FR_COLLECT  = 1'b1;

    reg        fr_state;
    reg [7:0]  rx_buf  [0:63];
    reg [7:0]  msg_buf [0:63];
    reg [6:0]  wr_len;
    reg [6:0]  msg_len;
    reg        msg_active;
    reg        new_msg_pulse;
    integer    i;

    assign LED1 = msg_active;

    always @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN) begin
            fr_state      <= FR_WAIT_STX;
            wr_len        <= 7'd0;
            msg_len       <= 7'd0;
            msg_active    <= 1'b0;
            new_msg_pulse <= 1'b0;
            for (i = 0; i < 64; i = i + 1) begin
                rx_buf[i]  <= 8'h20;
                msg_buf[i] <= 8'h20;
            end
        end else begin
            new_msg_pulse <= 1'b0;
            if (rx_valid) begin
                case (fr_state)
                    FR_WAIT_STX: begin
                        if (rx_byte == 8'h02) begin
                            wr_len   <= 7'd0;
                            fr_state <= FR_COLLECT;
                        end
                    end

                    FR_COLLECT: begin
                        if (rx_byte == 8'h0A) begin
                            // Commit received frame to display buffer
                            for (i = 0; i < 64; i = i + 1) begin
                                if (i < wr_len)
                                    msg_buf[i] <= rx_buf[i];
                                else
                                    msg_buf[i] <= 8'h20;
                            end
                            msg_len       <= wr_len;
                            msg_active    <= (wr_len > 7'd0);
                            new_msg_pulse <= 1'b1;
                            fr_state      <= FR_WAIT_STX;
                        end else if (rx_byte == 8'h02) begin
                            // Restart frame cleanly on unexpected STX
                            wr_len <= 7'd0;
                        end else if (rx_byte >= 8'h20 && rx_byte <= 8'h7E) begin
                            if (wr_len < 7'd64) begin
                                rx_buf[wr_len[5:0]] <= rx_byte;
                                wr_len <= wr_len + 7'd1;
                            end
                        end
                    end
                endcase
            end
        end
    end

    // -------------------------------------------------------------------------
    // 4. Scrolling Controller (~0.35 s per step, static if msg_len <= 8)
    // -------------------------------------------------------------------------
    reg [25:0] scroll_cnt;
    reg [6:0]  scroll_pos;

    always @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN) begin
            scroll_cnt <= 26'd0;
            scroll_pos <= 7'd0;
        end else if (new_msg_pulse || !msg_active || msg_len <= 7'd8) begin
            scroll_cnt <= 26'd0;
            scroll_pos <= 7'd0;
        end else if (scroll_cnt >= SCROLL_CLKS - 1) begin
            scroll_cnt <= 26'd0;
            if (scroll_pos >= msg_len)
                scroll_pos <= 7'd0;
            else
                scroll_pos <= scroll_pos + 7'd1;
        end else begin
            scroll_cnt <= scroll_cnt + 26'd1;
        end
    end

    // -------------------------------------------------------------------------
    // 5. 7-Segment Multiplexed Refresh (~763 Hz frame rate: 100MHz / 2^17)
    // -------------------------------------------------------------------------
    reg [16:0] refresh_cnt;
    wire [2:0] digit_idx = refresh_cnt[16:14]; // 0..7

    always @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN)
            refresh_cnt <= 17'd0;
        else
            refresh_cnt <= refresh_cnt + 17'd1;
    end

    // Map digit_idx 7 (leftmost) -> char offset 0, digit_idx 0 (rightmost) -> char offset 7
    wire [2:0] char_offset = 3'd7 - digit_idx;
    wire [6:0] buf_idx     = scroll_pos + {4'd0, char_offset};
    reg  [7:0] active_char;

    always @(*) begin
        AN = ~(8'b0000_0001 << digit_idx);
        if (!msg_active)
            active_char = 8'h20; // blank
        else if (msg_len <= 7'd8)
            active_char = (char_offset < msg_len) ? msg_buf[char_offset] : 8'h20;
        else if (buf_idx < msg_len)
            active_char = msg_buf[buf_idx[5:0]];
        else
            active_char = 8'h20; // gap before wrap
    end

    // -------------------------------------------------------------------------
    // 6. ASCII-to-7-Segment Decoder (Active-Low {g, f, e, d, c, b, a})
    // -------------------------------------------------------------------------
    always @(*) begin
        case (active_char)
            // Digits 0-9
            8'h30: SEG = 7'b100_0000; // 0
            8'h31: SEG = 7'b111_1001; // 1
            8'h32: SEG = 7'b010_0100; // 2
            8'h33: SEG = 7'b011_0000; // 3
            8'h34: SEG = 7'b001_1001; // 4
            8'h35: SEG = 7'b001_0010; // 5
            8'h36: SEG = 7'b000_0010; // 6
            8'h37: SEG = 7'b111_1000; // 7
            8'h38: SEG = 7'b000_0000; // 8
            8'h39: SEG = 7'b001_0000; // 9

            // Letters A-Z & a-z
            8'h41, 8'h61: SEG = 7'b000_1000; // A
            8'h42, 8'h62: SEG = 7'b000_0011; // b
            8'h43, 8'h63: SEG = 7'b100_0110; // C
            8'h44, 8'h64: SEG = 7'b010_0001; // d
            8'h45, 8'h65: SEG = 7'b000_0110; // E
            8'h46, 8'h66: SEG = 7'b000_1110; // F
            8'h47, 8'h67: SEG = 7'b001_0000; // g
            8'h48, 8'h68: SEG = 7'b000_1001; // H
            8'h49, 8'h69: SEG = 7'b111_1001; // I
            8'h4A, 8'h6A: SEG = 7'b110_0001; // J
            8'h4B, 8'h6B: SEG = 7'b000_1010; // K
            8'h4C, 8'h6C: SEG = 7'b100_0111; // L
            8'h4D, 8'h6D: SEG = 7'b010_1010; // M (approx)
            8'h4E, 8'h6E: SEG = 7'b010_1011; // n
            8'h4F, 8'h6F: SEG = 7'b100_0000; // O
            8'h50, 8'h70: SEG = 7'b000_1100; // P
            8'h51, 8'h71: SEG = 7'b001_1000; // q
            8'h52, 8'h72: SEG = 7'b010_1111; // r
            8'h53, 8'h73: SEG = 7'b001_0010; // S
            8'h54, 8'h74: SEG = 7'b000_0111; // t
            8'h55, 8'h75: SEG = 7'b100_0001; // U
            8'h56, 8'h76: SEG = 7'b110_0011; // v
            8'h57, 8'h77: SEG = 7'b001_0101; // W (approx)
            8'h58, 8'h78: SEG = 7'b000_1001; // X (approx H)
            8'h59, 8'h79: SEG = 7'b001_0001; // y
            8'h5A, 8'h7A: SEG = 7'b010_0100; // Z

            // Punctuation: - _ = ? and space
            8'h2D: SEG = 7'b011_1111; // -
            8'h5F: SEG = 7'b111_0111; // _
            8'h3D: SEG = 7'b011_0111; // =
            8'h3F: SEG = 7'b010_0100; // ?
            default: SEG = 7'b111_1111; // space / blank
        endcase
    end
endmodule

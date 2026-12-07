`timescale 1ns / 1ps

module seven_seg_ctrl #(
    parameter int CLK_FREQ_HZ = 100_000_000
)(
    input  logic       clk,
    input  logic       rst_n,
    input  accel_pkg::accel_status_e status,
    input  logic [1:0] bank_id,
    input  logic [5:0] out_tok_cnt,
    output logic [7:0] an,
    output logic [6:0] seg,
    output logic       dp
);
    import accel_pkg::*;

    // ~1 kHz digit refresh per 8 digits -> 8 kHz scan
    localparam int REFRESH_DIV = CLK_FREQ_HZ / 8000;
    logic [$clog2(REFRESH_DIV)-1:0] div_cnt;
    logic [2:0] digit_idx;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            div_cnt   <= '0;
            digit_idx <= '0;
        end else if (div_cnt == REFRESH_DIV - 1) begin
            div_cnt   <= '0;
            digit_idx <= digit_idx + 1'b1;
        end else begin
            div_cnt <= div_cnt + 1'b1;
        end
    end

    // Characters encoded as 5-bit index: 0-9 = hex 0-9, 10=I, 11=d, 12=L, 13=E,
    // 14=b, 15=U, 16=S, 17=y, 18=o, 19=n, 20=r, 21=H, 22=t, 23=A, 24=blank
    logic [4:0] char_code;

    always_comb begin
        an = ~(8'b0000_0001 << digit_idx);
        dp = 1'b1; // active low off
        char_code = 5'd24;

        case (digit_idx)
            // Left 4 digits [7:4]: Status text
            3'd7: begin
                case (status)
                    ST_IDLE:    char_code = 5'd10; // I
                    ST_LOADING: char_code = 5'd12; // L
                    ST_ENCODE:  char_code = 5'd13; // E
                    ST_DECODE:  char_code = 5'd11; // d
                    ST_DONE:    char_code = 5'd11; // d
                    ST_ERROR:   char_code = 5'd13; // E
                    default:    char_code = 5'd24;
                endcase
            end
            3'd6: begin
                case (status)
                    ST_IDLE:    char_code = 5'd11; // d
                    ST_LOADING: char_code = 5'd18; // o
                    ST_ENCODE:  char_code = 5'd19; // n
                    ST_DECODE:  char_code = 5'd13; // E
                    ST_DONE:    char_code = 5'd18; // o
                    ST_ERROR:   char_code = 5'd20; // r
                    default:    char_code = 5'd24;
                endcase
            end
            3'd5: begin
                case (status)
                    ST_IDLE:    char_code = 5'd12; // L
                    ST_LOADING: char_code = 5'd23; // A
                    ST_ENCODE:  char_code = 5'd24;
                    ST_DECODE:  char_code = 5'd24;
                    ST_DONE:    char_code = 5'd19; // n
                    ST_ERROR:   char_code = 5'd20; // r
                    default:    char_code = 5'd24;
                endcase
            end
            3'd4: begin
                case (status)
                    ST_IDLE:    char_code = 5'd13; // E
                    ST_LOADING: char_code = 5'd11; // d
                    ST_DONE:    char_code = 5'd13; // E
                    default:    char_code = 5'd24;
                endcase
            end
            // Digit 3: Language bank (H / t / A)
            3'd3: begin
                case (bank_id)
                    2'd0: char_code = 5'd21; // H (Hindi)
                    2'd1: char_code = 5'd22; // t (Telugu)
                    2'd2: char_code = 5'd23; // A (Tamil)
                    default: char_code = 5'd21;
                endcase
            end
            3'd2: char_code = 5'd24; // blank
            // Digits [1:0]: Output token count in decimal/hex
            3'd1: char_code = {1'b0, out_tok_cnt[5:4]};
            3'd0: char_code = {1'b0, out_tok_cnt[3:0]};
        endcase
    end

    // Active-low 7-segment lookup {g, f, e, d, c, b, a}
    always_comb begin
        case (char_code)
            5'd0:  seg = 7'b100_0000; // 0
            5'd1:  seg = 7'b111_1001; // 1
            5'd2:  seg = 7'b010_0100; // 2
            5'd3:  seg = 7'b011_0000; // 3
            5'd4:  seg = 7'b001_1001; // 4
            5'd5:  seg = 7'b001_0010; // 5
            5'd6:  seg = 7'b000_0010; // 6
            5'd7:  seg = 7'b111_1000; // 7
            5'd8:  seg = 7'b000_0000; // 8
            5'd9:  seg = 7'b001_0000; // 9
            5'd10: seg = 7'b111_1001; // I
            5'd11: seg = 7'b010_0001; // d
            5'd12: seg = 7'b100_0111; // L
            5'd13: seg = 7'b000_0110; // E
            5'd18: seg = 7'b010_0011; // o
            5'd19: seg = 7'b010_1011; // n
            5'd20: seg = 7'b010_1111; // r
            5'd21: seg = 7'b000_1001; // H
            5'd22: seg = 7'b000_0111; // t
            5'd23: seg = 7'b000_1000; // A
            default: seg = 7'b111_1111; // blank
        endcase
    end
endmodule

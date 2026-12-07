`timescale 1ns / 1ps

// 8x8 Output-Stationary Systolic Array (64 DSP48E1 slices)
// Computes C[8][8] += A[8][K] * B[K][8]
// Note: Caller streams skewed A rows (row r delayed by r cycles) and skewed B cols (col c delayed by c cycles),
// or sets SKEW_INPUTS=1 to let the built-in triangular delay registers skew them automatically.
module systolic_array_8x8 #(
    parameter int ROWS = 8,
    parameter int COLS = 8,
    parameter bit SKEW_INPUTS = 1'b1
)(
    input  logic               clk,
    input  logic               rst_n,
    input  logic               clear_acc,
    input  logic               en,
    input  logic signed [7:0]  a_in  [ROWS],
    input  logic signed [7:0]  b_in  [COLS],
    output logic signed [31:0] c_out [ROWS][COLS]
);
    logic signed [7:0] a_skew [ROWS];
    logic signed [7:0] b_skew [COLS];

    // Optional built-in triangular skew registers so caller can present unskewed K-vectors
    generate
        if (SKEW_INPUTS) begin : gen_skew
            for (genvar r = 0; r < ROWS; r++) begin : gen_r_skew
                if (r == 0) begin : gen_r0
                    assign a_skew[0] = a_in[0];
                end else begin : gen_rn
                    logic signed [7:0] sr [r];
                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n) begin
                            for (int i = 0; i < r; i++) sr[i] <= 8'sd0;
                        end else if (clear_acc) begin
                            for (int i = 0; i < r; i++) sr[i] <= 8'sd0;
                        end else if (en) begin
                            sr[0] <= a_in[r];
                            for (int i = 1; i < r; i++) sr[i] <= sr[i-1];
                        end
                    end
                    assign a_skew[r] = sr[r-1];
                end
            end

            for (genvar c = 0; c < COLS; c++) begin : gen_c_skew
                if (c == 0) begin : gen_c0
                    assign b_skew[0] = b_in[0];
                end else begin : gen_cn
                    logic signed [7:0] sc [c];
                    always_ff @(posedge clk or negedge rst_n) begin
                        if (!rst_n) begin
                            for (int i = 0; i < c; i++) sc[i] <= 8'sd0;
                        end else if (clear_acc) begin
                            for (int i = 0; i < c; i++) sc[i] <= 8'sd0;
                        end else if (en) begin
                            sc[0] <= b_in[c];
                            for (int i = 1; i < c; i++) sc[i] <= sc[i-1];
                        end
                    end
                    assign b_skew[c] = sc[c-1];
                end
            end
        end else begin : gen_noskew
            assign a_skew = a_in;
            assign b_skew = b_in;
        end
    endgenerate

    // 2D PE Mesh
    logic signed [7:0] a_wire [ROWS][COLS+1];
    logic signed [7:0] b_wire [ROWS+1][COLS];

    generate
        for (genvar r = 0; r < ROWS; r++) begin : gen_row
            assign a_wire[r][0] = a_skew[r];
            for (genvar c = 0; c < COLS; c++) begin : gen_col
                if (r == 0) begin : gen_top
                    assign b_wire[0][c] = b_skew[c];
                end
                systolic_pe u_pe (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .clear_acc (clear_acc),
                    .en        (en),
                    .a_in      (a_wire[r][c]),
                    .b_in      (b_wire[r][c]),
                    .a_out     (a_wire[r][c+1]),
                    .b_out     (b_wire[r+1][c]),
                    .acc_out   (c_out[r][c])
                );
            end
        end
    endgenerate
endmodule

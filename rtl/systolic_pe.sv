`timescale 1ns / 1ps

// Single Output-Stationary Processing Element (PE)
// Maps directly to 1x DSP48E1 slice on Artix-7: acc <= acc + (a * b)
(* use_dsp = "yes" *)
module systolic_pe (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               clear_acc,
    input  logic               en,
    input  logic signed [7:0]  a_in,
    input  logic signed [7:0]  b_in,
    output logic signed [7:0]  a_out,
    output logic signed [7:0]  b_out,
    output logic signed [31:0] acc_out
);
    logic signed [15:0] prod;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out   <= 8'sd0;
            b_out   <= 8'sd0;
            acc_out <= 32'sd0;
        end else begin
            if (clear_acc) begin
                acc_out <= 32'sd0;
                a_out   <= 8'sd0;
                b_out   <= 8'sd0;
            end else if (en) begin
                a_out   <= a_in;
                b_out   <= b_in;
                prod    = a_in * b_in;
                acc_out <= acc_out + {{16{prod[15]}}, prod};
            end
        end
    end
endmodule

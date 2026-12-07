`timescale 1ns / 1ps

// Requantization unit: (acc + bias) >>> shift, optional ReLU, saturate to int8 [-128, 127]
module requant_unit (
    input  logic signed [31:0] acc_in,
    input  logic signed [31:0] bias_in,
    input  logic [4:0]         shift,
    input  logic               do_relu,
    output logic signed [7:0]  data_out
);
    import accel_pkg::*;

    logic signed [31:0] sum_biased;
    logic signed [31:0] shifted;
    logic signed [7:0]  sat_val;

    always_comb begin
        sum_biased = acc_in + bias_in;
        shifted    = sum_biased >>> shift;
        sat_val    = sat_int8(shifted);
        if (do_relu && (sat_val < 8'sd0))
            data_out = 8'sd0;
        else
            data_out = sat_val;
    end
endmodule

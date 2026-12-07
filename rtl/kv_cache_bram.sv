`timescale 1ns / 1ps

// Simple Dual-Port Synchronous BRAM for KV Cache & Activation Buffers
(* ram_style = "block" *)
module kv_cache_bram #(
    parameter int DATA_W = 8,
    parameter int DEPTH  = 15360 // e.g., 3 layers * 32 tokens * 160 dim
)(
    input  logic                      clk,
    input  logic                      we,
    input  logic [$clog2(DEPTH)-1:0]  waddr,
    input  logic [DATA_W-1:0]         wdata,
    input  logic [$clog2(DEPTH)-1:0]  raddr,
    output logic [DATA_W-1:0]         rdata
);
    logic [DATA_W-1:0] mem [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (we)
            mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule

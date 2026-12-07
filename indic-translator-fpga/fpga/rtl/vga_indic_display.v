`timescale 1ns / 1ps

// Optional Part 4 Extension: 640x480 @ 60Hz VGA 1-bpp Framebuffer Display
// Designed as a separate module so Indic text (rendered by the browser's
// <canvas> with full HarfBuzz/OpenType shaping) can be streamed over UART
// as a 1-bit-per-pixel bitmap into on-chip BRAM (38,400 bytes ~= 11 BRAM36).
module vga_indic_display (
    input  wire        CLK100MHZ,
    input  wire        CPU_RESETN,

    // Framebuffer write port (1 byte = 8 horizontal pixels, MSB first)
    input  wire        fb_we,
    input  wire [15:0] fb_waddr, // 0 .. 38399
    input  wire [7:0]  fb_wdata,

    // VGA outputs (4-bit R/G/B on Nexys A7)
    output reg         VGA_HS,
    output reg         VGA_VS,
    output reg  [3:0]  VGA_R,
    output reg  [3:0]  VGA_G,
    output reg  [3:0]  VGA_B
);
    // 25 MHz pixel clock enable from 100 MHz
    reg [1:0] pix_div;
    wire pix_en = (pix_div == 2'd3);

    always @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN) pix_div <= 2'd0;
        else             pix_div <= pix_div + 2'd1;
    end

    // 640x480 @ 60Hz timing constants (800 x 525 total)
    localparam H_VIS = 640, H_FP = 16, H_SYNC = 96, H_TOT = 800;
    localparam V_VIS = 480, V_FP = 10, V_SYNC = 2,  V_TOT = 525;

    reg [9:0] h_cnt, v_cnt;
    always @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN) begin
            h_cnt <= 10'd0;
            v_cnt <= 10'd0;
        end else if (pix_en) begin
            if (h_cnt == H_TOT - 1) begin
                h_cnt <= 10'd0;
                v_cnt <= (v_cnt == V_TOT - 1) ? 10'd0 : (v_cnt + 10'd1);
            end else begin
                h_cnt <= h_cnt + 10'd1;
            end
        end
    end

    wire visible = (h_cnt < H_VIS) && (v_cnt < V_VIS);

    // 38,400 x 8-bit BRAM framebuffer
    (* ram_style = "block" *) reg [7:0] fb_mem [0:38399];
    wire [15:0] rd_byte_addr = (v_cnt * 16'd80) + (h_cnt[9:3]);
    reg  [7:0]  rd_byte;
    reg  [2:0]  bit_sel_d1;
    reg         vis_d1;

    always @(posedge CLK100MHZ) begin
        if (fb_we && fb_waddr < 16'd38400)
            fb_mem[fb_waddr] <= fb_wdata;
        rd_byte    <= fb_mem[rd_byte_addr];
        bit_sel_d1 <= 3'd7 - h_cnt[2:0];
        vis_d1     <= visible;
    end

    wire pixel_on = rd_byte[bit_sel_d1];

    always @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN) begin
            VGA_HS <= 1'b1;
            VGA_VS <= 1'b1;
            VGA_R  <= 4'h0;
            VGA_G  <= 4'h0;
            VGA_B  <= 4'h0;
        end else begin
            VGA_HS <= !((h_cnt >= H_VIS + H_FP) && (h_cnt < H_VIS + H_FP + H_SYNC));
            VGA_VS <= !((v_cnt >= V_VIS + V_FP) && (v_cnt < V_VIS + V_FP + V_SYNC));
            if (vis_d1 && pixel_on) begin
                VGA_R <= 4'hF;
                VGA_G <= 4'hF;
                VGA_B <= 4'hF;
            end else begin
                VGA_R <= 4'h0;
                VGA_G <= 4'h0;
                VGA_B <= 4'h0;
            end
        end
    end
endmodule

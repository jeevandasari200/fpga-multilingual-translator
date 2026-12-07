`timescale 1ns / 1ps

package accel_pkg;
    // Model hyperparameters (must match ml/model.py & export/model_manifest.json)
    parameter int VOCAB_SIZE     = 4096;
    parameter int D_MODEL        = 160;
    parameter int N_HEADS        = 4;
    parameter int D_HEAD         = D_MODEL / N_HEADS; // 40
    parameter int D_FF           = 384;
    parameter int N_ENC_LAYERS   = 3;
    parameter int N_DEC_LAYERS   = 3;
    parameter int MAX_SEQ_LEN    = 32;

    parameter logic [15:0] TOK_PAD = 16'd0;
    parameter logic [15:0] TOK_UNK = 16'd1;
    parameter logic [15:0] TOK_BOS = 16'd2;
    parameter logic [15:0] TOK_EOS = 16'd3;

    // Systolic array dimensions
    parameter int SYS_ROWS = 8;
    parameter int SYS_COLS = 8;

    // UART Framing Protocol
    parameter logic [7:0] FRAME_START      = 8'hAA;
    parameter logic [7:0] CMD_PING         = 8'h01;
    parameter logic [7:0] CMD_LOAD_WEIGHTS = 8'h02;
    parameter logic [7:0] CMD_SET_BANK     = 8'h03;
    parameter logic [7:0] CMD_TRANSLATE    = 8'h04;
    parameter logic [7:0] CMD_SET_SHIFTS   = 8'h05;
    parameter logic [7:0] RSP_ACK_MASK     = 8'h80;
    parameter logic [7:0] RSP_NACK         = 8'hEE;

    // DDR2 Language Bank Stride (4 MB per language: 0=Hindi, 1=Telugu, 2=Tamil)
    parameter logic [27:0] BANK_STRIDE = 28'h0040_0000;

    // Status codes for LEDs & 7-segment display
    typedef enum logic [2:0] {
        ST_IDLE    = 3'd0,
        ST_LOADING = 3'd1,
        ST_ENCODE  = 3'd2,
        ST_DECODE  = 3'd3,
        ST_DONE    = 3'd4,
        ST_ERROR   = 3'd5
    } accel_status_e;

    // DDR2 Tensor Base Offsets (64B aligned, matches export/model_manifest.json)
    // Note: Exact offsets can also be updated via CMD_SET_SHIFTS / manifest header.
    parameter logic [27:0] OFF_TOK_EMB   = 28'h0000_0000; // 4096 * 160 = 655,360 B (0x0A0000)
    parameter logic [27:0] OFF_POS_EMB   = 28'h000A_0000; // 32 * 160   = 5,120 B   (0x001400)
    parameter logic [27:0] OFF_ENC_BASE  = 28'h000A_1400;
    parameter logic [27:0] ENC_LAYER_SZ  = 28'h0003_7580; // aligned per-layer stride
    parameter logic [27:0] OFF_DEC_BASE  = 28'h0014_7480;
    parameter logic [27:0] DEC_LAYER_SZ  = 28'h0005_0680;
    parameter logic [27:0] OFF_FINAL_NORM= 28'h0023_8800;

    // Helper function: saturate signed 32-bit to signed 8-bit [-128, 127]
    function automatic logic signed [7:0] sat_int8(input logic signed [31:0] val);
        if (val > 32'sd127)
            return 8'sd127;
        else if (val < -32'sd128)
            return -8'sd128;
        else
            return val[7:0];
    endfunction
endpackage

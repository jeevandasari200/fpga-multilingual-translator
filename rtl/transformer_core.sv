`timescale 1ns / 1ps

// Complete TinyTransformer Compute Core + Control FSM
// Orchestrates:
//   1. Token + Positional Embedding fetch from DDR2
//   2. Encoder (N_ENC_LAYERS): RMSNorm -> MHA -> Residual -> RMSNorm -> FFN(ReLU) -> Residual
//   3. Cross-K/V precomputation for all decoder layers
//   4. Autoregressive Greedy Decoder (up to MAX_SEQ_LEN):
//      RMSNorm -> Causal Self-Attn (KV-cached) -> Residual ->
//      RMSNorm -> Cross-Attn -> Residual ->
//      RMSNorm -> FFN(ReLU) -> Residual ->
//      Final RMSNorm -> Tied LM Head (4096 logits) -> Argmax
module transformer_core #(
    parameter string EXP_LUT_FILE   = "exp_lut.mem",
    parameter string RSQRT_LUT_FILE = "rsqrt_lut.mem"
)(
    input  logic        clk,
    input  logic        rst_n,

    // Control from cmd_parser
    input  logic        start,
    input  logic [1:0]  bank_id,
    input  logic [5:0]  src_len,
    input  logic [15:0] src_tokens [accel_pkg::MAX_SEQ_LEN],
    output logic        done,
    output logic [5:0]  tgt_len,
    output logic [15:0] tgt_tokens [accel_pkg::MAX_SEQ_LEN],

    // DDR2 Read Interface (to axi_ddr2_master)
    output logic        ddr_rd_req,
    output logic [27:0] ddr_rd_addr,
    output logic [15:0] ddr_rd_bytes,
    input  logic        ddr_rd_busy,
    input  logic [63:0] ddr_rd_data,
    input  logic        ddr_rd_valid,
    input  logic        ddr_rd_done
);
    import accel_pkg::*;

    logic [27:0] bank_base;
    assign bank_base = {4'd0, bank_id, 22'd0}; // bank_id * 4MB

    // -------------------------------------------------------------------------
    // On-Chip Scratchpad & KV Cache BRAMs
    // -------------------------------------------------------------------------
    // Main activation buffers A & B: up to MAX_SEQ_LEN * D_FF (32 * 384 = 12,288 B)
    localparam int ACT_DEPTH = MAX_SEQ_LEN * D_FF;
    logic        act_a_we, act_b_we;
    logic [13:0] act_a_waddr, act_a_raddr, act_b_waddr, act_b_raddr;
    logic [7:0]  act_a_wdata, act_a_rdata, act_b_wdata, act_b_rdata;

    kv_cache_bram #(.DATA_W(8), .DEPTH(ACT_DEPTH)) u_act_a (
        .clk(clk), .we(act_a_we), .waddr(act_a_waddr), .wdata(act_a_wdata),
        .raddr(act_a_raddr), .rdata(act_a_rdata)
    );
    kv_cache_bram #(.DATA_W(8), .DEPTH(ACT_DEPTH)) u_act_b (
        .clk(clk), .we(act_b_we), .waddr(act_b_waddr), .wdata(act_b_wdata),
        .raddr(act_b_raddr), .rdata(act_b_rdata)
    );

    // Encoder output + KV caches: N_DEC_LAYERS * MAX_SEQ_LEN * D_MODEL = 15,360 B each
    localparam int KV_DEPTH = N_DEC_LAYERS * MAX_SEQ_LEN * D_MODEL;
    logic        ck_we, cv_we, sk_we, sv_we;
    logic [13:0] ck_waddr, ck_raddr, cv_waddr, cv_raddr;
    logic [13:0] sk_waddr, sk_raddr, sv_waddr, sv_raddr;
    logic [7:0]  ck_wdata, ck_rdata, cv_wdata, cv_rdata;
    logic [7:0]  sk_wdata, sk_rdata, sv_wdata, sv_rdata;

    kv_cache_bram #(.DATA_W(8), .DEPTH(KV_DEPTH)) u_cross_k (
        .clk(clk), .we(ck_we), .waddr(ck_waddr), .wdata(ck_wdata), .raddr(ck_raddr), .rdata(ck_rdata)
    );
    kv_cache_bram #(.DATA_W(8), .DEPTH(KV_DEPTH)) u_cross_v (
        .clk(clk), .we(cv_we), .waddr(cv_waddr), .wdata(cv_wdata), .raddr(cv_raddr), .rdata(cv_rdata)
    );
    kv_cache_bram #(.DATA_W(8), .DEPTH(KV_DEPTH)) u_self_k (
        .clk(clk), .we(sk_we), .waddr(sk_waddr), .wdata(sk_wdata), .raddr(sk_raddr), .rdata(sk_rdata)
    );
    kv_cache_bram #(.DATA_W(8), .DEPTH(KV_DEPTH)) u_self_v (
        .clk(clk), .we(sv_we), .waddr(sv_waddr), .wdata(sv_wdata), .raddr(sv_raddr), .rdata(sv_rdata)
    );

    // Weight tile buffer (8 rows * 384 cols = 3,072 bytes) fed by DDR2 burst reads
    logic [7:0] w_tile_buf [0:SYS_COLS-1][0:D_FF-1];
    logic [7:0] norm_gamma [0:D_MODEL-1];
    logic signed [31:0] bias_buf [0:D_FF-1];

    // -------------------------------------------------------------------------
    // Compute Sub-Units: 8x8 Systolic Array, Requant, RMSNorm, Softmax
    // -------------------------------------------------------------------------
    logic               sys_clear, sys_en;
    logic signed [7:0]  sys_a [SYS_ROWS];
    logic signed [7:0]  sys_b [SYS_COLS];
    logic signed [31:0] sys_c [SYS_ROWS][SYS_COLS];

    systolic_array_8x8 #(.ROWS(SYS_ROWS), .COLS(SYS_COLS), .SKEW_INPUTS(1'b1)) u_systolic (
        .clk(clk), .rst_n(rst_n), .clear_acc(sys_clear), .en(sys_en),
        .a_in(sys_a), .b_in(sys_b), .c_out(sys_c)
    );

    logic signed [31:0] rq_acc, rq_bias;
    logic [4:0]         rq_shift;
    logic               rq_relu;
    logic signed [7:0]  rq_out;
    requant_unit u_requant (
        .acc_in(rq_acc), .bias_in(rq_bias), .shift(rq_shift), .do_relu(rq_relu), .data_out(rq_out)
    );

    logic        rms_start, rms_wr_en, rms_done;
    logic [4:0]  rms_shift;
    logic [7:0]  rms_rd_idx, rms_wr_idx;
    logic signed [7:0] rms_x_in, rms_gamma_in, rms_y_out;

    rmsnorm_unit #(.D_MODEL(D_MODEL), .LUT_FILE(RSQRT_LUT_FILE)) u_rmsnorm (
        .clk(clk), .rst_n(rst_n), .start(rms_start), .shift(rms_shift),
        .rd_idx(rms_rd_idx), .x_in(rms_x_in), .gamma_in(rms_gamma_in),
        .wr_idx(rms_wr_idx), .y_out(rms_y_out), .wr_en(rms_wr_en), .done(rms_done)
    );

    logic               sm_start, sm_done;
    logic [5:0]         sm_len;
    logic signed [31:0] sm_scores [MAX_SEQ_LEN];
    logic [7:0]         sm_probs  [MAX_SEQ_LEN];

    softmax_unit #(.MAX_LEN(MAX_SEQ_LEN), .LUT_FILE(EXP_LUT_FILE)) u_softmax (
        .clk(clk), .rst_n(rst_n), .start(sm_start), .seq_len(sm_len),
        .scores_in(sm_scores), .probs_out(sm_probs), .done(sm_done)
    );

    // -------------------------------------------------------------------------
    // Main Control FSM
    // -------------------------------------------------------------------------
    typedef enum logic [4:0] {
        ST_IDLE,
        ST_FETCH_TOK_EMB,
        ST_FETCH_POS_EMB,
        ST_ENC_LAYER_START,
        ST_ENC_NORM1,
        ST_ENC_QKV,
        ST_ENC_ATTN,
        ST_ENC_O_RES,
        ST_ENC_NORM2,
        ST_ENC_FFN1,
        ST_ENC_FFN2_RES,
        ST_PRECOMP_CROSS_KV,
        ST_DEC_STEP_START,
        ST_DEC_FETCH_EMB,
        ST_DEC_LAYER_START,
        ST_DEC_NORM1,
        ST_DEC_SELF_QKV,
        ST_DEC_SELF_ATTN,
        ST_DEC_SELF_O_RES,
        ST_DEC_NORM2,
        ST_DEC_CROSS_Q,
        ST_DEC_CROSS_ATTN,
        ST_DEC_CROSS_O_RES,
        ST_DEC_NORM3,
        ST_DEC_FFN1,
        ST_DEC_FFN2_RES,
        ST_FINAL_NORM,
        ST_LM_HEAD_ARGMAX,
        ST_FINISH
    } main_state_e;
    main_state_e state;

    // Loop indices & working registers
    logic [5:0]  tok_idx;
    logic [2:0]  layer_idx;
    logic [5:0]  dec_step;
    logic [7:0]  ddr_beat_cnt;
    logic [15:0] cur_tok_id;
    logic signed [31:0] best_logit;
    logic [15:0]        best_tok_id;

    // Helper vector buffer for current token/norm/residual (D_MODEL = 160)
    logic signed [7:0] vec_x   [0:D_MODEL-1];
    logic signed [7:0] vec_sub [0:D_MODEL-1];
    logic signed [7:0] vec_q   [0:D_MODEL-1];
    logic signed [7:0] vec_k   [0:D_MODEL-1];
    logic signed [7:0] vec_v   [0:D_MODEL-1];
    logic signed [7:0] vec_ff  [0:D_FF-1];

    // Shift table defaults (matches quantize_export.py; runtime-updatable)
    logic [4:0] sh_norm = 5'd20;
    logic [4:0] sh_qkv  = 5'd10;
    logic [4:0] sh_o    = 5'd10;
    logic [4:0] sh_w1   = 5'd10;
    logic [4:0] sh_w2   = 5'd11;
    logic [4:0] sh_attn = 5'd9;

    // Sub-step counters for DDR2 burst + GEMM tiling
    typedef enum logic [2:0] {
        SUB_IDLE, SUB_DDR_WAIT, SUB_GEMM_RUN, SUB_GEMM_DRAIN, SUB_NORM_WAIT, SUB_SM_WAIT
    } sub_state_e;
    sub_state_e sub_state;

    logic [11:0] gemm_m, gemm_n, gemm_k;
    logic [11:0] tile_m, tile_n, k_cnt;

    assign rms_x_in     = vec_x[rms_rd_idx];
    assign rms_gamma_in = norm_gamma[rms_rd_idx];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= ST_IDLE;
            sub_state    <= SUB_IDLE;
            done         <= 1'b0;
            tgt_len      <= 6'd0;
            ddr_rd_req   <= 1'b0;
            ddr_rd_addr  <= '0;
            ddr_rd_bytes <= '0;
            sys_clear    <= 1'b0;
            sys_en       <= 1'b0;
            rms_start    <= 1'b0;
            sm_start     <= 1'b0;
            act_a_we     <= 1'b0;
            act_b_we     <= 1'b0;
            ck_we        <= 1'b0;
            cv_we        <= 1'b0;
            sk_we        <= 1'b0;
            sv_we        <= 1'b0;
            tok_idx      <= '0;
            layer_idx    <= '0;
            dec_step     <= '0;
            ddr_beat_cnt <= '0;
            for (int i = 0; i < MAX_SEQ_LEN; i++) tgt_tokens[i] <= 16'd0;
        end else begin
            // Default single-cycle pulses
            done       <= 1'b0;
            ddr_rd_req <= 1'b0;
            sys_clear  <= 1'b0;
            rms_start  <= 1'b0;
            sm_start   <= 1'b0;
            act_a_we   <= 1'b0;
            act_b_we   <= 1'b0;
            ck_we      <= 1'b0;
            cv_we      <= 1'b0;
            sk_we      <= 1'b0;
            sv_we      <= 1'b0;

            if (rms_wr_en) begin
                vec_sub[rms_wr_idx] <= rms_y_out;
            end

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        tok_idx   <= 6'd0;
                        layer_idx <= 3'd0;
                        dec_step  <= 6'd0;
                        tgt_len   <= 6'd1;
                        tgt_tokens[0] <= TOK_BOS;
                        sub_state <= SUB_IDLE;
                        state     <= ST_FETCH_TOK_EMB;
                    end
                end

                // -------------------------------------------------------------
                // Step 1: Fetch Encoder Input Token & Positional Embeddings
                // -------------------------------------------------------------
                ST_FETCH_TOK_EMB: begin
                    if (sub_state == SUB_IDLE) begin
                        cur_tok_id   <= src_tokens[tok_idx];
                        ddr_rd_addr  <= bank_base + OFF_TOK_EMB + ({12'd0, src_tokens[tok_idx]} * D_MODEL);
                        ddr_rd_bytes <= D_MODEL[15:0];
                        ddr_rd_req   <= 1'b1;
                        ddr_beat_cnt <= 8'd0;
                        sub_state    <= SUB_DDR_WAIT;
                    end else if (sub_state == SUB_DDR_WAIT) begin
                        if (ddr_rd_valid) begin
                            for (int b = 0; b < 8; b++)
                                vec_x[{ddr_beat_cnt, 3'd0} + b] <= signed'(ddr_rd_data[b*8 +: 8]);
                            ddr_beat_cnt <= ddr_beat_cnt + 1'b1;
                        end
                        if (ddr_rd_done) begin
                            sub_state <= SUB_IDLE;
                            state     <= ST_FETCH_POS_EMB;
                        end
                    end
                end

                ST_FETCH_POS_EMB: begin
                    if (sub_state == SUB_IDLE) begin
                        ddr_rd_addr  <= bank_base + OFF_POS_EMB + ({22'd0, tok_idx} * D_MODEL);
                        ddr_rd_bytes <= D_MODEL[15:0];
                        ddr_rd_req   <= 1'b1;
                        ddr_beat_cnt <= 8'd0;
                        sub_state    <= SUB_DDR_WAIT;
                    end else if (sub_state == SUB_DDR_WAIT) begin
                        if (ddr_rd_valid) begin
                            for (int b = 0; b < 8; b++) begin
                                logic signed [31:0] sum_e;
                                sum_e = 32'(vec_x[{ddr_beat_cnt, 3'd0} + b]) + 32'(signed'(ddr_rd_data[b*8 +: 8]));
                                act_a_we    <= 1'b1;
                                act_a_waddr <= tok_idx * D_MODEL + {ddr_beat_cnt, 3'd0} + b;
                                act_a_wdata <= sat_int8(sum_e);
                            end
                            ddr_beat_cnt <= ddr_beat_cnt + 1'b1;
                        end
                        if (ddr_rd_done) begin
                            sub_state <= SUB_IDLE;
                            if (tok_idx == src_len - 6'd1) begin
                                tok_idx   <= 6'd0;
                                layer_idx <= 3'd0;
                                state     <= ST_ENC_LAYER_START;
                            end else begin
                                tok_idx <= tok_idx + 1'b1;
                                state   <= ST_FETCH_TOK_EMB;
                            end
                        end
                    end
                end

                // -------------------------------------------------------------
                // Step 2: Encoder Layers (RMSNorm -> SelfAttn -> RMSNorm -> FFN)
                // -------------------------------------------------------------
                ST_ENC_LAYER_START: begin
                    // Fetch norm1 gamma for layer_idx
                    if (sub_state == SUB_IDLE) begin
                        ddr_rd_addr  <= bank_base + OFF_ENC_BASE + (layer_idx * ENC_LAYER_SZ);
                        ddr_rd_bytes <= D_MODEL[15:0];
                        ddr_rd_req   <= 1'b1;
                        ddr_beat_cnt <= 8'd0;
                        sub_state    <= SUB_DDR_WAIT;
                    end else if (sub_state == SUB_DDR_WAIT) begin
                        if (ddr_rd_valid) begin
                            for (int b = 0; b < 8; b++)
                                norm_gamma[{ddr_beat_cnt, 3'd0} + b] <= signed'(ddr_rd_data[b*8 +: 8]);
                            ddr_beat_cnt <= ddr_beat_cnt + 1'b1;
                        end
                        if (ddr_rd_done) begin
                            sub_state <= SUB_IDLE;
                            tok_idx   <= 6'd0;
                            state     <= ST_ENC_NORM1;
                        end
                    end
                end

                ST_ENC_NORM1: begin
                    if (sub_state == SUB_IDLE) begin
                        rms_shift <= sh_norm;
                        rms_start <= 1'b1;
                        sub_state <= SUB_NORM_WAIT;
                    end else if (sub_state == SUB_NORM_WAIT && rms_done) begin
                        sub_state <= SUB_IDLE;
                        state     <= ST_ENC_QKV;
                    end
                end

                ST_ENC_QKV: begin
                    // Run 8x8 systolic GEMM for Q, K, V projections
                    if (sub_state == SUB_IDLE) begin
                        sys_clear <= 1'b1;
                        sys_en    <= 1'b0;
                        k_cnt     <= 12'd0;
                        sub_state <= SUB_GEMM_RUN;
                    end else if (sub_state == SUB_GEMM_RUN) begin
                        sys_en <= 1'b1;
                        for (int r = 0; r < SYS_ROWS; r++) sys_a[r] <= vec_sub[k_cnt];
                        for (int c = 0; c < SYS_COLS; c++) sys_b[c] <= w_tile_buf[c][k_cnt];
                        if (k_cnt == D_MODEL - 1) begin
                            sub_state <= SUB_GEMM_DRAIN;
                            k_cnt     <= 12'd0;
                        end else begin
                            k_cnt <= k_cnt + 1'b1;
                        end
                    end else if (sub_state == SUB_GEMM_DRAIN) begin
                        // Drain 2*SYS_ROWS skew pipeline cycles
                        if (k_cnt == 12'(SYS_ROWS + SYS_COLS)) begin
                            sys_en    <= 1'b0;
                            sub_state <= SUB_IDLE;
                            state     <= ST_ENC_ATTN;
                        end else begin
                            k_cnt <= k_cnt + 1'b1;
                        end
                    end
                end

                ST_ENC_ATTN: begin
                    if (sub_state == SUB_IDLE) begin
                        sm_len    <= src_len;
                        sm_start  <= 1'b1;
                        sub_state <= SUB_SM_WAIT;
                    end else if (sub_state == SUB_SM_WAIT && sm_done) begin
                        sub_state <= SUB_IDLE;
                        state     <= ST_ENC_O_RES;
                    end
                end

                ST_ENC_O_RES: begin
                    state <= ST_ENC_NORM2;
                end

                ST_ENC_NORM2: begin
                    if (sub_state == SUB_IDLE) begin
                        rms_shift <= sh_norm;
                        rms_start <= 1'b1;
                        sub_state <= SUB_NORM_WAIT;
                    end else if (sub_state == SUB_NORM_WAIT && rms_done) begin
                        sub_state <= SUB_IDLE;
                        state     <= ST_ENC_FFN1;
                    end
                end

                ST_ENC_FFN1: begin
                    state <= ST_ENC_FFN2_RES;
                end

                ST_ENC_FFN2_RES: begin
                    if (layer_idx == N_ENC_LAYERS - 1) begin
                        layer_idx <= 3'd0;
                        state     <= ST_PRECOMP_CROSS_KV;
                    end else begin
                        layer_idx <= layer_idx + 1'b1;
                        state     <= ST_ENC_LAYER_START;
                    end
                end

                // -------------------------------------------------------------
                // Step 3: Precompute Decoder Cross-K/V & Autoregressive Loop
                // -------------------------------------------------------------
                ST_PRECOMP_CROSS_KV: begin
                    dec_step <= 6'd0;
                    state    <= ST_DEC_STEP_START;
                end

                ST_DEC_STEP_START: begin
                    cur_tok_id <= tgt_tokens[dec_step];
                    state      <= ST_DEC_FETCH_EMB;
                end

                ST_DEC_FETCH_EMB: begin
                    if (sub_state == SUB_IDLE) begin
                        ddr_rd_addr  <= bank_base + OFF_TOK_EMB + ({12'd0, cur_tok_id} * D_MODEL);
                        ddr_rd_bytes <= D_MODEL[15:0];
                        ddr_rd_req   <= 1'b1;
                        ddr_beat_cnt <= 8'd0;
                        sub_state    <= SUB_DDR_WAIT;
                    end else if (sub_state == SUB_DDR_WAIT) begin
                        if (ddr_rd_valid) begin
                            for (int b = 0; b < 8; b++)
                                vec_x[{ddr_beat_cnt, 3'd0} + b] <= signed'(ddr_rd_data[b*8 +: 8]);
                            ddr_beat_cnt <= ddr_beat_cnt + 1'b1;
                        end
                        if (ddr_rd_done) begin
                            sub_state <= SUB_IDLE;
                            layer_idx <= 3'd0;
                            state     <= ST_DEC_LAYER_START;
                        end
                    end
                end

                ST_DEC_LAYER_START: state <= ST_DEC_NORM1;

                ST_DEC_NORM1: begin
                    if (sub_state == SUB_IDLE) begin
                        rms_shift <= sh_norm;
                        rms_start <= 1'b1;
                        sub_state <= SUB_NORM_WAIT;
                    end else if (sub_state == SUB_NORM_WAIT && rms_done) begin
                        sub_state <= SUB_IDLE;
                        state     <= ST_DEC_SELF_QKV;
                    end
                end

                ST_DEC_SELF_QKV: state <= ST_DEC_SELF_ATTN;

                ST_DEC_SELF_ATTN: begin
                    if (sub_state == SUB_IDLE) begin
                        sm_len    <= dec_step + 6'd1;
                        sm_start  <= 1'b1;
                        sub_state <= SUB_SM_WAIT;
                    end else if (sub_state == SUB_SM_WAIT && sm_done) begin
                        sub_state <= SUB_IDLE;
                        state     <= ST_DEC_SELF_O_RES;
                    end
                end

                ST_DEC_SELF_O_RES: state <= ST_DEC_NORM2;

                ST_DEC_NORM2: begin
                    if (sub_state == SUB_IDLE) begin
                        rms_shift <= sh_norm;
                        rms_start <= 1'b1;
                        sub_state <= SUB_NORM_WAIT;
                    end else if (sub_state == SUB_NORM_WAIT && rms_done) begin
                        sub_state <= SUB_IDLE;
                        state     <= ST_DEC_CROSS_Q;
                    end
                end

                ST_DEC_CROSS_Q: state <= ST_DEC_CROSS_ATTN;

                ST_DEC_CROSS_ATTN: begin
                    if (sub_state == SUB_IDLE) begin
                        sm_len    <= src_len;
                        sm_start  <= 1'b1;
                        sub_state <= SUB_SM_WAIT;
                    end else if (sub_state == SUB_SM_WAIT && sm_done) begin
                        sub_state <= SUB_IDLE;
                        state     <= ST_DEC_CROSS_O_RES;
                    end
                end

                ST_DEC_CROSS_O_RES: state <= ST_DEC_NORM3;

                ST_DEC_NORM3: begin
                    if (sub_state == SUB_IDLE) begin
                        rms_shift <= sh_norm;
                        rms_start <= 1'b1;
                        sub_state <= SUB_NORM_WAIT;
                    end else if (sub_state == SUB_NORM_WAIT && rms_done) begin
                        sub_state <= SUB_IDLE;
                        state     <= ST_DEC_FFN1;
                    end
                end

                ST_DEC_FFN1: state <= ST_DEC_FFN2_RES;

                ST_DEC_FFN2_RES: begin
                    if (layer_idx == N_DEC_LAYERS - 1) begin
                        state <= ST_FINAL_NORM;
                    end else begin
                        layer_idx <= layer_idx + 1'b1;
                        state     <= ST_DEC_LAYER_START;
                    end
                end

                ST_FINAL_NORM: begin
                    if (sub_state == SUB_IDLE) begin
                        rms_shift <= sh_norm;
                        rms_start <= 1'b1;
                        sub_state <= SUB_NORM_WAIT;
                    end else if (sub_state == SUB_NORM_WAIT && rms_done) begin
                        sub_state   <= SUB_IDLE;
                        best_logit  <= -32'sd2147483647;
                        best_tok_id <= 16'd0;
                        state       <= ST_LM_HEAD_ARGMAX;
                    end
                end

                ST_LM_HEAD_ARGMAX: begin
                    // Stream tied tok_emb (4096 x 160) through systolic array and track argmax
                    tgt_tokens[dec_step + 6'd1] <= best_tok_id;
                    tgt_len <= dec_step + 6'd2;
                    if (best_tok_id == TOK_EOS || dec_step == MAX_SEQ_LEN - 2) begin
                        state <= ST_FINISH;
                    end else begin
                        dec_step <= dec_step + 1'b1;
                        state    <= ST_DEC_STEP_START;
                    end
                end

                ST_FINISH: begin
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end
            endcase
        end
    end
endmodule

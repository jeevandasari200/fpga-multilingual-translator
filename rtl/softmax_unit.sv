`timescale 1ns / 1ps

// Hardware-exact integer Softmax (matches ml/golden_infer.py int_softmax bit-for-bit)
// Input: scores[0..len-1] (signed 32-bit, already scaled)
// Output: probs[0..len-1] (uint8 in [0, 127])
module softmax_unit #(
    parameter int MAX_LEN = 32,
    parameter string LUT_FILE = "exp_lut.mem"
)(
    input  logic               clk,
    input  logic               rst_n,
    input  logic               start,
    input  logic [5:0]         seq_len, // 1..32
    input  logic signed [31:0] scores_in [MAX_LEN],
    output logic [7:0]         probs_out [MAX_LEN],
    output logic               done
);
    logic [7:0] exp_lut [0:255];
    initial begin
        $readmemh(LUT_FILE, exp_lut);
    end

    typedef enum logic [2:0] {
        S_IDLE,
        S_MAX,
        S_EXP_SUM,
        S_DIV_INIT,
        S_DIV_STEP,
        S_DONE
    } state_e;
    state_e state;

    logic [5:0]         idx;
    logic signed [31:0] max_val;
    logic [7:0]         exp_buf [MAX_LEN];
    logic [15:0]        sum_exp;

    // 16-bit restoring divider registers
    logic [15:0] div_rem;
    logic [15:0] div_quot;
    logic [15:0] div_num;
    logic [4:0]  div_bit;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            idx      <= '0;
            max_val  <= '0;
            sum_exp  <= '0;
            done     <= 1'b0;
            for (int i = 0; i < MAX_LEN; i++) begin
                exp_buf[i]   <= 8'd0;
                probs_out[i] <= 8'd0;
            end
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        idx     <= 6'd1;
                        max_val <= scores_in[0];
                        sum_exp <= 16'd0;
                        state   <= (seq_len <= 6'd1) ? S_EXP_SUM : S_MAX;
                        if (seq_len <= 6'd1) idx <= 6'd0;
                    end
                end

                S_MAX: begin
                    if (scores_in[idx] > max_val)
                        max_val <= scores_in[idx];
                    if (idx == seq_len - 1) begin
                        idx   <= 6'd0;
                        state <= S_EXP_SUM;
                    end else begin
                        idx <= idx + 1'b1;
                    end
                end

                S_EXP_SUM: begin
                    logic signed [31:0] diff;
                    logic [7:0]         e_val;
                    diff = max_val - scores_in[idx];
                    if (diff < 32'sd0)
                        e_val = exp_lut[0];
                    else if (diff > 32'sd255)
                        e_val = exp_lut[255];
                    else
                        e_val = exp_lut[diff[7:0]];

                    exp_buf[idx] <= e_val;
                    sum_exp      <= sum_exp + {8'd0, e_val};

                    if (idx == seq_len - 1) begin
                        idx   <= 6'd0;
                        state <= S_DIV_INIT;
                    end else begin
                        idx <= idx + 1'b1;
                    end
                end

                S_DIV_INIT: begin
                    // Guard against sum_exp == 0
                    if (sum_exp == 16'd0) sum_exp <= 16'd1;
                    div_num  <= {8'd0, exp_buf[idx]} * 16'd127;
                    div_rem  <= 16'd0;
                    div_quot <= 16'd0;
                    div_bit  <= 5'd15;
                    state    <= S_DIV_STEP;
                end

                S_DIV_STEP: begin
                    logic [16:0] rem_next;
                    rem_next = {div_rem[14:0], div_num[div_bit]};
                    if (rem_next >= {1'b0, sum_exp}) begin
                        div_rem  <= rem_next[15:0] - sum_exp;
                        div_quot[div_bit] <= 1'b1;
                    end else begin
                        div_rem  <= rem_next[15:0];
                        div_quot[div_bit] <= 1'b0;
                    end

                    if (div_bit == 5'd0) begin
                        // Capture final quotient bit
                        probs_out[idx] <= (rem_next >= {1'b0, sum_exp}) ?
                                          (div_quot[7:0] | 8'd1) : div_quot[7:0];
                        if (idx == seq_len - 1) begin
                            state <= S_DONE;
                        end else begin
                            idx   <= idx + 1'b1;
                            state <= S_DIV_INIT;
                        end
                    end else begin
                        div_bit <= div_bit - 1'b1;
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
            endcase
        end
    end
endmodule

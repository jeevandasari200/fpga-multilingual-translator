`timescale 1ns / 1ps

// Hardware-exact integer RMSNorm (matches ml/golden_infer.py rmsnorm bit-for-bit)
// 1) sq_sum = sum(x[i]^2) for i=0..D-1
// 2) ms = max(1, (sq_sum * 102) >> 14)
// 3) normalize ms into [0..255] via 2-bit shifts -> lookup rsqrt_lut[m] >> k
// 4) y[i] = sat_int8((x[i] * inv_rms * gamma[i]) >>> shift)
module rmsnorm_unit #(
    parameter int D_MODEL = 160,
    parameter string LUT_FILE = "rsqrt_lut.mem"
)(
    input  logic               clk,
    input  logic               rst_n,
    input  logic               start,
    input  logic [4:0]         shift,
    // Vector access interfaces (1 element/cycle)
    output logic [$clog2(D_MODEL)-1:0] rd_idx,
    input  logic signed [7:0]  x_in,
    input  logic signed [7:0]  gamma_in,
    output logic [$clog2(D_MODEL)-1:0] wr_idx,
    output logic signed [7:0]  y_out,
    output logic               wr_en,
    output logic               done
);
    import accel_pkg::*;

    // 256 x 16-bit rsqrt LUT ROM
    logic [15:0] rsqrt_lut [0:255];
    initial begin
        $readmemh(LUT_FILE, rsqrt_lut);
    end

    typedef enum logic [2:0] {
        S_IDLE,
        S_SQ_SUM,
        S_MS_CALC,
        S_NORM_SHIFT,
        S_LUT_READ,
        S_SCALE,
        S_DONE
    } state_e;
    state_e state;

    logic [$clog2(D_MODEL)-1:0] idx;
    logic [31:0] sq_sum;
    logic [31:0] ms_reg;
    logic [3:0]  k_shift;
    logic [15:0] inv_rms;
    logic signed [47:0] prod_full;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state   <= S_IDLE;
            idx     <= '0;
            sq_sum  <= '0;
            ms_reg  <= '0;
            k_shift <= '0;
            inv_rms <= '0;
            rd_idx  <= '0;
            wr_idx  <= '0;
            y_out   <= '0;
            wr_en   <= 1'b0;
            done    <= 1'b0;
        end else begin
            wr_en <= 1'b0;
            done  <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        idx    <= '0;
                        rd_idx <= '0;
                        sq_sum <= '0;
                        state  <= S_SQ_SUM;
                    end
                end

                S_SQ_SUM: begin
                    // Accumulate x_in^2
                    sq_sum <= sq_sum + ($signed(x_in) * $signed(x_in));
                    if (idx == D_MODEL - 1) begin
                        state <= S_MS_CALC;
                    end else begin
                        idx    <= idx + 1'b1;
                        rd_idx <= idx + 1'b1;
                    end
                end

                S_MS_CALC: begin
                    logic [31:0] ms_tmp;
                    ms_tmp  = (sq_sum * 32'd102) >> 14;
                    ms_reg  <= (ms_tmp == 32'd0) ? 32'd1 : ms_tmp;
                    k_shift <= '0;
                    state   <= S_NORM_SHIFT;
                end

                S_NORM_SHIFT: begin
                    if (ms_reg >= 32'd256) begin
                        ms_reg  <= ms_reg >> 2;
                        k_shift <= k_shift + 1'b1;
                    end else begin
                        state <= S_LUT_READ;
                    end
                end

                S_LUT_READ: begin
                    inv_rms <= rsqrt_lut[ms_reg[7:0]] >> k_shift;
                    idx     <= '0;
                    rd_idx  <= '0;
                    state   <= S_SCALE;
                end

                S_SCALE: begin
                    prod_full = $signed(x_in) * $signed({1'b0, inv_rms}) * $signed(gamma_in);
                    wr_idx    <= idx;
                    y_out     <= sat_int8(32'(prod_full >>> shift));
                    wr_en     <= 1'b1;

                    if (idx == D_MODEL - 1) begin
                        state <= S_DONE;
                    end else begin
                        idx    <= idx + 1'b1;
                        rd_idx <= idx + 1'b1;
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

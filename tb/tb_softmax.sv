`timescale 1ns / 1ps

module tb_softmax;
    localparam int MAX_LEN = 32;
    localparam int SEQ_LEN = 16;
    logic clk = 0;
    always #5 clk = ~clk;

    logic               rst_n, start, done;
    logic [5:0]         seq_len = SEQ_LEN;
    logic signed [31:0] scores_in [MAX_LEN];
    logic [7:0]         probs_out [MAX_LEN];

    logic [31:0] scores_hex [0:SEQ_LEN-1];
    logic [7:0]  probs_gold [0:SEQ_LEN-1];

    softmax_unit #(
        .MAX_LEN  (MAX_LEN),
        .LUT_FILE ("export/exp_lut.mem")
    ) dut (.*);

    int errors = 0;
    initial begin
        $readmemh("tb/vectors/sm_scores.mem", scores_hex);
        $readmemh("tb/vectors/sm_probs_gold.mem", probs_gold);

        for (int i = 0; i < MAX_LEN; i++)
            scores_in[i] = (i < SEQ_LEN) ? signed'(scores_hex[i]) : -32'sd32768;

        rst_n = 0; start = 0;
        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);
        start = 1;
        @(posedge clk);
        start = 0;

        wait(done);
        @(posedge clk);

        for (int i = 0; i < SEQ_LEN; i++) begin
            if (probs_out[i] !== probs_gold[i]) begin
                $display("FAIL idx %0d: got %0d, expected %0d", i, probs_out[i], probs_gold[i]);
                errors++;
            end
        end

        if (errors == 0)
            $display("PASS: tb_softmax (all 16 probs matched Python golden model bit-for-bit)");
        else
            $fatal(1, "tb_softmax failed with %0d errors", errors);
        $finish;
    end
endmodule

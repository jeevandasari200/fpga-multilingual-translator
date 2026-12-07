`timescale 1ns / 1ps

module tb_rmsnorm;
    localparam int D = 160;
    logic clk = 0;
    always #5 clk = ~clk;

    logic       rst_n, start, wr_en, done;
    logic [4:0] shift = 5'd20;
    logic [7:0] rd_idx, wr_idx;
    logic signed [7:0] x_in, gamma_in, y_out;

    logic [7:0] x_mem     [0:D-1];
    logic [7:0] g_mem     [0:D-1];
    logic [7:0] y_gold    [0:D-1];
    logic [7:0] y_rtl     [0:D-1];

    assign x_in     = signed'(x_mem[rd_idx]);
    assign gamma_in = signed'(g_mem[rd_idx]);

    rmsnorm_unit #(
        .D_MODEL  (D),
        .LUT_FILE ("export/rsqrt_lut.mem")
    ) dut (.*);

    always_ff @(posedge clk) begin
        if (wr_en) y_rtl[wr_idx] <= y_out;
    end

    int errors = 0;
    initial begin
        $readmemh("tb/vectors/rms_x.mem", x_mem);
        $readmemh("tb/vectors/rms_g.mem", g_mem);
        $readmemh("tb/vectors/rms_y_gold.mem", y_gold);

        rst_n = 0; start = 0;
        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);
        start = 1;
        @(posedge clk);
        start = 0;

        wait(done);
        @(posedge clk);

        for (int i = 0; i < D; i++) begin
            if (y_rtl[i] !== y_gold[i]) begin
                $display("FAIL idx %0d: got %0d, expected %0d", i, signed'(y_rtl[i]), signed'(y_gold[i]));
                errors++;
            end
        end

        if (errors == 0)
            $display("PASS: tb_rmsnorm (all 160 elements matched Python golden model bit-for-bit)");
        else
            $fatal(1, "tb_rmsnorm failed with %0d errors", errors);
        $finish;
    end
endmodule

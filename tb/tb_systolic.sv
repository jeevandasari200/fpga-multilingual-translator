`timescale 1ns / 1ps

module tb_systolic;
    localparam int ROWS = 8;
    localparam int COLS = 8;
    localparam int K    = 16;

    logic clk = 0;
    always #5 clk = ~clk; // 100 MHz

    logic               rst_n;
    logic               clear_acc;
    logic               en;
    logic signed [7:0]  a_in  [ROWS];
    logic signed [7:0]  b_in  [COLS];
    logic signed [31:0] c_out [ROWS][COLS];

    systolic_array_8x8 #(.ROWS(ROWS), .COLS(COLS), .SKEW_INPUTS(1'b1)) dut (.*);

    logic signed [7:0]  mat_a [ROWS][K];
    logic signed [7:0]  mat_b [K][COLS];
    logic signed [31:0] gold  [ROWS][COLS];
    int errors = 0;

    initial begin
        rst_n = 0; clear_acc = 0; en = 0;
        for (int r = 0; r < ROWS; r++) a_in[r] = 0;
        for (int c = 0; c < COLS; c++) b_in[c] = 0;

        // Deterministic test matrices
        for (int r = 0; r < ROWS; r++)
            for (int k = 0; k < K; k++)
                mat_a[r][k] = 8'((r * 7 + k * 3) % 25 - 12);

        for (int k = 0; k < K; k++)
            for (int c = 0; c < COLS; c++)
                mat_b[k][c] = 8'((k * 5 + c * 11) % 23 - 11);

        for (int r = 0; r < ROWS; r++) begin
            for (int c = 0; c < COLS; c++) begin
                gold[r][c] = 0;
                for (int k = 0; k < K; k++)
                    gold[r][c] += 32'(mat_a[r][k]) * 32'(mat_b[k][c]);
            end
        end

        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);
        clear_acc = 1;
        @(posedge clk);
        clear_acc = 0;
        en = 1;

        // Stream K vectors
        for (int k = 0; k < K; k++) begin
            for (int r = 0; r < ROWS; r++) a_in[r] = mat_a[r][k];
            for (int c = 0; c < COLS; c++) b_in[c] = mat_b[k][c];
            @(posedge clk);
        end

        // Zero inputs and drain skew + array pipeline
        for (int r = 0; r < ROWS; r++) a_in[r] = 0;
        for (int c = 0; c < COLS; c++) b_in[c] = 0;
        repeat (ROWS + COLS + 2) @(posedge clk);
        en = 0;

        for (int r = 0; r < ROWS; r++) begin
            for (int c = 0; c < COLS; c++) begin
                if (c_out[r][c] !== gold[r][c]) begin
                    $display("FAIL [%0d][%0d]: got %0d, expected %0d", r, c, c_out[r][c], gold[r][c]);
                    errors++;
                end
            end
        end

        if (errors == 0)
            $display("PASS: tb_systolic (all 64 PEs matched bit-for-bit)");
        else
            $fatal(1, "tb_systolic failed with %0d errors", errors);
        $finish;
    end
endmodule

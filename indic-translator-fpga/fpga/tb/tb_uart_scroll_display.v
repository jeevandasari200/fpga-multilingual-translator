`timescale 1ns / 1ps

module tb_uart_scroll_display;
    localparam integer CLKS_PER_BIT = 868;

    reg        CLK100MHZ = 0;
    reg        CPU_RESETN;
    reg        UART_TXD_IN;
    wire [6:0] SEG;
    wire       DP;
    wire [7:0] AN;
    wire       LED0;
    wire       LED1;

    always #5 CLK100MHZ = ~CLK100MHZ; // 100 MHz

    // Use a fast scroll interval (20,000 clocks) in simulation
    uart_scroll_display #(
        .CLK_FREQ_HZ (100_000_000),
        .BAUD_RATE   (115_200),
        .SCROLL_CLKS (20_000)
    ) dut (
        .CLK100MHZ   (CLK100MHZ),
        .CPU_RESETN  (CPU_RESETN),
        .UART_TXD_IN (UART_TXD_IN),
        .SEG         (SEG),
        .DP          (DP),
        .AN          (AN),
        .LED0        (LED0),
        .LED1        (LED1)
    );

    task send_uart_byte;
        input [7:0] b;
        integer k;
        begin
            // Start bit
            UART_TXD_IN = 1'b0;
            repeat (CLKS_PER_BIT) @(posedge CLK100MHZ);
            // 8 data bits LSB first
            for (k = 0; k < 8; k = k + 1) begin
                UART_TXD_IN = b[k];
                repeat (CLKS_PER_BIT) @(posedge CLK100MHZ);
            end
            // Stop bit
            UART_TXD_IN = 1'b1;
            repeat (CLKS_PER_BIT) @(posedge CLK100MHZ);
        end
    endtask

    reg [6:0] captured_seg [0:7];
    integer errors = 0;
    integer d;

    initial begin
        CPU_RESETN  = 1'b0;
        UART_TXD_IN = 1'b1;
        repeat (10) @(posedge CLK100MHZ);
        CPU_RESETN  = 1'b1;
        repeat (10) @(posedge CLK100MHZ);

        // Verify LED1 is off before any frame
        if (LED1 !== 1'b0) begin
            $display("FAIL: LED1 should be 0 before frame");
            errors = errors + 1;
        end

        // Send frame: 0x02 + "HELLO" + 0x0A
        send_uart_byte(8'h02);
        send_uart_byte("H");
        send_uart_byte("E");
        send_uart_byte("L");
        send_uart_byte("L");
        send_uart_byte("O");
        send_uart_byte(8'h0A);

        repeat (20) @(posedge CLK100MHZ);
        if (LED1 !== 1'b1) begin
            $display("FAIL: LED1 did not assert after valid frame");
            errors = errors + 1;
        end

        // Capture one full 8-digit refresh cycle (~131,072 clocks)
        for (d = 0; d < 8; d = d + 1) captured_seg[d] = 7'b111_1111;
        repeat (135_000) begin
            @(posedge CLK100MHZ);
            case (AN)
                8'b0111_1111: captured_seg[7] = SEG; // leftmost
                8'b1011_1111: captured_seg[6] = SEG;
                8'b1101_1111: captured_seg[5] = SEG;
                8'b1110_1111: captured_seg[4] = SEG;
                8'b1111_0111: captured_seg[3] = SEG;
                8'b1111_1011: captured_seg[2] = SEG;
                8'b1111_1101: captured_seg[1] = SEG;
                8'b1111_1110: captured_seg[0] = SEG; // rightmost
            endcase
        end

        // Check expected 7-seg patterns for "HELLO   " on AN7..AN0
        if (captured_seg[7] !== 7'b000_1001) begin $display("FAIL AN7 (H): %b", captured_seg[7]); errors = errors + 1; end
        if (captured_seg[6] !== 7'b000_0110) begin $display("FAIL AN6 (E): %b", captured_seg[6]); errors = errors + 1; end
        if (captured_seg[5] !== 7'b100_0111) begin $display("FAIL AN5 (L): %b", captured_seg[5]); errors = errors + 1; end
        if (captured_seg[4] !== 7'b100_0111) begin $display("FAIL AN4 (L): %b", captured_seg[4]); errors = errors + 1; end
        if (captured_seg[3] !== 7'b100_0000) begin $display("FAIL AN3 (O): %b", captured_seg[3]); errors = errors + 1; end
        if (captured_seg[2] !== 7'b111_1111) begin $display("FAIL AN2 ( ): %b", captured_seg[2]); errors = errors + 1; end

        if (errors == 0)
            $display("PASS: tb_uart_scroll_display (HELLO rendered on AN7..AN3, LED1=1)");
        else
            $fatal(1, "tb_uart_scroll_display failed with %0d errors", errors);
        $finish;
    end
endmodule

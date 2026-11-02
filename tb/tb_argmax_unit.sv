`timescale 1ns/1ps

module tb_argmax_unit;
    localparam LENGTH = 11;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg in_valid = 0;
    reg [7:0] in_index = 0;
    reg signed [7:0] in_data = 0;
    reg in_last = 0;
    wire result_valid;
    wire [7:0] result_index;
    wire signed [7:0] result_value;
    reg signed [7:0] logits [0:LENGTH-1];
    integer i;

    always #5 clk = ~clk;

    argmax_unit #(.INDEX_WIDTH(8)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .in_valid(in_valid), .in_index(in_index),
        .in_data(in_data), .in_last(in_last),
        .result_valid(result_valid), .result_index(result_index),
        .result_value(result_value)
    );

    always @(posedge clk) begin
        if (result_valid) begin
            if (result_index !== 8'd6 || result_value !== 8'sd99)
                $fatal(1, "argmax expected (6,99), got (%0d,%0d)",
                       result_index, result_value);
            $display("PASS argmax_unit: index=%0d value=%0d",
                     result_index, result_value);
            $finish;
        end
    end

    initial begin
        $readmemh("build/vectors/argmax_logits.mem", logits);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        for (i = 0; i < LENGTH; i = i + 1) begin
            in_valid <= 1;
            in_index <= i;
            in_data <= logits[i];
            in_last <= (i == LENGTH - 1);
            @(posedge clk);
        end
        in_valid <= 0;
        in_last <= 0;
        repeat (20) @(posedge clk);
        $fatal(1, "argmax_unit timeout");
    end
endmodule


`timescale 1ns/1ps

module tb_rope_unit;
    localparam DIM = 8;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    wire busy, done, out_valid;
    wire [$clog2(DIM)-1:0] out_index;
    wire signed [7:0] out_data;
    reg signed [7:0] expected [0:DIM-1];
    integer errors = 0;
    integer seen = 0;

    always #5 clk = ~clk;

    rope_unit #(.DIM(DIM)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .busy(busy), .done(done), .out_valid(out_valid),
        .out_index(out_index), .out_data(out_data)
    );

    always @(posedge clk) begin
        if (out_valid) begin
            seen = seen + 1;
            if (out_data !== expected[out_index]) begin
                $display("FAIL rope index %0d expected %0d got %0d",
                         out_index, expected[out_index], out_data);
                errors = errors + 1;
            end
        end
        if (done) begin
            if (seen != DIM)
                errors = errors + 1;
            if (errors == 0)
                $display("PASS rope_unit: %0d values", seen);
            else
                $fatal(1, "rope_unit had %0d errors", errors);
            $finish;
        end
    end

    initial begin
        $readmemh("build/vectors/rope_expected.mem", expected);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (100) @(posedge clk);
        $fatal(1, "rope_unit timeout");
    end
endmodule


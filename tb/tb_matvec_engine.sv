`timescale 1ns/1ps

module tb_matvec_engine;
    parameter IN_DIM = 8;
    parameter VECTOR_PREFIX = "build/vectors/matvec";
    localparam OUT_DIM = 5;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg x_we = 0;
    reg [$clog2(IN_DIM)-1:0] x_addr = 0;
    reg signed [7:0] x_data = 0;
    wire busy, done, out_valid;
    wire [$clog2(OUT_DIM)-1:0] out_index;
    wire signed [7:0] out_data;
    reg signed [7:0] x [0:IN_DIM-1];
    reg signed [7:0] expected [0:OUT_DIM-1];
    integer i;
    integer seen = 0;
    integer errors = 0;

    always #5 clk = ~clk;

    matvec_engine #(
        .IN_DIM(IN_DIM), .OUT_DIM(OUT_DIM), .LANES(4),
        .WEIGHT_LANE0_FILE({VECTOR_PREFIX, "_weight.lane0.mem"}),
        .WEIGHT_LANE1_FILE({VECTOR_PREFIX, "_weight.lane1.mem"}),
        .WEIGHT_LANE2_FILE({VECTOR_PREFIX, "_weight.lane2.mem"}),
        .WEIGHT_LANE3_FILE({VECTOR_PREFIX, "_weight.lane3.mem"}),
        .MULTIPLIER_FILE({VECTOR_PREFIX, "_multiplier.mem"}),
        .SHIFT_FILE({VECTOR_PREFIX, "_shift.mem"})
    ) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .busy(busy), .done(done), .out_valid(out_valid),
        .out_index(out_index), .out_data(out_data)
    );

    always @(posedge clk) begin
        if (out_valid) begin
            seen = seen + 1;
            if (out_data !== expected[out_index]) begin
                $display("FAIL matvec row %0d expected %0d got %0d",
                         out_index, expected[out_index], out_data);
                errors = errors + 1;
            end
        end
        if (done) begin
            if (seen != OUT_DIM)
                errors = errors + 1;
            if (errors == 0)
                $display("PASS matvec_engine: %0d rows", seen);
            else
                $fatal(1, "matvec_engine had %0d errors", errors);
            $finish;
        end
    end

    initial begin
        $readmemh({VECTOR_PREFIX, "_x.mem"}, x);
        $readmemh({VECTOR_PREFIX, "_expected.mem"}, expected);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        for (i = 0; i < IN_DIM; i = i + 1) begin
            x_we <= 1;
            x_addr <= i;
            x_data <= x[i];
            @(posedge clk);
        end
        x_we <= 0;
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (100) @(posedge clk);
        $fatal(1, "matvec_engine timeout");
    end
endmodule


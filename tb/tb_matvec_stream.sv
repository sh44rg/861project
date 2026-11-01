`timescale 1ns/1ps

// IN_DIM need not be a multiple of the 4 lanes: banks hold ceil(IN_DIM/4)
// zero-padded chunks per row, the layout pack_transformer.py writes.
module tb_matvec_stream #(
    parameter integer IN_DIM = 8,
    parameter integer OUT_DIM = 5,
    parameter VECTOR_PREFIX = "build/vectors/matvec"
);
    localparam BANK = OUT_DIM * ((IN_DIM + 3) / 4);
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg x_we = 0;
    reg [$clog2(32)-1:0] x_addr = 0;
    reg signed [7:0] x_data = 0;
    wire [63:0] w_addr;
    wire [15:0] coeff_addr;
    wire busy, done, out_valid;
    wire [$clog2(32)-1:0] out_index;
    wire signed [7:0] out_data;
    reg signed [7:0] x [0:IN_DIM-1];
    reg signed [7:0] expected [0:OUT_DIM-1];
    reg signed [7:0] lane0 [0:BANK-1];
    reg signed [7:0] lane1 [0:BANK-1];
    reg signed [7:0] lane2 [0:BANK-1];
    reg signed [7:0] lane3 [0:BANK-1];
    reg signed [31:0] multiplier [0:OUT_DIM-1];
    reg [7:0] shift [0:OUT_DIM-1];
    wire [31:0] w_data;
    wire [31:0] x_rd_idx;
    integer i;
    integer seen = 0;
    integer errors = 0;

    always #5 clk = ~clk;

    assign w_data[7:0]   = (w_addr[15:0]  < BANK) ? lane0[w_addr[15:0]]  : 8'sd0;
    assign w_data[15:8]  = (w_addr[31:16] < BANK) ? lane1[w_addr[31:16]] : 8'sd0;
    assign w_data[23:16] = (w_addr[47:32] < BANK) ? lane2[w_addr[47:32]] : 8'sd0;
    assign w_data[31:24] = (w_addr[63:48] < BANK) ? lane3[w_addr[63:48]] : 8'sd0;

    matvec_stream #(.MAX_IN(32), .MAX_OUT(32), .LANES(4)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .cfg_in_dim(16'(IN_DIM)), .cfg_out_dim(16'(OUT_DIM)),
        .base_w(16'd0), .base_coeff(16'd0),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .x_rd_idx(x_rd_idx), .x_rd_data(32'd0),
        .w_addr(w_addr), .w_data(w_data),
        .coeff_addr(coeff_addr),
        .coeff_mult(multiplier[coeff_addr]),
        .coeff_shift(shift[coeff_addr]),
        .busy(busy), .done(done),
        .out_valid(out_valid), .out_index(out_index), .out_data(out_data)
    );

    always @(posedge clk) begin
        if (out_valid) begin
            seen = seen + 1;
            if (out_data !== expected[out_index]) begin
                $display("FAIL matvec_stream row %0d expected %0d got %0d",
                         out_index, expected[out_index], out_data);
                errors = errors + 1;
            end
        end
        if (done) begin
            if (seen != OUT_DIM)
                errors = errors + 1;
            if (errors == 0)
                $display("PASS matvec_stream: %0d rows", seen);
            else
                $fatal(1, "matvec_stream had %0d errors", errors);
            $finish;
        end
    end

    initial begin
        $readmemh({VECTOR_PREFIX, "_x.mem"}, x);
        $readmemh({VECTOR_PREFIX, "_expected.mem"}, expected);
        $readmemh({VECTOR_PREFIX, "_weight.lane0.mem"}, lane0);
        $readmemh({VECTOR_PREFIX, "_weight.lane1.mem"}, lane1);
        $readmemh({VECTOR_PREFIX, "_weight.lane2.mem"}, lane2);
        $readmemh({VECTOR_PREFIX, "_weight.lane3.mem"}, lane3);
        $readmemh({VECTOR_PREFIX, "_multiplier.mem"}, multiplier);
        $readmemh({VECTOR_PREFIX, "_shift.mem"}, shift);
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
        $fatal(1, "matvec_stream timeout");
    end
endmodule

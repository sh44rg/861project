`timescale 1ns/1ps

// 7x7 image, 3x3 window, stride 2. Values increase with address, so each
// window max is its bottom-right pixel.
module tb_pool_k3;
    parameter integer LANES = 1;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    wire busy, done, out_we;
    wire [15:0] in_addr [0:LANES-1];
    wire signed [7:0] in_data [0:LANES-1];
    wire [15:0] out_addr;
    wire signed [7:0] out_data;
    genvar gi;
    reg signed [7:0] image [0:48];
    reg signed [7:0] got [0:8];
    reg signed [7:0] expected [0:8];
    integer i;
    integer errors = 0;

    always #5 clk = ~clk;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : pool_rom
            assign in_data[gi] = (in_addr[gi] < 49) ? image[in_addr[gi]] : 8'sd0;
        end
    endgenerate

    pool_engine #(.LANES(LANES)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .cfg_channels(8'd1), .cfg_in_h(8'd7), .cfg_in_w(8'd7),
        .cfg_k(8'd3), .cfg_stride(8'd2),
        .busy(busy), .done(done),
        .in_addr(in_addr), .in_data(in_data),
        .out_we(out_we), .out_addr(out_addr), .out_data(out_data)
    );

    always @(posedge clk) begin
        if (out_we)
            got[out_addr] = out_data;
        if (done) begin
            for (i = 0; i < 9; i = i + 1) begin
                if (got[i] !== expected[i]) begin
                    $display("FAIL pool3[%0d] expected %0d got %0d",
                             i, expected[i], got[i]);
                    errors = errors + 1;
                end
            end
            if (errors == 0)
                $display("PASS pool_k3");
            else
                $fatal(1, "pool_k3 mismatch");
            $finish;
        end
    end

    initial begin
        for (i = 0; i < 49; i = i + 1)
            image[i] = i[7:0];
        expected[0] = 8'sd16;
        expected[1] = 8'sd18;
        expected[2] = 8'sd20;
        expected[3] = 8'sd30;
        expected[4] = 8'sd32;
        expected[5] = 8'sd34;
        expected[6] = 8'sd44;
        expected[7] = 8'sd46;
        expected[8] = 8'sd48;
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (400) @(posedge clk);
        $fatal(1, "pool_k3 timeout");
    end
endmodule

`timescale 1ns/1ps

module tb_pool_engine;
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
    reg signed [7:0] image [0:24];
    reg signed [7:0] got [0:3];
    integer i;
    integer errors = 0;

    always #5 clk = ~clk;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : pool_rom
            assign in_data[gi] = (in_addr[gi] < 25) ? image[in_addr[gi]] : 8'sd0;
        end
    endgenerate

    pool_engine #(.LANES(LANES)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .cfg_channels(8'd1), .cfg_in_h(8'd5), .cfg_in_w(8'd5),
        .cfg_k(8'd2), .cfg_stride(8'd2),
        .busy(busy), .done(done),
        .in_addr(in_addr), .in_data(in_data),
        .out_we(out_we), .out_addr(out_addr), .out_data(out_data)
    );

    always @(posedge clk) begin
        if (out_we)
            got[out_addr] = out_data;
        if (done) begin
            if (got[0] !== 8'sd6 || got[1] !== 8'sd8 ||
                got[2] !== 8'sd16 || got[3] !== 8'sd18) begin
                $display("pool got %0d %0d %0d %0d", got[0], got[1], got[2], got[3]);
                errors = errors + 1;
            end
            if (errors == 0)
                $display("PASS pool_engine");
            else
                $fatal(1, "pool_engine mismatch");
            $finish;
        end
    end

    initial begin
        for (i = 0; i < 25; i = i + 1)
            image[i] = i;
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (80) @(posedge clk);
        $fatal(1, "pool_engine timeout");
    end
endmodule


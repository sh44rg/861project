`timescale 1ns/1ps

// 15x15x3 input, 11x11 kernel, stride 4, pad 2, two outputs. PARALLEL may be 3,
// so the last kernel group is shorter than the datapath.
module tb_conv_stride;
    parameter integer PARALLEL = 1;
    localparam IN_PIXELS = 675;
    localparam WEIGHTS = 726;
    localparam OUTPUTS = 18;

    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    wire busy, done, out_we;
    wire [15:0] in_addr [0:PARALLEL-1];
    wire [15:0] w_addr [0:PARALLEL-1];
    wire signed [7:0] in_data [0:PARALLEL-1];
    wire signed [7:0] w_data [0:PARALLEL-1];
    wire [15:0] out_addr;
    wire [7:0] active_channel;
    wire signed [7:0] out_data;
    genvar gi;
    reg signed [7:0] image [0:IN_PIXELS-1];
    reg signed [7:0] weights [0:WEIGHTS-1];
    reg signed [31:0] bias [0:1];
    reg signed [31:0] multiplier [0:1];
    reg [7:0] shift [0:1];
    reg signed [7:0] expected [0:OUTPUTS-1];
    reg signed [7:0] got [0:OUTPUTS-1];
    integer errors = 0;
    integer seen = 0;
    integer i;

    always #5 clk = ~clk;

    generate
        for (gi = 0; gi < PARALLEL; gi = gi + 1) begin : stride_rom
            assign in_data[gi] = (in_addr[gi] < IN_PIXELS) ? image[in_addr[gi]] : 8'sd0;
            assign w_data[gi] = (w_addr[gi] < WEIGHTS) ? weights[w_addr[gi]] : 8'sd0;
        end
    endgenerate

    conv_engine #(.PARALLEL(PARALLEL)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .cfg_in_c(8'd3), .cfg_out_c(8'd2),
        .cfg_in_h(8'd15), .cfg_in_w(8'd15), .cfg_k(8'd11),
        .cfg_stride(8'd4), .cfg_pad(8'd2), .cfg_relu(1'b1),
        .busy(busy), .done(done),
        .in_addr(in_addr), .in_data(in_data),
        .w_addr(w_addr), .w_data(w_data),
        .bias(bias[active_channel]), .multiplier(multiplier[active_channel]),
        .shift(shift[active_channel]), .active_channel(active_channel),
        .out_we(out_we), .out_addr(out_addr), .out_data(out_data)
    );

    always @(posedge clk) begin
        if (out_we) begin
            got[out_addr] = out_data;
            seen = seen + 1;
            if (out_data !== expected[out_addr]) begin
                $display("FAIL stride conv addr %0d expected %0d got %0d",
                         out_addr, expected[out_addr], out_data);
                errors = errors + 1;
            end
        end
        if (done) begin
            if (seen != OUTPUTS)
                errors = errors + 1;
            if (errors == 0)
                $display("PASS conv_stride PARALLEL=%0d", PARALLEL);
            else
                $fatal(1, "conv_stride had %0d errors", errors);
            $finish;
        end
    end

    initial begin
        $readmemh("build/vectors/alex_conv_x.mem", image);
        $readmemh("build/vectors/alex_conv_w.mem", weights);
        $readmemh("build/vectors/alex_conv_b.mem", bias);
        $readmemh("build/vectors/alex_conv_m.mem", multiplier);
        $readmemh("build/vectors/alex_conv_s.mem", shift);
        $readmemh("build/vectors/alex_conv_expected.mem", expected);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (20000) @(posedge clk);
        $fatal(1, "conv_stride timeout");
    end
endmodule

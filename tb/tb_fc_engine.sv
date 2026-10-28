`timescale 1ns/1ps

module tb_fc_engine;
    parameter integer PARALLEL = 1;
    localparam INPUTS = 6;
    localparam OUTPUTS = 3;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    wire busy, done, out_we;
    wire [15:0] in_addr [0:PARALLEL-1];
    wire [15:0] w_addr [0:PARALLEL-1];
    wire signed [7:0] in_data [0:PARALLEL-1];
    wire signed [7:0] w_data [0:PARALLEL-1];
    wire [15:0] active_unit, out_index;
    wire signed [7:0] out_data;
    genvar gi;
    reg signed [7:0] vector [0:INPUTS-1];
    reg signed [7:0] weights [0:OUTPUTS*INPUTS-1];
    reg signed [31:0] bias [0:OUTPUTS-1];
    reg signed [31:0] multiplier [0:OUTPUTS-1];
    reg [7:0] shift [0:OUTPUTS-1];
    reg signed [7:0] expected [0:OUTPUTS-1];
    integer errors = 0;
    integer seen = 0;

    always #5 clk = ~clk;

    generate
        for (gi = 0; gi < PARALLEL; gi = gi + 1) begin : fc_rom
            assign in_data[gi] = (in_addr[gi] < INPUTS) ? vector[in_addr[gi]] : 8'sd0;
            assign w_data[gi] = (w_addr[gi] < OUTPUTS * INPUTS) ? weights[w_addr[gi]] : 8'sd0;
        end
    endgenerate

    fc_engine #(.PARALLEL(PARALLEL)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .cfg_in_features(16'(INPUTS)), .cfg_out_features(16'(OUTPUTS)), .cfg_relu(1'b1),
        .busy(busy), .done(done),
        .in_addr(in_addr), .in_data(in_data),
        .w_addr(w_addr), .w_data(w_data),
        .bias(bias[active_unit]), .multiplier(multiplier[active_unit]),
        .shift(shift[active_unit]), .active_unit(active_unit),
        .out_we(out_we), .out_index(out_index), .out_data(out_data)
    );

    always @(posedge clk) begin
        if (out_we) begin
            seen = seen + 1;
            if (out_data !== expected[out_index]) begin
                $display("FAIL fc unit %0d expected %0d got %0d",
                         out_index, expected[out_index], out_data);
                errors = errors + 1;
            end
        end
        if (done) begin
            if (seen != OUTPUTS)
                errors = errors + 1;
            if (errors == 0)
                $display("PASS fc_engine");
            else
                $fatal(1, "fc_engine had %0d errors", errors);
            $finish;
        end
    end

    initial begin
        $readmemh("build/vectors/cnn_fc_x.mem", vector);
        $readmemh("build/vectors/cnn_fc_w.mem", weights);
        $readmemh("build/vectors/cnn_fc_b.mem", bias);
        $readmemh("build/vectors/cnn_fc_m.mem", multiplier);
        $readmemh("build/vectors/cnn_fc_s.mem", shift);
        $readmemh("build/vectors/cnn_fc_expected.mem", expected);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (200) @(posedge clk);
        $fatal(1, "fc_engine timeout");
    end
endmodule

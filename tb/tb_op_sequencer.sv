`timescale 1ns/1ps

module tb_op_sequencer;
    localparam N_LAYERS = 2;
    localparam EXPECTED_OPS = N_LAYERS * 7 + 3;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg op_ready = 1;
    reg engine_done = 0;
    wire busy, done, op_valid;
    wire [3:0] op_code;
    wire [$clog2(N_LAYERS+1)-1:0] layer_index;
    integer count = 0;
    integer expected_code;
    integer expected_layer;

    always #5 clk = ~clk;

    op_sequencer #(.N_LAYERS(N_LAYERS)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .op_ready(op_ready), .engine_done(engine_done),
        .busy(busy), .done(done), .op_valid(op_valid),
        .op_code(op_code), .layer_index(layer_index)
    );

    always @(posedge clk) begin
        engine_done <= 0;
        if (op_valid && op_ready) begin
            if (count < N_LAYERS * 7) begin
                expected_layer = count / 7;
                expected_code = count % 7;
            end else begin
                expected_layer = N_LAYERS;
                expected_code = 8 + count - N_LAYERS * 7;
            end
            if (layer_index !== expected_layer || op_code !== expected_code)
                $fatal(1, "op %0d expected layer/code %0d/%0d got %0d/%0d",
                       count, expected_layer, expected_code, layer_index, op_code);
            count = count + 1;
            engine_done <= 1;
        end
        if (done) begin
            if (count != EXPECTED_OPS)
                $fatal(1, "expected %0d operations, saw %0d", EXPECTED_OPS, count);
            $display("PASS op_sequencer: %0d operations", count);
            $finish;
        end
    end

    initial begin
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (200) @(posedge clk);
        $fatal(1, "op_sequencer timeout");
    end
endmodule

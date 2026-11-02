`timescale 1ns/1ps

// Runs the sequencer twice: a full pass (layers, final norm, classifier, argmax)
// and a skip_head pass that must end right after the last layer.
module tb_op_sequencer;
    localparam N_LAYERS = 2;
    localparam FULL_OPS = N_LAYERS * 7 + 3;
    localparam SKIP_OPS = N_LAYERS * 7;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg skip_head = 0;
    reg op_ready = 1;
    reg engine_done = 0;
    wire busy, done, op_valid;
    wire [3:0] op_code;
    wire [$clog2(N_LAYERS+1)-1:0] layer_index;
    integer count = 0;
    integer run = 0;
    integer expected_code;
    integer expected_layer;

    always #5 clk = ~clk;

    op_sequencer #(.N_LAYERS(N_LAYERS)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .skip_head(skip_head),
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
                $fatal(1, "run %0d op %0d expected layer/code %0d/%0d got %0d/%0d",
                       run, count, expected_layer, expected_code, layer_index, op_code);
            count = count + 1;
            engine_done <= 1;
        end
        if (done) begin
            if (count != (run == 0 ? FULL_OPS : SKIP_OPS))
                $fatal(1, "run %0d expected %0d operations, saw %0d", run,
                       (run == 0 ? FULL_OPS : SKIP_OPS), count);
            if (busy)
                $fatal(1, "run %0d: busy high with done", run);
            if (run == 0) begin
                $display("PASS op_sequencer: %0d operations", count);
                run = 1;
                count = 0;
                skip_head <= 1;
                start <= 1;       // second pass: skip_head sampled on this start
            end else begin
                $display("PASS op_sequencer skip_head: %0d operations (no final norm, classifier or argmax)", count);
                $finish;
            end
        end
        if (start && busy)
            start <= 0;
    end

    initial begin
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (400) @(posedge clk);
        $fatal(1, "op_sequencer timeout");
    end
endmodule

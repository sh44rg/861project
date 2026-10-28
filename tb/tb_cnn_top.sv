`timescale 1ns/1ps

module tb_cnn_top;
    parameter integer PARALLEL = 1;
    parameter integer FC_PARALLEL = 1;
    parameter integer POOL_LANES = 1;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg img_we = 0;
    reg [9:0] img_addr = 0;
    reg signed [7:0] img_data = 0;
    wire busy, done, debug_valid, out_valid, class_valid;
    wire [3:0] layer_index, out_index, class_index;
    wire [6:0] debug_index;
    wire signed [7:0] debug_data, out_data;
    wire [31:0] cycle_count;
    reg signed [7:0] image [0:783];
    reg signed [7:0] expected_fc1 [0:63];
    reg signed [7:0] expected_logits [0:9];
    reg signed [7:0] got_fc1 [0:63];
    reg signed [7:0] got_logits [0:9];
    integer i;
    integer fc1_seen = 0;
    integer logit_seen = 0;
    integer errors = 0;
    integer fc1_fd, logit_fd;

    always #5 clk = ~clk;

    cnn_top #(
        .PARALLEL(PARALLEL),
        .FC_PARALLEL(FC_PARALLEL),
        .POOL_LANES(POOL_LANES)
    ) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .img_we(img_we), .img_addr(img_addr), .img_data(img_data),
        .busy(busy), .done(done), .layer_index(layer_index),
        .cycle_count(cycle_count),
        .debug_valid(debug_valid), .debug_index(debug_index), .debug_data(debug_data),
        .out_valid(out_valid), .out_index(out_index), .out_data(out_data),
        .class_valid(class_valid), .class_index(class_index)
    );

    always @(posedge clk) begin
        if (debug_valid) begin
            got_fc1[debug_index] = debug_data;
            fc1_seen = fc1_seen + 1;
        end
        if (out_valid) begin
            got_logits[out_index] = out_data;
            logit_seen = logit_seen + 1;
        end
        if (done) begin
            for (i = 0; i < 64; i = i + 1) begin
                if (got_fc1[i] !== expected_fc1[i]) begin
                    $display("FAIL fc1[%0d] expected %0d got %0d",
                             i, expected_fc1[i], got_fc1[i]);
                    errors = errors + 1;
                end
            end
            for (i = 0; i < 10; i = i + 1) begin
                if (got_logits[i] !== expected_logits[i]) begin
                    $display("FAIL logit[%0d] expected %0d got %0d",
                             i, expected_logits[i], got_logits[i]);
                    errors = errors + 1;
                end
            end
            if (fc1_seen != 64 || logit_seen != 10)
                errors = errors + 1;
            fc1_fd = $fopen("build/cnn/hw_fc1.txt", "w");
            logit_fd = $fopen("build/cnn/hw_logits.txt", "w");
            for (i = 0; i < 64; i = i + 1)
                $fwrite(fc1_fd, "%0d\n", got_fc1[i]);
            for (i = 0; i < 10; i = i + 1)
                $fwrite(logit_fd, "%0d\n", got_logits[i]);
            $fwrite(logit_fd, "# cycles %0d class %0d\n", cycle_count, class_index);
            $fclose(fc1_fd);
            $fclose(logit_fd);
            if (errors == 0)
                $display("PASS cnn_top class=%0d cycles=%0d", class_index, cycle_count);
            else
                $fatal(1, "cnn_top had %0d errors", errors);
            $finish;
        end
    end

    initial begin
        $readmemh("build/cnn/image.mem", image);
        $readmemh("build/cnn/expected_fc1.mem", expected_fc1);
        $readmemh("build/cnn/expected_logits.mem", expected_logits);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        for (i = 0; i < 784; i = i + 1) begin
            img_we <= 1;
            img_addr <= i;
            img_data <= image[i];
            @(posedge clk);
        end
        img_we <= 0;
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (400000) @(posedge clk);
        $fatal(1, "cnn_top timeout");
    end
endmodule

`timescale 1ns/1ps

module tb_alexnet_top;
    parameter integer PARALLEL = 1;
    parameter integer FC_PARALLEL = 1;
    parameter integer POOL_LANES = 1;
    localparam integer PIXELS = 12288;
    localparam integer HIDDEN = 64;
    localparam integer CLASSES = 10;

    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg img_we = 0;
    reg [13:0] img_addr = 0;
    reg signed [7:0] img_data = 0;
    wire busy, done, debug_valid, out_valid, class_valid;
    wire [3:0] layer_index, out_index, class_index;
    wire [6:0] debug_index;
    wire signed [7:0] debug_data, out_data;
    wire [31:0] cycle_count;
    reg signed [7:0] image [0:PIXELS-1];
    reg signed [7:0] expected_fc2 [0:HIDDEN-1];
    reg signed [7:0] expected_logits [0:CLASSES-1];
    reg signed [7:0] got_fc2 [0:HIDDEN-1];
    reg signed [7:0] got_logits [0:CLASSES-1];
    integer i;
    integer fc2_seen = 0;
    integer logit_seen = 0;
    integer errors = 0;
    integer fc2_fd, logit_fd;
    reg signed [7:0] best;
    reg [3:0] expect_class;

    always #5 clk = ~clk;

    alexnet_top #(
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
            got_fc2[debug_index] = debug_data;
            fc2_seen = fc2_seen + 1;
        end
        if (out_valid) begin
            got_logits[out_index] = out_data;
            logit_seen = logit_seen + 1;
        end
        if (done) begin
            best = -8'sd128;
            expect_class = 0;
            for (i = 0; i < HIDDEN; i = i + 1) begin
                if (got_fc2[i] !== expected_fc2[i]) begin
                    $display("FAIL fc2[%0d] expected %0d got %0d",
                             i, expected_fc2[i], got_fc2[i]);
                    errors = errors + 1;
                end
            end
            for (i = 0; i < CLASSES; i = i + 1) begin
                if (got_logits[i] !== expected_logits[i]) begin
                    $display("FAIL logit[%0d] expected %0d got %0d",
                             i, expected_logits[i], got_logits[i]);
                    errors = errors + 1;
                end
                if (expected_logits[i] > best) begin
                    best = expected_logits[i];
                    expect_class = i[3:0];
                end
            end
            if (fc2_seen != HIDDEN || logit_seen != CLASSES ||
                !class_valid || class_index !== expect_class)
                errors = errors + 1;
            fc2_fd = $fopen("build/alexnet/hw_fc2.txt", "w");
            logit_fd = $fopen("build/alexnet/hw_logits.txt", "w");
            for (i = 0; i < HIDDEN; i = i + 1)
                $fwrite(fc2_fd, "%0d\n", got_fc2[i]);
            for (i = 0; i < CLASSES; i = i + 1)
                $fwrite(logit_fd, "%0d\n", got_logits[i]);
            $fwrite(logit_fd, "# cycles %0d class %0d\n", cycle_count, class_index);
            $fclose(fc2_fd);
            $fclose(logit_fd);
            if (errors == 0)
                $display("PASS alexnet_top class=%0d cycles=%0d", class_index, cycle_count);
            else
                $fatal(1, "alexnet_top had %0d errors", errors);
            $finish;
        end
    end

    initial begin
        $readmemh("build/alexnet/image.mem", image);
        $readmemh("build/alexnet/expected_fc2.mem", expected_fc2);
        $readmemh("build/alexnet/expected_logits.mem", expected_logits);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        for (i = 0; i < PIXELS; i = i + 1) begin
            img_we <= 1;
            img_addr <= i[13:0];
            img_data <= image[i];
            @(posedge clk);
        end
        img_we <= 0;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (2000000) @(posedge clk);
        $fatal(1, "alexnet_top timeout");
    end
endmodule

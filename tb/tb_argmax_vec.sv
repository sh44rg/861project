`timescale 1ns/1ps

module tb_argmax_vec #(
    parameter integer WIDTH = 4,
    parameter integer MAX_GROUPS = 16,
    parameter integer RUNS = 400,
    parameter integer SEED = 32'h2468ace1
);
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg in_valid = 0;
    reg [15:0] in_index = 0;
    reg [WIDTH*8-1:0] in_data = 0;
    reg in_last = 0;
    wire result_valid;
    wire [15:0] result_index;
    wire signed [7:0] result_value;
    integer errors = 0;
    integer results = 0;
    integer rnd = SEED;
    integer run, g, k, groups, gap, narrow, best_i;
    integer values [0:MAX_GROUPS*WIDTH-1];
    reg signed [7:0] best_v;
    integer trace_fd, trace_k;

    always #5 clk = ~clk;

    argmax_unit #(.INDEX_WIDTH(16), .WIDTH(WIDTH)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .in_valid(in_valid), .in_index(in_index), .in_data(in_data), .in_last(in_last),
        .result_valid(result_valid), .result_index(result_index), .result_value(result_value)
    );

    always @(posedge clk) begin
        if (result_valid) begin
            results = results + 1;
            // Record DUT outputs and the exact stimulus, not the expected answer.
            $fwrite(trace_fd, "run %0d result %0d %0d inputs:", run, result_index, result_value);
            for (trace_k = 0; trace_k < groups * WIDTH; trace_k = trace_k + 1)
                $fwrite(trace_fd, " %0d", values[trace_k]);
            $fwrite(trace_fd, "\n");
            if (result_index !== best_i || result_value !== best_v) begin
                $display("FAIL run %0d: got (%0d,%0d) expected (%0d,%0d)", run, result_index, result_value, best_i, best_v);
                errors = errors + 1;
            end
        end
    end

    function integer rand_below;
        input integer limit;
        begin
            rnd = rnd * 1103515245 + 12345;
            rand_below = ((rnd >>> 8) & 32'h7fffff) % limit;
        end
    endfunction

    initial begin
        trace_fd = $fopen("hw_argmax.txt", "w");
        if (trace_fd == 0)
            $fatal(1, "Cannot open hw_argmax.txt");
        repeat (3) @(posedge clk);
        rst_n <= 1;
        repeat (2) @(posedge clk);
        for (run = 0; run < RUNS; run = run + 1) begin
            groups = 1 + rand_below(MAX_GROUPS);
            narrow = rand_below(3);
            for (k = 0; k < groups * WIDTH; k = k + 1) begin
                if (narrow == 0)
                    values[k] = rand_below(256) - 128;
                else if (narrow == 1)
                    values[k] = rand_below(4) - 2;
                else
                    values[k] = (run % 2) ? -128 : 127;
            end
            if (run % 7 == 3)
                values[rand_below(groups * WIDTH)] = 127;
            best_v = values[0];
            best_i = 0;
            for (k = 1; k < groups * WIDTH; k = k + 1)
                if (values[k] > best_v) begin
                    best_v = values[k];
                    best_i = k;
                end
            @(posedge clk);
            start <= 1;
            @(posedge clk);
            start <= 0;
            for (g = 0; g < groups; g = g + 1) begin
                gap = (rand_below(3) == 0) ? rand_below(3) : 0;
                repeat (gap) begin
                    in_valid <= 0;
                    @(posedge clk);
                end
                in_valid <= 1;
                in_index <= g * WIDTH;
                for (k = 0; k < WIDTH; k = k + 1)
                    in_data[k*8 +: 8] <= values[g*WIDTH + k];
                in_last <= (g == groups - 1);
                @(posedge clk);
            end
            in_valid <= 0;
            in_last <= 0;
            repeat (3) @(posedge clk);
        end
        if (results != RUNS) begin
            $display("FAIL %0d results for %0d runs", results, RUNS);
            errors = errors + 1;
        end
        $fclose(trace_fd);
        if (errors == 0)
            $display("PASS argmax_vec: WIDTH=%0d runs=%0d", WIDTH, RUNS);
        else
            $fatal(1, "argmax_vec had %0d errors", errors);
        $finish;
    end
endmodule


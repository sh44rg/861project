`timescale 1ns/1ps
module tb_argmax_restart;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0, start = 0, in_valid = 0, in_last = 0;
    reg [7:0] in_index = 0;
    reg signed [7:0] in_data = 0;
    wire result_valid;
    wire [7:0] result_index;
    wire signed [7:0] result_value;
    argmax_unit #(.INDEX_WIDTH(8)) dut (.*);

    task send;
        input begin_stream, last;
        input [7:0] index;
        input signed [7:0] value;
        begin
            start = begin_stream;
            in_valid = 1;
            in_last = last;
            in_index = index;
            in_data = value;
            @(negedge clk);
        end
    endtask

    initial begin
        repeat (2) @(negedge clk);
        rst_n = 1;
        send(1, 1, 8'd3, -8'sd128);
        if (!result_valid || result_index !== 8'd3 || result_value !== -8'sd128)
            $fatal(1, "start-cycle singleton was lost");
        send(1, 0, 8'd0, 8'sd100);
        // Restart an active stream: the abandoned maximum must be discarded.
        send(1, 0, 8'd4, -8'sd2);
        send(0, 1, 8'd5, -8'sd2);
        if (!result_valid || result_index !== 8'd4 || result_value !== -8'sd2)
            $fatal(1, "restart or first-maximum tie handling failed");
        in_valid = 0; start = 0; in_last = 0;
        @(negedge clk);
        if (result_valid) $fatal(1, "result_valid did not clear");
        $display("PASS argmax start, singleton, restart and ties");
        $finish;
    end
    initial begin
        #1000;
        $fatal(1, "argmax restart timeout");
    end
endmodule

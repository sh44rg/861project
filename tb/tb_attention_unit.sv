`timescale 1ns/1ps

module tb_attention_unit;
    localparam HEAD_DIM = 4;
    localparam CONTEXT = 3;
    localparam MAX_CONTEXT = 8;
    reg clk = 0;
    reg rst_n = 0;
    reg q_we = 0;
    reg [$clog2(HEAD_DIM)-1:0] q_index = 0;
    reg signed [7:0] q_data = 0;
    reg kv_we = 0;
    reg [$clog2(MAX_CONTEXT)-1:0] kv_position = 0;
    reg [$clog2(HEAD_DIM)-1:0] kv_index = 0;
    reg signed [7:0] k_data = 0;
    reg signed [7:0] v_data = 0;
    reg start = 0;
    reg [$clog2(MAX_CONTEXT+1)-1:0] context_len = 0;
    wire busy, done, out_valid;
    wire [$clog2(HEAD_DIM)-1:0] out_index;
    wire signed [7:0] out_data;
    reg signed [7:0] query [0:HEAD_DIM-1];
    reg signed [7:0] keys [0:CONTEXT*HEAD_DIM-1];
    reg signed [7:0] values [0:CONTEXT*HEAD_DIM-1];
    reg signed [7:0] expected [0:HEAD_DIM-1];
    integer p, d;
    integer seen = 0;
    integer errors = 0;

    always #5 clk = ~clk;

    attention_unit #(
        .HEAD_DIM(HEAD_DIM), .MAX_CONTEXT(MAX_CONTEXT), .SCORE_DIVISOR(8)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .q_we(q_we), .q_index(q_index), .q_data(q_data),
        .kv_we(kv_we), .kv_position(kv_position), .kv_index(kv_index),
        .k_data(k_data), .v_data(v_data),
        .start(start), .context_len(context_len),
        .busy(busy), .done(done), .out_valid(out_valid),
        .out_index(out_index), .out_data(out_data)
    );

    always @(posedge clk) begin
        if (out_valid) begin
            seen = seen + 1;
            if (out_data !== expected[out_index]) begin
                $display("FAIL attention index %0d expected %0d got %0d",
                         out_index, expected[out_index], out_data);
                errors = errors + 1;
            end
        end
        if (done) begin
            if (seen != HEAD_DIM)
                errors = errors + 1;
            if (errors == 0)
                $display("PASS attention_unit: %0d values", seen);
            else
                $fatal(1, "attention_unit had %0d errors", errors);
            $finish;
        end
    end

    initial begin
        $readmemh("build/vectors/attention_q.mem", query);
        $readmemh("build/vectors/attention_k.mem", keys);
        $readmemh("build/vectors/attention_v.mem", values);
        $readmemh("build/vectors/attention_expected.mem", expected);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        for (d = 0; d < HEAD_DIM; d = d + 1) begin
            q_we <= 1;
            q_index <= d;
            q_data <= query[d];
            @(posedge clk);
        end
        q_we <= 0;
        for (p = 0; p < CONTEXT; p = p + 1) begin
            for (d = 0; d < HEAD_DIM; d = d + 1) begin
                kv_we <= 1;
                kv_position <= p;
                kv_index <= d;
                k_data <= keys[p * HEAD_DIM + d];
                v_data <= values[p * HEAD_DIM + d];
                @(posedge clk);
            end
        end
        kv_we <= 0;
        context_len <= CONTEXT;
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (100) @(posedge clk);
        $fatal(1, "attention_unit timeout");
    end
endmodule


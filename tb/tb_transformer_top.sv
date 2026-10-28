`timescale 1ns/1ps

// Feeds the demo prompt 1,7,3, then the DUT argmax, and checks every argmax.
// Logits are compared after the first token and after the full prompt.
module tb_transformer_top;
    localparam integer N_PROMPT = 3;
    localparam integer N_FORWARD = 6;
    localparam integer VOCAB = 32;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg [15:0] token_id = 0;
    wire busy, done, logit_valid, token_valid;
    wire [31:0] cycle_count;
    wire [7:0] position;
    wire [15:0] logit_index, next_token;
    wire signed [7:0] logit_data;
    reg [15:0] prompt [0:N_PROMPT-1];
    reg [15:0] outputs [0:N_FORWARD-1];
    reg signed [7:0] expect_logits [0:VOCAB-1];
    reg signed [7:0] expect_logits0 [0:VOCAB-1];
    reg signed [7:0] got_logits [0:VOCAB-1];
    integer got_count;
    integer errors;
    integer step;
    integer i;
    reg [15:0] feed;

    always #5 clk = ~clk;

    transformer_top dut (
        .clk(clk), .rst_n(rst_n), .start(start), .token_id(token_id),
        .busy(busy), .done(done), .cycle_count(cycle_count), .position(position),
        .logit_valid(logit_valid), .logit_index(logit_index), .logit_data(logit_data),
        .token_valid(token_valid), .next_token(next_token)
    );

    always @(posedge clk) begin
        if (logit_valid) begin
            got_logits[logit_index] = logit_data;
            got_count = got_count + 1;
        end
    end

    initial begin
        errors = 0;
        got_count = 0;
        $readmemh("build/demo/top/prompt.mem", prompt);
        $readmemh("build/demo/top/outputs.mem", outputs);
        $readmemh("build/demo/top/logits.mem", expect_logits);
        $readmemh("build/demo/top/logits0.mem", expect_logits0);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        feed = prompt[0];
        for (step = 0; step < N_FORWARD; step = step + 1) begin
            got_count = 0;
            token_id <= feed;
            @(posedge clk);
            start <= 1;
            @(posedge clk);
            start <= 0;
            begin : wait_done
                forever begin
                    @(posedge clk);
                    if (done)
                        disable wait_done;
                end
            end
            $display("token %0d -> %0d cycles=%0d", feed, next_token, cycle_count);
            if (next_token !== outputs[step] || !token_valid) begin
                $display("FAIL forward %0d expected %0d got %0d",
                         step, outputs[step], next_token);
                errors = errors + 1;
            end
            if (step == 0 || step == N_PROMPT - 1) begin
                if (got_count != VOCAB)
                    errors = errors + 1;
                for (i = 0; i < VOCAB; i = i + 1) begin
                    if (got_logits[i] !== (step == 0 ? expect_logits0[i] : expect_logits[i])) begin
                        $display("FAIL step %0d logit[%0d] expected %0d got %0d",
                                 step, i, (step == 0 ? expect_logits0[i] : expect_logits[i]),
                                 got_logits[i]);
                        errors = errors + 1;
                    end
                end
            end
            if (step + 1 < N_PROMPT)
                feed = prompt[step + 1];
            else
                feed = next_token;
        end
        if (errors == 0)
            $display("PASS transformer_top forwards=%0d", N_FORWARD);
        else
            $fatal(1, "transformer_top had %0d errors", errors);
        $finish;
    end
endmodule

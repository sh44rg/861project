`timescale 1ns/1ps

// Feeds the demo prompt 1,7,3, then the DUT argmax, and checks every argmax.
// Logits are compared after the first token and after the full prompt.
module tb_transformer_top #(
    parameter integer DIM = 16,
    parameter integer HIDDEN = 32,
    parameter integer N_LAYERS = 2,
    parameter integer N_HEADS = 4,
    parameter integer N_KV_HEADS = 2,
    parameter integer VOCAB = 32,
    parameter integer SEQ = 16,
    parameter integer LANES = 4,
    parameter integer CACHE_BITS = 8,
    parameter integer TIMEOUT_CYCLES = 1000000,
    parameter integer N_PROMPT = 3,
    parameter integer N_FORWARD = 6,
    parameter MEM_DIR = "build/demo/top/",
    parameter EXP_FILE = "build/vectors/attention_exp.mem"
);
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg [15:0] token_id = 0;
    wire busy, done, logit_valid, token_valid;
    wire [31:0] cycle_count;
    wire [((SEQ <= 256) ? 7 : $clog2(SEQ)-1):0] position;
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
    integer watchdog;
    reg [15:0] feed;

    always #5 clk = ~clk;

    always @(posedge clk) begin
        if (!rst_n)
            watchdog <= 0;
        else begin
            watchdog <= watchdog + 1;
            if ((watchdog % 100000) == 0)
                $display("watchdog=%0d top_state=%0d sequencer_busy=%0d op=%0d layer=%0d phase=%0d work=%0d elem=%0d mv_busy=%0d rms_busy=%0d rope_busy=%0d position=%0d",
                         watchdog, dut.state, dut.seq_busy, dut.op_code,
                         dut.layer_index, dut.phase, dut.work, dut.elem,
                         dut.mv_busy, dut.rms_busy, dut.rope_busy, dut.position);
            if (watchdog >= TIMEOUT_CYCLES)
                $fatal(1, "transformer_top testbench timed out after %0d cycles", TIMEOUT_CYCLES);
        end
    end

    transformer_top #(
        .DIM(DIM), .HIDDEN(HIDDEN), .N_LAYERS(N_LAYERS), .N_HEADS(N_HEADS),
        .N_KV_HEADS(N_KV_HEADS), .VOCAB(VOCAB), .SEQ(SEQ),
        .LANES(LANES), .CACHE_BITS(CACHE_BITS),
        .W0_FILE({MEM_DIR, "w.lane0.mem"}), .W1_FILE({MEM_DIR, "w.lane1.mem"}),
        .W2_FILE({MEM_DIR, "w.lane2.mem"}), .W3_FILE({MEM_DIR, "w.lane3.mem"}),
        .MULT_FILE({MEM_DIR, "multiplier.mem"}), .SHIFT_FILE({MEM_DIR, "shift.mem"}),
        .EMBED_FILE({MEM_DIR, "embedding.mem"}), .ROPE_COS_FILE({MEM_DIR, "rope_cos.mem"}),
        .ROPE_SIN_FILE({MEM_DIR, "rope_sin.mem"}), .SILU_FILE({MEM_DIR, "silu.mem"}),
        .EXP_FILE(EXP_FILE)
    ) dut (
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
        watchdog = 0;
        $readmemh({MEM_DIR, "prompt.mem"}, prompt);
        $readmemh({MEM_DIR, "outputs.mem"}, outputs);
        $readmemh({MEM_DIR, "logits.mem"}, expect_logits);
        $readmemh({MEM_DIR, "logits0.mem"}, expect_logits0);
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

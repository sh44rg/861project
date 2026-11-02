`timescale 1ns/1ps

// Feeds the prompt, then the DUT argmax, and checks every argmax.
// By default logits are compared after the first token and after the full
// prompt. With CHECK_ALL_LOGITS=1 every forward's whole INT8 logit vector is
// compared with logits_all.mem. hw_tokens.txt (token in, token out, cycles)
// and, with DUMP_LAYERS=1, hw_layers.txt (the residual stream after each of
// the last two layers plus final logits) are written into MEM_DIR for the
// demo and check.py.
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
    parameter integer NORM_SCALE = 32,
    parameter integer SCORE_DIV = 8,
    parameter integer SILU_SHIFT = 5,
    parameter integer RMS_OPC = 1,
    parameter integer ROWS = 1,
    // BATCH > 1 builds the batched datapath; this bench still feeds one token per start
    // (batch_n = 1), which checks that the unused token slots never disturb the result
    parameter integer BATCH = 1,
    parameter integer CHECK_ALL_LOGITS = 0,
    parameter integer DUMP_LAYERS = 0,
    parameter integer PROFILE = 0,
    parameter integer TIMEOUT_CYCLES = 1000000,
    parameter integer N_PROMPT = 3,
    parameter integer N_FORWARD = 6,
    parameter MEM_DIR = "build/demo/top/",
    parameter EXP_FILE = "build/vectors/attention_exp.mem"
);
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg [BATCH*16-1:0] token_id = 0;
    wire busy, done, logit_valid, token_valid;
    wire [31:0] cycle_count;
    wire [((SEQ <= 256) ? 7 : $clog2(SEQ)-1):0] position;
    wire [15:0] logit_index, next_token;
    wire signed [7:0] logit_data;
    wire [ROWS*8-1:0] logit_vec;
    integer lk;
    reg [15:0] prompt [0:N_PROMPT-1];
    reg [15:0] outputs [0:N_FORWARD-1];
    reg signed [7:0] expect_logits [0:VOCAB-1];
    reg signed [7:0] expect_logits0 [0:VOCAB-1];
    reg signed [7:0] got_logits [0:VOCAB-1];
    reg signed [7:0] expect_all [0:(CHECK_ALL_LOGITS ? N_FORWARD * VOCAB : 1) - 1];
    reg signed [7:0] snap [0:N_LAYERS * DIM - 1];
    integer f_tokens, f_layers, sl, lyr;
    longint prof_op [0:15];
    longint prof_idle_embed;
    integer pk;
    longint total_cycles;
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
                $display("watchdog=%0d top_state=%0d sequencer_busy=%0d op=%0d layer=%0d phase=%0d work=%0d elem=%0d mv_busy=%0d rms_busy=%0d position=%0d",
                         watchdog, dut.state, dut.seq_busy, dut.op_code,
                         dut.layer_index, dut.phase, dut.work, dut.elem,
                         dut.mv_busy, dut.rms_busy, dut.position);
            if (watchdog >= TIMEOUT_CYCLES)
                $fatal(1, "transformer_top testbench timed out after %0d cycles", TIMEOUT_CYCLES);
        end
    end

    transformer_top #(
        .DIM(DIM), .HIDDEN(HIDDEN), .N_LAYERS(N_LAYERS), .N_HEADS(N_HEADS),
        .N_KV_HEADS(N_KV_HEADS), .VOCAB(VOCAB), .SEQ(SEQ),
        .LANES(LANES), .CACHE_BITS(CACHE_BITS),
        .NORM_SCALE(NORM_SCALE), .SCORE_DIV(SCORE_DIV), .SILU_SHIFT(SILU_SHIFT), .RMS_OPC(RMS_OPC),
        .ROWS(ROWS), .BATCH(BATCH),
        .W_PREFIX({MEM_DIR, "w.lane"}),
        .MULT_FILE({MEM_DIR, "multiplier.mem"}), .SHIFT_FILE({MEM_DIR, "shift.mem"}),
        .EMBED_FILE({MEM_DIR, "embedding.mem"}), .ROPE_COS_FILE({MEM_DIR, "rope_cos.mem"}),
        .ROPE_SIN_FILE({MEM_DIR, "rope_sin.mem"}), .SILU_FILE({MEM_DIR, "silu.mem"}),
        .EXP_FILE(EXP_FILE)
    ) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .token_id(token_id), .batch_n(8'd1), .skip_head(1'b0),
        .busy(busy), .done(done), .cycle_count(cycle_count), .position(position),
        .logit_valid(logit_valid), .logit_index(logit_index), .logit_data(logit_data),
        .logit_vec(logit_vec),
        .token_valid(token_valid), .next_token(next_token)
    );

    // Optional profile: cycles spent per sequencer op (PROFILE=1). Ops are
    // 0 attn-norm, 1 qkv, 2 attention, 3 out-proj, 4 ffn-norm, 5 up/gate,
    // 6 down, 8 final norm, 9 classifier, 10 argmax.
    always @(posedge clk) begin
        if (PROFILE && dut.state != 0) begin
            if (dut.state == 1)
                prof_idle_embed = prof_idle_embed + 1;
            else
                prof_op[dut.latched_op] = prof_op[dut.latched_op] + 1;
        end
    end

    // Residual stream at each layer boundary: when the next layer's first op
    // is armed, x_buf still holds the previous layer's output.
    always @(posedge clk) begin
        if (dut.state == 4 && dut.latched_op == 0 && dut.latched_layer >= 1)
            for (sl = 0; sl < DIM; sl = sl + 1)
                snap[(dut.latched_layer - 1) * DIM + sl] = dut.x_buf[sl];
    end

    always @(posedge clk) begin
        if (logit_valid) begin
            for (lk = 0; lk < ROWS; lk = lk + 1)
                got_logits[logit_index + lk] = logit_vec[lk*8 +: 8];
            got_count = got_count + ROWS;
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
        if (CHECK_ALL_LOGITS)
            $readmemh({MEM_DIR, "logits_all.mem"}, expect_all);
        total_cycles = 0;
        prof_idle_embed = 0;
        for (pk = 0; pk < 16; pk = pk + 1)
            prof_op[pk] = 0;
        f_tokens = $fopen({MEM_DIR, "hw_tokens.txt"}, "w");
        f_layers = 0;
        if (DUMP_LAYERS)
            f_layers = $fopen({MEM_DIR, "hw_layers.txt"}, "w");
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
            total_cycles = total_cycles + cycle_count;
            $fwrite(f_tokens, "%0d %0d %0d\n", feed, next_token, cycle_count);
            if (DUMP_LAYERS) begin
                for (sl = 0; sl < DIM; sl = sl + 1)
                    snap[(N_LAYERS - 1) * DIM + sl] = dut.x_buf[sl];
                for (lyr = (N_LAYERS >= 2 ? N_LAYERS - 2 : 0); lyr < N_LAYERS; lyr = lyr + 1) begin
                    $fwrite(f_layers, "step %0d layer %0d:", step, lyr);
                    for (sl = 0; sl < DIM; sl = sl + 1)
                        $fwrite(f_layers, " %0d", snap[lyr * DIM + sl]);
                    $fwrite(f_layers, "\n");
                end
                $fwrite(f_layers, "step %0d logits:", step);
                for (i = 0; i < VOCAB; i = i + 1)
                    $fwrite(f_layers, " %0d", got_logits[i]);
                $fwrite(f_layers, "\n");
            end
            if (next_token !== outputs[step] || !token_valid) begin
                $display("FAIL forward %0d expected %0d got %0d",
                         step, outputs[step], next_token);
                errors = errors + 1;
            end
            if (CHECK_ALL_LOGITS || step == 0 || step == N_PROMPT - 1) begin
                if (got_count != VOCAB) begin
                    $display("FAIL step %0d: %0d logits streamed, expected %0d", step, got_count, VOCAB);
                    errors = errors + 1;
                end
                for (i = 0; i < VOCAB; i = i + 1) begin
                    if (got_logits[i] !== (CHECK_ALL_LOGITS ? expect_all[step * VOCAB + i] :
                                           (step == 0 ? expect_logits0[i] : expect_logits[i]))) begin
                        $display("FAIL step %0d logit[%0d] expected %0d got %0d",
                                 step, i, (CHECK_ALL_LOGITS ? expect_all[step * VOCAB + i] :
                                           (step == 0 ? expect_logits0[i] : expect_logits[i])),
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
        if (PROFILE) begin
            $display("profile embed %0d", prof_idle_embed);
            for (pk = 0; pk < 16; pk = pk + 1)
                if (prof_op[pk] != 0)
                    $display("profile op %0d %0d", pk, prof_op[pk]);
        end
        $fclose(f_tokens);
        if (DUMP_LAYERS)
            $fclose(f_layers);
        if (errors == 0)
            $display("PASS transformer_top forwards=%0d total_cycles=%0d", N_FORWARD, total_cycles);
        else
            $fatal(1, "transformer_top had %0d errors", errors);
        $finish;
    end
endmodule

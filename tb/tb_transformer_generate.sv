`timescale 1ns/1ps

module tb_transformer_generate #(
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
    parameter integer BATCH = 1,
    parameter integer CHECK_ALL_LOGITS = 0,
    parameter integer TIMEOUT_CYCLES = 1000000,
    parameter integer N_PROMPT = 3,
    parameter integer N_FORWARD = 6,
    parameter MEM_DIR = "build/demo/top/",
    parameter EXP_FILE = "build/vectors/attention_exp.mem"
);
    localparam integer N_GEN = N_FORWARD - N_PROMPT + 1;
    localparam integer PD_AW = (SEQ <= 1) ? 1 : $clog2(SEQ);

    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg [15:0] prompt_len = 0, max_new_tokens = 0, eos_token = 0;
    reg eos_enable = 0;
    reg skip_prompt_logits = 0;
    reg prompt_we = 0;
    reg [PD_AW-1:0] prompt_addr = 0;
    reg [15:0] prompt_data = 0;
    reg [PD_AW-1:0] out_rd_addr = 0;
    wire busy, done, error, gen_valid, logit_valid;
    wire [15:0] gen_index, gen_token, gen_count, out_rd_data, logit_index;
    wire [31:0] total_cycles;
    wire signed [7:0] logit_data;
    wire [ROWS*8-1:0] logit_vec;

    reg [15:0] prompt [0:N_PROMPT-1];
    reg [15:0] outputs [0:N_FORWARD-1];
    reg signed [7:0] expect_logits [0:VOCAB-1];
    reg signed [7:0] expect_logits0 [0:VOCAB-1];
    reg signed [7:0] expect_all [0:(CHECK_ALL_LOGITS ? N_FORWARD * VOCAB : 1) - 1];
    reg signed [7:0] got_logits [0:VOCAB-1];

    integer errors, watchdog, i, j, run_id, gp;
    always #5 clk = ~clk;

    always @(posedge clk) begin
        if (!rst_n)
            watchdog <= 0;
        else begin
            watchdog <= watchdog + 1;
            if (watchdog >= TIMEOUT_CYCLES)
                $fatal(1, "transformer_generate testbench timed out after %0d cycles", TIMEOUT_CYCLES);
        end
    end

    transformer_generate_top #(
        .DIM(DIM), .HIDDEN(HIDDEN), .N_LAYERS(N_LAYERS), .N_HEADS(N_HEADS),
        .N_KV_HEADS(N_KV_HEADS), .VOCAB(VOCAB), .SEQ(SEQ),
        .LANES(LANES), .CACHE_BITS(CACHE_BITS),
        .NORM_SCALE(NORM_SCALE), .SCORE_DIV(SCORE_DIV), .SILU_SHIFT(SILU_SHIFT), .RMS_OPC(RMS_OPC),
        .ROWS(ROWS), .BATCH(BATCH), .PROMPT_DEPTH(SEQ),
        .W_PREFIX({MEM_DIR, "w.lane"}),
        .MULT_FILE({MEM_DIR, "multiplier.mem"}), .SHIFT_FILE({MEM_DIR, "shift.mem"}),
        .EMBED_FILE({MEM_DIR, "embedding.mem"}), .ROPE_COS_FILE({MEM_DIR, "rope_cos.mem"}),
        .ROPE_SIN_FILE({MEM_DIR, "rope_sin.mem"}), .SILU_FILE({MEM_DIR, "silu.mem"}),
        .EXP_FILE(EXP_FILE)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .start(start), .prompt_len(prompt_len), .max_new_tokens(max_new_tokens),
        .eos_enable(eos_enable), .eos_token(eos_token),
        .skip_prompt_logits(skip_prompt_logits),
        .busy(busy), .done(done), .error(error),
        .prompt_we(prompt_we), .prompt_addr(prompt_addr), .prompt_data(prompt_data),
        .gen_valid(gen_valid), .gen_index(gen_index), .gen_token(gen_token),
        .gen_count(gen_count), .out_rd_addr(out_rd_addr), .out_rd_data(out_rd_data),
        .total_cycles(total_cycles),
        .logit_valid(logit_valid), .logit_index(logit_index), .logit_data(logit_data),
        .logit_vec(logit_vec)
    );

    integer got_n, got_done, stream_bad;
    integer got_tok [0:SEQ+1];
    integer got_idx [0:SEQ+1];
    integer core_starts;
    integer core_cycle_sum;
    integer logit_pass;
    integer logit_fill;
    integer lk;
    integer logit_errors;
    integer skip_en;
    integer logit_off;
    integer trace_fd, trace_step, trace_i, trace_layer;
    reg signed [7:0] trace_snap [0:N_LAYERS*DIM-1];

    // The demo uses BATCH=1. Capture the final two residual layers and each
    // emitted logit vector directly from the DUT for the external PyTorch run.
    always @(posedge clk) begin
        if (BATCH == 1 && trace_fd != 0) begin
            if (dut.core.state == 4 && dut.core.latched_op == 0 && dut.core.latched_layer >= 1)
                for (trace_i = 0; trace_i < DIM; trace_i = trace_i + 1)
                    trace_snap[(dut.core.latched_layer - 1)*DIM + trace_i] = dut.core.x_buf[trace_i];
            if (dut.core_done) begin
                $fwrite(trace_fd, "run %0d step %0d input %0d skip %0d token_valid %0d next_token %0d\n",
                        run_id, trace_step, dut.core_token_id, dut.core_skip_head,
                        dut.core.token_valid, dut.core_next_token);
                for (trace_i = 0; trace_i < DIM; trace_i = trace_i + 1)
                    trace_snap[(N_LAYERS-1)*DIM + trace_i] = dut.core.x_buf[trace_i];
                for (trace_layer = (N_LAYERS >= 2 ? N_LAYERS-2 : 0); trace_layer < N_LAYERS; trace_layer = trace_layer + 1) begin
                    $fwrite(trace_fd, "run %0d step %0d layer %0d:", run_id, trace_step, trace_layer);
                    for (trace_i = 0; trace_i < DIM; trace_i = trace_i + 1)
                        $fwrite(trace_fd, " %0d", trace_snap[trace_layer*DIM + trace_i]);
                    $fwrite(trace_fd, "\n");
                end
                if (dut.core.token_valid) begin
                    $fwrite(trace_fd, "run %0d step %0d logits:", run_id, trace_step);
                    for (trace_i = 0; trace_i < VOCAB; trace_i = trace_i + 1)
                        $fwrite(trace_fd, " %0d", got_logits[trace_i]);
                    $fwrite(trace_fd, "\n");
                end
                trace_step = trace_step + 1;
            end
            if (gen_valid)
                $fwrite(trace_fd, "run %0d generated %0d token %0d\n", run_id, gen_index, gen_token);
        end
    end

    always @(posedge clk) begin
        if (gen_valid) begin
            if (got_n <= SEQ) begin
                got_tok[got_n] = gen_token;
                got_idx[got_n] = gen_index;
            end else
                stream_bad = stream_bad + 1;
            got_n = got_n + 1;
        end
        if (done)
            got_done = got_done + 1;
        if (dut.core.start)
            core_starts = core_starts + 1;
        if (dut.core.done) begin
            core_cycle_sum = core_cycle_sum + dut.core.cycle_count;
            if (dut.core.token_valid !== ~dut.core_skip_head) begin
                $display("FAIL run %0d: token_valid=%0d on a pass with skip_head=%0d", run_id,
                         dut.core.token_valid, dut.core_skip_head);
                logit_errors = logit_errors + 1;
            end
        end
    end

    always @(posedge clk) begin
        if (logit_valid) begin
            if (logit_index != logit_fill) begin
                $display("FAIL run %0d pass %0d: logit index %0d, expected %0d", run_id, logit_pass, logit_index, logit_fill);
                logit_errors = logit_errors + 1;
            end
            for (lk = 0; lk < ROWS; lk = lk + 1)
                got_logits[(logit_index + lk) % VOCAB] = logit_vec[lk*8 +: 8];
            logit_fill = logit_fill + ROWS;
            if (logit_fill == VOCAB) begin
                gp = logit_pass + logit_off;
                if (CHECK_ALL_LOGITS || gp == 0 || gp == N_PROMPT - 1) begin
                    for (j = 0; j < VOCAB; j = j + 1) begin
                        if (got_logits[j] !== (CHECK_ALL_LOGITS ? expect_all[gp * VOCAB + j] :
                                               (gp == 0 ? expect_logits0[j] : expect_logits[j]))) begin
                            $display("FAIL run %0d pass %0d logit[%0d] expected %0d got %0d", run_id, gp, j,
                                     (CHECK_ALL_LOGITS ? expect_all[gp * VOCAB + j] :
                                      (gp == 0 ? expect_logits0[j] : expect_logits[j])),
                                     got_logits[j]);
                            logit_errors = logit_errors + 1;
                        end
                    end
                end
                logit_fill = 0;
                logit_pass = logit_pass + 1;
            end
        end
    end

    task write_prompt;
        integer k;
        begin
            for (k = 0; k < N_PROMPT; k = k + 1) begin
                @(posedge clk);
                prompt_we <= 1'b1;
                prompt_addr <= k;
                prompt_data <= prompt[k];
            end
            @(posedge clk);
            prompt_we <= 1'b0;
        end
    endtask

    integer exp_n, exp_passes, exp_err;
    integer first_hit, pick;
    integer last_total, last_core_cycles, last_passes;
    integer full_core, saved;

    task run_case;
        input integer plen;
        input integer nnew;
        input integer eosen;
        input integer eostok;
        input integer expect_n;
        input integer expect_passes;
        input integer expect_err;
        input integer disturb;
        integer waited;
        integer starts0;
        integer cyc0;
        integer skipped;
        integer calls;
        integer trace_p;
        begin
            trace_step = 0;
            $fwrite(trace_fd, "request %0d prompt_len %0d max_new %0d eos_enable %0d eos_token %0d skip %0d\n",
                    run_id, plen, nnew, eosen, eostok, skip_en);
            got_n = 0;
            got_done = 0;
            stream_bad = 0;
            logit_pass = 0;
            logit_fill = 0;
            logit_errors = 0;
            starts0 = core_starts;
            cyc0 = core_cycle_sum;
            skipped = (skip_en == 0 || expect_passes == 0) ? 0 :
                      (expect_passes < N_PROMPT - 1 ? expect_passes : N_PROMPT - 1);
            calls = (expect_passes == 0) ? 0 :
                    (BATCH > 1 && skip_en) ? ((N_PROMPT + BATCH - 1) / BATCH + expect_passes - N_PROMPT)
                                           : expect_passes;
            logit_off = skipped;
            @(posedge clk);
            skip_prompt_logits <= skip_en[0];
            prompt_len <= plen;
            max_new_tokens <= nnew;
            eos_enable <= eosen;
            eos_token <= eostok;
            start <= 1'b1;
            @(posedge clk);
            start <= 1'b0;
            $fwrite(trace_fd, "prompt %0d:", run_id);
            for (trace_p = 0; trace_p < plen && trace_p < SEQ; trace_p = trace_p + 1)
                $fwrite(trace_fd, " %0d", dut.ctrl.prompt_mem[trace_p]);
            $fwrite(trace_fd, "\n");
            skip_prompt_logits <= ~skip_en[0];
            prompt_len <= 16'd1;
            max_new_tokens <= 16'd1;
            eos_enable <= 1'b0;
            if (disturb) begin
                repeat (40) @(posedge clk);
                start <= 1'b1;
                @(posedge clk);
                start <= 1'b0;
                for (j = 0; j < N_PROMPT; j = j + 1) begin
                    prompt_we <= 1'b1;
                    prompt_addr <= j;
                    prompt_data <= 16'd0;
                    @(posedge clk);
                end
                prompt_we <= 1'b0;
            end
            waited = 0;
            while (got_done == 0) begin
                @(posedge clk);
                waited = waited + 1;
            end
            repeat (4) @(posedge clk);
            if (disturb && waited < 50) begin
                $display("FAIL run %0d: finished before the busy-time disturbance", run_id);
                errors = errors + 1;
            end
            if (got_done != 1) begin
                $display("FAIL run %0d: done pulsed %0d times", run_id, got_done);
                errors = errors + 1;
            end
            if (busy) begin
                $display("FAIL run %0d: busy high after done", run_id);
                errors = errors + 1;
            end
            if (error !== expect_err[0]) begin
                $display("FAIL run %0d: error=%0d expected %0d", run_id, error, expect_err);
                errors = errors + 1;
            end
            if (got_n != expect_n || stream_bad != 0) begin
                $display("FAIL run %0d: %0d tokens streamed, expected %0d", run_id, got_n, expect_n);
                errors = errors + 1;
            end
            if (gen_count !== expect_n) begin
                $display("FAIL run %0d: gen_count=%0d expected %0d", run_id, gen_count, expect_n);
                errors = errors + 1;
            end
            for (j = 0; j < expect_n; j = j + 1) begin
                if (got_idx[j] != j || got_tok[j] != outputs[N_PROMPT - 1 + j]) begin
                    $display("FAIL run %0d: token %0d = %0d (index %0d), expected %0d", run_id, j,
                             got_tok[j], got_idx[j], outputs[N_PROMPT - 1 + j]);
                    errors = errors + 1;
                end
            end
            for (j = 0; j < expect_n; j = j + 1) begin
                out_rd_addr <= j;
                @(posedge clk);
                @(posedge clk);
                $fwrite(trace_fd, "run %0d readback %0d token %0d\n", run_id, j, out_rd_data);
                if (out_rd_data !== outputs[N_PROMPT - 1 + j]) begin
                    $display("FAIL run %0d: output buffer[%0d]=%0d expected %0d", run_id, j, out_rd_data,
                             outputs[N_PROMPT - 1 + j]);
                    errors = errors + 1;
                end
            end
            if (core_starts - starts0 != calls) begin
                $display("FAIL run %0d: the core was started %0d times, expected %0d", run_id, core_starts - starts0, calls);
                errors = errors + 1;
            end
            if (logit_pass != expect_passes - skipped || logit_fill != 0) begin
                $display("FAIL run %0d: %0d logit vectors, expected %0d", run_id, logit_pass, expect_passes - skipped);
                errors = errors + 1;
            end
            errors = errors + logit_errors;
            last_total = total_cycles;
            last_core_cycles = core_cycle_sum - cyc0;
            last_passes = expect_passes;
            if (!expect_err && total_cycles - (core_cycle_sum - cyc0) != 5 * calls + 2) begin
                $display("FAIL run %0d: loop overhead %0d cycles, expected %0d", run_id,
                         total_cycles - (core_cycle_sum - cyc0), 5 * calls + 2);
                errors = errors + 1;
            end
            $display("run %0d: prompt_len=%0d max_new=%0d eos=%0d skip=%0d -> %0d tokens, %0d core starts, total_cycles=%0d core_cycles=%0d error=%0d",
                     run_id, plen, nnew, eosen, skip_en, got_n, core_starts - starts0, total_cycles, core_cycle_sum - cyc0, error);
            $fwrite(trace_fd, "finished %0d error %0d tokens %0d core_starts %0d total_cycles %0d\n",
                    run_id, error, gen_count, core_starts-starts0, total_cycles);
            run_id = run_id + 1;
        end
    endtask

    initial begin
        trace_fd = $fopen({MEM_DIR, "hw_generate_trace.txt"}, "w");
        if (trace_fd == 0)
            $fatal(1, "Cannot open hw_generate_trace.txt");
        trace_step = 0;
        errors = 0;
        watchdog = 0;
        run_id = 0;
        skip_en = 0;
        logit_off = 0;
        got_n = 0;
        got_done = 0;
        stream_bad = 0;
        core_starts = 0;
        core_cycle_sum = 0;
        logit_pass = 0;
        logit_fill = 0;
        logit_errors = 0;
        for (i = 0; i < SEQ + 2; i = i + 1) begin
            got_tok[i] = 0;
            got_idx[i] = 0;
        end
        $readmemh({MEM_DIR, "prompt.mem"}, prompt);
        $readmemh({MEM_DIR, "outputs.mem"}, outputs);
        $readmemh({MEM_DIR, "logits.mem"}, expect_logits);
        $readmemh({MEM_DIR, "logits0.mem"}, expect_logits0);
        if (CHECK_ALL_LOGITS)
            $readmemh({MEM_DIR, "logits_all.mem"}, expect_all);
        if (N_PROMPT > SEQ || N_FORWARD > SEQ || N_GEN < 1)
            $fatal(1, "testbench geometry does not fit SEQ");
        repeat (2) @(posedge clk);
        rst_n <= 1'b1;
        repeat (3) @(posedge clk);
        write_prompt;

        skip_en = 1;
        run_case(N_PROMPT, N_GEN, 0, outputs[N_PROMPT - 1], N_GEN, N_FORWARD, 0, 0);
        skip_en = 0;
        run_case(N_PROMPT, N_GEN, 0, outputs[N_PROMPT - 1], N_GEN, N_FORWARD, 0, 0);
        $display("onchip_loop total_cycles=%0d core_cycles=%0d overhead=%0d passes=%0d",
                 last_total, last_core_cycles, last_total - last_core_cycles, last_passes);
        run_case(N_PROMPT, N_GEN, 0, outputs[N_PROMPT - 1], N_GEN, N_FORWARD, 0, 0);
        run_case(N_PROMPT, 1, 0, outputs[N_PROMPT - 1], 1, N_PROMPT, 0, 0);
        pick = (N_GEN > 2) ? 2 : N_GEN - 1;
        first_hit = pick;
        for (i = N_GEN - 1; i >= 0; i = i - 1)
            if (outputs[N_PROMPT - 1 + i] == outputs[N_PROMPT - 1 + pick])
                first_hit = i;
        run_case(N_PROMPT, N_GEN, 1, outputs[N_PROMPT - 1 + pick], first_hit + 1, N_PROMPT + first_hit, 0, 0);
        run_case(N_PROMPT, N_GEN, 0, outputs[N_PROMPT - 1], N_GEN, N_FORWARD, 0, 1);
        full_core = last_core_cycles;
        skip_en = 1;
        run_case(N_PROMPT, N_GEN, 0, outputs[N_PROMPT - 1], N_GEN, N_FORWARD, 0, 0);
        saved = full_core - last_core_cycles;
        $display("skip_prompt_logits skipped_passes=%0d cycles_saved=%0d per_pass=%0d core_cycles=%0d -> %0d batch=%0d",
                 N_PROMPT - 1, saved, (N_PROMPT > 1) ? saved / (N_PROMPT - 1) : 0, full_core, last_core_cycles, BATCH);
        if (N_PROMPT > 1 ? (saved <= 0 || (BATCH == 1 && saved % (N_PROMPT - 1) != 0)) : saved != 0) begin
            $display("FAIL skip saved %0d core cycles over %0d skipped passes", saved, N_PROMPT - 1);
            errors = errors + 1;
        end
        run_case(N_PROMPT, N_GEN, 0, outputs[N_PROMPT - 1], N_GEN, N_FORWARD, 0, 1);
        run_case(N_PROMPT, 1, 0, outputs[N_PROMPT - 1], 1, N_PROMPT, 0, 0);
        run_case(N_PROMPT, N_GEN, 1, outputs[N_PROMPT - 1 + pick], first_hit + 1, N_PROMPT + first_hit, 0, 0);
        skip_en = 0;
        run_case(N_PROMPT, 0, 0, 0, 0, 0, 1, 0);
        run_case(0, N_GEN, 0, 0, 0, 0, 1, 0);
        run_case(N_PROMPT, SEQ - N_PROMPT + 2, 0, 0, 0, 0, 1, 0);
        @(posedge clk);
        prompt_we <= 1'b1;
        prompt_addr <= 0;
        prompt_data <= VOCAB + 1;
        @(posedge clk);
        prompt_we <= 1'b0;
        run_case(N_PROMPT, N_GEN, 0, outputs[N_PROMPT - 1], 0, 0, 1, 0);
        write_prompt;
        run_case(N_PROMPT, N_GEN, 0, outputs[N_PROMPT - 1], N_GEN, N_FORWARD, 0, 0);

        $fclose(trace_fd);
        trace_fd = 0;
        if (errors == 0)
            $display("PASS transformer_generate runs=%0d forwards=%0d tokens=%0d loop_overhead=%0d cycles over %0d passes",
                     run_id, N_FORWARD, N_GEN, last_total - last_core_cycles, N_FORWARD);
        else
            $fatal(1, "transformer_generate had %0d errors", errors);
        $finish;
    end
endmodule


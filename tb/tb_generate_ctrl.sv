`timescale 1ns/1ps

module tb_generate_ctrl #(
    parameter integer SEQ = 16,
    parameter integer VOCAB = 32,
    parameter integer PROMPT_DEPTH = 16,
    parameter integer BATCH = 1,
    parameter integer RANDOM_RUNS = 300
);
    localparam integer PD_AW = (PROMPT_DEPTH <= 1) ? 1 : $clog2(PROMPT_DEPTH);
    localparam integer SEQ_AW = (SEQ <= 1) ? 1 : $clog2(SEQ);

    reg clk = 0;
    reg rst_n = 0;
    always #5 clk = ~clk;

    reg start = 0;
    reg [15:0] prompt_len = 0, max_new_tokens = 0, eos_token = 0;
    reg eos_enable = 0;
    reg skip_prompt_logits = 0;
    reg prompt_we = 0;
    reg [PD_AW-1:0] prompt_addr = 0;
    reg [15:0] prompt_data = 0;
    reg [SEQ_AW-1:0] out_rd_addr = 0;
    wire busy, done, error, gen_valid;
    wire [15:0] gen_index, gen_token, gen_count, out_rd_data;
    wire [31:0] total_cycles;

    wire core_rst_n, core_start, core_skip_head;
    wire [BATCH*16-1:0] core_token_id;
    wire [7:0] core_batch_n;
    wire core_busy;
    wire core_done;
    wire [15:0] core_next_token;

    generate_ctrl #(.SEQ(SEQ), .VOCAB(VOCAB), .PROMPT_DEPTH(PROMPT_DEPTH), .BATCH(BATCH)) dut (
        .clk(clk), .rst_n(rst_n),
        .start(start), .prompt_len(prompt_len), .max_new_tokens(max_new_tokens),
        .eos_enable(eos_enable), .eos_token(eos_token),
        .skip_prompt_logits(skip_prompt_logits),
        .prompt_we(prompt_we), .prompt_addr(prompt_addr), .prompt_data(prompt_data),
        .busy(busy), .done(done), .error(error),
        .gen_valid(gen_valid), .gen_index(gen_index), .gen_token(gen_token),
        .gen_count(gen_count), .out_rd_addr(out_rd_addr), .out_rd_data(out_rd_data),
        .total_cycles(total_cycles),
        .core_rst_n(core_rst_n), .core_start(core_start), .core_token_id(core_token_id),
        .core_batch_n(core_batch_n), .core_skip_head(core_skip_head),
        .core_busy(core_busy), .core_done(core_done), .core_next_token(core_next_token)
    );

    integer errors = 0;
    integer latency = 3;
    integer m_state = 0;
    integer m_cnt = 0;
    integer hold_len = 1;
    integer m_hold = 0;
    integer m_pos = 0;
    integer m_call = 0;
    integer m_total = 0;
    integer m_n = 1;
    integer m_tok = 0;
    reg core_done_r = 0;
    reg [15:0] core_next_r = 0;
    integer rst_low = 0;
    assign core_busy = (m_state != 0);
    assign core_done = core_done_r;
    assign core_next_token = core_next_r;

    integer skip_en = 0;
    integer m_skip = 0;
    integer exp_call_n [0:SEQ+1];
    integer exp_call_skip [0:SEQ+1];
    integer exp_call_tok [0:(SEQ+2)*BATCH-1];
    integer exp_calls = 0;
    integer exp_passes = 0;
    integer ck;

    function integer model_next;
        input integer token;
        input integer position;
        begin
            model_next = (token * 7 + position * 3 + 1) % VOCAB;
        end
    endfunction

    always @(posedge clk) begin
        if (!core_rst_n)
            rst_low = rst_low + 1;
        else begin
            if (rst_low == 1) begin
                $display("FAIL core reset lasted a single cycle (t=%0t)", $time);
                errors = errors + 1;
            end
            rst_low = 0;
        end
        if (!core_rst_n) begin
            m_state <= 0;
            m_cnt <= 0;
            m_pos <= 0;
            m_call <= 0;
            core_done_r <= 1'b0;
        end else begin
            core_done_r <= 1'b0;
            if (core_start && m_state != 0) begin
                $display("FAIL core_start while the core is busy (t=%0t)", $time);
                errors = errors + 1;
            end
            case (m_state)
                0: if (core_start) begin
                    if (m_call >= exp_calls) begin
                        $display("FAIL extra core start %0d (expected %0d) (t=%0t)", m_call, exp_calls, $time);
                        errors = errors + 1;
                    end else begin
                        if (core_batch_n !== exp_call_n[m_call]) begin
                            $display("FAIL start %0d carries %0d tokens, expected %0d", m_call, core_batch_n, exp_call_n[m_call]);
                            errors = errors + 1;
                        end
                        for (ck = 0; ck < BATCH; ck = ck + 1)
                            if (ck < exp_call_n[m_call] && core_token_id[ck*16 +: 16] !== exp_call_tok[m_call*BATCH + ck]) begin
                                $display("FAIL start %0d token %0d is %0d, expected %0d", m_call, ck,
                                         core_token_id[ck*16 +: 16], exp_call_tok[m_call*BATCH + ck]);
                                errors = errors + 1;
                            end
                        if (core_skip_head !== exp_call_skip[m_call][0]) begin
                            $display("FAIL start %0d skip_head=%0d, expected %0d", m_call, core_skip_head, exp_call_skip[m_call]);
                            errors = errors + 1;
                        end
                    end
                    if (core_batch_n < 1 || core_batch_n > BATCH) begin
                        $display("FAIL core_batch_n=%0d outside 1..%0d", core_batch_n, BATCH);
                        errors = errors + 1;
                    end
                    m_n <= core_batch_n;
                    m_tok <= core_token_id[((core_batch_n >= 1 && core_batch_n <= BATCH) ? core_batch_n - 1 : 0)*16 +: 16];
                    m_skip <= core_skip_head;
                    m_cnt <= latency;
                    m_state <= 1;
                end
                1: begin
                    if (m_cnt <= 1) begin
                        core_done_r <= 1'b1;
                        core_next_r <= m_skip ? 16'hFFFF : model_next(m_tok, m_pos + m_n - 1);
                        m_pos <= m_pos + m_n;
                        m_call <= m_call + 1;
                        m_total <= m_total + 1;
                        m_hold <= hold_len;
                        m_state <= 2;
                    end else begin
                        m_cnt <= m_cnt - 1;
                    end
                end
                2: begin
                    if (m_hold <= 1)
                        m_state <= 0;
                    else
                        m_hold <= m_hold - 1;
                end
                default: m_state <= 0;
            endcase
        end
    end

    integer got_n;
    integer got_tok [0:SEQ+1];
    integer got_idx [0:SEQ+1];
    integer got_done;
    integer stream_extra;
    always @(posedge clk) begin
        if (gen_valid) begin
            if (got_n <= SEQ) begin
                got_tok[got_n] = gen_token;
                got_idx[got_n] = gen_index;
            end else begin
                stream_extra = stream_extra + 1;
            end
            got_n = got_n + 1;
        end
        if (done)
            got_done = got_done + 1;
    end

    integer ptok [0:PROMPT_DEPTH-1];
    integer exp_tok [0:SEQ+1];
    integer exp_n, exp_err, exp_accept;
    integer rnd = 32'h1234abcd;
    integer i, j, run_id, plen_i, nnew_i;
    integer seen_total;
    integer prev_total;

    function integer next_rand;
        input integer limit;
        begin
            rnd = rnd * 1103515245 + 12345;
            next_rand = (rnd >>> 8) & 32'h7fffff;
            next_rand = next_rand % limit;
        end
    endfunction

    task write_prompt;
        input integer count;
        integer k;
        begin
            for (k = 0; k < count && k < PROMPT_DEPTH; k = k + 1) begin
                @(posedge clk);
                prompt_we <= 1'b1;
                prompt_addr <= k;
                prompt_data <= ptok[k];
            end
            @(posedge clk);
            prompt_we <= 1'b0;
        end
    endtask

    task check_prompt_slot;
        input integer k;
        begin
            if (dut.prompt_mem[k] !== ptok[k]) begin
                $display("FAIL run %0d: prompt_mem[%0d]=%0d changed while busy, host value %0d",
                         run_id, k, dut.prompt_mem[k], ptok[k]);
                errors = errors + 1;
            end
        end
    endtask

    task compute_expected;
        input integer plen;
        input integer nnew;
        input integer eosen;
        input integer eostok;
        integer skipen;
        integer pass, feed, out, last, stop, call, n, kk, bad, left;
        begin
            skipen = skip_en;
            exp_err = 0;
            exp_n = 0;
            exp_passes = 0;
            exp_calls = 0;
            exp_accept = 1;
            if (plen == 0 || nnew == 0 || plen > PROMPT_DEPTH || plen + nnew - 1 > SEQ) begin
                exp_err = 1;
                exp_accept = 0;
            end else begin
                pass = 0;
                call = 0;
                last = 0;
                stop = 0;
                while (!stop) begin
                    left = plen - pass;
                    n = (BATCH > 1 && skipen && pass < plen) ? ((left < BATCH) ? left : BATCH) : 1;
                    bad = 0;
                    for (kk = 0; kk < n; kk = kk + 1) begin
                        feed = (pass + kk < plen) ? ptok[pass + kk] : last;
                        exp_call_tok[call*BATCH + kk] = feed;
                        if (feed >= VOCAB) bad = 1;
                    end
                    if (bad) begin
                        exp_err = 1;
                        stop = 1;
                    end else begin
                        exp_call_n[call] = n;
                        exp_call_skip[call] = (skipen && pass + n < plen) ? 1 : 0;
                        out = model_next(exp_call_tok[call*BATCH + n - 1], pass + n - 1);
                        exp_calls = call + 1;
                        exp_passes = pass + n;
                        if (pass + n >= plen) begin
                            exp_tok[exp_n] = out;
                            exp_n = exp_n + 1;
                            last = out;
                            if (exp_n >= nnew || (eosen && out == eostok))
                                stop = 1;
                        end
                        pass = pass + n;
                        call = call + 1;
                    end
                end
            end
        end
    endtask

    task run_case;
        input integer plen;
        input integer nnew;
        input integer eosen;
        input integer eostok;
        input integer lat;
        input integer disturb;
        integer waited;
        integer c0;
        integer do_disturb;
        begin
            if (disturb)
                write_prompt(PROMPT_DEPTH);
            latency = lat;
            compute_expected(plen, nnew, eosen, eostok);
            prev_total = m_total;
            got_n = 0;
            stream_extra = 0;
            got_done = 0;
            @(posedge clk);
            prompt_len <= plen;
            max_new_tokens <= nnew;
            eos_enable <= eosen;
            eos_token <= eostok;
            skip_prompt_logits <= skip_en[0];
            start <= 1'b1;
            @(posedge clk);
            start <= 1'b0;
            skip_prompt_logits <= ~skip_en[0];
            prompt_len <= 16'd7;
            max_new_tokens <= 16'd9;
            eos_enable <= ~eosen;
            eos_token <= 16'd3;
            do_disturb = disturb && exp_accept && (exp_calls * (lat + 3) > PROMPT_DEPTH + 10);
            if (do_disturb) begin
                repeat (4) @(posedge clk);
                start <= 1'b1;
                prompt_len <= 16'd1;
                max_new_tokens <= 16'd1;
                @(posedge clk);
                start <= 1'b0;
                for (c0 = 0; c0 < PROMPT_DEPTH; c0 = c0 + 1) begin
                    prompt_we <= 1'b1;
                    prompt_addr <= c0;
                    prompt_data <= 16'd1;
                    @(posedge clk);
                end
                prompt_we <= 1'b0;
            end
            waited = 0;
            while (got_done == 0 && waited < 20000) begin
                @(posedge clk);
                waited = waited + 1;
            end
            repeat (3) @(posedge clk);
            if (got_done != 1) begin
                $display("FAIL run %0d: done pulsed %0d times", run_id, got_done);
                errors = errors + 1;
            end
            if (busy) begin
                $display("FAIL run %0d: busy still high after done", run_id);
                errors = errors + 1;
            end
            if (error !== exp_err[0]) begin
                $display("FAIL run %0d: error=%0d expected %0d (plen=%0d new=%0d)", run_id, error, exp_err, plen, nnew);
                errors = errors + 1;
            end
            if (got_n != exp_n || stream_extra != 0) begin
                $display("FAIL run %0d: %0d tokens streamed, expected %0d", run_id, got_n, exp_n);
                errors = errors + 1;
            end
            if (gen_count !== exp_n) begin
                $display("FAIL run %0d: gen_count=%0d expected %0d", run_id, gen_count, exp_n);
                errors = errors + 1;
            end
            for (j = 0; j < exp_n && j <= SEQ; j = j + 1) begin
                if (got_tok[j] != exp_tok[j] || got_idx[j] != j) begin
                    $display("FAIL run %0d: streamed token %0d = %0d (index %0d), expected %0d",
                             run_id, j, got_tok[j], got_idx[j], exp_tok[j]);
                    errors = errors + 1;
                end
            end
            for (j = 0; j < exp_n; j = j + 1) begin
                out_rd_addr <= j;
                @(posedge clk);
                @(posedge clk);
                if (out_rd_data !== exp_tok[j]) begin
                    $display("FAIL run %0d: out_mem[%0d]=%0d expected %0d", run_id, j, out_rd_data, exp_tok[j]);
                    errors = errors + 1;
                end
            end
            if (m_total - prev_total != exp_calls) begin
                $display("FAIL run %0d: core started %0d times, expected %0d", run_id, m_total - prev_total, exp_calls);
                errors = errors + 1;
            end
            if (exp_accept && total_cycles < exp_calls * (lat + 1)) begin
                $display("FAIL run %0d: total_cycles=%0d too small for %0d core starts", run_id, total_cycles, exp_calls);
                errors = errors + 1;
            end
            if (!exp_accept && total_cycles != 0) begin
                $display("FAIL run %0d: rejected request has total_cycles=%0d", run_id, total_cycles);
                errors = errors + 1;
            end
            run_id = run_id + 1;
            if (do_disturb) begin
                for (j = 0; j < PROMPT_DEPTH; j = j + 1)
                    check_prompt_slot(j);
            end
        end
    endtask

    task fill_prompt;
        input integer count;
        integer k;
        begin
            for (k = 0; k < PROMPT_DEPTH; k = k + 1)
                ptok[k] = next_rand(VOCAB);
            write_prompt(count);
        end
    endtask

    integer plist [0:6];
    integer bi, bl, bn;
    integer eos_pick;
    integer first_hit;
    integer r_plen, r_new, r_eosen, r_eos, r_bad;

    initial begin
        got_n = 0;
        got_done = 0;
        stream_extra = 0;
        run_id = 0;
        exp_passes = 0;
        exp_calls = 0;
        for (i = 0; i < (SEQ + 2) * BATCH; i = i + 1)
            exp_call_tok[i] = 0;
        for (i = 0; i < SEQ + 2; i = i + 1) begin
            exp_call_n[i] = 1;
            exp_call_skip[i] = 0;
            exp_tok[i] = 0;
            got_tok[i] = 0;
            got_idx[i] = 0;
        end
        for (i = 0; i < PROMPT_DEPTH; i = i + 1)
            ptok[i] = 0;
        repeat (3) @(posedge clk);
        rst_n <= 1'b1;
        repeat (3) @(posedge clk);

        plen_i = (PROMPT_DEPTH >= 3) ? 3 : PROMPT_DEPTH;
        nnew_i = (SEQ >= plen_i + 4) ? 5 : (SEQ - plen_i + 1);
        fill_prompt(plen_i);
        run_case(plen_i, nnew_i, 0, 0, 3, 0);
        run_case(plen_i, nnew_i, 0, 0, 3, 0);
        run_case(plen_i, nnew_i, 0, 0, 1, 1);
        run_case(1, 1, 0, 0, 2, 0);
        hold_len = 5;
        run_case(plen_i, nnew_i, 0, 0, 2, 0);
        hold_len = 1;
        skip_en = 1;
        run_case(plen_i, nnew_i, 0, 0, 3, 0);
        run_case(1, 1, 0, 0, 2, 0);
        run_case(1, SEQ, 0, 0, 2, 0);
        run_case(plen_i, nnew_i, 0, 0, 1, 1);
        if (BATCH > 1) begin
            plist[0] = 1; plist[1] = 2; plist[2] = BATCH - 1; plist[3] = BATCH;
            plist[4] = BATCH + 1; plist[5] = 2 * BATCH; plist[6] = 2 * BATCH + 1;
            for (bi = 0; bi < 7; bi = bi + 1) begin
                bl = plist[bi];
                if (bl >= 1 && bl <= PROMPT_DEPTH && bl <= SEQ) begin
                    bn = (SEQ - bl + 1 < 3) ? SEQ - bl + 1 : 3;
                    fill_prompt(bl);
                    run_case(bl, bn, 0, 0, 2, 0);
                    run_case(bl, bn, 1, 1, 2, 0);
                end
            end
            if (PROMPT_DEPTH >= 2 * BATCH + 1 && SEQ >= 2 * BATCH + 2) begin
                fill_prompt(2 * BATCH + 1);
                ptok[BATCH - 1] = VOCAB;
                write_prompt(2 * BATCH + 1);
                run_case(2 * BATCH + 1, 2, 0, 0, 2, 0);
                ptok[BATCH - 1] = 1;
                ptok[BATCH] = VOCAB + 3;
                write_prompt(2 * BATCH + 1);
                run_case(2 * BATCH + 1, 2, 0, 0, 2, 0);
                ptok[BATCH] = 1;
                write_prompt(2 * BATCH + 1);
                run_case(2 * BATCH + 1, 2, 0, 0, 2, 0);
            end
        end
        skip_en = 0;
        fill_prompt(PROMPT_DEPTH);
        if (PROMPT_DEPTH <= SEQ)
            run_case(PROMPT_DEPTH, SEQ - PROMPT_DEPTH + 1, 0, 0, 2, 0);
        run_case(1, SEQ, 0, 0, 4, 0);
        if (SEQ >= 4) begin
            fill_prompt(1);
            compute_expected(1, SEQ, 0, 0);
            eos_pick = exp_tok[(exp_n > 2) ? 2 : exp_n - 1];
            run_case(1, SEQ, 1, eos_pick, 2, 0);
            run_case(1, SEQ, 0, eos_pick, 2, 0);
        end
        run_case(0, 3, 0, 0, 2, 0);
        run_case(2, 0, 0, 0, 2, 0);
        run_case(PROMPT_DEPTH + 1, 1, 0, 0, 2, 0);
        run_case(SEQ, 2, 0, 0, 2, 0);
        if (PROMPT_DEPTH >= 3 && SEQ >= 4) begin
            fill_prompt(3);
            ptok[2] = VOCAB + 5;
            write_prompt(3);
            run_case(3, 2, 0, 0, 2, 0);
            ptok[2] = VOCAB;
            write_prompt(3);
            run_case(3, 2, 0, 0, 2, 0);
            ptok[2] = VOCAB - 1;
            write_prompt(3);
            run_case(3, 2, 0, 0, 2, 0);
            ptok[2] = 1;
            write_prompt(3);
            run_case(3, 2, 0, 0, 2, 0);
        end
        fill_prompt(plen_i);
        latency = 6;
        compute_expected(plen_i, nnew_i, 0, 0);
        @(posedge clk);
        prompt_len <= plen_i;
        max_new_tokens <= nnew_i;
        eos_enable <= 1'b0;
        skip_prompt_logits <= 1'b0;
        start <= 1'b1;
        @(posedge clk);
        start <= 1'b0;
        repeat (20) @(posedge clk);
        rst_n <= 1'b0;
        repeat (3) @(posedge clk);
        rst_n <= 1'b1;
        repeat (3) @(posedge clk);
        if (busy || error) begin
            $display("FAIL: controller not idle after a mid-run reset");
            errors = errors + 1;
        end
        run_case(plen_i, nnew_i, 0, 0, 2, 0);

        for (i = 0; i < RANDOM_RUNS; i = i + 1) begin
            r_plen = 1 + next_rand(PROMPT_DEPTH);
            r_new = 1 + next_rand(SEQ);
            r_bad = next_rand(10);
            if (r_bad == 0)
                r_plen = PROMPT_DEPTH + 1;
            if (r_bad >= 1 && r_bad <= 3 && r_plen + r_new - 1 > SEQ)
                r_new = SEQ - r_plen + 1;
            r_eosen = next_rand(3) == 0;
            r_eos = next_rand(VOCAB);
            hold_len = 1 + next_rand(5);
            skip_en = next_rand(2);
            fill_prompt(r_plen);
            if (r_bad == 9)
                ptok[next_rand(PROMPT_DEPTH)] = VOCAB + next_rand(5);
            write_prompt(PROMPT_DEPTH);
            run_case(r_plen, r_new, r_eosen, r_eos, 1 + next_rand(6), next_rand(4) == 0);
        end

        if (errors == 0)
            $display("PASS generate_ctrl: SEQ=%0d VOCAB=%0d PROMPT_DEPTH=%0d runs=%0d", SEQ, VOCAB, PROMPT_DEPTH, run_id);
        else
            $fatal(1, "generate_ctrl had %0d errors", errors);
        $finish;
    end

    initial begin
        #200000000;
        $fatal(1, "generate_ctrl testbench timed out");
    end
endmodule


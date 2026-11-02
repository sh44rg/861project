`timescale 1ns/1ps

// matvec_stream with ROWS row slots against the single-row engine on random data.
//
// Both engines get the same random INT8 matrices, inputs and requantisation
// coefficients (through EXTERNAL_X, as transformer_top uses them). The reference
// (ROWS = 1) reads the standard layout, the engine under test (ROWS = R) the banked
// layout pack_transformer.py --rows writes: bank s*LANES + l, word g*chunks + c holds
// weight[g*R + s][c*LANES + l]. Two matrices per run, at different base addresses.
// With TOKENS > 1 the engine under test applies the same weights to TOKENS input vectors at
// once (prompt batching) and the reference is run once per token.
// Checked: every output row, the group index and out_vec/out_data bookkeeping, and the
// busy time (OUT_DIM * chunks cycles per reference run, OUT_DIM / R * chunks for R rows and
// any number of tokens).
module tb_matvec_rows #(
    parameter integer LANES = 4,
    parameter integer ROWS = 4,
    parameter integer IN_DIM = 13,
    parameter integer OUT_DIM = 12,
    parameter integer TOKENS = 1,
    parameter integer RUNS = 40
);
    localparam integer CHUNKS = (IN_DIM + LANES - 1) / LANES;
    localparam integer GROUPS = OUT_DIM / ROWS;
    localparam integer MATRIX_WORDS = OUT_DIM * CHUNKS;          // reference words per matrix
    localparam integer REF_DEPTH = 2 * MATRIX_WORDS;
    localparam integer ROW_DEPTH = 2 * GROUPS * CHUNKS;          // words per banked bank
    localparam integer AW = 16;

    reg clk = 0;
    reg rst_n = 0;
    always #5 clk = ~clk;

    // ---------------------------------------------------------------- data
    integer rnd = 32'h0badc0de;
    function integer rand_below;
        input integer limit;
        begin
            rnd = rnd * 1103515245 + 12345;
            rand_below = ((rnd >>> 8) & 32'h7fffff) % limit;
        end
    endfunction

    reg signed [7:0] weights [0:2*OUT_DIM*IN_DIM-1];             // matrix m, row r, col c
    reg signed [7:0] xvec [0:TOKENS*IN_DIM-1];                   // token t, element c
    reg signed [31:0] mult_mem [0:2*OUT_DIM-1];
    reg [7:0] shift_mem [0:2*OUT_DIM-1];
    reg signed [7:0] ref_bank [0:LANES*REF_DEPTH-1];
    reg signed [7:0] row_bank [0:LANES*ROWS*ROW_DEPTH-1];
    reg signed [7:0] ref_out [0:TOKENS*OUT_DIM-1];
    reg signed [7:0] dut_out [0:TOKENS*OUT_DIM-1];
    integer ref_tok = 0;                                         // token the reference is running

    // ---------------------------------------------------------------- reference engine (ROWS = 1)
    reg ref_start = 0;
    wire ref_busy, ref_done, ref_valid;
    wire [15:0] ref_index;
    wire signed [7:0] ref_data;
    wire [7:0] ref_vec;
    wire [LANES*16-1:0] ref_xidx;
    wire [LANES*8-1:0] ref_xdata;
    wire [LANES*AW-1:0] ref_waddr;
    wire [LANES*8-1:0] ref_wdata;
    wire [15:0] ref_caddr;
    reg [AW-1:0] cfg_base_w = 0;
    reg [15:0] cfg_base_c = 0;
    reg [AW-1:0] cfg_base_w_row = 0;

    // ---------------------------------------------------------------- engine under test (ROWS = R)
    reg dut_start = 0;
    wire dut_busy, dut_done, dut_valid;
    wire [15:0] dut_index;
    wire signed [7:0] dut_data;
    wire [TOKENS*ROWS*8-1:0] dut_vec;
    wire [LANES*16-1:0] dut_xidx;
    wire [TOKENS*LANES*8-1:0] dut_xdata;
    wire [LANES*ROWS*AW-1:0] dut_waddr;
    wire [LANES*ROWS*8-1:0] dut_wdata;
    wire [ROWS*16-1:0] dut_caddr;
    wire [ROWS*32-1:0] dut_cmult;
    wire [ROWS*8-1:0] dut_cshift;

    genvar gi;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : feeds
            assign ref_xdata[gi*8 +: 8] = (ref_xidx[gi*16 +: 16] < IN_DIM) ? xvec[ref_tok * IN_DIM + ref_xidx[gi*16 +: 16]] : 8'sd0;
            assign ref_wdata[gi*8 +: 8] = ref_bank[gi*REF_DEPTH + ref_waddr[gi*AW +: AW]];
        end
        for (gi = 0; gi < TOKENS * LANES; gi = gi + 1) begin : tok_feeds
            assign dut_xdata[gi*8 +: 8] = (dut_xidx[(gi % LANES)*16 +: 16] < IN_DIM)
                ? xvec[(gi / LANES) * IN_DIM + dut_xidx[(gi % LANES)*16 +: 16]] : 8'sd0;
        end
        for (gi = 0; gi < LANES * ROWS; gi = gi + 1) begin : banks
            assign dut_wdata[gi*8 +: 8] = row_bank[gi*ROW_DEPTH + dut_waddr[gi*AW +: AW]];
        end
        for (gi = 0; gi < ROWS; gi = gi + 1) begin : coeffs
            assign dut_cmult[gi*32 +: 32] = mult_mem[dut_caddr[gi*16 +: 16]];
            assign dut_cshift[gi*8 +: 8] = shift_mem[dut_caddr[gi*16 +: 16]];
        end
    endgenerate

    matvec_stream #(.MAX_IN(IN_DIM), .MAX_OUT(OUT_DIM), .LANES(LANES), .WEIGHT_AW(AW),
                    .EXTERNAL_X(1), .ROWS(1)) ref_engine (
        .clk(clk), .rst_n(rst_n), .start(ref_start),
        .cfg_in_dim(16'(IN_DIM)), .cfg_out_dim(16'(OUT_DIM)),
        .base_w(cfg_base_w), .base_coeff(cfg_base_c),
        .x_we(1'b0), .x_addr({$clog2(IN_DIM+1){1'b0}}), .x_data(8'sd0),
        .x_rd_idx(ref_xidx), .x_rd_data(ref_xdata),
        .w_addr(ref_waddr), .w_data(ref_wdata),
        .coeff_addr(ref_caddr),
        .coeff_mult(mult_mem[ref_caddr]), .coeff_shift(shift_mem[ref_caddr]),
        .busy(ref_busy), .done(ref_done),
        .out_valid(ref_valid), .out_index(ref_index), .out_data(ref_data), .out_vec(ref_vec)
    );

    matvec_stream #(.MAX_IN(IN_DIM), .MAX_OUT(OUT_DIM), .LANES(LANES), .WEIGHT_AW(AW),
                    .EXTERNAL_X(1), .ROWS(ROWS), .TOKENS(TOKENS)) dut (
        .clk(clk), .rst_n(rst_n), .start(dut_start),
        .cfg_in_dim(16'(IN_DIM)), .cfg_out_dim(16'(OUT_DIM)),
        .base_w(cfg_base_w_row), .base_coeff(cfg_base_c),
        .x_we(1'b0), .x_addr({$clog2(IN_DIM+1){1'b0}}), .x_data(8'sd0),
        .x_rd_idx(dut_xidx), .x_rd_data(dut_xdata),
        .w_addr(dut_waddr), .w_data(dut_wdata),
        .coeff_addr(dut_caddr), .coeff_mult(dut_cmult), .coeff_shift(dut_cshift),
        .busy(dut_busy), .done(dut_done),
        .out_valid(dut_valid), .out_index(dut_index), .out_data(dut_data), .out_vec(dut_vec)
    );

    // ---------------------------------------------------------------- collect outputs and cycles
    integer errors = 0;
    integer ref_rows_seen, dut_rows_seen, ref_busy_cycles, dut_busy_cycles;
    integer dut_groups_seen;
    integer k, tk;

    always @(posedge clk) begin
        if (ref_busy) ref_busy_cycles = ref_busy_cycles + 1;
        if (dut_busy) dut_busy_cycles = dut_busy_cycles + 1;
        if (ref_valid) begin
            ref_out[ref_tok * OUT_DIM + ref_index] = ref_data;
            ref_rows_seen = ref_rows_seen + 1;
        end
        if (dut_valid) begin
            if (dut_index != dut_groups_seen * ROWS) begin
                $display("FAIL group %0d reported out_index %0d", dut_groups_seen, dut_index);
                errors = errors + 1;
            end
            if (dut_data !== dut_vec[7:0]) begin
                $display("FAIL out_data != out_vec[7:0] in group %0d", dut_groups_seen);
                errors = errors + 1;
            end
            for (tk = 0; tk < TOKENS; tk = tk + 1)
                for (k = 0; k < ROWS; k = k + 1)
                    dut_out[tk * OUT_DIM + dut_index + k] = dut_vec[(tk*ROWS + k)*8 +: 8];
            dut_groups_seen = dut_groups_seen + 1;
            dut_rows_seen = dut_rows_seen + ROWS;
        end
    end

    // ---------------------------------------------------------------- test
    integer run, m, r, c, l, s, g, w_i;
    reg signed [7:0] wv;
    reg [31:0] mval;

    reg ref_done_seen = 0, dut_done_seen = 0;
    always @(posedge clk) begin
        if (ref_done) ref_done_seen <= 1;
        if (dut_done) dut_done_seen <= 1;
    end

    task load_banks;
        input integer mat;                                   // 0 or 1: which half of the banks
        begin
            for (r = 0; r < OUT_DIM; r = r + 1)
                for (c = 0; c < CHUNKS; c = c + 1)
                    for (l = 0; l < LANES; l = l + 1) begin
                        wv = (c * LANES + l < IN_DIM) ? weights[(mat * OUT_DIM + r) * IN_DIM + c * LANES + l] : 8'sd0;
                        ref_bank[l * REF_DEPTH + mat * MATRIX_WORDS + r * CHUNKS + c] = wv;
                        s = r % ROWS;
                        g = r / ROWS;
                        row_bank[(s * LANES + l) * ROW_DEPTH + mat * GROUPS * CHUNKS + g * CHUNKS + c] = wv;
                    end
        end
    endtask

    task run_both;
        input integer mat;
        integer t;
        begin
            cfg_base_w <= mat * MATRIX_WORDS;
            cfg_base_w_row <= mat * GROUPS * CHUNKS;
            cfg_base_c <= mat * OUT_DIM;
            ref_rows_seen = 0;
            dut_rows_seen = 0;
            dut_groups_seen = 0;
            ref_busy_cycles = 0;
            dut_busy_cycles = 0;
            ref_done_seen = 0;
            dut_done_seen = 0;
            // engine under test: all tokens in one run
            @(posedge clk);
            dut_start <= 1;
            @(posedge clk);
            dut_start <= 0;
            t = 0;
            while (!dut_done_seen && t < 20000) begin
                @(posedge clk);
                t = t + 1;
            end
            // reference: one run per token
            for (tk = 0; tk < TOKENS; tk = tk + 1) begin
                ref_tok = tk;
                ref_done_seen = 0;
                @(posedge clk);
                ref_start <= 1;
                @(posedge clk);
                ref_start <= 0;
                t = 0;
                while (!ref_done_seen && t < 20000) begin
                    @(posedge clk);
                    t = t + 1;
                end
                if (!ref_done_seen) begin
                    $display("FAIL reference timeout");
                    errors = errors + 1;
                end
            end
            repeat (2) @(posedge clk);
            if (!dut_done_seen) begin
                $display("FAIL timeout (dut done %0d)", dut_done_seen);
                errors = errors + 1;
            end
            if (ref_rows_seen != TOKENS * OUT_DIM || dut_rows_seen != OUT_DIM) begin
                $display("FAIL rows seen: reference %0d, engine %0d, expected %0d / %0d", ref_rows_seen, dut_rows_seen,
                         TOKENS * OUT_DIM, OUT_DIM);
                errors = errors + 1;
            end
            if (ref_busy_cycles != TOKENS * OUT_DIM * CHUNKS || dut_busy_cycles != GROUPS * CHUNKS) begin
                $display("FAIL busy cycles: reference %0d (expect %0d), engine %0d (expect %0d)",
                         ref_busy_cycles, TOKENS * OUT_DIM * CHUNKS, dut_busy_cycles, GROUPS * CHUNKS);
                errors = errors + 1;
            end
            for (tk = 0; tk < TOKENS; tk = tk + 1)
                for (r = 0; r < OUT_DIM; r = r + 1)
                    if (ref_out[tk * OUT_DIM + r] !== dut_out[tk * OUT_DIM + r]) begin
                        $display("FAIL run %0d matrix %0d token %0d row %0d: reference %0d, engine %0d", run, mat, tk, r,
                                 ref_out[tk * OUT_DIM + r], dut_out[tk * OUT_DIM + r]);
                        errors = errors + 1;
                    end
        end
    endtask

    initial begin
        if (OUT_DIM % ROWS != 0 || ROWS < 1)
            $fatal(1, "OUT_DIM must be a multiple of ROWS");
        repeat (3) @(posedge clk);
        rst_n <= 1;
        repeat (2) @(posedge clk);
        for (run = 0; run < RUNS; run = run + 1) begin
            for (m = 0; m < 2 * OUT_DIM * IN_DIM; m = m + 1)
                weights[m] = (run % 5 == 4) ? ((m % 2) ? 8'sd127 : -8'sd128) : (rand_below(256) - 128);
            for (m = 0; m < TOKENS * IN_DIM; m = m + 1)
                xvec[m] = (run % 5 == 4) ? -8'sd128 : (rand_below(256) - 128);
            for (m = 0; m < 2 * OUT_DIM; m = m + 1) begin
                mult_mem[m] = 1 + rand_below(1 << 14);
                shift_mem[m] = 8 + rand_below(14);
            end
            load_banks(0);
            load_banks(1);
            run_both(0);
            run_both(1);
        end
        if (errors == 0)
            $display("PASS matvec_rows: LANES=%0d ROWS=%0d TOKENS=%0d IN=%0d OUT=%0d runs=%0d (busy %0d vs %0d cycles per matrix)",
                     LANES, ROWS, TOKENS, IN_DIM, OUT_DIM, RUNS, GROUPS * CHUNKS, TOKENS * OUT_DIM * CHUNKS);
        else
            $fatal(1, "matvec_rows had %0d errors", errors);
        $finish;
    end
endmodule

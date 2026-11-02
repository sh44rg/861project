`timescale 1ns/1ps

// transformer_top plus an on-chip generation loop (generate_ctrl). With BATCH > 1 and
// skip_prompt_logits the prompt is carried through the core in chunks of up to BATCH tokens.
//
// The host writes the prompt token ids into the prompt buffer, programs
// prompt_len / max_new_tokens (and optionally an end-of-sequence token), pulses
// start once, and reads the generated token ids from the gen_* stream or the
// output buffer after done. It no longer takes part in the per-token loop.
// See rtl/generate_ctrl.sv for the exact protocol. The parameters of
// transformer_top are passed through unchanged; PROMPT_DEPTH defaults to SEQ.
module transformer_generate_top #(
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
    parameter integer PROMPT_DEPTH = SEQ,
    parameter W_PREFIX = "build/demo/top/w.lane",
    parameter MULT_FILE = "build/demo/top/multiplier.mem",
    parameter SHIFT_FILE = "build/demo/top/shift.mem",
    parameter EMBED_FILE = "build/demo/top/embedding.mem",
    parameter ROPE_COS_FILE = "build/demo/top/rope_cos.mem",
    parameter ROPE_SIN_FILE = "build/demo/top/rope_sin.mem",
    parameter SILU_FILE = "build/demo/top/silu.mem",
    parameter EXP_FILE = "build/vectors/attention_exp.mem"
) (
    input  wire                           clk,
    input  wire                           rst_n,

    // run control
    input  wire                           start,
    input  wire [15:0]                    prompt_len,
    input  wire [15:0]                    max_new_tokens,
    input  wire                           eos_enable,
    input  wire [15:0]                    eos_token,
    // 1: prompt passes except the last skip the final norm / classifier / argmax
    // (no logits for them, see generate_ctrl.sv)
    input  wire                           skip_prompt_logits,
    output wire                           busy,
    output wire                           done,
    output wire                           error,

    // prompt buffer (writes are ignored while busy)
    input  wire                           prompt_we,
    input  wire [((PROMPT_DEPTH <= 1) ? 1 : $clog2(PROMPT_DEPTH))-1:0] prompt_addr,
    input  wire [15:0]                    prompt_data,

    // generated tokens: stream and buffer
    output wire                           gen_valid,
    output wire [15:0]                    gen_index,
    output wire [15:0]                    gen_token,
    output wire [15:0]                    gen_count,
    input  wire [((SEQ <= 1) ? 1 : $clog2(SEQ))-1:0] out_rd_addr,
    output wire [15:0]                    out_rd_data,
    output wire [31:0]                    total_cycles,

    // INT8 logits of every pass (verification / debug; may be left unconnected). Each valid
    // cycle carries ROWS logits: logit_vec[k*8 +: 8] is logit logit_index + k; logit_data is
    // logit_vec[7:0] (the only one when ROWS = 1).
    output wire                           logit_valid,
    output wire [15:0]                    logit_index,
    output wire signed [7:0]              logit_data,
    output wire [ROWS*8-1:0]              logit_vec
);
    wire        core_rst_n, core_start, core_skip_head, core_busy, core_done;
    wire [BATCH*16-1:0] core_token_id;
    wire [7:0]  core_batch_n;
    wire [15:0] core_next_token;

    generate_ctrl #(.SEQ(SEQ), .VOCAB(VOCAB), .PROMPT_DEPTH(PROMPT_DEPTH), .BATCH(BATCH)) ctrl (
        .clk(clk), .rst_n(rst_n),
        .start(start), .prompt_len(prompt_len), .max_new_tokens(max_new_tokens),
        .eos_enable(eos_enable), .eos_token(eos_token), .skip_prompt_logits(skip_prompt_logits),
        .prompt_we(prompt_we), .prompt_addr(prompt_addr), .prompt_data(prompt_data),
        .busy(busy), .done(done), .error(error),
        .gen_valid(gen_valid), .gen_index(gen_index), .gen_token(gen_token),
        .gen_count(gen_count), .out_rd_addr(out_rd_addr), .out_rd_data(out_rd_data),
        .total_cycles(total_cycles),
        .core_rst_n(core_rst_n), .core_start(core_start), .core_token_id(core_token_id),
        .core_batch_n(core_batch_n), .core_skip_head(core_skip_head),
        .core_busy(core_busy), .core_done(core_done), .core_next_token(core_next_token)
    );

    transformer_top #(
        .DIM(DIM), .HIDDEN(HIDDEN), .N_LAYERS(N_LAYERS), .N_HEADS(N_HEADS),
        .N_KV_HEADS(N_KV_HEADS), .VOCAB(VOCAB), .SEQ(SEQ),
        .LANES(LANES), .CACHE_BITS(CACHE_BITS),
        .NORM_SCALE(NORM_SCALE), .SCORE_DIV(SCORE_DIV), .SILU_SHIFT(SILU_SHIFT), .RMS_OPC(RMS_OPC),
        .ROWS(ROWS), .BATCH(BATCH),
        .W_PREFIX(W_PREFIX), .MULT_FILE(MULT_FILE), .SHIFT_FILE(SHIFT_FILE),
        .EMBED_FILE(EMBED_FILE), .ROPE_COS_FILE(ROPE_COS_FILE), .ROPE_SIN_FILE(ROPE_SIN_FILE),
        .SILU_FILE(SILU_FILE), .EXP_FILE(EXP_FILE)
    ) core (
        .clk(clk), .rst_n(core_rst_n), .start(core_start), .token_id(core_token_id),
        .batch_n(core_batch_n), .skip_head(core_skip_head),
        .busy(core_busy), .done(core_done), .cycle_count(), .position(),
        .logit_valid(logit_valid), .logit_index(logit_index), .logit_data(logit_data),
        .logit_vec(logit_vec),
        .token_valid(), .next_token(core_next_token)
    );
endmodule

`timescale 1ns/1ps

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

    input  wire                           start,
    input  wire [15:0]                    prompt_len,
    input  wire [15:0]                    max_new_tokens,
    input  wire                           eos_enable,
    input  wire [15:0]                    eos_token,
    input  wire                           skip_prompt_logits,
    output wire                           busy,
    output wire                           done,
    output wire                           error,

    input  wire                           prompt_we,
    input  wire [((PROMPT_DEPTH <= 1) ? 1 : $clog2(PROMPT_DEPTH))-1:0] prompt_addr,
    input  wire [15:0]                    prompt_data,

    output wire                           gen_valid,
    output wire [15:0]                    gen_index,
    output wire [15:0]                    gen_token,
    output wire [15:0]                    gen_count,
    input  wire [((SEQ <= 1) ? 1 : $clog2(SEQ))-1:0] out_rd_addr,
    output wire [15:0]                    out_rd_data,
    output wire [31:0]                    total_cycles,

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


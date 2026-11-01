`timescale 1ns/1ps

// One-head causal attention baseline with an on-chip K/V cache. It uses the
// same Q0.16 exp LUT and rounded weighted-average arithmetic as fixed.py.
// The loops are intentionally simple; synthesis results establish the baseline
// before cache banking and parallel-position optimizations.
module attention_unit #(
    parameter integer HEAD_DIM = 4,
    parameter integer MAX_CONTEXT = 8,
    parameter integer SCORE_DIVISOR = 8,
    parameter integer CACHE_BITS = 8,
    parameter EXP_LUT_FILE = "build/vectors/attention_exp.mem"
) (
    input  wire                                  clk,
    input  wire                                  rst_n,
    input  wire                                  q_we,
    input  wire [$clog2(HEAD_DIM)-1:0]           q_index,
    input  wire signed [7:0]                     q_data,
    input  wire                                  kv_we,
    input  wire [$clog2(MAX_CONTEXT)-1:0]        kv_position,
    input  wire [$clog2(HEAD_DIM)-1:0]           kv_index,
    input  wire signed [7:0]                     k_data,
    input  wire signed [7:0]                     v_data,
    input  wire                                  start,
    input  wire [$clog2(MAX_CONTEXT+1)-1:0]      context_len,
    output reg                                   busy,
    output reg                                   done,
    output reg                                   out_valid,
    output reg [$clog2(HEAD_DIM)-1:0]            out_index,
    output reg signed [7:0]                      out_data
);
    localparam integer DIM_W = (HEAD_DIM <= 1) ? 1 : $clog2(HEAD_DIM);
    localparam integer POS_W = (MAX_CONTEXT <= 1) ? 1 : $clog2(MAX_CONTEXT);
    localparam [2:0] IDLE = 0, SCORE = 1, EXP_SUM = 2, OUTPUT_VALUE = 3;

    reg signed [7:0] query [0:HEAD_DIM-1];
    reg signed [CACHE_BITS-1:0] key_cache [0:MAX_CONTEXT*HEAD_DIM-1];
    reg signed [CACHE_BITS-1:0] value_cache [0:MAX_CONTEXT*HEAD_DIM-1];
    reg signed [7:0] scores [0:MAX_CONTEXT-1];
    reg [15:0] weights [0:MAX_CONTEXT-1];
    reg [15:0] exp_lut [0:255];
    reg [2:0] state;
    reg [POS_W-1:0] position;
    reg [DIM_W-1:0] dimension;
    reg [$clog2(MAX_CONTEXT+1)-1:0] active_context;
    reg signed [7:0] max_score;
    reg [31:0] exp_sum;

    integer d;
    integer p;
    reg signed [31:0] dot_product;
    reg signed [31:0] divided_score;
    reg signed [7:0] current_score;
    reg [8:0] score_delta;
    reg [15:0] current_exp;
    reg signed [63:0] weighted_sum;
    reg signed [63:0] divided_value;

    function automatic signed [15:0] product_int8;
        input signed [7:0] a;
        input signed [7:0] b;
        reg signed [15:0] wide_a;
        reg signed [15:0] wide_b;
        begin
            wide_a = a;
            wide_b = b;
            product_int8 = wide_a * wide_b;
        end
    endfunction

    function automatic signed [CACHE_BITS-1:0] quantize_cache;
        input signed [7:0] value;
        reg signed [7:0] clipped;
        begin
            if (CACHE_BITS == 4) begin
                if (value > 7)
                    clipped = 8'sd7;
                else if (value < -8)
                    clipped = -8'sd8;
                else
                    clipped = value;
            end else begin
                clipped = value;
            end
            quantize_cache = clipped;
        end
    endfunction

    function automatic signed [63:0] rounded_divide;
        input signed [63:0] numerator;
        input [31:0] denominator;
        reg signed [63:0] magnitude;
        begin
            magnitude = numerator < 0 ? -numerator : numerator;
            magnitude = (magnitude + denominator / 2) / denominator;
            rounded_divide = numerator < 0 ? -magnitude : magnitude;
        end
    endfunction

    initial begin
`ifndef SYNTHESIS
        if (CACHE_BITS != 4 && CACHE_BITS != 8)
            $fatal(1, "attention CACHE_BITS must be 4 or 8");
`endif
        $readmemh(EXP_LUT_FILE, exp_lut);
    end

    always @(*) begin
        dot_product = 0;
        for (d = 0; d < HEAD_DIM; d = d + 1)
            dot_product = dot_product
                + product_int8(query[d], key_cache[position * HEAD_DIM + d]);
        if (dot_product >= 0)
            divided_score = dot_product / SCORE_DIVISOR;
        else
            divided_score = -((-dot_product) / SCORE_DIVISOR);
        if (divided_score > 127)
            current_score = 8'sd127;
        else if (divided_score < -128)
            current_score = -8'sd128;
        else
            current_score = divided_score[7:0];

        score_delta = $signed(max_score) - $signed(scores[position]);
        if (score_delta > 255)
            score_delta = 255;
        current_exp = exp_lut[score_delta[7:0]];

        weighted_sum = 0;
        for (p = 0; p < MAX_CONTEXT; p = p + 1)
            if (p < active_context)
                weighted_sum = weighted_sum
                    + $signed({1'b0, weights[p]})
                    * $signed(value_cache[p * HEAD_DIM + dimension]);
        if (exp_sum == 0)
            divided_value = 0;
        else
            divided_value = rounded_divide(weighted_sum, exp_sum);
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            out_valid <= 1'b0;
            out_index <= 0;
            out_data <= 0;
            position <= 0;
            dimension <= 0;
            active_context <= 0;
            max_score <= -8'sd128;
            exp_sum <= 0;
        end else begin
            done <= 1'b0;
            out_valid <= 1'b0;
            if (q_we)
                query[q_index] <= q_data;
            if (kv_we) begin
                key_cache[kv_position * HEAD_DIM + kv_index] <= quantize_cache(k_data);
                value_cache[kv_position * HEAD_DIM + kv_index] <= quantize_cache(v_data);
            end

            case (state)
                IDLE: if (start) begin
`ifndef SYNTHESIS
                    if (context_len == 0 || context_len > MAX_CONTEXT)
                        $fatal(1, "invalid attention context length");
`endif
                    active_context <= context_len;
                    position <= 0;
                    max_score <= -8'sd128;
                    exp_sum <= 0;
                    busy <= 1'b1;
                    state <= SCORE;
                end
                SCORE: begin
                    scores[position] <= current_score;
                    if (current_score > max_score)
                        max_score <= current_score;
                    if (position == active_context - 1) begin
                        position <= 0;
                        state <= EXP_SUM;
                    end else begin
                        position <= position + 1'b1;
                    end
                end
                EXP_SUM: begin
                    weights[position] <= current_exp;
                    exp_sum <= exp_sum + current_exp;
                    if (position == active_context - 1) begin
                        position <= 0;
                        dimension <= 0;
                        state <= OUTPUT_VALUE;
                    end else begin
                        position <= position + 1'b1;
                    end
                end
                OUTPUT_VALUE: begin
                    out_valid <= 1'b1;
                    out_index <= dimension;
                    if (divided_value > 127)
                        out_data <= 8'sd127;
                    else if (divided_value < -128)
                        out_data <= -8'sd128;
                    else
                        out_data <= divided_value[7:0];
                    if (dimension == HEAD_DIM - 1) begin
                        dimension <= 0;
                        busy <= 1'b0;
                        done <= 1'b1;
                        state <= IDLE;
                    end else begin
                        dimension <= dimension + 1'b1;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule

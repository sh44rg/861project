`timescale 1ns/1ps

module generate_ctrl #(
    parameter integer SEQ = 16,
    parameter integer VOCAB = 32,
    parameter integer PROMPT_DEPTH = 16,
    parameter integer BATCH = 1
) (
    input  wire                           clk,
    input  wire                           rst_n,

    input  wire                           start,
    input  wire [15:0]                    prompt_len,
    input  wire [15:0]                    max_new_tokens,
    input  wire                           eos_enable,
    input  wire [15:0]                    eos_token,
    input  wire                           skip_prompt_logits,
    input  wire                           prompt_we,
    input  wire [((PROMPT_DEPTH <= 1) ? 1 : $clog2(PROMPT_DEPTH))-1:0] prompt_addr,
    input  wire [15:0]                    prompt_data,
    output wire                           busy,
    output reg                            done,
    output reg                            error,
    output reg                            gen_valid,
    output reg  [15:0]                    gen_index,
    output reg  [15:0]                    gen_token,
    output reg  [15:0]                    gen_count,
    input  wire [((SEQ <= 1) ? 1 : $clog2(SEQ))-1:0] out_rd_addr,
    output reg  [15:0]                    out_rd_data,
    output reg  [31:0]                    total_cycles,

    output reg                            core_rst_n,
    output reg                            core_start,
    output reg  [BATCH*16-1:0]            core_token_id,
    output reg  [7:0]                     core_batch_n,
    output reg                            core_skip_head,
    input  wire                           core_busy,
    input  wire                           core_done,
    input  wire [15:0]                    core_next_token
);
    localparam integer PROMPT_AW = (PROMPT_DEPTH <= 1) ? 1 : $clog2(PROMPT_DEPTH);
    localparam integer OUT_AW = (SEQ <= 1) ? 1 : $clog2(SEQ);

    localparam [2:0] S_IDLE = 3'd0, S_CLEAR0 = 3'd1, S_CLEAR1 = 3'd2, S_FETCH = 3'd3,
                     S_ISSUE = 3'd4, S_RUN = 3'd5, S_NEXT = 3'd6, S_FINISH = 3'd7;

    reg [15:0] prompt_mem [0:PROMPT_DEPTH-1];
    reg [15:0] out_mem [0:SEQ-1];

    reg [2:0]  state;
    reg [15:0] lat_prompt_len;
    reg [15:0] lat_new;
    reg [15:0] lat_eos;
    reg        lat_eos_en;
    reg        lat_skip;
    reg [15:0] pass;
    reg [15:0] call_n;
    reg [15:0] last_token;
    reg [15:0] prompt_rd [0:BATCH-1];

    assign busy = (state != S_IDLE);

    wire batching = (BATCH > 1) && lat_skip && (pass < lat_prompt_len);
    wire [15:0] prompt_left = lat_prompt_len - pass;
    wire [15:0] call_now = batching ? ((prompt_left < BATCH) ? prompt_left : BATCH) : 16'd1;
    wire gen_call = ({16'd0, pass} + {16'd0, call_now} >= {16'd0, lat_prompt_len});
    wire gen_done = ({16'd0, pass} + {16'd0, call_n} >= {16'd0, lat_prompt_len});
    reg [BATCH*16-1:0] issue_tokens;
    reg issue_bad;
    integer ik;
    always @(*) begin
        issue_bad = 1'b0;
        for (ik = 0; ik < BATCH; ik = ik + 1) begin
            issue_tokens[ik*16 +: 16] = ({16'd0, pass} + ik < {16'd0, lat_prompt_len}) ? prompt_rd[ik]
                                      : ((ik == 0) ? last_token : 16'd0);
            if (ik < call_now && issue_tokens[ik*16 +: 16] >= VOCAB)
                issue_bad = 1'b1;
        end
    end
    wire [31:0] request_passes = {16'd0, prompt_len} + {16'd0, max_new_tokens} - 32'd1;
    wire request_bad = (prompt_len == 16'd0) || (max_new_tokens == 16'd0) ||
                       ({16'd0, prompt_len} > PROMPT_DEPTH) || (request_passes > SEQ);
    wire last_new = ({16'd0, gen_count} + 32'd1 >= {16'd0, lat_new});

`ifndef SYNTHESIS
    initial begin
        if (SEQ < 1 || SEQ > 65535 || VOCAB < 1 || VOCAB > 65536 ||
            PROMPT_DEPTH < 1 || PROMPT_DEPTH > 65535)
            $fatal(1, "generate_ctrl geometry is not supported");
    end
`endif

    integer rk;
    always @(posedge clk) begin
        if (prompt_we && state == S_IDLE && prompt_addr < PROMPT_DEPTH)
            prompt_mem[prompt_addr] <= prompt_data;
        for (rk = 0; rk < BATCH; rk = rk + 1)
            prompt_rd[rk] <= (pass + rk < PROMPT_DEPTH) ? prompt_mem[pass + rk] : 16'd0;
        out_rd_data <= out_mem[out_rd_addr];
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            done <= 1'b0;
            error <= 1'b0;
            gen_valid <= 1'b0;
            gen_index <= 16'd0;
            gen_token <= 16'd0;
            gen_count <= 16'd0;
            total_cycles <= 32'd0;
            core_rst_n <= 1'b0;
            core_start <= 1'b0;
            core_token_id <= 0;
            core_batch_n <= 8'd1;
            core_skip_head <= 1'b0;
            call_n <= 16'd1;
            lat_skip <= 1'b0;
            lat_prompt_len <= 16'd0;
            lat_new <= 16'd0;
            lat_eos <= 16'd0;
            lat_eos_en <= 1'b0;
            pass <= 16'd0;
            last_token <= 16'd0;
        end else begin
            done <= 1'b0;
            gen_valid <= 1'b0;
            core_start <= 1'b0;
            if (state != S_IDLE)
                total_cycles <= total_cycles + 32'd1;

            case (state)
                S_IDLE: begin
                    core_rst_n <= 1'b1;
                    if (start) begin
                        lat_prompt_len <= prompt_len;
                        lat_new <= max_new_tokens;
                        lat_eos_en <= eos_enable;
                        lat_eos <= eos_token;
                        lat_skip <= skip_prompt_logits;
                        error <= 1'b0;
                        gen_count <= 16'd0;
                        pass <= 16'd0;
                        last_token <= 16'd0;
                        total_cycles <= 32'd0;
                        if (request_bad) begin
                            error <= 1'b1;
                            done <= 1'b1;
                        end else begin
                            state <= S_CLEAR0;
                        end
                    end
                end
                S_CLEAR0: begin
                    core_rst_n <= 1'b0;
                    state <= S_CLEAR1;
                end
                S_CLEAR1: begin
                    state <= S_FETCH;
                end
                S_FETCH: begin
                    core_rst_n <= 1'b1;
                    state <= S_ISSUE;
                end
                S_ISSUE: begin
                    if (issue_bad) begin
                        error <= 1'b1;
                        state <= S_FINISH;
                    end else begin
                        core_token_id <= issue_tokens;
                        core_batch_n <= call_now[7:0];
                        call_n <= call_now;
                        core_skip_head <= lat_skip && !gen_call;
                        core_start <= 1'b1;
                        state <= S_RUN;
                    end
                end
                S_RUN: begin
                    if (core_done) begin
                        pass <= pass + call_n;
                        if (gen_done) begin
                            out_mem[gen_count[OUT_AW-1:0]] <= core_next_token;
                            gen_valid <= 1'b1;
                            gen_index <= gen_count;
                            gen_token <= core_next_token;
                            gen_count <= gen_count + 16'd1;
                            last_token <= core_next_token;
                            if (last_new || (lat_eos_en && core_next_token == lat_eos))
                                state <= S_FINISH;
                            else
                                state <= S_NEXT;
                        end else begin
                            state <= S_NEXT;
                        end
                    end
                end
                S_NEXT: begin
                    if (!core_busy)
                        state <= S_FETCH;
                end
                S_FINISH: begin
                    done <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule


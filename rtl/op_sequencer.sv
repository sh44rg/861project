`timescale 1ns/1ps

// Reusable decoder-layer operation sequencer. A shared datapath accepts one
// operation, raises engine_done, and receives the next operation.
// skip_head (sampled on start): finish the pass after the last layer, without
// the final norm, classifier and argmax. For prompt tokens whose output is
// discarded; the layers (and so the KV cache) are unchanged.
module op_sequencer #(
    parameter integer N_LAYERS = 2
) (
    input  wire                              clk,
    input  wire                              rst_n,
    input  wire                              start,
    input  wire                              skip_head,
    input  wire                              op_ready,
    input  wire                              engine_done,
    output reg                               busy,
    output reg                               done,
    output reg                               op_valid,
    output reg [3:0]                         op_code,
    output reg [$clog2(N_LAYERS+1)-1:0]      layer_index
);
    localparam [3:0] OP_ATTN_NORM = 0;
    localparam [3:0] OP_QKV = 1;
    localparam [3:0] OP_ATTENTION = 2;
    localparam [3:0] OP_OUT_PROJECT = 3;
    localparam [3:0] OP_FFN_NORM = 4;
    localparam [3:0] OP_FFN_UP_GATE = 5;
    localparam [3:0] OP_FFN_DOWN = 6;
    localparam [3:0] OP_FINAL_NORM = 8;
    localparam [3:0] OP_CLASSIFIER = 9;
    localparam [3:0] OP_ARGMAX = 10;

    reg waiting;
    reg in_final;
    reg skip_q;
    reg [2:0] phase;

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            done <= 1'b0;
            op_valid <= 1'b0;
            op_code <= OP_ATTN_NORM;
            layer_index <= 0;
            waiting <= 1'b0;
            in_final <= 1'b0;
            skip_q <= 1'b0;
            phase <= 0;
        end else begin
            done <= 1'b0;
            if (start && !busy) begin
                skip_q <= skip_head;
                busy <= 1'b1;
                op_valid <= 1'b1;
                op_code <= OP_ATTN_NORM;
                layer_index <= 0;
                waiting <= 1'b0;
                in_final <= 1'b0;
                phase <= 0;
            end else begin
                if (op_valid && op_ready) begin
                    op_valid <= 1'b0;
                    waiting <= 1'b1;
                end
                if (waiting && engine_done) begin
                    waiting <= 1'b0;
                    if (!in_final) begin
                        if (phase < 6) begin
                            phase <= phase + 1'b1;
                            op_code <= op_code + 1'b1;
                            op_valid <= 1'b1;
                        end else if (layer_index < N_LAYERS - 1) begin
                            phase <= 0;
                            layer_index <= layer_index + 1'b1;
                            op_code <= OP_ATTN_NORM;
                            op_valid <= 1'b1;
                        end else if (skip_q) begin
                            busy <= 1'b0;
                            done <= 1'b1;
                        end else begin
                            in_final <= 1'b1;
                            phase <= 0;
                            layer_index <= N_LAYERS;
                            op_code <= OP_FINAL_NORM;
                            op_valid <= 1'b1;
                        end
                    end else if (phase < 2) begin
                        phase <= phase + 1'b1;
                        op_code <= (phase == 0) ? OP_CLASSIFIER : OP_ARGMAX;
                        op_valid <= 1'b1;
                    end else begin
                        busy <= 1'b0;
                        done <= 1'b1;
                    end
                end
            end
        end
    end
endmodule

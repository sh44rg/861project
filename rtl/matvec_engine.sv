`timescale 1ns/1ps

// Row-major INT8 matvec with lane-banked weights and per-row requantization.
// IN_DIM need not be a multiple of LANES; unused lanes in the final cycle are
// gated off. The supplied memory bank files use flat_index % LANES banking.
module matvec_engine #(
    parameter integer IN_DIM = 8,
    parameter integer OUT_DIM = 5,
    parameter integer LANES = 4,
    parameter WEIGHT_LANE0_FILE = "build/vectors/matvec_weight.lane0.mem",
    parameter WEIGHT_LANE1_FILE = "build/vectors/matvec_weight.lane1.mem",
    parameter WEIGHT_LANE2_FILE = "build/vectors/matvec_weight.lane2.mem",
    parameter WEIGHT_LANE3_FILE = "build/vectors/matvec_weight.lane3.mem",
    parameter MULTIPLIER_FILE = "build/vectors/matvec_multiplier.mem",
    parameter SHIFT_FILE = "build/vectors/matvec_shift.mem"
) (
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         start,
    input  wire                         x_we,
    input  wire [$clog2(IN_DIM)-1:0]    x_addr,
    input  wire signed [7:0]            x_data,
    output reg                          busy,
    output reg                          done,
    output reg                          out_valid,
    output reg [$clog2(OUT_DIM)-1:0]    out_index,
    output reg signed [7:0]             out_data
);
    localparam integer CHUNKS = (IN_DIM + LANES - 1) / LANES;
    localparam integer BANK_DEPTH = (OUT_DIM * IN_DIM + LANES - 1) / LANES;
    localparam integer ROW_W = (OUT_DIM <= 1) ? 1 : $clog2(OUT_DIM);
    localparam integer CHUNK_W = (CHUNKS <= 1) ? 1 : $clog2(CHUNKS);

    reg signed [7:0] x_mem [0:IN_DIM-1];
    reg signed [7:0] weight_mem0 [0:BANK_DEPTH-1];
    reg signed [7:0] weight_mem1 [0:BANK_DEPTH-1];
    reg signed [7:0] weight_mem2 [0:BANK_DEPTH-1];
    reg signed [7:0] weight_mem3 [0:BANK_DEPTH-1];
    reg signed [31:0] multiplier_mem [0:OUT_DIM-1];
    reg [7:0] shift_mem [0:OUT_DIM-1];
    reg [ROW_W-1:0] row;
    reg [CHUNK_W-1:0] chunk;
    reg signed [63:0] accumulator;

    integer lane;
    integer input_index;
    integer flat_index, bank_index;
    reg signed [7:0] lane_weight;
    reg signed [63:0] cycle_sum;
    reg signed [63:0] next_accumulator;

    function automatic signed [7:0] requantize;
        input signed [63:0] acc;
        input signed [31:0] multiplier;
        input [7:0] shift;
        reg signed [63:0] product;
        reg signed [63:0] magnitude;
        reg signed [63:0] rounded;
        begin
            product = acc * multiplier;
            magnitude = (product < 0) ? -product : product;
            if (shift == 0)
                rounded = magnitude;
            else
                rounded = (magnitude + (64'sd1 << (shift - 1))) >>> shift;
            if (product < 0)
                rounded = -rounded;
            if (rounded > 127)
                requantize = 8'sd127;
            else if (rounded < -128)
                requantize = -8'sd128;
            else
                requantize = rounded[7:0];
        end
    endfunction

    initial begin
        if (LANES != 4)
            $fatal(1, "matvec_engine only supports LANES=4 for now (the memory wrapper is hard-wired to 4 banks)");
        $readmemh(WEIGHT_LANE0_FILE, weight_mem0, 0, (OUT_DIM * IN_DIM - 1) / LANES);
        if (OUT_DIM * IN_DIM > 1)
            $readmemh(WEIGHT_LANE1_FILE, weight_mem1, 0, (OUT_DIM * IN_DIM - 2) / LANES);
        if (OUT_DIM * IN_DIM > 2)
            $readmemh(WEIGHT_LANE2_FILE, weight_mem2, 0, (OUT_DIM * IN_DIM - 3) / LANES);
        if (OUT_DIM * IN_DIM > 3)
            $readmemh(WEIGHT_LANE3_FILE, weight_mem3, 0, (OUT_DIM * IN_DIM - 4) / LANES);
        $readmemh(MULTIPLIER_FILE, multiplier_mem);
        $readmemh(SHIFT_FILE, shift_mem);
    end

    always @(*) begin
        cycle_sum = 0;
        input_index = 0;
        for (lane = 0; lane < LANES; lane = lane + 1) begin
            input_index = chunk * LANES + lane;
            flat_index = row * IN_DIM + input_index;
            bank_index = flat_index / LANES;
            lane_weight = 0;
            if (input_index < IN_DIM) begin
                case (flat_index % LANES)
                    0: lane_weight = weight_mem0[bank_index];
                    1: lane_weight = weight_mem1[bank_index];
                    2: lane_weight = weight_mem2[bank_index];
                    default: lane_weight = weight_mem3[bank_index];
                endcase
                cycle_sum = cycle_sum
                    + $signed(lane_weight) * $signed(x_mem[input_index]);
            end
        end
        next_accumulator = accumulator + cycle_sum;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            done <= 1'b0;
            out_valid <= 1'b0;
            out_index <= 0;
            out_data <= 0;
            row <= 0;
            chunk <= 0;
            accumulator <= 0;
        end else begin
            done <= 1'b0;
            out_valid <= 1'b0;
            if (x_we)
                x_mem[x_addr] <= x_data;

            if (start && !busy) begin
                busy <= 1'b1;
                row <= 0;
                chunk <= 0;
                accumulator <= 0;
            end else if (busy) begin
                if (chunk == CHUNKS - 1) begin
                    out_valid <= 1'b1;
                    out_index <= row;
                    out_data <= requantize(
                        next_accumulator, multiplier_mem[row], shift_mem[row]
                    );
                    accumulator <= 0;
                    chunk <= 0;
                    if (row == OUT_DIM - 1) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                        row <= 0;
                    end else begin
                        row <= row + 1'b1;
                    end
                end else begin
                    accumulator <= next_accumulator;
                    chunk <= chunk + 1'b1;
                end
            end
        end
    end
endmodule

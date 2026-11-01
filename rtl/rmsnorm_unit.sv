`timescale 1ns/1ps

// Gain-free RMSNorm. Learned gains are folded into the next matrix by
// python/export.py. Mean and integer square root round down.
module rmsnorm_unit #(
    parameter integer DIM = 8,
    parameter integer NORM_SCALE = 32,
    // EXTERNAL_X=1: read the vector from x_ext (stable while busy) instead of
    // a private copy loaded through x_we/x_addr/x_data.
    parameter integer EXTERNAL_X = 0,
    // OPC elements are normalised per cycle (DIM must be a multiple of OPC).
    // out_index is then the first element's index, out_data its value, and
    // out_vec all OPC values (element k in bits [k*8 +: 8]).
    parameter integer OPC = 1
) (
    input  wire                      clk,
    input  wire                      rst_n,
    input  wire                      start,
    input  wire                      x_we,
    input  wire [$clog2(DIM)-1:0]    x_addr,
    input  wire signed [7:0]         x_data,
    input  wire [DIM*8-1:0]          x_ext,   // packed, element i in [i*8 +: 8]
    output reg                       busy,
    output reg                       done,
    output reg                       out_valid,
    output reg [$clog2(DIM)-1:0]     out_index,
    output reg signed [7:0]          out_data,
    output reg [OPC*8-1:0]           out_vec
);
    localparam integer INDEX_W = (DIM <= 1) ? 1 : $clog2(DIM);
    reg signed [7:0] x_mem [0:DIM-1];
    reg [INDEX_W-1:0] index;
    integer i;
    reg [31:0] sum_squares;
    reg [31:0] mean_square;
    reg [15:0] rms;
    reg signed [31:0] scaled;
    reg signed [31:0] quotient;

    wire signed [7:0] xs [0:DIM-1];
    genvar gx;
    generate
        for (gx = 0; gx < DIM; gx = gx + 1) begin : x_select
            assign xs[gx] = EXTERNAL_X ? $signed(x_ext[gx*8 +: 8]) : x_mem[gx];
        end
    endgenerate

    function automatic [15:0] square_int8;
        input signed [7:0] value;
        reg signed [15:0] wide_value;
        begin
            wide_value = value;
            square_int8 = wide_value * wide_value;
        end
    endfunction

    function automatic [15:0] integer_sqrt;
        input [31:0] value;
        integer bit_index;
        reg [31:0] result;
        reg [31:0] trial;
        reg [63:0] square;
        begin
            result = 0;
            for (bit_index = 15; bit_index >= 0; bit_index = bit_index - 1) begin
                trial = result | (32'd1 << bit_index);
                square = trial * trial;
                if (square <= value)
                    result = trial;
            end
            integer_sqrt = result[15:0];
        end
    endfunction

    // OPC parallel divide-and-saturate lanes
    wire [OPC*8-1:0] vec_next;
    genvar gk;
    generate
        for (gk = 0; gk < OPC; gk = gk + 1) begin : opc_lane
            wire signed [31:0] q = ($signed(xs[index + gk]) * NORM_SCALE) / $signed({1'b0, rms});
            assign vec_next[gk*8 +: 8] = (q > 127) ? 8'sd127 : (q < -128) ? -8'sd128 : q[7:0];
        end
    endgenerate

    always @(*) begin
        sum_squares = 0;
        for (i = 0; i < DIM; i = i + 1)
            sum_squares = sum_squares + square_int8(xs[i]);
        mean_square = sum_squares / DIM;
        rms = integer_sqrt(mean_square);
        if (rms == 0)
            rms = 1;
        scaled = $signed(xs[index]) * NORM_SCALE;
        quotient = scaled / $signed({1'b0, rms});
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            done <= 1'b0;
            out_valid <= 1'b0;
            out_index <= 0;
            out_data <= 0;
            out_vec <= 0;
            index <= 0;
        end else begin
            done <= 1'b0;
            out_valid <= 1'b0;
            if (x_we)
                x_mem[x_addr] <= x_data;
            if (start && !busy) begin
                busy <= 1'b1;
                index <= 0;
            end else if (busy) begin
                out_valid <= 1'b1;
                out_index <= index;
                out_vec <= vec_next;
                out_data <= vec_next[7:0];
                if (index + OPC >= DIM) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    index <= 0;
                end else begin
                    index <= index + OPC;
                end
            end
        end
    end
endmodule

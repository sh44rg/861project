`timescale 1ns/1ps

// Gain-free RMSNorm. Learned gains are folded into the next matrix by
// python/export.py. Mean and integer square root round down.
module rmsnorm_unit #(
    parameter integer DIM = 8,
    parameter integer NORM_SCALE = 32
) (
    input  wire                      clk,
    input  wire                      rst_n,
    input  wire                      start,
    input  wire                      x_we,
    input  wire [$clog2(DIM)-1:0]    x_addr,
    input  wire signed [7:0]         x_data,
    output reg                       busy,
    output reg                       done,
    output reg                       out_valid,
    output reg [$clog2(DIM)-1:0]     out_index,
    output reg signed [7:0]          out_data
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

    always @(*) begin
        sum_squares = 0;
        for (i = 0; i < DIM; i = i + 1)
            sum_squares = sum_squares + square_int8(x_mem[i]);
        mean_square = sum_squares / DIM;
        rms = integer_sqrt(mean_square);
        if (rms == 0)
            rms = 1;
        scaled = $signed(x_mem[index]) * NORM_SCALE;
        quotient = scaled / $signed({1'b0, rms});
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            done <= 1'b0;
            out_valid <= 1'b0;
            out_index <= 0;
            out_data <= 0;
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
                if (quotient > 127)
                    out_data <= 8'sd127;
                else if (quotient < -128)
                    out_data <= -8'sd128;
                else
                    out_data <= quotient[7:0];
                if (index == DIM - 1) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    index <= 0;
                end else begin
                    index <= index + 1'b1;
                end
            end
        end
    end
endmodule

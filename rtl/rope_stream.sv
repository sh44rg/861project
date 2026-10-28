`timescale 1ns/1ps

// Q1.14 rotary embedding for one head. The vector and the cos/sin pair table
// are written before start. Arithmetic matches rtl/rope_unit.sv and fixed.rope.
module rope_stream #(
    parameter integer DIM = 4,
    parameter integer FRAC_BITS = 14
) (
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        start,
    input  wire                        x_we,
    input  wire [$clog2(DIM)-1:0]      x_addr,
    input  wire signed [7:0]           x_data,
    input  wire                        cos_we,
    input  wire [$clog2(DIM/2)-1:0]    cos_addr,
    input  wire signed [15:0]          cos_data,
    input  wire                        sin_we,
    input  wire [$clog2(DIM/2)-1:0]    sin_addr,
    input  wire signed [15:0]          sin_data,
    output reg                         busy,
    output reg                         done,
    output reg                         out_valid,
    output reg [$clog2(DIM)-1:0]       out_index,
    output reg signed [7:0]            out_data
);
    localparam integer INDEX_W = (DIM <= 1) ? 1 : $clog2(DIM);
    reg signed [7:0] x_mem [0:DIM-1];
    reg signed [15:0] cos_mem [0:DIM/2-1];
    reg signed [15:0] sin_mem [0:DIM/2-1];
    reg [INDEX_W-1:0] index = 0;
    reg signed [31:0] rotated;
    integer pair_index;
    reg signed [31:0] even_x, odd_x, cos_v, sin_v;

    function automatic signed [31:0] symmetric_round_shift;
        input signed [31:0] value;
        input integer shift;
        reg signed [31:0] magnitude;
        reg signed [31:0] rounded;
        begin
            magnitude = value < 0 ? -value : value;
            rounded = (magnitude + (32'sd1 << (shift - 1))) >>> shift;
            symmetric_round_shift = value < 0 ? -rounded : rounded;
        end
    endfunction

    always @(*) begin
        pair_index = index >> 1;
        even_x = x_mem[2 * pair_index];
        odd_x = x_mem[2 * pair_index + 1];
        cos_v = cos_mem[pair_index];
        sin_v = sin_mem[pair_index];
        if (index[0] == 1'b0)
            rotated = even_x * cos_v - odd_x * sin_v;
        else
            rotated = even_x * sin_v + odd_x * cos_v;
        rotated = symmetric_round_shift(rotated, FRAC_BITS);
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
            if (cos_we)
                cos_mem[cos_addr] <= cos_data;
            if (sin_we)
                sin_mem[sin_addr] <= sin_data;
            if (start && !busy) begin
                if (DIM % 2 != 0)
                    $fatal(1, "RoPE DIM must be even");
                busy <= 1'b1;
                index <= 0;
            end else if (busy) begin
                out_valid <= 1'b1;
                out_index <= index;
                if (rotated > 127)
                    out_data <= 8'sd127;
                else if (rotated < -128)
                    out_data <= -8'sd128;
                else
                    out_data <= rotated[7:0];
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

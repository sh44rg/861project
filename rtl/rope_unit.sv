`timescale 1ns/1ps

// Q1.14 rotary position embedding for one attention head.
module rope_unit #(
    parameter integer DIM = 8,
    parameter integer FRAC_BITS = 14,
    parameter X_FILE = "build/vectors/rope_x.mem",
    parameter COS_FILE = "build/vectors/rope_cos.mem",
    parameter SIN_FILE = "build/vectors/rope_sin.mem"
) (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    start,
    output reg                     busy,
    output reg                     done,
    output reg                     out_valid,
    output reg [$clog2(DIM)-1:0]   out_index,
    output reg signed [7:0]        out_data
);
    localparam integer INDEX_W = (DIM <= 1) ? 1 : $clog2(DIM);
    reg signed [7:0] x_mem [0:DIM-1];
    reg signed [15:0] cos_mem [0:DIM/2-1];
    reg signed [15:0] sin_mem [0:DIM/2-1];
    reg [INDEX_W-1:0] index;
    reg signed [31:0] rotated;
    integer pair_index;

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

    initial begin
        if (DIM % 2 != 0)
            $fatal(1, "RoPE DIM must be even");
        $readmemh(X_FILE, x_mem);
        $readmemh(COS_FILE, cos_mem);
        $readmemh(SIN_FILE, sin_mem);
    end

    always @(*) begin
        pair_index = index >> 1;
        if (index[0] == 1'b0)
            rotated = $signed(x_mem[2 * pair_index]) * $signed(cos_mem[pair_index])
                    - $signed(x_mem[2 * pair_index + 1]) * $signed(sin_mem[pair_index]);
        else
            rotated = $signed(x_mem[2 * pair_index]) * $signed(sin_mem[pair_index])
                    + $signed(x_mem[2 * pair_index + 1]) * $signed(cos_mem[pair_index]);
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
            if (start && !busy) begin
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

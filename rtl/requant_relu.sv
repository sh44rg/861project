`timescale 1ns/1ps

// INT8 accumulator to INT8, with the symmetric half-up shift used by fixed.py.
module requant_relu (
    input  wire signed [63:0] acc,
    input  wire signed [31:0] multiplier,
    input  wire [7:0]         shift,
    input  wire               relu,
    output reg signed [7:0]   result
);
    reg signed [63:0] product;
    reg signed [63:0] magnitude;
    reg signed [63:0] rounded;

    always @(*) begin
        product = acc * {{32{multiplier[31]}}, multiplier};
        magnitude = product < 0 ? -product : product;
        if (shift == 0)
            rounded = magnitude;
        else
            rounded = (magnitude + (64'sd1 << (shift - 1))) >>> shift;
        if (product < 0)
            rounded = -rounded;
        if (rounded > 127)
            result = 8'sd127;
        else if (rounded < -128)
            result = -8'sd128;
        else
            result = rounded[7:0];
        if (relu && result < 0)
            result = 0;
    end
endmodule

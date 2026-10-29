`timescale 1ns/1ps

// INT32 accumulator to INT8: y = clamp(sign(p) * ((|p| + 2^(S-1)) >> S)), p = acc*M,
// then optional ReLU. Matches qnet.requant. The compiler proves |acc| < 2^31 and
// M < 2^31, so p fits in 63 bits and one 32x32 multiplier is enough.
module requant_relu (
    input  wire signed [31:0] acc,
    input  wire signed [31:0] multiplier,
    input  wire [7:0]         shift,
    input  wire               relu,
    output reg signed [7:0]   result
);
    reg signed [63:0] product;
    reg [63:0] magnitude;
    reg [63:0] rounded;

    always @(*) begin
        product = acc * multiplier;
        magnitude = product[63] ? -product : product;
        if (shift == 0)
            rounded = magnitude;
        else
            rounded = (magnitude + (64'd1 << (shift - 8'd1))) >> shift;
        if (!product[63] && rounded > 64'd127)
            result = 8'sd127;
        else if (product[63] && rounded > 64'd128)
            result = -8'sd128;
        else if (product[63])
            result = -$signed(rounded[7:0]);
        else
            result = rounded[7:0];
        if (relu && result < 0)
            result = 8'sd0;
    end
endmodule

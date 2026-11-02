`timescale 1ns/1ps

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


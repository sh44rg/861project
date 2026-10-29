`timescale 1ns/1ps

// Streaming signed-logit argmax. Equal values retain the lower/first index.
module argmax_unit #(
    parameter integer INDEX_WIDTH = 16
) (
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         start,
    input  wire                         in_valid,
    input  wire [INDEX_WIDTH-1:0]       in_index,
    input  wire signed [7:0]            in_data,
    input  wire                         in_last,
    output reg                          result_valid,
    output reg [INDEX_WIDTH-1:0]        result_index,
    output reg signed [7:0]             result_value
);
    reg active;
    reg have_value;
    reg signed [7:0] best_value;
    reg [INDEX_WIDTH-1:0] best_index;
    reg signed [7:0] selected_value;
    reg [INDEX_WIDTH-1:0] selected_index;

    always @(*) begin
        if (start || !have_value || in_data > best_value) begin
            selected_value = in_data;
            selected_index = in_index;
        end else begin
            selected_value = best_value;
            selected_index = best_index;
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            active <= 1'b0;
            have_value <= 1'b0;
            best_value <= -8'sd128;
            best_index <= 0;
            result_valid <= 1'b0;
            result_index <= 0;
            result_value <= 0;
        end else begin
            result_valid <= 1'b0;
            if (start) begin
                active <= 1'b1;
                have_value <= 1'b0;
                best_value <= -8'sd128;
                best_index <= 0;
            end
            if ((active || start) && in_valid) begin
                have_value <= 1'b1;
                best_value <= selected_value;
                best_index <= selected_index;
                if (in_last) begin
                    active <= 1'b0;
                    result_valid <= 1'b1;
                    result_value <= selected_value;
                    result_index <= selected_index;
                end
            end
        end
    end
endmodule

`timescale 1ns/1ps

// Streaming signed-logit argmax. Equal values retain the lower/first index.
// WIDTH values arrive per valid cycle: in_data[k*8 +: 8] has index in_index + k
// (in_index is the first one). The best of the group is picked with the same
// first-wins rule, then compared with the running best. WIDTH = 1 is the
// original single-value interface.
module argmax_unit #(
    parameter integer INDEX_WIDTH = 16,
    parameter integer WIDTH = 1
) (
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         start,
    input  wire                         in_valid,
    input  wire [INDEX_WIDTH-1:0]       in_index,
    input  wire [WIDTH*8-1:0]           in_data,
    input  wire                         in_last,
    output reg                          result_valid,
    output reg [INDEX_WIDTH-1:0]        result_index,
    output reg signed [7:0]             result_value
);
    reg active;
    reg have_value;
    reg signed [7:0] best_value;
    reg [INDEX_WIDTH-1:0] best_index;
    reg signed [7:0] group_value;
    reg [INDEX_WIDTH-1:0] group_index;
    reg signed [7:0] selected_value;
    reg [INDEX_WIDTH-1:0] selected_index;
    integer k;

    always @(*) begin
        // best of this cycle's group: strictly greater wins, so the first of equals stays
        group_value = $signed(in_data[7:0]);
        group_index = in_index;
        for (k = 1; k < WIDTH; k = k + 1) begin
            if ($signed(in_data[k*8 +: 8]) > group_value) begin
                group_value = $signed(in_data[k*8 +: 8]);
                group_index = in_index + k;
            end
        end
        if (start || !have_value || group_value > best_value) begin
            selected_value = group_value;
            selected_index = group_index;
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

`timescale 1ns/1ps

// Output-stationary fully connected layer. PARALLEL inputs are accepted per
// cycle. A short final group covers a length that is not a multiple of
// PARALLEL. Bias is included in the requantization retired with the last group.
module fc_engine #(
    parameter integer PARALLEL = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire [15:0]        cfg_in_features,
    input  wire [15:0]        cfg_out_features,
    input  wire               cfg_relu,
    output reg                busy,
    output reg                done,
    output reg [15:0]         in_addr [0:PARALLEL-1],
    input  wire signed [7:0]  in_data [0:PARALLEL-1],
    output reg [15:0]         w_addr [0:PARALLEL-1],
    input  wire signed [7:0]  w_data [0:PARALLEL-1],
    input  wire signed [31:0] bias,
    input  wire signed [31:0] multiplier,
    input  wire [7:0]         shift,
    output wire [15:0]        active_unit,
    output reg                out_we,
    output reg [15:0]         out_index,
    output reg signed [7:0]   out_data
);
    localparam [1:0] IDLE = 0, MAC = 1;

    reg [1:0] phase;
    reg [15:0] unit, element;
    reg signed [63:0] acc;
    reg signed [31:0] partial;
    wire [15:0] group_taps = fc_group(element, cfg_in_features);
    wire last_group = (cfg_in_features != 0) && (element + group_taps == cfg_in_features);
    wire signed [63:0] acc_next = acc + {{32{partial[31]}}, partial};
    wire signed [63:0] acc_bias = acc_next + {{32{bias[31]}}, bias};
    wire signed [7:0] requant_y;

    assign active_unit = unit;

    function automatic signed [15:0] mul8;
        input signed [7:0] a;
        input signed [7:0] b;
        reg signed [15:0] wide_a, wide_b;
        begin
            wide_a = a;
            wide_b = b;
            mul8 = wide_a * wide_b;
        end
    endfunction

    function automatic [15:0] fc_group;
        input [15:0] base;
        input [15:0] features;
        reg [15:0] span;
        begin
            span = base + PARALLEL[15:0];
            if (features == 0 || span > features)
                fc_group = (features > base) ? (features - base) : 16'd0;
            else
                fc_group = PARALLEL[15:0];
        end
    endfunction

    requant_relu requant (
        .acc(acc_bias),
        .multiplier(multiplier),
        .shift(shift),
        .relu(cfg_relu),
        .result(requant_y)
    );

    integer lane;
    reg [15:0] active;
    reg [31:0] linear;
    reg use_l;
    reg signed [15:0] prod_l;

    always @(*) begin
        active = fc_group(element, cfg_in_features);
        partial = 0;
        for (lane = 0; lane < PARALLEL; lane = lane + 1) begin
            use_l = (cfg_in_features != 0) && (lane[15:0] < active);
            linear = {16'd0, unit} * {16'd0, cfg_in_features} + {16'd0, element} + lane[31:0];
            in_addr[lane] = use_l ? (element + lane[15:0]) : 16'd0;
            w_addr[lane] = use_l ? linear[15:0] : 16'd0;
            prod_l = use_l ? mul8(in_data[lane], w_data[lane]) : 16'sd0;
            partial = partial + {{16{prod_l[15]}}, prod_l};
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            phase <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            out_we <= 1'b0;
            out_index <= 0;
            out_data <= 0;
            unit <= 0;
            element <= 0;
            acc <= 0;
        end else begin
            done <= 1'b0;
            out_we <= 1'b0;
            if (start && phase == IDLE) begin
                if (PARALLEL < 1 || PARALLEL > 16)
                    $fatal(1, "fc PARALLEL must be 1..16");
                busy <= 1'b1;
                phase <= MAC;
                acc <= 0;
                unit <= 0;
                element <= 0;
            end else if (phase == MAC) begin
                if (last_group) begin
                    out_we <= 1'b1;
                    out_index <= unit;
                    out_data <= requant_y;
                    acc <= 0;
                    element <= 0;
                    if (unit + 16'd1 == cfg_out_features) begin
                        unit <= 0;
                        phase <= IDLE;
                        busy <= 1'b0;
                        done <= 1'b1;
                    end else begin
                        unit <= unit + 16'd1;
                    end
                end else begin
                    acc <= acc_next;
                    element <= element + group_taps;
                end
            end
        end
    end
endmodule

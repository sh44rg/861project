`timescale 1ns/1ps

// Output-stationary convolution. One group of kernel taps is accepted per
// cycle and accumulated into the current output. PARALLEL may be smaller than
// the kernel, in which case the final group is shorter. The requantized result
// is retired on the cycle that accepts the last tap.
module conv_engine #(
    parameter integer PARALLEL = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire [7:0]         cfg_in_c,
    input  wire [7:0]         cfg_out_c,
    input  wire [7:0]         cfg_in_h,
    input  wire [7:0]         cfg_in_w,
    input  wire [7:0]         cfg_k,
    input  wire [7:0]         cfg_stride,
    input  wire [7:0]         cfg_pad,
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
    output wire [7:0]         active_channel,
    output reg                out_we,
    output reg [15:0]         out_addr,
    output reg signed [7:0]   out_data
);
    localparam [1:0] IDLE = 0, MAC = 1;

    reg [1:0] phase;
    reg [7:0] oc, ic, oy, ox, kpos;
    reg signed [63:0] acc;
    reg signed [31:0] partial;
    wire [15:0] kernel_taps = {8'd0, cfg_k} * {8'd0, cfg_k};
    wire [15:0] out_h_full =
        ({8'd0, cfg_in_h} + {7'd0, cfg_pad, 1'b0} - {8'd0, cfg_k}) / {8'd0, cfg_stride} + 16'd1;
    wire [15:0] out_w_full =
        ({8'd0, cfg_in_w} + {7'd0, cfg_pad, 1'b0} - {8'd0, cfg_k}) / {8'd0, cfg_stride} + 16'd1;
    wire [7:0] out_h = out_h_full[7:0];
    wire [7:0] out_w = out_w_full[7:0];
    wire [15:0] group_taps = conv_group(kpos, kernel_taps);
    wire last_group = (kernel_taps != 0) &&
                      ({8'd0, kpos} + group_taps == kernel_taps) &&
                      (ic + 8'd1 == cfg_in_c);
    wire signed [63:0] acc_next = acc + {{32{partial[31]}}, partial};
    wire signed [63:0] acc_bias = acc_next + {{32{bias[31]}}, bias};
    wire signed [7:0] requant_y;

    assign active_channel = oc;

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

    function automatic [15:0] feature_addr;
        input [7:0] channel, y, x, height, width;
        begin
            feature_addr = (channel * height + y) * width + x;
        end
    endfunction

    function automatic [15:0] weight_addr;
        input [7:0] out_c, in_c, y, x, in_channels, kernel;
        begin
            weight_addr = ((out_c * in_channels + in_c) * kernel + y) * kernel + x;
        end
    endfunction

    function automatic signed [15:0] tap_coord;
        input [7:0] out_pos, kernel_pos, stride, pad;
        begin
            tap_coord = $signed({1'b0, out_pos}) * $signed({1'b0, stride})
                + $signed({1'b0, kernel_pos}) - $signed({1'b0, pad});
        end
    endfunction

    // Both the cursor and the kernel length are arguments. A function that
    // reads those wires from module scope is not re-evaluated when only the
    // kernel length changes, which stalls the next layer.
    function automatic [15:0] conv_group;
        input [7:0] base;
        input [15:0] taps;
        reg [15:0] span;
        begin
            span = {8'd0, base} + PARALLEL[15:0];
            if (taps == 0 || span > taps)
                conv_group = (taps > {8'd0, base}) ? (taps - {8'd0, base}) : 16'd0;
            else
                conv_group = PARALLEL[15:0];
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
    reg [15:0] tap_index;
    reg [15:0] ky_l, kx_l;
    reg signed [15:0] y_l, x_l, limit_h, limit_w, prod_l;
    reg use_l;

    always @(*) begin
        limit_h = cfg_in_h;
        limit_w = cfg_in_w;
        active = conv_group(kpos, kernel_taps);
        partial = 0;
        for (lane = 0; lane < PARALLEL; lane = lane + 1) begin
            tap_index = {8'd0, kpos} + lane[15:0];
            use_l = (cfg_k != 0) && (lane[15:0] < active);
            if (use_l) begin
                ky_l = tap_index / {8'd0, cfg_k};
                kx_l = tap_index - ky_l * {8'd0, cfg_k};
                y_l = tap_coord(oy, ky_l[7:0], cfg_stride, cfg_pad);
                x_l = tap_coord(ox, kx_l[7:0], cfg_stride, cfg_pad);
                if (!(y_l >= 0 && x_l >= 0 && y_l < limit_h && x_l < limit_w))
                    use_l = 1'b0;
            end
            if (use_l) begin
                in_addr[lane] = feature_addr(ic, y_l[7:0], x_l[7:0], cfg_in_h, cfg_in_w);
                w_addr[lane] = weight_addr(oc, ic, ky_l[7:0], kx_l[7:0], cfg_in_c, cfg_k);
                prod_l = mul8(in_data[lane], w_data[lane]);
            end else begin
                in_addr[lane] = 16'd0;
                w_addr[lane] = 16'd0;
                prod_l = 16'sd0;
            end
            partial = partial + {{16{prod_l[15]}}, prod_l};
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            phase <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            out_we <= 1'b0;
            out_addr <= 0;
            out_data <= 0;
            oc <= 0; ic <= 0; oy <= 0; ox <= 0; kpos <= 0;
            acc <= 0;
        end else begin
            done <= 1'b0;
            out_we <= 1'b0;
            if (start && phase == IDLE) begin
                if (PARALLEL < 1 || PARALLEL > 121)
                    $fatal(1, "conv PARALLEL must be 1..121");
                busy <= 1'b1;
                phase <= MAC;
                acc <= 0;
                oc <= 0; ic <= 0; oy <= 0; ox <= 0; kpos <= 0;
            end else if (phase == MAC) begin
                if (last_group) begin
                    out_we <= 1'b1;
                    out_addr <= feature_addr(oc, oy, ox, out_h, out_w);
                    out_data <= requant_y;
                    acc <= 0;
                    ic <= 0;
                    kpos <= 0;
                    if (ox + 8'd1 == out_w) begin
                        ox <= 0;
                        if (oy + 8'd1 == out_h) begin
                            oy <= 0;
                            if (oc + 8'd1 == cfg_out_c) begin
                                oc <= 0;
                                phase <= IDLE;
                                busy <= 1'b0;
                                done <= 1'b1;
                            end else begin
                                oc <= oc + 8'd1;
                            end
                        end else begin
                            oy <= oy + 8'd1;
                        end
                    end else begin
                        ox <= ox + 8'd1;
                    end
                end else if ({8'd0, kpos} + group_taps == kernel_taps) begin
                    acc <= acc_next;
                    kpos <= 0;
                    ic <= ic + 8'd1;
                end else begin
                    acc <= acc_next;
                    kpos <= kpos + group_taps[7:0];
                end
            end
        end
    end
endmodule

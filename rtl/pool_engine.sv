`timescale 1ns/1ps

// Floor-mode KxK max pool with stride. LANES taps of a window are compared per
// cycle, and the maximum is retired on the cycle that accepts the last tap.
// A partial trailing window is dropped.
module pool_engine #(
    parameter integer LANES = 1,
    parameter integer SYNC_READ = 0
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire [7:0]         cfg_channels,
    input  wire [7:0]         cfg_in_h,
    input  wire [7:0]         cfg_in_w,
    input  wire [7:0]         cfg_k,
    input  wire [7:0]         cfg_stride,
    output reg                busy,
    output reg                done,
    output reg [15:0]         in_addr [0:LANES-1],
    input  wire signed [7:0]  in_data [0:LANES-1],
    output reg                out_we,
    output reg [15:0]         out_addr,
    output reg signed [7:0]   out_data
);
    localparam [1:0] IDLE = 0, READ = 1, WAIT_READ = 2;

    reg [1:0] phase;
    reg [7:0] tap;
    reg [7:0] channel, oy, ox;
    reg signed [7:0] running_max;
    wire [15:0] out_h_full = ({8'd0, cfg_in_h} - {8'd0, cfg_k}) / {8'd0, cfg_stride} + 16'd1;
    wire [15:0] out_w_full = ({8'd0, cfg_in_w} - {8'd0, cfg_k}) / {8'd0, cfg_stride} + 16'd1;
    wire [7:0] out_h = out_h_full[7:0];
    wire [7:0] out_w = out_w_full[7:0];
    wire [7:0] window = cfg_k * cfg_k;
    wire [7:0] group_taps = pool_group(tap, window);

    function automatic [7:0] pool_group;
        input [7:0] base;
        input [7:0] span;
        reg [7:0] left;
        begin
            if (span > base)
                left = span - base;
            else
                left = 0;
            pool_group = (left > LANES[7:0]) ? LANES[7:0] : left;
        end
    endfunction

    integer lane;
    reg [7:0] active;
    reg [7:0] cursor, ty, tx;
    reg use_l, group_any;
    reg signed [7:0] group_max;
    reg signed [15:0] y_l, x_l;

    always @(*) begin
        active = pool_group(tap, window);
        group_max = -8'sd128;
        group_any = 1'b0;
        for (lane = 0; lane < LANES; lane = lane + 1) begin
            use_l = (cfg_k != 0) && (lane[7:0] < active);
            if (use_l) begin
                cursor = tap + lane[7:0];
                ty = cursor / cfg_k;
                tx = cursor - ty * cfg_k;
                y_l = {8'd0, oy} * {8'd0, cfg_stride} + {8'd0, ty};
                x_l = {8'd0, ox} * {8'd0, cfg_stride} + {8'd0, tx};
                in_addr[lane] = (channel * cfg_in_h + y_l[7:0]) * cfg_in_w + x_l[7:0];
            end else begin
                in_addr[lane] = 16'd0;
            end
            if (use_l && (!group_any || in_data[lane] > group_max)) begin
                group_max = in_data[lane];
                group_any = 1'b1;
            end
        end
    end

    reg signed [7:0] chosen;

    always @(posedge clk) begin
        if (!rst_n) begin
            phase <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            out_we <= 1'b0;
            out_addr <= 0;
            out_data <= 0;
            tap <= 0;
            channel <= 0; oy <= 0; ox <= 0;
            running_max <= 0;
        end else begin
            done <= 1'b0;
            out_we <= 1'b0;
            if (start && phase == IDLE) begin
                if (LANES < 1 || LANES > 9)
                    $fatal(1, "pool LANES must be 1..9");
                busy <= 1'b1;
                phase <= READ;
                tap <= 0;
                channel <= 0; oy <= 0; ox <= 0;
            end else if (phase == READ) begin
                if (SYNC_READ) begin
                    // The address is presented during READ. A synchronous
                    // feature RAM updates in_data on this edge, so consume it
                    // on the following WAIT_READ edge.
                    phase <= WAIT_READ;
                end else begin
                    chosen = group_max;
                    if (tap != 0 && running_max > chosen)
                        chosen = running_max;
                    if (tap + group_taps == window) begin
                        out_we <= 1'b1;
                        out_data <= chosen;
                        out_addr <= (channel * out_h + oy) * out_w + ox;
                        tap <= 0;
                        if (ox + 8'd1 == out_w) begin
                            ox <= 0;
                            if (oy + 8'd1 == out_h) begin
                                oy <= 0;
                                if (channel + 8'd1 == cfg_channels) begin
                                    channel <= 0;
                                    phase <= IDLE;
                                    busy <= 1'b0;
                                    done <= 1'b1;
                                end else begin
                                    channel <= channel + 8'd1;
                                end
                            end else begin
                                oy <= oy + 8'd1;
                            end
                        end else begin
                            ox <= ox + 8'd1;
                        end
                    end else begin
                        running_max <= chosen;
                        tap <= tap + group_taps;
                    end
                end
            end else if (phase == WAIT_READ) begin
                chosen = group_max;
                if (tap != 0 && running_max > chosen)
                    chosen = running_max;
                if (tap + group_taps == window) begin
                    out_we <= 1'b1;
                    out_data <= chosen;
                    out_addr <= (channel * out_h + oy) * out_w + ox;
                    tap <= 0;
                    if (ox + 8'd1 == out_w) begin
                        ox <= 0;
                        if (oy + 8'd1 == out_h) begin
                            oy <= 0;
                            if (channel + 8'd1 == cfg_channels) begin
                                channel <= 0;
                                phase <= IDLE;
                                busy <= 1'b0;
                                done <= 1'b1;
                            end else begin
                                channel <= channel + 1'b1;
                                phase <= READ;
                            end
                        end else begin
                            oy <= oy + 1'b1;
                            phase <= READ;
                        end
                    end else begin
                        ox <= ox + 1'b1;
                        phase <= READ;
                    end
                end else begin
                    running_max <= chosen;
                    tap <= tap + group_taps;
                    phase <= READ;
                end
            end
        end
    end
endmodule

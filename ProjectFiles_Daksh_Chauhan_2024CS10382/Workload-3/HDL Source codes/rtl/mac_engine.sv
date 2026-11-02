`timescale 1ns/1ps

module mac_engine #(
    parameter integer L = 64,
    parameter integer P = 16,
    parameter integer AW = 17,
    parameter integer RW = 20,
    parameter integer PACK = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire [7:0]         cfg_in_h,
    input  wire [7:0]         cfg_in_w,
    input  wire [15:0]        cfg_out_c,
    input  wire [7:0]         cfg_out_h,
    input  wire [7:0]         cfg_out_w,
    input  wire [7:0]         cfg_stride,
    input  wire [7:0]         cfg_pad,
    input  wire               cfg_relu,
    input  wire [15:0]        cfg_groups,
    input  wire [RW-1:0]      cfg_tap_base,
    input  wire [RW-1:0]      cfg_w_base,
    input  wire [RW-1:0]      cfg_coef_base,
    input  wire signed [23:0] cfg_row_step,
    input  wire signed [23:0] cfg_row_start,
    input  wire [7:0]         cfg_pool_s,
    input  wire [AW-1:0]      cfg_pool_w,
    input  wire [AW-1:0]      cfg_ocg_step,
    output reg                busy,
    output reg                done,
    output wire [RW-1:0]      tap_addr,
    input  wire [L*32-1:0]    tap_data,
    output wire [RW-1:0]      w_addr,
    input  wire [P*L*8-1:0]   w_data,
    output wire [RW-1:0]      coef_addr,
    input  wire [P*32-1:0]    bias_data,
    input  wire [P*32-1:0]    mult_data,
    input  wire [P*8-1:0]     shift_data,
    output reg  [L*AW-1:0]    act_addr,
    input  wire [L*8-1:0]     act_data,
    output reg                out_valid,
    output reg  [P-1:0]       out_mask,
    output reg  [AW-1:0]      out_chbase,
    output reg  [AW-1:0]      out_pix,
    output reg  [7:0]         out_qy,
    output reg  [7:0]         out_ry,
    output reg  [7:0]         out_qx,
    output reg  [7:0]         out_rx,
    output reg  [AW-1:0]      out_qrow,
    output reg  [P*8-1:0]     out_data
);
    integer l, p;

    reg               issuing;
    reg [15:0]        ocg, n_ocg, g;
    reg [7:0]         oy, ox, qy, ry, qx, rx;
    reg signed [15:0] y0, x0;
    reg signed [23:0] row_base;
    reg [AW-1:0]      pix, qrow, chbase;
    reg [RW-1:0]      w_row, ocg_row;

    wire last_g = (g + 16'd1 == cfg_groups);
    wire last_x = (ox + 8'd1 == cfg_out_w);
    wire last_y = (oy + 8'd1 == cfg_out_h);
    wire last_c = (ocg + 16'd1 == n_ocg);

    assign tap_addr = cfg_tap_base + g;
    assign w_addr = w_row;
    assign coef_addr = cfg_coef_base + ocg;

    reg               b_valid, b_first, b_last, b_final;
    reg signed [15:0] b_y0, b_x0;
    reg signed [23:0] b_base;
    reg [15:0]        b_ocg;
    reg [AW-1:0]      b_pix, b_qrow, b_chbase;
    reg [7:0]         b_qy, b_ry, b_qx, b_rx;

    reg [L-1:0]       lane_ok;
    reg [31:0]        entry;
    reg signed [15:0] ly, lx;
    reg signed [23:0] laddr;
    always @(*) begin
        for (l = 0; l < L; l = l + 1) begin
            entry = tap_data[l*32 +: 32];
            ly = b_y0 + $signed({12'd0, entry[23:20]});
            lx = b_x0 + $signed({12'd0, entry[27:24]});
            lane_ok[l] = b_valid && entry[31] &&
                         ly >= 0 && ly < $signed({8'd0, cfg_in_h}) &&
                         lx >= 0 && lx < $signed({8'd0, cfg_in_w});
            laddr = b_base + $signed({4'd0, entry[19:0]});
            act_addr[l*AW +: AW] = lane_ok[l] ? laddr[AW-1:0] : {AW{1'b0}};
        end
    end

    reg               c_valid, c_first, c_last, c_final;
    reg [L-1:0]       c_mask;
    reg [P*L*8-1:0]   c_w;
    reg [P*32-1:0]    c_bias, c_mult;
    reg [P*8-1:0]     c_shift;
    reg [15:0]        c_ocg;
    reg [AW-1:0]      c_pix, c_qrow, c_chbase;
    reg [7:0]         c_qy, c_ry, c_qx, c_rx;

    localparam integer N = (L <= 1) ? 1 : (1 << $clog2(L));
    wire [P*32-1:0] partial;
    genvar gc, gt;
    wire signed [15:0] prodv [0:P*L-1];
    generate
        for (gc = 0; gc < P; gc = gc + 1) begin : mul_col
            for (gt = 0; gt < L; gt = gt + 1) begin : mul_lane
                if (PACK != 0 && (gc % 2) == 0 && gc + 1 < P) begin : packed_pair
                    wire signed [7:0]  wa = c_w[(gc*L + gt)*8 +: 8];
                    wire signed [7:0]  wb = c_w[((gc+1)*L + gt)*8 +: 8];
                    wire signed [25:0] wpk = $signed({wb, 18'd0}) + $signed({{18{wa[7]}}, wa});
                    wire signed [33:0] full = $signed(act_data[gt*8 +: 8]) * wpk;
                    assign prodv[gc*L + gt] = full[15:0];
                    assign prodv[(gc+1)*L + gt] = $signed(full[33:18]) + $signed({1'b0, full[17]});
                end else if (!(PACK != 0 && (gc % 2) == 1)) begin : single
                    assign prodv[gc*L + gt] = $signed(act_data[gt*8 +: 8]) * $signed(c_w[(gc*L + gt)*8 +: 8]);
                end
            end
        end
        for (gc = 0; gc < P; gc = gc + 1) begin : column
            wire signed [31:0] node [1:2*N-1];
            for (gt = 0; gt < N; gt = gt + 1) begin : leaf
                if (gt < L) begin : used
                    wire signed [15:0] product = prodv[gc*L + gt];
                    assign node[N + gt] = c_mask[gt] ? product : 32'sd0;
                end else begin : unused
                    assign node[N + gt] = 32'sd0;
                end
            end
            for (gt = N - 1; gt >= 1; gt = gt - 1) begin : sum
                assign node[gt] = node[2*gt] + node[2*gt + 1];
            end
            if (N == 1) begin : single
                assign partial[gc*32 +: 32] = node[1];
            end else begin : tree
                assign partial[gc*32 +: 32] = node[1];
            end
        end
    endgenerate

    reg               d_valid, d_first, d_last, d_final;
    reg [P*32-1:0]    d_partial;
    reg [P*32-1:0]    d_bias, d_mult;
    reg [P*8-1:0]     d_shift;
    reg [15:0]        d_ocg;
    reg [AW-1:0]      d_pix, d_qrow, d_chbase;
    reg [7:0]         d_qy, d_ry, d_qx, d_rx;
    reg [P*32-1:0]    acc;

    reg               e_valid, e_final;
    reg [P*32-1:0]    e_sum;
    reg [P*32-1:0]    e_mult;
    reg [P*8-1:0]     e_shift;
    reg [15:0]        e_ocg;
    reg [AW-1:0]      e_pix, e_qrow, e_chbase;
    reg [7:0]         e_qy, e_ry, e_qx, e_rx;

    wire [P*8-1:0] requant_y;
    genvar gp;
    generate
        for (gp = 0; gp < P; gp = gp + 1) begin : rq
            requant_relu unit (
                .acc(e_sum[gp*32 +: 32]),
                .multiplier(e_mult[gp*32 +: 32]),
                .shift(e_shift[gp*8 +: 8]),
                .relu(cfg_relu),
                .result(requant_y[gp*8 +: 8])
            );
        end
    endgenerate

    reg signed [31:0] sum_now;

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            done <= 1'b0;
            issuing <= 1'b0;
            b_valid <= 1'b0;
            c_valid <= 1'b0;
            d_valid <= 1'b0;
            e_valid <= 1'b0;
            out_valid <= 1'b0;
            b_final <= 1'b0;
            c_final <= 1'b0;
            d_final <= 1'b0;
            e_final <= 1'b0;
        end else begin
            done <= 1'b0;

            if (start && !busy) begin
                busy <= 1'b1;
                issuing <= 1'b1;
                n_ocg <= (cfg_out_c + P - 1) / P;
                ocg <= 0; g <= 0; oy <= 0; ox <= 0;
                qy <= 0; ry <= 0; qx <= 0; rx <= 0;
                y0 <= -$signed({8'd0, cfg_pad});
                x0 <= -$signed({8'd0, cfg_pad});
                row_base <= cfg_row_start;
                pix <= 0; qrow <= 0; chbase <= 0;
                w_row <= cfg_w_base;
                ocg_row <= cfg_w_base;
            end else if (issuing) begin
                if (!last_g) begin
                    g <= g + 16'd1;
                    w_row <= w_row + 1'b1;
                end else begin
                    g <= 0;
                    w_row <= ocg_row;
                    if (!last_x) begin
                        ox <= ox + 8'd1;
                        x0 <= x0 + $signed({8'd0, cfg_stride});
                        pix <= pix + 1'b1;
                        if (rx + 8'd1 == cfg_pool_s) begin
                            rx <= 0;
                            qx <= qx + 8'd1;
                        end else begin
                            rx <= rx + 8'd1;
                        end
                    end else begin
                        ox <= 0; rx <= 0; qx <= 0;
                        x0 <= -$signed({8'd0, cfg_pad});
                        if (!last_y) begin
                            oy <= oy + 8'd1;
                            y0 <= y0 + $signed({8'd0, cfg_stride});
                            row_base <= row_base + cfg_row_step;
                            pix <= pix + 1'b1;
                            if (ry + 8'd1 == cfg_pool_s) begin
                                ry <= 0;
                                qy <= qy + 8'd1;
                                qrow <= qrow + cfg_pool_w;
                            end else begin
                                ry <= ry + 8'd1;
                            end
                        end else begin
                            oy <= 0; ry <= 0; qy <= 0; qrow <= 0; pix <= 0;
                            y0 <= -$signed({8'd0, cfg_pad});
                            row_base <= cfg_row_start;
                            if (!last_c) begin
                                ocg <= ocg + 16'd1;
                                chbase <= chbase + cfg_ocg_step;
                                ocg_row <= ocg_row + cfg_groups;
                                w_row <= ocg_row + cfg_groups;
                            end else begin
                                issuing <= 1'b0;
                            end
                        end
                    end
                end
            end

            b_valid <= issuing;
            b_first <= (g == 0);
            b_last <= last_g;
            b_final <= issuing && last_g && last_x && last_y && last_c;
            b_y0 <= y0;
            b_x0 <= x0;
            b_base <= row_base + x0;
            b_ocg <= ocg;
            b_pix <= pix; b_qrow <= qrow; b_chbase <= chbase;
            b_qy <= qy; b_ry <= ry; b_qx <= qx; b_rx <= rx;

            c_valid <= b_valid;
            c_first <= b_first;
            c_last <= b_last;
            c_final <= b_final;
            c_mask <= lane_ok;
            c_w <= w_data;
            c_bias <= bias_data;
            c_mult <= mult_data;
            c_shift <= shift_data;
            c_ocg <= b_ocg;
            c_pix <= b_pix; c_qrow <= b_qrow; c_chbase <= b_chbase;
            c_qy <= b_qy; c_ry <= b_ry; c_qx <= b_qx; c_rx <= b_rx;

            d_valid <= c_valid;
            d_first <= c_first;
            d_last <= c_last;
            d_final <= c_final;
            d_partial <= partial;
            d_bias <= c_bias;
            d_mult <= c_mult;
            d_shift <= c_shift;
            d_ocg <= c_ocg;
            d_pix <= c_pix; d_qrow <= c_qrow; d_chbase <= c_chbase;
            d_qy <= c_qy; d_ry <= c_ry; d_qx <= c_qx; d_rx <= c_rx;

            e_valid <= d_valid && d_last;
            e_final <= d_valid && d_final;
            for (p = 0; p < P; p = p + 1) begin
                sum_now = (d_first ? 32'sd0 : $signed(acc[p*32 +: 32])) + $signed(d_partial[p*32 +: 32]);
                if (d_valid)
                    acc[p*32 +: 32] <= sum_now;
                e_sum[p*32 +: 32] <= sum_now + $signed(d_bias[p*32 +: 32]);
            end
            e_mult <= d_mult;
            e_shift <= d_shift;
            e_ocg <= d_ocg;
            e_pix <= d_pix; e_qrow <= d_qrow; e_chbase <= d_chbase;
            e_qy <= d_qy; e_ry <= d_ry; e_qx <= d_qx; e_rx <= d_rx;

            out_valid <= e_valid;
            out_data <= requant_y;
            for (p = 0; p < P; p = p + 1)
                out_mask[p] <= (e_ocg * P + p) < cfg_out_c;
            out_chbase <= e_chbase;
            out_pix <= e_pix;
            out_qy <= e_qy; out_ry <= e_ry; out_qx <= e_qx; out_rx <= e_rx;
            out_qrow <= e_qrow;
            if (e_valid && e_final) begin
                busy <= 1'b0;
                done <= 1'b1;
            end
        end
    end
endmodule


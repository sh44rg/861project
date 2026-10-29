`timescale 1ns/1ps

// Fused max-pool on the conv write path (layer fusion, Alwani et al., MICRO 2016).
//
// Conv outputs arrive in raster order per channel. Output (oy, ox) belongs to
// pool window (py, px) when 0 <= oy - py*s < k (same for x). The engine tracks
// qy = oy / s and ry = oy % s incrementally, so the candidate windows are
// py = qy - jy for jy < SPAN, valid when ry + jy*s < k. A window's first
// contributor in raster order is (py*s, px*s): it overwrites, later
// contributors keep the maximum. No full-size conv map is ever stored.
module pool_fuse #(
    parameter integer P = 16,
    parameter integer AW = 17,
    parameter integer SPAN = 2
) (
    input  wire                     valid,
    input  wire [P-1:0]             mask,
    input  wire [AW-1:0]            chbase,
    input  wire [AW-1:0]            plane,
    input  wire [7:0]               qy,
    input  wire [7:0]               ry,
    input  wire [7:0]               qx,
    input  wire [7:0]               rx,
    input  wire [AW-1:0]            qrow,
    input  wire [7:0]               pool_k,
    input  wire [7:0]               pool_s,
    input  wire [7:0]               pool_h,
    input  wire [7:0]               pool_w,
    input  wire [P*8-1:0]           data,
    input  wire [P*SPAN*SPAN*8-1:0] old_data,
    output reg  [P*SPAN*SPAN-1:0]   we,
    output reg  [P*SPAN*SPAN*AW-1:0] addr,
    output reg  [P*SPAN*SPAN*8-1:0] wdata
);
    integer p, jy, jx;
    reg ok_y, ok_x, first;
    reg signed [7:0] value, previous;

    always @(*) begin
        for (p = 0; p < P; p = p + 1) begin
            for (jy = 0; jy < SPAN; jy = jy + 1) begin
                for (jx = 0; jx < SPAN; jx = jx + 1) begin
                    ok_y = ({8'd0, ry} + jy * pool_s < pool_k) && (qy >= jy) && (qy - jy < pool_h);
                    ok_x = ({8'd0, rx} + jx * pool_s < pool_k) && (qx >= jx) && (qx - jx < pool_w);
                    we[(p * SPAN + jy) * SPAN + jx] = valid && mask[p] && ok_y && ok_x;
                    addr[((p * SPAN + jy) * SPAN + jx) * AW +: AW] = chbase + p * plane + qrow - jy * pool_w + qx - jx;
                    first = (ry == 0) && (jy == 0) && (rx == 0) && (jx == 0);
                    value = data[p*8 +: 8];
                    previous = old_data[((p * SPAN + jy) * SPAN + jx) * 8 +: 8];
                    wdata[((p * SPAN + jy) * SPAN + jx) * 8 +: 8] = (first || value > previous) ? value : previous;
                end
            end
        end
    end
endmodule

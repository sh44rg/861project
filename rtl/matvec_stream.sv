`timescale 1ns/1ps

// One shared INT8 matvec. The caller selects a matrix by base_w / base_coeff
// and supplies that matrix's lane-banked weights. Lane b of chunk c in row r
// is bank index base_w + r * ceil(in_dim / LANES) + c, matching pack_transformer.py.
// in_dim need not be a multiple of LANES: the final chunk of each row is
// zero-padded in the banks and its unused lanes are masked, so the padding
// weights and x_mem entries past in_dim never contribute.
// Requantization matches matvec_engine.
module matvec_stream #(
    parameter integer MAX_IN = 32,
    parameter integer MAX_OUT = 32,
    parameter integer LANES = 4,
    parameter integer WEIGHT_AW = 16,
    // EXTERNAL_X=1: the input vector is not copied into x_mem. The engine
    // drives x_rd_idx (one index per lane) and reads x_rd_data combinationally
    // from the caller's buffer, which must stay stable while busy. This saves
    // in_dim cycles per matvec and the x_mem register file.
    parameter integer EXTERNAL_X = 0
) (
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          start,
    input  wire [15:0]                   cfg_in_dim,
    input  wire [15:0]                   cfg_out_dim,
    input  wire [WEIGHT_AW-1:0]          base_w,
    input  wire [15:0]                   base_coeff,
    input  wire                          x_we,
    input  wire [$clog2(MAX_IN)-1:0]     x_addr,
    input  wire signed [7:0]             x_data,
    // Per-lane buses are packed (lane n in bits [n*W +: W]) so the module is
    // synthesisable by tools without unpacked-array port support (Yosys).
    output wire [LANES*16-1:0]           x_rd_idx,
    input  wire [LANES*8-1:0]            x_rd_data,
    output wire [LANES*WEIGHT_AW-1:0]    w_addr,
    input  wire [LANES*8-1:0]            w_data,
    output wire [15:0]                   coeff_addr,
    input  wire signed [31:0]            coeff_mult,
    input  wire [7:0]                    coeff_shift,
    output reg                           busy,
    output reg                           done,
    output reg                           out_valid,
    output reg [$clog2(MAX_OUT)-1:0]     out_index,
    output reg signed [7:0]              out_data
);
    reg signed [7:0] x_mem [0:MAX_IN-1];
    reg [15:0] row = 0, chunk = 0;
    reg [15:0] in_dim_r = 0, out_dim_r = 0, chunks_r = 1, base_c_r = 0;
    reg [WEIGHT_AW-1:0] base_w_r = 0;
    reg signed [63:0] accumulator;
    reg signed [63:0] cycle_sum;
    reg signed [63:0] next_accumulator;
    integer lane;
    integer input_index;
    reg signed [15:0] prod;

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

    function automatic signed [7:0] requantize;
        input signed [63:0] acc;
        input signed [31:0] multiplier;
        input [7:0] shift;
        reg signed [63:0] product;
        reg signed [63:0] magnitude;
        reg signed [63:0] rounded;
        begin
            product = acc * multiplier;
            magnitude = (product < 0) ? -product : product;
            if (shift == 0)
                rounded = magnitude;
            else
                rounded = (magnitude + (64'sd1 << (shift - 1))) >>> shift;
            if (product < 0)
                rounded = -rounded;
            if (rounded > 127)
                requantize = 8'sd127;
            else if (rounded < -128)
                requantize = -8'sd128;
            else
                requantize = rounded[7:0];
        end
    endfunction

    assign coeff_addr = base_c_r + row;

    genvar gi;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : lane_addr
            assign w_addr[gi*WEIGHT_AW +: WEIGHT_AW] = base_w_r + row * chunks_r + chunk;
            assign x_rd_idx[gi*16 +: 16] = chunk * LANES + gi;
        end
    endgenerate

    always @(*) begin
        cycle_sum = 0;
        for (lane = 0; lane < LANES; lane = lane + 1) begin
            input_index = chunk * LANES + lane;
            prod = 0;
            if (input_index < in_dim_r)
                prod = mul8($signed(w_data[lane*8 +: 8]),
                            EXTERNAL_X ? $signed(x_rd_data[lane*8 +: 8]) : x_mem[input_index]);
            cycle_sum = cycle_sum + {{48{prod[15]}}, prod};
        end
        next_accumulator = accumulator + cycle_sum;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            done <= 1'b0;
            out_valid <= 1'b0;
            out_index <= 0;
            out_data <= 0;
            row <= 0;
            chunk <= 0;
            accumulator <= 0;
            in_dim_r <= 0;
            out_dim_r <= 0;
            chunks_r <= 0;
            base_w_r <= 0;
            base_c_r <= 0;
        end else begin
            done <= 1'b0;
            out_valid <= 1'b0;
            if (x_we)
                x_mem[x_addr] <= x_data;
            if (start && !busy) begin
`ifndef SYNTHESIS
                if (cfg_in_dim == 0 || cfg_out_dim == 0 ||
                    cfg_in_dim > MAX_IN || cfg_out_dim > MAX_OUT)
                    $fatal(1, "illegal matvec shape in=%0d out=%0d", cfg_in_dim, cfg_out_dim);
`endif
                busy <= 1'b1;
                row <= 0;
                chunk <= 0;
                accumulator <= 0;
                in_dim_r <= cfg_in_dim;
                out_dim_r <= cfg_out_dim;
                chunks_r <= (cfg_in_dim + LANES[15:0] - 16'd1) / LANES[15:0];
                base_w_r <= base_w;
                base_c_r <= base_coeff;
            end else if (busy) begin
                if (chunk + 16'd1 == chunks_r) begin
                    out_valid <= 1'b1;
                    out_index <= row[$clog2(MAX_OUT)-1:0];
                    out_data <= requantize(next_accumulator, coeff_mult, coeff_shift);
                    accumulator <= 0;
                    chunk <= 0;
                    if (row + 16'd1 == out_dim_r) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                        row <= 0;
                    end else begin
                        row <= row + 16'd1;
                    end
                end else begin
                    accumulator <= next_accumulator;
                    chunk <= chunk + 16'd1;
                end
            end
        end
    end
endmodule

`timescale 1ns/1ps

// One shared INT8 matvec. The caller selects a matrix by base_w / base_coeff
// and supplies that matrix's lane-banked weights. Lane b of chunk c in row r
// is bank index base_w + r * ceil(in_dim / LANES) + c, matching pack_transformer.py.
// in_dim need not be a multiple of LANES: the final chunk of each row is
// zero-padded in the banks and its unused lanes are masked, so the padding
// weights and x_mem entries past in_dim never contribute.
// Requantization matches matvec_engine.
//
// ROWS > 1 computes ROWS output rows at once (LANES * ROWS multipliers, ROWS
// accumulators and requantisers). Rows are processed in groups of ROWS; group
// g holds rows g*ROWS .. g*ROWS+ROWS-1 and takes ceil(in_dim / LANES) cycles,
// after which all ROWS results are presented together on out_vec (row g*ROWS+s
// in bits [s*8 +: 8]; out_index is the first row; out_data is out_vec[7:0]).
//   * cfg_out_dim must be a multiple of ROWS.
//   * Weight bank s*LANES + l holds lane l of the rows with row % ROWS == s, so
//     the ROWS rows of a group are read in parallel without duplicating any
//     weight. Bank word index is base_w + g * ceil(in_dim / LANES) + c, the same
//     address for every bank (pack_transformer.py --rows writes this layout).
//   * Coefficients are read ROWS at a time: coeff_addr[s*16 +: 16] is the
//     multiplier/shift address of row g*ROWS+s.
// TOKENS > 1 applies the same weights to TOKENS input vectors at once (prompt batching):
// the weight banks, their addresses and the coefficients are shared, while every token has
// its own operand stream (x_rd_data[(t*LANES + l)*8 +: 8] is lane l of token t), its own
// ROWS accumulators and requantisers, and its own results (out_vec[(t*ROWS + s)*8 +: 8]).
// It needs EXTERNAL_X = 1. out_data is token 0, slot 0.
// With ROWS = 1 and TOKENS = 1 every port reduces to the original single-row interface.
module matvec_stream #(
    parameter integer MAX_IN = 32,
    parameter integer MAX_OUT = 32,
    parameter integer LANES = 4,
    parameter integer WEIGHT_AW = 16,
    // EXTERNAL_X=1: the input vector is not copied into x_mem. The engine
    // drives x_rd_idx (one index per lane) and reads x_rd_data combinationally
    // from the caller's buffer, which must stay stable while busy. This saves
    // in_dim cycles per matvec and the x_mem register file.
    parameter integer EXTERNAL_X = 0,
    parameter integer ROWS = 1,
    parameter integer TOKENS = 1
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
    input  wire [TOKENS*LANES*8-1:0]     x_rd_data,
    // weight banks: bank s*LANES + l (row slot s, lane l)
    output wire [LANES*ROWS*WEIGHT_AW-1:0] w_addr,
    input  wire [LANES*ROWS*8-1:0]       w_data,
    output wire [ROWS*16-1:0]            coeff_addr,
    input  wire [ROWS*32-1:0]            coeff_mult,   // row slot s: signed [s*32 +: 32]
    input  wire [ROWS*8-1:0]             coeff_shift,
    output reg                           busy,
    output reg                           done,
    output reg                           out_valid,
    output reg [$clog2(MAX_OUT)-1:0]     out_index,
    output reg signed [7:0]              out_data,
    output reg [TOKENS*ROWS*8-1:0]       out_vec
);
    reg signed [7:0] x_mem [0:MAX_IN-1];
    reg [15:0] group = 0, chunk = 0;
    reg [15:0] in_dim_r = 0, groups_r = 0, chunks_r = 1, base_c_r = 0;
    reg [WEIGHT_AW-1:0] base_w_r = 0;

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

`ifndef SYNTHESIS
    initial begin
        if (TOKENS < 1 || (TOKENS > 1 && !EXTERNAL_X))
            $fatal(1, "matvec_stream: TOKENS > 1 needs EXTERNAL_X = 1");
    end
`endif

    wire last_chunk = busy && (chunk + 16'd1 == chunks_r);
    wire [WEIGHT_AW-1:0] word_addr = base_w_r + group * chunks_r + chunk;

    // The same word address in every bank; the x index depends on the lane only.
    genvar gi;
    generate
        for (gi = 0; gi < LANES * ROWS; gi = gi + 1) begin : bank_addr
            assign w_addr[gi*WEIGHT_AW +: WEIGHT_AW] = word_addr;
        end
        for (gi = 0; gi < LANES; gi = gi + 1) begin : lane_idx
            assign x_rd_idx[gi*16 +: 16] = chunk * LANES + gi;
        end
        for (gi = 0; gi < ROWS; gi = gi + 1) begin : coeff_sel
            assign coeff_addr[gi*16 +: 16] = base_c_r + group * ROWS + gi;
        end
    endgenerate

    // Input operand of each lane for the current chunk (shared by all row slots of a token).
    wire [TOKENS*LANES*8-1:0] x_sel;
    generate
        for (gi = 0; gi < TOKENS * LANES; gi = gi + 1) begin : x_pick
            wire [15:0] input_index = chunk * LANES + (gi % LANES);
            assign x_sel[gi*8 +: 8] = EXTERNAL_X ? x_rd_data[gi*8 +: 8]
                                    : ((input_index < MAX_IN) ? x_mem[input_index] : 8'sd0);
        end
    endgenerate

    // One accumulator and one requantiser per (token, row slot); gs = token * ROWS + slot.
    wire [TOKENS*ROWS*8-1:0] rq_vec;
    genvar gs;
    generate
        for (gs = 0; gs < TOKENS * ROWS; gs = gs + 1) begin : slot
            localparam integer TOK = gs / ROWS;
            localparam integer SL = gs % ROWS;
            reg signed [63:0] accumulator = 0;
            reg signed [63:0] cycle_sum;
            reg signed [63:0] next_accumulator;
            reg signed [15:0] prod;
            integer lane;
            integer input_index;

            always @(*) begin
                cycle_sum = 0;
                for (lane = 0; lane < LANES; lane = lane + 1) begin
                    input_index = chunk * LANES + lane;
                    prod = 0;
                    if (input_index < in_dim_r)
                        prod = mul8($signed(w_data[(SL*LANES + lane)*8 +: 8]),
                                    $signed(x_sel[(TOK*LANES + lane)*8 +: 8]));
                    cycle_sum = cycle_sum + {{48{prod[15]}}, prod};
                end
                next_accumulator = accumulator + cycle_sum;
            end

            assign rq_vec[gs*8 +: 8] = requantize(next_accumulator,
                                                  $signed(coeff_mult[SL*32 +: 32]),
                                                  coeff_shift[SL*8 +: 8]);

            always @(posedge clk) begin
                if (!rst_n)
                    accumulator <= 0;
                else if (start && !busy)
                    accumulator <= 0;
                else if (busy) begin
                    if (last_chunk)
                        accumulator <= 0;
                    else
                        accumulator <= next_accumulator;
                end
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            done <= 1'b0;
            out_valid <= 1'b0;
            out_index <= 0;
            out_data <= 0;
            out_vec <= 0;
            group <= 0;
            chunk <= 0;
            in_dim_r <= 0;
            groups_r <= 0;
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
                    cfg_in_dim > MAX_IN || cfg_out_dim > MAX_OUT ||
                    cfg_out_dim % ROWS != 0)
                    $fatal(1, "illegal matvec shape in=%0d out=%0d rows=%0d", cfg_in_dim, cfg_out_dim, ROWS);
`endif
                busy <= 1'b1;
                group <= 0;
                chunk <= 0;
                in_dim_r <= cfg_in_dim;
                groups_r <= cfg_out_dim / ROWS;
                chunks_r <= (cfg_in_dim + LANES[15:0] - 16'd1) / LANES[15:0];
                base_w_r <= base_w;
                base_c_r <= base_coeff;
            end else if (busy) begin
                if (last_chunk) begin
                    out_valid <= 1'b1;
                    out_index <= group * ROWS;
                    out_vec <= rq_vec;
                    out_data <= rq_vec[7:0];
                    chunk <= 0;
                    if (group + 16'd1 == groups_r) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                        group <= 0;
                    end else begin
                        group <= group + 16'd1;
                    end
                end else begin
                    chunk <= chunk + 16'd1;
                end
            end
        end
    end
endmodule

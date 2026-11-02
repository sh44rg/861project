`timescale 1ns/1ps

module matvec_stream #(
    parameter integer MAX_IN = 32,
    parameter integer MAX_OUT = 32,
    parameter integer LANES = 4,
    parameter integer WEIGHT_AW = 16,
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
    output wire [LANES*16-1:0]           x_rd_idx,
    input  wire [TOKENS*LANES*8-1:0]     x_rd_data,
    output wire [LANES*ROWS*WEIGHT_AW-1:0] w_addr,
    input  wire [LANES*ROWS*8-1:0]       w_data,
    output wire [ROWS*16-1:0]            coeff_addr,
    input  wire [ROWS*32-1:0]            coeff_mult,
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

    wire [TOKENS*LANES*8-1:0] x_sel;
    generate
        for (gi = 0; gi < TOKENS * LANES; gi = gi + 1) begin : x_pick
            wire [15:0] input_index = chunk * LANES + (gi % LANES);
            assign x_sel[gi*8 +: 8] = EXTERNAL_X ? x_rd_data[gi*8 +: 8]
                                    : ((input_index < MAX_IN) ? x_mem[input_index] : 8'sd0);
        end
    endgenerate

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


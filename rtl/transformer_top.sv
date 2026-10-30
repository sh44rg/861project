`timescale 1ns/1ps

// One-token Llama-style top for the deterministic demo geometry.
// One matvec_stream, one rmsnorm_unit, and one rope_stream are reused.
// One attention_unit is instantiated per layer and KV head so each cache stays private.
// op_sequencer supplies the layer operation list. The host presents one token
// per start; the KV cache and position survive across starts until reset.
module transformer_top #(
    parameter integer DIM = 16,
    parameter integer HIDDEN = 32,
    parameter integer N_LAYERS = 2,
    parameter integer N_HEADS = 4,
    parameter integer N_KV_HEADS = 2,
    parameter integer VOCAB = 32,
    parameter integer SEQ = 16,
    parameter integer LANES = 4,
    parameter integer CACHE_BITS = 8,
    parameter W0_FILE = "build/demo/top/w.lane0.mem",
    parameter W1_FILE = "build/demo/top/w.lane1.mem",
    parameter W2_FILE = "build/demo/top/w.lane2.mem",
    parameter W3_FILE = "build/demo/top/w.lane3.mem",
    parameter MULT_FILE = "build/demo/top/multiplier.mem",
    parameter SHIFT_FILE = "build/demo/top/shift.mem",
    parameter EMBED_FILE = "build/demo/top/embedding.mem",
    parameter ROPE_COS_FILE = "build/demo/top/rope_cos.mem",
    parameter ROPE_SIN_FILE = "build/demo/top/rope_sin.mem",
    parameter SILU_FILE = "build/demo/top/silu.mem",
    parameter EXP_FILE = "build/vectors/attention_exp.mem"
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire [15:0]        token_id,
    output wire               busy,
    output reg                done,
    output reg [31:0]         cycle_count,
    output reg [((SEQ <= 256) ? 7 : $clog2(SEQ)-1):0] position,
    output reg                logit_valid,
    output reg [15:0]         logit_index,
    output reg signed [7:0]   logit_data,
    output reg                token_valid,
    output reg [15:0]         next_token
);
    localparam integer KV_DIM = DIM * N_KV_HEADS / N_HEADS;
    localparam integer MAX_MV_OUT = (VOCAB > HIDDEN) ? VOCAB : HIDDEN;
    localparam integer HEAD_DIM = DIM / N_HEADS;
    localparam integer PAIRS = HEAD_DIM / 2;
    localparam integer Q_PER_KV = N_HEADS / N_KV_HEADS;
    localparam integer SCORE_DIV = 8;

    localparam integer BW_Q = DIM * (DIM / LANES);
    localparam integer BW_K = KV_DIM * (DIM / LANES);
    localparam integer BW_V = KV_DIM * (DIM / LANES);
    localparam integer BW_O = DIM * (DIM / LANES);
    localparam integer BW_1 = HIDDEN * (DIM / LANES);
    localparam integer BW_2 = DIM * (HIDDEN / LANES);
    localparam integer BW_3 = HIDDEN * (DIM / LANES);
    localparam integer LAYER_BANK = BW_Q + BW_K + BW_V + BW_O + BW_1 + BW_2 + BW_3;
    localparam integer BANK_DEPTH = N_LAYERS * LAYER_BANK + VOCAB * (DIM / LANES);
    localparam integer WEIGHT_AW = (BANK_DEPTH <= 1) ? 1 : $clog2(BANK_DEPTH);

    localparam integer LAYER_COEFF = DIM + KV_DIM + KV_DIM + DIM + HIDDEN + DIM + HIDDEN;
    localparam integer COEFF_DEPTH = N_LAYERS * LAYER_COEFF + VOCAB;

    localparam integer S_IDLE = 0, S_EMBED = 1, S_SEQ = 2, S_WAIT = 3, S_ARM = 4;
    localparam integer S_RMS_LOAD = 5, S_RMS_RUN = 6;
    localparam integer S_MV_LOAD = 7, S_MV_RUN = 8;
    localparam integer S_ROPE_COS = 9, S_ROPE_LOAD = 10, S_ROPE_RUN = 11;
    localparam integer S_ATTN = 12, S_SILU = 13, S_ADD = 14, S_PULSE = 15, S_HOLD = 16;

    localparam integer W_RMS = 0, W_QKV = 1, W_ATTN = 2, W_OUT = 3;
    localparam integer W_UP = 4, W_DOWN = 5, W_CLASS = 6, W_ARG = 7;

    localparam integer SRC_NORM = 0, SRC_ATTN = 1, SRC_HID = 2;
    localparam integer DST_Q = 0, DST_K = 1, DST_V = 2, DST_PROJ = 3;
    localparam integer DST_GATE = 4, DST_UP = 5, DST_LOGIT = 6;

    localparam [3:0] OP_ATTN_NORM = 0, OP_QKV = 1, OP_ATTENTION = 2, OP_OUT = 3;
    localparam [3:0] OP_FFN_NORM = 4, OP_UP = 5, OP_DOWN = 6;
    localparam [3:0] OP_FINAL = 8, OP_CLASS = 9, OP_ARG = 10;

    reg signed [7:0] w0 [0:BANK_DEPTH-1];
    reg signed [7:0] w1 [0:BANK_DEPTH-1];
    reg signed [7:0] w2 [0:BANK_DEPTH-1];
    reg signed [7:0] w3 [0:BANK_DEPTH-1];
    reg signed [31:0] mult_mem [0:COEFF_DEPTH-1];
    reg [7:0] shift_mem [0:COEFF_DEPTH-1];
    reg signed [7:0] embedding [0:VOCAB*DIM-1];
    reg signed [15:0] rope_cos [0:SEQ*PAIRS-1];
    reg signed [15:0] rope_sin [0:SEQ*PAIRS-1];
    reg signed [15:0] silu_lut [0:255];

    reg signed [7:0] x_buf [0:DIM-1];
    reg signed [7:0] norm_buf [0:DIM-1];
    reg signed [7:0] q_buf [0:DIM-1];
    reg signed [7:0] k_buf [0:KV_DIM-1];
    reg signed [7:0] v_buf [0:KV_DIM-1];
    reg signed [7:0] attn_buf [0:DIM-1];
    reg signed [7:0] proj_buf [0:DIM-1];
    reg signed [7:0] gate_buf [0:HIDDEN-1];
    reg signed [7:0] up_buf [0:HIDDEN-1];
    reg signed [7:0] hidden_buf [0:HIDDEN-1];

    reg [4:0] state;
    reg [2:0] work;
    reg [2:0] phase;
    reg [15:0] token_q;
    reg [WEIGHT_AW-1:0] base_w;
    reg [15:0] base_c, cfg_in, cfg_out;
    reg is_class, do_argmax;
    reg [2:0] mat_id, src, dst;
    reg [3:0] latched_op;
    reg [7:0] latched_layer;
    integer elem;
    integer kv_i, q_local, attn_phase;
    reg rope_k;
    reg [7:0] rope_base;

    reg seq_start, op_ready, engine_done;
    wire seq_busy, seq_done, op_valid;
    wire [3:0] op_code;
    wire [$clog2(N_LAYERS+1)-1:0] layer_index;

    reg rms_start, rms_x_we;
    reg [$clog2(DIM)-1:0] rms_x_addr;
    reg signed [7:0] rms_x_data;
    wire rms_busy, rms_done, rms_out_valid;
    wire [$clog2(DIM)-1:0] rms_out_index;
    wire signed [7:0] rms_out_data;

    reg mv_start, mv_x_we;
    reg [$clog2(HIDDEN)-1:0] mv_x_addr;
    reg signed [7:0] mv_x_data;
    wire [WEIGHT_AW-1:0] w_addr [0:LANES-1];
    wire signed [7:0] w_data [0:LANES-1];
    wire [15:0] coeff_addr;
    wire mv_busy, mv_done, mv_out_valid;
    wire [$clog2(MAX_MV_OUT)-1:0] mv_out_index;
    wire signed [7:0] mv_out_data;

    reg rope_start, rope_x_we, rope_cos_we, rope_sin_we;
    reg [$clog2(HEAD_DIM)-1:0] rope_x_addr;
    reg [$clog2(PAIRS)-1:0] rope_pair_addr;
    reg signed [7:0] rope_x_data;
    reg signed [15:0] rope_cos_data, rope_sin_data;
    wire rope_busy, rope_done, rope_out_valid;
    wire [$clog2(HEAD_DIM)-1:0] rope_out_index;
    wire signed [7:0] rope_out_data;

    reg attn_q_we, attn_kv_we, attn_start;
    reg [$clog2(HEAD_DIM)-1:0] attn_index;
    reg signed [7:0] attn_q_data, attn_k_data, attn_v_data;
    wire [$clog2(SEQ+1)-1:0] context_len = position + 1'b1;
    localparam integer N_ATTN = N_LAYERS * N_KV_HEADS;
    wire [N_ATTN-1:0] a_done, a_out_valid;
    wire [$clog2(HEAD_DIM)-1:0] a_out_index [0:N_ATTN-1];
    wire signed [7:0] a_out_data [0:N_ATTN-1];
    wire [$clog2(N_ATTN)-1:0] attn_slot = layer_index * N_KV_HEADS + kv_i;
    wire attn_done = a_done[attn_slot];
    wire attn_out_valid = a_out_valid[attn_slot];
    wire [$clog2(HEAD_DIM)-1:0] attn_out_index = a_out_index[attn_slot];
    wire signed [7:0] attn_out_data = a_out_data[attn_slot];
    genvar ai;
    wire [15:0] arg_index = mv_out_index;
    wire signed [7:0] arg_unused;

    reg arg_start;
    wire arg_result_valid;
    wire [15:0] arg_result_index;
    wire arg_feed = do_argmax && mv_out_valid;
    integer i;

    assign busy = (state != S_IDLE);

    function integer bank_off;
        input integer id;
        begin
            case (id)
                0: bank_off = 0;
                1: bank_off = BW_Q;
                2: bank_off = BW_Q + BW_K;
                3: bank_off = BW_Q + BW_K + BW_V;
                4: bank_off = BW_Q + BW_K + BW_V + BW_O;
                5: bank_off = BW_Q + BW_K + BW_V + BW_O + BW_1;
                6: bank_off = BW_Q + BW_K + BW_V + BW_O + BW_1 + BW_2;
                default: bank_off = 0;
            endcase
        end
    endfunction

    function integer coeff_off;
        input integer id;
        begin
            case (id)
                0: coeff_off = 0;
                1: coeff_off = DIM;
                2: coeff_off = DIM + KV_DIM;
                3: coeff_off = DIM + KV_DIM + KV_DIM;
                4: coeff_off = DIM + KV_DIM + KV_DIM + DIM;
                5: coeff_off = DIM + KV_DIM + KV_DIM + DIM + HIDDEN;
                6: coeff_off = DIM + KV_DIM + KV_DIM + DIM + HIDDEN + DIM;
                default: coeff_off = 0;
            endcase
        end
    endfunction

    function integer mat_in_dim;
        input integer id;
        begin
            mat_in_dim = (id == 5) ? HIDDEN : DIM;
        end
    endfunction

    function integer mat_out_dim;
        input integer id;
        begin
            case (id)
                1, 2: mat_out_dim = KV_DIM;
                4, 6: mat_out_dim = HIDDEN;
                default: mat_out_dim = DIM;
            endcase
        end
    endfunction

    function automatic signed [7:0] silu_apply;
        input signed [7:0] up_v;
        input signed [7:0] gate_v;
        reg [7:0] lut_index;
        reg signed [15:0] activated;
        reg signed [31:0] product, magnitude, rounded;
        begin
            lut_index = $unsigned(gate_v) + 8'd128;
            activated = silu_lut[lut_index];
            product = $signed(up_v) * activated;
            magnitude = product < 0 ? -product : product;
            rounded = (magnitude + 32'sd16) >>> 5;
            if (product < 0)
                rounded = -rounded;
            if (rounded > 127)
                silu_apply = 8'sd127;
            else if (rounded < -128)
                silu_apply = -8'sd128;
            else
                silu_apply = rounded[7:0];
        end
    endfunction

    function automatic signed [7:0] clip_add;
        input signed [7:0] a;
        input signed [7:0] b;
        reg signed [15:0] sum;
        begin
            sum = a + b;
            if (sum > 127)
                clip_add = 8'sd127;
            else if (sum < -128)
                clip_add = -8'sd128;
            else
                clip_add = sum[7:0];
        end
    endfunction

    initial begin
        if (LANES < 1 || LANES > 4 || (CACHE_BITS != 4 && CACHE_BITS != 8) ||
            DIM % N_HEADS != 0 || N_HEADS % N_KV_HEADS != 0 ||
            DIM % LANES != 0 || HIDDEN % LANES != 0 || HEAD_DIM < 2 || HEAD_DIM % 2 != 0)
            $fatal(1, "transformer_top geometry is not supported");
        $readmemh(W0_FILE, w0);
        $readmemh(W1_FILE, w1);
        $readmemh(W2_FILE, w2);
        $readmemh(W3_FILE, w3);
        $readmemh(MULT_FILE, mult_mem);
        $readmemh(SHIFT_FILE, shift_mem);
        $readmemh(EMBED_FILE, embedding);
        $readmemh(ROPE_COS_FILE, rope_cos);
        $readmemh(ROPE_SIN_FILE, rope_sin);
        $readmemh(SILU_FILE, silu_lut);
    end

    genvar wi;
    generate
        for (wi = 0; wi < LANES; wi = wi + 1) begin : weight_lane
            if (wi == 0) assign w_data[wi] = w0[w_addr[wi]];
            else if (wi == 1) assign w_data[wi] = w1[w_addr[wi]];
            else if (wi == 2) assign w_data[wi] = w2[w_addr[wi]];
            else if (wi == 3) assign w_data[wi] = w3[w_addr[wi]];
        end
    endgenerate

    op_sequencer #(.N_LAYERS(N_LAYERS)) sequencer (
        .clk(clk), .rst_n(rst_n), .start(seq_start),
        .op_ready(op_ready), .engine_done(engine_done),
        .busy(seq_busy), .done(seq_done), .op_valid(op_valid),
        .op_code(op_code), .layer_index(layer_index)
    );

    rmsnorm_unit #(.DIM(DIM), .NORM_SCALE(32)) norm (
        .clk(clk), .rst_n(rst_n), .start(rms_start),
        .x_we(rms_x_we), .x_addr(rms_x_addr), .x_data(rms_x_data),
        .busy(rms_busy), .done(rms_done),
        .out_valid(rms_out_valid), .out_index(rms_out_index), .out_data(rms_out_data)
    );

    matvec_stream #(.MAX_IN(HIDDEN), .MAX_OUT(MAX_MV_OUT),
                    .LANES(LANES), .WEIGHT_AW(WEIGHT_AW)) matvec (
        .clk(clk), .rst_n(rst_n), .start(mv_start),
        .cfg_in_dim(cfg_in), .cfg_out_dim(cfg_out),
        .base_w(base_w), .base_coeff(base_c),
        .x_we(mv_x_we), .x_addr(mv_x_addr), .x_data(mv_x_data),
        .w_addr(w_addr), .w_data(w_data),
        .coeff_addr(coeff_addr),
        .coeff_mult(mult_mem[coeff_addr]),
        .coeff_shift(shift_mem[coeff_addr]),
        .busy(mv_busy), .done(mv_done),
        .out_valid(mv_out_valid), .out_index(mv_out_index), .out_data(mv_out_data)
    );

    rope_stream #(.DIM(HEAD_DIM)) rope (
        .clk(clk), .rst_n(rst_n), .start(rope_start),
        .x_we(rope_x_we), .x_addr(rope_x_addr), .x_data(rope_x_data),
        .cos_we(rope_cos_we), .cos_addr(rope_pair_addr), .cos_data(rope_cos_data),
        .sin_we(rope_sin_we), .sin_addr(rope_pair_addr), .sin_data(rope_sin_data),
        .busy(rope_busy), .done(rope_done),
        .out_valid(rope_out_valid), .out_index(rope_out_index), .out_data(rope_out_data)
    );

    generate
        for (ai = 0; ai < N_ATTN; ai = ai + 1) begin : attn
            attention_unit #(
                .HEAD_DIM(HEAD_DIM), .MAX_CONTEXT(SEQ), .SCORE_DIVISOR(SCORE_DIV),
                .CACHE_BITS(CACHE_BITS),
                .EXP_LUT_FILE(EXP_FILE)
            ) u (
                .clk(clk), .rst_n(rst_n),
                .q_we(attn_q_we && attn_slot == ai), .q_index(attn_index), .q_data(attn_q_data),
                .kv_we(attn_kv_we && attn_slot == ai),
                .kv_position(position[$clog2(SEQ)-1:0]), .kv_index(attn_index),
                .k_data(attn_k_data), .v_data(attn_v_data),
                .start(attn_start && attn_slot == ai), .context_len(context_len),
                .busy(), .done(a_done[ai]),
                .out_valid(a_out_valid[ai]), .out_index(a_out_index[ai]), .out_data(a_out_data[ai])
            );
        end
    endgenerate

    argmax_unit #(.INDEX_WIDTH(16)) argmax (
        .clk(clk), .rst_n(rst_n), .start(arg_start),
        .in_valid(arg_feed), .in_index(arg_index), .in_data(mv_out_data),
        .in_last(arg_feed && arg_index == VOCAB - 1),
        .result_valid(arg_result_valid), .result_index(arg_result_index),
        .result_value(arg_unused)
    );

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            done <= 1'b0;
            token_valid <= 1'b0;
            next_token <= 0;
            logit_valid <= 1'b0;
            logit_index <= 0;
            logit_data <= 0;
            cycle_count <= 0;
            position <= 0;
            seq_start <= 1'b0;
            op_ready <= 1'b0;
            engine_done <= 1'b0;
            rms_start <= 1'b0;
            rms_x_we <= 1'b0;
            mv_start <= 1'b0;
            mv_x_we <= 1'b0;
            rope_start <= 1'b0;
            rope_x_we <= 1'b0;
            rope_cos_we <= 1'b0;
            rope_sin_we <= 1'b0;
            attn_q_we <= 1'b0;
            attn_kv_we <= 1'b0;
            attn_start <= 1'b0;
            arg_start <= 1'b0;
            do_argmax <= 1'b0;
            work <= 0;
            phase <= 0;
            elem <= 0;
        end else begin
            done <= 1'b0;
            token_valid <= 1'b0;
            logit_valid <= 1'b0;
            seq_start <= 1'b0;
            op_ready <= 1'b0;
            engine_done <= 1'b0;
            rms_start <= 1'b0;
            rms_x_we <= 1'b0;
            mv_start <= 1'b0;
            mv_x_we <= 1'b0;
            rope_start <= 1'b0;
            rope_x_we <= 1'b0;
            rope_cos_we <= 1'b0;
            rope_sin_we <= 1'b0;
            attn_q_we <= 1'b0;
            attn_kv_we <= 1'b0;
            attn_start <= 1'b0;
            arg_start <= 1'b0;
            if (state != S_IDLE)
                cycle_count <= cycle_count + 32'd1;

            if (rms_out_valid)
                norm_buf[rms_out_index] <= rms_out_data;
            if (mv_out_valid) begin
                case (dst)
                    DST_Q: q_buf[mv_out_index] <= mv_out_data;
                    DST_K: k_buf[mv_out_index] <= mv_out_data;
                    DST_V: v_buf[mv_out_index] <= mv_out_data;
                    DST_PROJ: proj_buf[mv_out_index] <= mv_out_data;
                    DST_GATE: gate_buf[mv_out_index] <= mv_out_data;
                    DST_UP: up_buf[mv_out_index] <= mv_out_data;
                    DST_LOGIT: begin
                        logit_valid <= 1'b1;
                        logit_index <= arg_index;
                        logit_data <= mv_out_data;
                    end
                    default: begin
                    end
                endcase
            end
            if (rope_out_valid) begin
                if (rope_k)
                    k_buf[rope_base + rope_out_index] <= rope_out_data;
                else
                    q_buf[rope_base + rope_out_index] <= rope_out_data;
            end
            if (attn_out_valid)
                attn_buf[(kv_i * Q_PER_KV + q_local) * HEAD_DIM + attn_out_index] <= attn_out_data;

            case (state)
                S_IDLE: if (start) begin
                    token_q <= token_id;
                    cycle_count <= 0;
                    state <= S_EMBED;
                end
                S_EMBED: begin
                    for (i = 0; i < DIM; i = i + 1)
                        x_buf[i] <= embedding[token_q * DIM + i];
                    state <= S_SEQ;
                end
                S_SEQ: begin
                    seq_start <= 1'b1;
                    state <= S_WAIT;
                end
                S_WAIT: begin
                    if (seq_done) begin
                        token_valid <= 1'b1;
                        done <= 1'b1;
                        position <= position + 8'd1;
                        state <= S_HOLD;
                    end else if (op_valid) begin
                        op_ready <= 1'b1;
                        latched_op <= op_code;
                        latched_layer <= layer_index;
                        state <= S_ARM;
                    end
                end
                S_ARM: begin
                    phase <= 0;
                    elem <= 0;
                    kv_i <= 0;
                    q_local <= 0;
                    attn_phase <= 0;
                    is_class <= 1'b0;
                    do_argmax <= 1'b0;
                    case (latched_op)
                        OP_ATTN_NORM, OP_FFN_NORM, OP_FINAL: begin
                            work <= W_RMS;
                            state <= S_RMS_LOAD;
                        end
                        OP_QKV: begin
                            work <= W_QKV;
                            mat_id <= 0;
                            src <= SRC_NORM;
                            dst <= DST_Q;
                            state <= S_MV_LOAD;
                        end
                        OP_ATTENTION: begin
                            work <= W_ATTN;
                            state <= S_ATTN;
                        end
                        OP_OUT: begin
                            work <= W_OUT;
                            mat_id <= 3;
                            src <= SRC_ATTN;
                            dst <= DST_PROJ;
                            state <= S_MV_LOAD;
                        end
                        OP_UP: begin
                            work <= W_UP;
                            mat_id <= 4;
                            src <= SRC_NORM;
                            dst <= DST_GATE;
                            state <= S_MV_LOAD;
                        end
                        OP_DOWN: begin
                            work <= W_DOWN;
                            mat_id <= 5;
                            src <= SRC_HID;
                            dst <= DST_PROJ;
                            state <= S_MV_LOAD;
                        end
                        OP_CLASS: begin
                            work <= W_CLASS;
                            is_class <= 1'b1;
                            do_argmax <= 1'b1;
                            src <= SRC_NORM;
                            dst <= DST_LOGIT;
                            state <= S_MV_LOAD;
                        end
                        OP_ARG: state <= S_PULSE;
                        default: state <= S_PULSE;
                    endcase
                end
                S_RMS_LOAD: begin
                    if (elem < DIM) begin
                        rms_x_we <= 1'b1;
                        rms_x_addr <= elem[$clog2(DIM)-1:0];
                        rms_x_data <= x_buf[elem];
                        elem <= elem + 1;
                    end else begin
                        rms_start <= 1'b1;
                        state <= S_RMS_RUN;
                    end
                end
                S_RMS_RUN: if (rms_done)
                    state <= S_PULSE;
                S_MV_LOAD: begin
                    if (elem == 0) begin
                        if (is_class) begin
                            base_w <= N_LAYERS * LAYER_BANK;
                            base_c <= N_LAYERS * LAYER_COEFF;
                            cfg_in <= DIM;
                            cfg_out <= VOCAB;
                        end else begin
                            base_w <= latched_layer * LAYER_BANK + bank_off(mat_id);
                            base_c <= latched_layer * LAYER_COEFF + coeff_off(mat_id);
                            cfg_in <= mat_in_dim(mat_id);
                            cfg_out <= mat_out_dim(mat_id);
                        end
                    end
                    if (elem < (is_class ? DIM : mat_in_dim(mat_id))) begin
                        mv_x_we <= 1'b1;
                        mv_x_addr <= elem[$clog2(HIDDEN)-1:0];
                        case (src)
                            SRC_ATTN: mv_x_data <= attn_buf[elem];
                            SRC_HID: mv_x_data <= hidden_buf[elem];
                            default: mv_x_data <= norm_buf[elem];
                        endcase
                        elem <= elem + 1;
                    end else begin
                        mv_start <= 1'b1;
                        if (do_argmax)
                            arg_start <= 1'b1;
                        state <= S_MV_RUN;
                    end
                end
                S_MV_RUN: begin
                    if (do_argmax && arg_result_valid) begin
                        next_token <= arg_result_index;
                        do_argmax <= 1'b0;
                        state <= S_PULSE;
                    end else if (!do_argmax && mv_done) begin
                        elem <= 0;
                        if (work == W_QKV && phase < 2) begin
                            phase <= phase + 1'b1;
                            mat_id <= phase + 1'b1;
                            dst <= (phase == 0) ? DST_K : DST_V;
                            state <= S_MV_LOAD;
                        end else if (work == W_QKV) begin
                            state <= S_ROPE_COS;
                        end else if (work == W_UP && phase == 0) begin
                            phase <= 1;
                            mat_id <= 6;
                            dst <= DST_UP;
                            state <= S_MV_LOAD;
                        end else if (work == W_UP) begin
                            state <= S_SILU;
                        end else if (work == W_OUT || work == W_DOWN) begin
                            state <= S_ADD;
                        end else begin
                            state <= S_PULSE;
                        end
                    end
                end
                S_ROPE_COS: begin
                    if (elem < PAIRS) begin
                        rope_cos_we <= 1'b1;
                        rope_sin_we <= 1'b1;
                        rope_pair_addr <= elem[$clog2(PAIRS)-1:0];
                        rope_cos_data <= rope_cos[position * PAIRS + elem];
                        rope_sin_data <= rope_sin[position * PAIRS + elem];
                        elem <= elem + 1;
                    end else begin
                        elem <= 0;
                        phase <= 0;
                        rope_k <= 1'b0;
                        rope_base <= 0;
                        state <= S_ROPE_LOAD;
                    end
                end
                S_ROPE_LOAD: begin
                    if (elem < HEAD_DIM) begin
                        rope_x_we <= 1'b1;
                        rope_x_addr <= elem[$clog2(HEAD_DIM)-1:0];
                        if (rope_k)
                            rope_x_data <= k_buf[rope_base + elem];
                        else
                            rope_x_data <= q_buf[rope_base + elem];
                        elem <= elem + 1;
                    end else begin
                        rope_start <= 1'b1;
                        state <= S_ROPE_RUN;
                    end
                end
                S_ROPE_RUN: if (rope_done) begin
                    elem <= 0;
                    if (!rope_k && phase + 1 < N_HEADS) begin
                        phase <= phase + 1'b1;
                        rope_base <= (phase + 1) * HEAD_DIM;
                        state <= S_ROPE_LOAD;
                    end else if (!rope_k) begin
                        rope_k <= 1'b1;
                        phase <= 0;
                        rope_base <= 0;
                        state <= S_ROPE_LOAD;
                    end else if (phase + 1 < N_KV_HEADS) begin
                        phase <= phase + 1'b1;
                        rope_base <= (phase + 1) * HEAD_DIM;
                        state <= S_ROPE_LOAD;
                    end else begin
                        state <= S_PULSE;
                    end
                end
                S_ATTN: begin
                    case (attn_phase)
                        0: begin
                            if (elem < HEAD_DIM) begin
                                attn_kv_we <= 1'b1;
                                attn_index <= elem[$clog2(HEAD_DIM)-1:0];
                                attn_k_data <= k_buf[kv_i * HEAD_DIM + elem];
                                attn_v_data <= v_buf[kv_i * HEAD_DIM + elem];
                                elem <= elem + 1;
                            end else begin
                                elem <= 0;
                                attn_phase <= 1;
                            end
                        end
                        1: attn_phase <= 2;
                        2: begin
                            if (elem < HEAD_DIM) begin
                                attn_q_we <= 1'b1;
                                attn_index <= elem[$clog2(HEAD_DIM)-1:0];
                                attn_q_data <= q_buf[(kv_i * Q_PER_KV + q_local) * HEAD_DIM + elem];
                                elem <= elem + 1;
                            end else begin
                                elem <= 0;
                                attn_phase <= 3;
                            end
                        end
                        3: attn_phase <= 4;
                        4: begin
                            attn_start <= 1'b1;
                            attn_phase <= 5;
                        end
                        default: if (attn_done) begin
                            if (q_local + 1 < Q_PER_KV) begin
                                q_local <= q_local + 1;
                                elem <= 0;
                                attn_phase <= 2;
                            end else if (kv_i + 1 < N_KV_HEADS) begin
                                kv_i <= kv_i + 1;
                                q_local <= 0;
                                elem <= 0;
                                attn_phase <= 0;
                            end else begin
                                state <= S_PULSE;
                            end
                        end
                    endcase
                end
                S_SILU: begin
                    for (i = 0; i < HIDDEN; i = i + 1)
                        hidden_buf[i] <= silu_apply(up_buf[i], gate_buf[i]);
                    state <= S_PULSE;
                end
                S_ADD: begin
                    for (i = 0; i < DIM; i = i + 1)
                        x_buf[i] <= clip_add(x_buf[i], proj_buf[i]);
                    state <= S_PULSE;
                end
                S_PULSE: begin
                    engine_done <= 1'b1;
                    state <= S_WAIT;
                end
                S_HOLD: state <= S_IDLE;
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule

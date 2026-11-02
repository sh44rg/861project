`timescale 1ns/1ps

// Llama-style top level, sized for the fixed demo geometry. One forward pass per start
// (BATCH > 1: up to BATCH consecutive tokens per start, see below).
// One matvec_stream and one rmsnorm_unit are reused; RoPE is applied to Q/K as the matvec streams them out.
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
    // Arithmetic constants. These must match the model's calibrated scales;
    // the exporter writes the right values (model.json, top_params.json).
    parameter integer NORM_SCALE = 32,
    parameter integer SCORE_DIV = 8,
    parameter integer SILU_SHIFT = 5,
    // RMSNorm elements normalised per cycle (must divide DIM; 1 = original)
    parameter integer RMS_OPC = 1,
    // Output rows computed per matvec cycle. 1 = original. ROWS > 1 must be even and
    // divide every output dimension (DIM, KV_DIM, HIDDEN, VOCAB); it needs the weight
    // banks packed with the same ROWS (pack_transformer.py --rows).
    parameter integer ROWS = 1,
    // Prompt batching. BATCH > 1 lets one start carry up to BATCH consecutive tokens
    // (batch_n of them) through every layer together: the matvec applies each weight
    // to all BATCH operand vectors at once (BATCH x the multipliers and requantisers,
    // no extra weight banks), while norm, attention and SiLU run once per token on the
    // existing units, in order, so every token sees exactly the K/V of the tokens
    // before it. Results are identical to feeding the tokens one by one. Needs ROWS > 1.
    parameter integer BATCH = 1,
    // Weight bank b is the file W_PREFIX + b + ".mem" (w.lane0.mem, ...). b = s * LANES + lane
    // for row slot s; with ROWS = 1 that is just the lane.
    parameter W_PREFIX = "build/demo/top/w.lane",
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
    // token_id[t*16 +: 16] is the id of token t of the batch, at position `position` + t.
    // batch_n (1..BATCH, sampled on start) is how many tokens this start carries. The
    // head (final norm, classifier, argmax) works on the LAST token of the batch only:
    // logit_* and next_token are its logits and argmax. A batch of several tokens is
    // meant for prompt tokens, normally with skip_head = 1 except for the last chunk.
    input  wire [BATCH*16-1:0] token_id,
    input  wire [7:0]         batch_n,
    // 1 (sampled on start): run the layers only. No final norm, classifier or
    // argmax: no logits are streamed, next_token is left unchanged and
    // token_valid stays low. The KV cache and position advance as usual. Use it
    // for prompt tokens whose output is discarded.
    input  wire               skip_head,
    output wire               busy,
    output reg                done,
    output reg [31:0]         cycle_count,
    output reg [((SEQ <= 256) ? 7 : $clog2(SEQ)-1):0] position,
    output reg                logit_valid,
    output reg [15:0]         logit_index,
    output reg signed [7:0]   logit_data,
    // all ROWS logits of this cycle: logit_index + k is in bits [k*8 +: 8]; logit_data is [7:0]
    output reg [ROWS*8-1:0]   logit_vec,
    output reg                token_valid,
    output reg [15:0]         next_token
);
    localparam integer KV_DIM = DIM * N_KV_HEADS / N_HEADS;
    localparam integer MAX_MV_OUT = (VOCAB > HIDDEN) ? VOCAB : HIDDEN;
    localparam integer HEAD_DIM = DIM / N_HEADS;
    localparam integer PAIRS = HEAD_DIM / 2;
    localparam integer Q_PER_KV = N_HEADS / N_KV_HEADS;

    // Bank rows hold ceil(in_dim / LANES) chunks; the last chunk is zero padded.
    localparam integer CH_D = (DIM + LANES - 1) / LANES;
    localparam integer CH_H = (HIDDEN + LANES - 1) / LANES;
    localparam integer BW_Q = DIM * CH_D;
    localparam integer BW_K = KV_DIM * CH_D;
    localparam integer BW_V = KV_DIM * CH_D;
    localparam integer BW_O = DIM * CH_D;
    localparam integer BW_1 = HIDDEN * CH_D;
    localparam integer BW_2 = DIM * CH_H;
    localparam integer BW_3 = HIDDEN * CH_D;
    localparam integer LAYER_BANK = BW_Q + BW_K + BW_V + BW_O + BW_1 + BW_2 + BW_3;
    localparam integer BANK_DEPTH = N_LAYERS * LAYER_BANK + VOCAB * CH_D;   // rows * chunks words in all
    // ROWS row slots read different rows in the same cycle, so each of the LANES * ROWS banks
    // holds BANK_DEPTH / ROWS words and every bank uses the same word address.
    localparam integer NB = LANES * ROWS;
    localparam integer LAYER_BANK_R = LAYER_BANK / ROWS;
    localparam integer BANK_DEPTH_R = BANK_DEPTH / ROWS;
    localparam integer WEIGHT_AW = (BANK_DEPTH_R <= 1) ? 1 : $clog2(BANK_DEPTH_R);

    localparam integer LAYER_COEFF = DIM + KV_DIM + KV_DIM + DIM + HIDDEN + DIM + HIDDEN;
    localparam integer COEFF_DEPTH = N_LAYERS * LAYER_COEFF + VOCAB;

    localparam integer S_IDLE = 0, S_EMBED = 1, S_SEQ = 2, S_WAIT = 3, S_ARM = 4;
    localparam integer S_RMS_LOAD = 5, S_RMS_RUN = 6;
    localparam integer S_MV_LOAD = 7, S_MV_RUN = 8;
        localparam integer S_ATTN = 12, S_SILU = 13, S_ADD = 14, S_PULSE = 15, S_HOLD = 16;

    localparam integer W_RMS = 0, W_QKV = 1, W_ATTN = 2, W_OUT = 3;
    localparam integer W_UP = 4, W_DOWN = 5, W_CLASS = 6, W_ARG = 7;

    localparam integer SRC_NORM = 0, SRC_ATTN = 1, SRC_HID = 2;
    localparam integer DST_Q = 0, DST_K = 1, DST_V = 2, DST_PROJ = 3;
    localparam integer DST_GATE = 4, DST_UP = 5, DST_LOGIT = 6;

    localparam [3:0] OP_ATTN_NORM = 0, OP_QKV = 1, OP_ATTENTION = 2, OP_OUT = 3;
    localparam [3:0] OP_FFN_NORM = 4, OP_UP = 5, OP_DOWN = 6;
    localparam [3:0] OP_FINAL = 8, OP_CLASS = 9, OP_ARG = 10;

    reg signed [31:0] mult_mem [0:COEFF_DEPTH-1];
    reg [7:0] shift_mem [0:COEFF_DEPTH-1];
    reg signed [7:0] embedding [0:VOCAB*DIM-1];
    reg signed [15:0] rope_cos [0:SEQ*PAIRS-1];
    reg signed [15:0] rope_sin [0:SEQ*PAIRS-1];
    reg signed [15:0] silu_lut [0:255];

    // Activation buffers, token t at offset t * length (token 0 first, as with BATCH = 1).
    reg signed [7:0] x_buf [0:BATCH*DIM-1];
    reg signed [7:0] norm_buf [0:BATCH*DIM-1];
    reg signed [7:0] q_buf [0:BATCH*DIM-1];
    reg signed [7:0] k_buf [0:BATCH*KV_DIM-1];
    reg signed [7:0] v_buf [0:BATCH*KV_DIM-1];
    reg signed [7:0] attn_buf [0:BATCH*DIM-1];
    reg signed [7:0] proj_buf [0:BATCH*DIM-1];
    reg signed [7:0] gate_buf [0:BATCH*HIDDEN-1];
    reg signed [7:0] up_buf [0:BATCH*HIDDEN-1];
    reg signed [7:0] hidden_buf [0:BATCH*HIDDEN-1];

    reg [4:0] state;
    reg [2:0] work;
    reg [2:0] phase;
    reg [15:0] tok_q [0:BATCH-1];
    reg [7:0] bn_q;                  // tokens in this batch
    reg skip_q;
    reg [WEIGHT_AW-1:0] base_w;
    reg [15:0] base_c, cfg_in, cfg_out;
    reg is_class, do_argmax;
    reg [2:0] mat_id, src, dst;
    reg [3:0] latched_op;
    reg [7:0] latched_layer;
    integer elem;
    integer kv_i, q_local, attn_phase;
    integer tok_i;                   // token being handled by the per-token ops (norm, attention, SiLU)
    // tok_i as an index: a constant 0 when there is a single token, so BATCH = 1 adds no logic
    wire [15:0] tsel = (BATCH > 1) ? tok_i[15:0] : 16'd0;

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
    wire [RMS_OPC*8-1:0] rms_out_vec;

    reg mv_start, mv_x_we;
    reg [$clog2(HIDDEN)-1:0] mv_x_addr;
    reg signed [7:0] mv_x_data;
    wire [LANES*16-1:0] mv_x_rd_idx;
    wire [BATCH*LANES*8-1:0] mv_x_rd_data;
    wire [NB*WEIGHT_AW-1:0] w_addr;
    wire [NB*8-1:0] w_data;
    // RMSNorm input: the residual of token tok_i (the last token of the batch for the final norm)
    wire [BATCH*DIM*8-1:0] x_all_packed;
    genvar xp;
    generate
        for (xp = 0; xp < BATCH * DIM; xp = xp + 1) begin : pack_x
            assign x_all_packed[xp*8 +: 8] = x_buf[xp];
        end
    endgenerate
    wire [15:0] rms_in_tok = (BATCH == 1) ? 16'd0 : (latched_op == OP_FINAL) ? (bn_q - 8'd1) : tsel;
    wire [15:0] rms_out_tok = (latched_op == OP_FINAL) ? 16'd0 : tsel;   // final norm lands in slot 0
    wire [DIM*8-1:0] x_buf_packed = x_all_packed[rms_in_tok*DIM*8 +: DIM*8];
    wire [ROWS*16-1:0] coeff_addr;
    wire [ROWS*32-1:0] coeff_mult_bus;
    wire [ROWS*8-1:0] coeff_shift_bus;
    wire mv_busy, mv_done, mv_out_valid;
    wire [$clog2(MAX_MV_OUT)-1:0] mv_out_index;     // first row of the group
    wire signed [7:0] mv_out_data;
    wire [BATCH*ROWS*8-1:0] mv_out_vec;             // token t, row mv_out_index + k in bits [(t*ROWS + k)*8 +: 8]
    wire [ROWS*8-1:0] mv_out_vec0 = mv_out_vec[ROWS*8-1:0];     // token 0: the head and logits use it
    integer tk;
    integer rj;


    reg attn_q_we, attn_kv_we, attn_start;
    reg [$clog2(HEAD_DIM)-1:0] attn_index;
    reg [N_KV_HEADS-1:0] attn_done_seen;
    integer aj;
    wire [$clog2(SEQ+1)-1:0] context_len = position + tsel + 1'b1;
    wire [$clog2(SEQ)-1:0] kv_pos = position + tsel;
    localparam integer N_ATTN = N_LAYERS * N_KV_HEADS;
    wire [N_ATTN-1:0] a_done, a_out_valid;
    wire [$clog2(HEAD_DIM)-1:0] a_out_index [0:N_ATTN-1];
    wire signed [7:0] a_out_data [0:N_ATTN-1];
    // All KV-head units of the active layer run in parallel (they are
    // independent); each handles Q_PER_KV query heads one after another.
    reg [N_KV_HEADS-1:0] layer_done_bits;
    always @(*)
        for (aj = 0; aj < N_KV_HEADS; aj = aj + 1)
            layer_done_bits[aj] = a_done[layer_index * N_KV_HEADS + aj];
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
            rounded = (magnitude + (32'sd1 <<< (SILU_SHIFT - 1))) >>> SILU_SHIFT;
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

    // Q1.14 RoPE on one (even, odd) pair, identical to fixed.rope: symmetric
    // round-half-away shift by 14, saturated to INT8.
    function automatic signed [7:0] rope_sat;
        input signed [31:0] value;
        reg signed [31:0] magnitude, rounded;
        begin
            magnitude = value < 0 ? -value : value;
            rounded = (magnitude + 32'sd8192) >>> 14;
            if (value < 0) rounded = -rounded;
            if (rounded > 127) rope_sat = 8'sd127;
            else if (rounded < -128) rope_sat = -8'sd128;
            else rope_sat = rounded[7:0];
        end
    endfunction

    wire [$clog2(PAIRS)-1:0] rope_pair = (mv_out_index % HEAD_DIM) >> 1;
    wire signed [31:0] rc = rope_cos[position * PAIRS + rope_pair];
    wire signed [31:0] rs = rope_sin[position * PAIRS + rope_pair];
    wire signed [31:0] r_even = (dst == DST_Q) ? q_buf[mv_out_index - 1] : k_buf[mv_out_index - 1];
    wire signed [31:0] r_odd = mv_out_data;
    wire signed [7:0] rot_even = rope_sat(r_even * rc - r_odd * rs);
    wire signed [7:0] rot_odd  = rope_sat(r_even * rs + r_odd * rc);

    // ROWS >= 2 (even): a group holds whole (even, odd) pairs, so they are rotated together,
    // with the same formula as above. rot_vec[k*8 +: 8] is the rotated element of group row k.
    // With BATCH > 1 token t sits at position `position` + t, so it has its own cos / sin.
    wire [BATCH*ROWS*8-1:0] rot_vec;
    genvar rp;
    generate
        for (rp = 0; rp < BATCH * (ROWS / 2); rp = rp + 1) begin : rope_pairs
            localparam integer RT = rp / (ROWS / 2);           // token
            localparam integer RK = rp % (ROWS / 2);           // pair within the group
            wire [15:0] row_even = mv_out_index + 2 * RK;
            wire [$clog2(PAIRS)-1:0] pair_idx = (row_even % HEAD_DIM) >> 1;
            wire signed [31:0] cj = rope_cos[(position + RT) * PAIRS + pair_idx];
            wire signed [31:0] sj = rope_sin[(position + RT) * PAIRS + pair_idx];
            wire signed [31:0] ev = $signed(mv_out_vec[(RT*ROWS + 2*RK)*8 +: 8]);
            wire signed [31:0] od = $signed(mv_out_vec[(RT*ROWS + 2*RK + 1)*8 +: 8]);
            assign rot_vec[(RT*ROWS + 2*RK)*8 +: 8]   = rope_sat(ev * cj - od * sj);
            assign rot_vec[(RT*ROWS + 2*RK + 1)*8 +: 8] = rope_sat(ev * sj + od * cj);
        end
    endgenerate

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
        if (LANES < 1 || LANES > 64 || (CACHE_BITS != 4 && CACHE_BITS != 8) ||
            DIM % N_HEADS != 0 || N_HEADS % N_KV_HEADS != 0 ||
            HEAD_DIM < 2 || HEAD_DIM % 2 != 0 ||
            RMS_OPC < 1 || DIM % RMS_OPC != 0 ||
            BATCH < 1 || BATCH > 255 || (BATCH > 1 && ROWS < 2) ||
            ROWS < 1 || (ROWS > 1 && ROWS % 2 != 0) || DIM % ROWS != 0 || KV_DIM % ROWS != 0 ||
            HIDDEN % ROWS != 0 || VOCAB % ROWS != 0 ||
            NORM_SCALE < 1 || SCORE_DIV < 1 || SILU_SHIFT < 1 || SILU_SHIFT > 20)
            $fatal(1, "transformer_top geometry is not supported");
        $readmemh(MULT_FILE, mult_mem);
        $readmemh(SHIFT_FILE, shift_mem);
        $readmemh(EMBED_FILE, embedding);
        $readmemh(ROPE_COS_FILE, rope_cos);
        $readmemh(ROPE_SIN_FILE, rope_sin);
        $readmemh(SILU_FILE, silu_lut);
    end

    // Zero-copy matvec input: each lane reads the selected source buffer
    // directly (the buffers are not written while the matvec runs).
    genvar xi;
    generate
        for (xi = 0; xi < BATCH * LANES; xi = xi + 1) begin : x_read
            wire [15:0] idx = mv_x_rd_idx[(xi % LANES)*16 +: 16];
            localparam integer XT = xi / LANES;
            assign mv_x_rd_data[xi*8 +: 8] = (src == SRC_ATTN) ? attn_buf[XT*DIM + idx] :
                                             (src == SRC_HID)  ? hidden_buf[XT*HIDDEN + idx] :
                                                                 norm_buf[XT*DIM + idx];
        end
    endgenerate

    genvar wi;
    generate
        for (wi = 0; wi < NB; wi = wi + 1) begin : weight_lane
            reg signed [7:0] bank [0:BANK_DEPTH_R-1];
            initial $readmemh($sformatf("%s%0d.mem", W_PREFIX, wi), bank);
            assign w_data[wi*8 +: 8] = bank[w_addr[wi*WEIGHT_AW +: WEIGHT_AW]];
        end
    endgenerate

    genvar ci;
    generate
        for (ci = 0; ci < ROWS; ci = ci + 1) begin : coeff_rd
            assign coeff_mult_bus[ci*32 +: 32] = mult_mem[coeff_addr[ci*16 +: 16]];
            assign coeff_shift_bus[ci*8 +: 8] = shift_mem[coeff_addr[ci*16 +: 16]];
        end
    endgenerate

    op_sequencer #(.N_LAYERS(N_LAYERS)) sequencer (
        .clk(clk), .rst_n(rst_n), .start(seq_start), .skip_head(skip_q),
        .op_ready(op_ready), .engine_done(engine_done),
        .busy(seq_busy), .done(seq_done), .op_valid(op_valid),
        .op_code(op_code), .layer_index(layer_index)
    );

    rmsnorm_unit #(.DIM(DIM), .NORM_SCALE(NORM_SCALE), .EXTERNAL_X(1), .OPC(RMS_OPC)) norm (
        .clk(clk), .rst_n(rst_n), .start(rms_start),
        .x_we(rms_x_we), .x_addr(rms_x_addr), .x_data(rms_x_data), .x_ext(x_buf_packed),
        .busy(rms_busy), .done(rms_done),
        .out_valid(rms_out_valid), .out_index(rms_out_index), .out_data(rms_out_data), .out_vec(rms_out_vec)
    );

    matvec_stream #(.MAX_IN(HIDDEN), .MAX_OUT(MAX_MV_OUT),
                    .LANES(LANES), .WEIGHT_AW(WEIGHT_AW), .EXTERNAL_X(1), .ROWS(ROWS), .TOKENS(BATCH)) matvec (
        .clk(clk), .rst_n(rst_n), .start(mv_start),
        .cfg_in_dim(cfg_in), .cfg_out_dim(cfg_out),
        .base_w(base_w), .base_coeff(base_c),
        .x_we(mv_x_we), .x_addr(mv_x_addr), .x_data(mv_x_data),
        .x_rd_idx(mv_x_rd_idx), .x_rd_data(mv_x_rd_data),
        .w_addr(w_addr), .w_data(w_data),
        .coeff_addr(coeff_addr),
        .coeff_mult(coeff_mult_bus),
        .coeff_shift(coeff_shift_bus),
        .busy(mv_busy), .done(mv_done),
        .out_valid(mv_out_valid), .out_index(mv_out_index), .out_data(mv_out_data),
        .out_vec(mv_out_vec)
    );


    generate
        for (ai = 0; ai < N_ATTN; ai = ai + 1) begin : attn
            attention_unit #(
                .HEAD_DIM(HEAD_DIM), .MAX_CONTEXT(SEQ), .SCORE_DIVISOR(SCORE_DIV),
                .CACHE_BITS(CACHE_BITS),
                .EXP_LUT_FILE(EXP_FILE)
            ) u (
                .clk(clk), .rst_n(rst_n),
                .q_we(attn_q_we && layer_index == ai / N_KV_HEADS), .q_index(attn_index),
                .q_data(q_buf[tsel * DIM + ((ai % N_KV_HEADS) * Q_PER_KV + q_local) * HEAD_DIM + attn_index]),
                .kv_we(attn_kv_we && layer_index == ai / N_KV_HEADS),
                .kv_position(kv_pos), .kv_index(attn_index),
                .k_data(k_buf[tsel * KV_DIM + (ai % N_KV_HEADS) * HEAD_DIM + attn_index]),
                .v_data(v_buf[tsel * KV_DIM + (ai % N_KV_HEADS) * HEAD_DIM + attn_index]),
                .start(attn_start && layer_index == ai / N_KV_HEADS), .context_len(context_len),
                .busy(), .done(a_done[ai]),
                .out_valid(a_out_valid[ai]), .out_index(a_out_index[ai]), .out_data(a_out_data[ai])
            );
        end
    endgenerate

    argmax_unit #(.INDEX_WIDTH(16), .WIDTH(ROWS)) argmax (
        .clk(clk), .rst_n(rst_n), .start(arg_start),
        .in_valid(arg_feed), .in_index(arg_index), .in_data(mv_out_vec0),
        .in_last(arg_feed && arg_index == VOCAB - ROWS),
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
            logit_vec <= 0;
            cycle_count <= 0;
            position <= 0;
            skip_q <= 1'b0;
            bn_q <= 8'd1;
            tok_i <= 0;
            seq_start <= 1'b0;
            op_ready <= 1'b0;
            engine_done <= 1'b0;
            rms_start <= 1'b0;
            rms_x_we <= 1'b0;
            mv_start <= 1'b0;
            mv_x_we <= 1'b0;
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
            attn_q_we <= 1'b0;
            attn_kv_we <= 1'b0;
            attn_start <= 1'b0;
            arg_start <= 1'b0;
            if (state != S_IDLE)
                cycle_count <= cycle_count + 32'd1;

            if (rms_out_valid)
                for (aj = 0; aj < RMS_OPC; aj = aj + 1)
                    norm_buf[rms_out_tok * DIM + rms_out_index + aj] <= rms_out_vec[aj*8 +: 8];
            if (mv_out_valid) begin
                case (dst)
                    // Q and K are rotated as they stream out: the even element is
                    // stored raw, and the odd element completes the pair.
                    // ROWS > 1: the whole group arrives at once, pairs already complete
                    DST_Q: if (ROWS > 1) begin
                        for (tk = 0; tk < BATCH; tk = tk + 1)
                            for (rj = 0; rj < ROWS; rj = rj + 1)
                                q_buf[tk * DIM + mv_out_index + rj] <= rot_vec[(tk*ROWS + rj)*8 +: 8];
                    end else if (mv_out_index[0]) begin
                        q_buf[mv_out_index - 1] <= rot_even;
                        q_buf[mv_out_index] <= rot_odd;
                    end else q_buf[mv_out_index] <= mv_out_data;
                    DST_K: if (ROWS > 1) begin
                        for (tk = 0; tk < BATCH; tk = tk + 1)
                            for (rj = 0; rj < ROWS; rj = rj + 1)
                                k_buf[tk * KV_DIM + mv_out_index + rj] <= rot_vec[(tk*ROWS + rj)*8 +: 8];
                    end else if (mv_out_index[0]) begin
                        k_buf[mv_out_index - 1] <= rot_even;
                        k_buf[mv_out_index] <= rot_odd;
                    end else k_buf[mv_out_index] <= mv_out_data;
                    DST_V: for (tk = 0; tk < BATCH; tk = tk + 1)
                        for (rj = 0; rj < ROWS; rj = rj + 1)
                            v_buf[tk * KV_DIM + mv_out_index + rj] <= mv_out_vec[(tk*ROWS + rj)*8 +: 8];
                    DST_PROJ: for (tk = 0; tk < BATCH; tk = tk + 1)
                        for (rj = 0; rj < ROWS; rj = rj + 1)
                            proj_buf[tk * DIM + mv_out_index + rj] <= mv_out_vec[(tk*ROWS + rj)*8 +: 8];
                    DST_GATE: for (tk = 0; tk < BATCH; tk = tk + 1)
                        for (rj = 0; rj < ROWS; rj = rj + 1)
                            gate_buf[tk * HIDDEN + mv_out_index + rj] <= mv_out_vec[(tk*ROWS + rj)*8 +: 8];
                    DST_UP: for (tk = 0; tk < BATCH; tk = tk + 1)
                        for (rj = 0; rj < ROWS; rj = rj + 1)
                            up_buf[tk * HIDDEN + mv_out_index + rj] <= mv_out_vec[(tk*ROWS + rj)*8 +: 8];
                    DST_LOGIT: begin
                        logit_valid <= 1'b1;
                        logit_index <= arg_index;
                        logit_data <= mv_out_data;
                        logit_vec <= mv_out_vec0;
                    end
                    default: begin
                    end
                endcase
            end
            for (aj = 0; aj < N_KV_HEADS; aj = aj + 1)
                if (a_out_valid[layer_index * N_KV_HEADS + aj])
                    attn_buf[tsel * DIM + (aj * Q_PER_KV + q_local) * HEAD_DIM + a_out_index[layer_index * N_KV_HEADS + aj]]
                        <= a_out_data[layer_index * N_KV_HEADS + aj];

            case (state)
                S_IDLE: if (start) begin
`ifndef SYNTHESIS
                    if (batch_n == 0 || batch_n > BATCH)
                        $fatal(1, "batch_n %0d outside 1..%0d", batch_n, BATCH);
`endif
                    for (tk = 0; tk < BATCH; tk = tk + 1)
                        tok_q[tk] <= token_id[tk*16 +: 16];
                    bn_q <= batch_n;
                    skip_q <= skip_head;
                    cycle_count <= 0;
                    state <= S_EMBED;
                end
                S_EMBED: begin
                    for (tk = 0; tk < BATCH; tk = tk + 1)
                        if (tk < bn_q)
                            for (i = 0; i < DIM; i = i + 1)
                                x_buf[tk * DIM + i] <= embedding[tok_q[tk] * DIM + i];
                    state <= S_SEQ;
                end
                S_SEQ: begin
                    seq_start <= 1'b1;
                    state <= S_WAIT;
                end
                S_WAIT: begin
                    if (seq_done) begin
                        token_valid <= ~skip_q;
                        done <= 1'b1;
                        position <= position + bn_q;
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
                    tok_i <= 0;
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
                    // the norm unit reads x_buf directly: no vector copy
                    rms_start <= 1'b1;
                    state <= S_RMS_RUN;
                end
                // one run per token of the batch (the final norm only for its last token)
                S_RMS_RUN: if (rms_done) begin
                    if (latched_op == OP_FINAL || tok_i + 1 >= bn_q)
                        state <= S_PULSE;
                    else begin
                        tok_i <= tok_i + 1;
                        state <= S_RMS_LOAD;
                    end
                end
                S_MV_LOAD: begin
                    if (elem == 0) begin
                        if (is_class) begin
                            base_w <= N_LAYERS * LAYER_BANK_R;
                            base_c <= N_LAYERS * LAYER_COEFF;
                            cfg_in <= DIM;
                            cfg_out <= VOCAB;
                        end else begin
                            base_w <= latched_layer * LAYER_BANK_R + bank_off(mat_id) / ROWS;
                            base_c <= latched_layer * LAYER_COEFF + coeff_off(mat_id);
                            cfg_in <= mat_in_dim(mat_id);
                            cfg_out <= mat_out_dim(mat_id);
                        end
                    end
                    if (elem == 0) begin
                        elem <= 1;      // configuration is registered; start next cycle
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
                            state <= S_PULSE;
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
                S_ATTN: begin
                    case (attn_phase)
                        0: begin      // append this position's K/V to every KV-head cache at once
                            if (elem < HEAD_DIM) begin
                                attn_kv_we <= 1'b1;
                                attn_index <= elem[$clog2(HEAD_DIM)-1:0];
                                elem <= elem + 1;
                            end else begin
                                elem <= 0;
                                attn_phase <= 1;
                            end
                        end
                        1: attn_phase <= 2;
                        2: begin      // load query head q_local of every KV group
                            if (elem < HEAD_DIM) begin
                                attn_q_we <= 1'b1;
                                attn_index <= elem[$clog2(HEAD_DIM)-1:0];
                                elem <= elem + 1;
                            end else begin
                                elem <= 0;
                                attn_phase <= 3;
                            end
                        end
                        3: attn_phase <= 4;
                        4: begin
                            attn_start <= 1'b1;
                            attn_done_seen <= 0;
                            attn_phase <= 5;
                        end
                        default: begin
                            attn_done_seen <= attn_done_seen | layer_done_bits;
                            if ((attn_done_seen | layer_done_bits) == {N_KV_HEADS{1'b1}}) begin
                                if (q_local + 1 < Q_PER_KV) begin
                                    q_local <= q_local + 1;
                                    elem <= 0;
                                    attn_phase <= 2;
                                end else if (tok_i + 1 < bn_q) begin
                                    // next token of the batch: its K/V, then its queries
                                    tok_i <= tok_i + 1;
                                    q_local <= 0;
                                    elem <= 0;
                                    attn_phase <= 0;
                                end else begin
                                    state <= S_PULSE;
                                end
                            end
                        end
                    endcase
                end
                S_SILU: begin
                    for (i = 0; i < HIDDEN; i = i + 1)
                        hidden_buf[tsel * HIDDEN + i] <= silu_apply(up_buf[tsel * HIDDEN + i], gate_buf[tsel * HIDDEN + i]);
                    if (tok_i + 1 < bn_q)
                        tok_i <= tok_i + 1;
                    else
                        state <= S_PULSE;
                end
                S_ADD: begin
                    for (i = 0; i < BATCH * DIM; i = i + 1)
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

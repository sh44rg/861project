`timescale 1ns/1ps

// Generic INT8 CNN/MLP accelerator.
//
// One mac_engine (L x P MAC array), one pool_engine, and one pool_fuse writer
// run every model. The network is a layer-descriptor ROM written by
// python/compile.py at build time (it is configuration fixed before
// synthesis, not a runtime program). Feature maps ping-pong between fm0 and
// fm1: layer i reads fm[i%2] and writes fm[(i+1)%2]. The image is written into
// fm0 before start. The argmax of the last layer is computed as it is written.
//
// Memory files (MEM_DIR):
//   sizes.mem  layer count and ROM depths      desc.mem   32 words per layer
//   tap.mem    L x 32-bit tap entries per row  w.mem      P x L INT8 weights per row
//   bias/mult/shift.mem  P coefficients per row
module cnn_accel #(
    parameter integer L = 32,
    parameter integer P = 32,
    parameter integer POOL_LANES = 9,
    parameter integer AW = 17,
    parameter integer RW = 20,
    parameter integer SPAN = 2,
    parameter integer MAX_LAYERS = 16,
    parameter integer FM_DEPTH = 65536,
    parameter integer W_ROWS = 4096,
    parameter integer T_ROWS = 1024,
    parameter integer C_ROWS = 256,
    // FM_REPLICAS=0 keeps the compact behavioral multiport arrays. A positive
    // value creates one synchronous-read copy per MAC lane; use P=1 and
    // ENABLE_FUSE=0 so every physical copy has one read and one write port.
    parameter integer FM_REPLICAS = 0,
    parameter integer ENABLE_FUSE = 1,
    parameter MEM_DIR = "build/run/"
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              start,
    input  wire              img_we,
    input  wire [AW-1:0]     img_addr,
    input  wire signed [7:0] img_data,
    output wire              busy,
    output reg               done,
    output reg               layer_done,
    output reg  [7:0]        layer_index,
    output reg  [31:0]       cycle_count,
    output reg               class_valid,
    output reg  [15:0]       class_index
);
    localparam [2:0] S_IDLE = 0, S_LOAD = 1, S_GO = 2, S_RUN = 3, S_NEXT = 4;
    localparam integer F_TYPE = 0, F_RELU = 1, F_FUSE = 2, F_IN_C = 3, F_IN_H = 4;
    localparam integer F_IN_W = 5, F_OUT_C = 6, F_OUT_H = 7, F_OUT_W = 8, F_K = 9;
    localparam integer F_STRIDE = 10, F_PAD = 11, F_GROUPS = 12, F_TAP = 13;
    localparam integer F_WBASE = 14, F_COEF = 15, F_ROW_STEP = 16, F_ROW_START = 17;
    localparam integer F_POOL_K = 18, F_POOL_S = 19, F_POOL_H = 20, F_POOL_W = 21;
    localparam integer F_PLANE = 22, F_OCG_STEP = 23, F_LAST = 25;
    localparam integer NW = P * SPAN * SPAN;

    // ---------------- memories ----------------
    reg signed [7:0] fm0 [0:FM_DEPTH-1];
    reg signed [7:0] fm1 [0:FM_DEPTH-1];
    reg [31:0]       desc [0:MAX_LAYERS*32-1];
    reg [L*32-1:0]   tap_rom [0:T_ROWS-1];
    reg [P*L*8-1:0]  w_rom [0:W_ROWS-1];
    reg [P*32-1:0]   bias_rom [0:C_ROWS-1];
    reg [P*32-1:0]   mult_rom [0:C_ROWS-1];
    reg [P*8-1:0]    shift_rom [0:C_ROWS-1];
    reg [31:0]       sizes [0:15];

    // FLAT_MEM: Vivado copies simulation .mem files into the xsim run
    // directory, so file names are used without a directory prefix.
`ifdef FLAT_MEM
    `define ACCEL_MEM(name) name
`else
    `define ACCEL_MEM(name) {MEM_DIR, name}
`endif
    initial begin
        $readmemh(`ACCEL_MEM("sizes.mem"), sizes);
`ifdef SYNTHESIS
        // synthesis tools need constant ranges; unread words are don't-care
        $readmemh(`ACCEL_MEM("desc.mem"), desc);
        $readmemh(`ACCEL_MEM("w.mem"), w_rom);
        $readmemh(`ACCEL_MEM("tap.mem"), tap_rom);
        $readmemh(`ACCEL_MEM("bias.mem"), bias_rom);
        $readmemh(`ACCEL_MEM("mult.mem"), mult_rom);
        $readmemh(`ACCEL_MEM("shift.mem"), shift_rom);
`else
        $readmemh(`ACCEL_MEM("desc.mem"), desc, 0, sizes[0] * 32 - 1);
        $readmemh(`ACCEL_MEM("w.mem"), w_rom, 0, sizes[1] - 1);
        $readmemh(`ACCEL_MEM("tap.mem"), tap_rom, 0, sizes[2] - 1);
        $readmemh(`ACCEL_MEM("bias.mem"), bias_rom, 0, sizes[3] - 1);
        $readmemh(`ACCEL_MEM("mult.mem"), mult_rom, 0, sizes[3] - 1);
        $readmemh(`ACCEL_MEM("shift.mem"), shift_rom, 0, sizes[3] - 1);
`endif
    end
`undef ACCEL_MEM

    // ---------------- layer configuration ----------------
    reg [2:0]  state;
    reg [7:0]  li;
    // Store the descriptor as one packed vector. Vivado's simulator rejects
    // variable-index writes to an unpacked array inside the S_LOAD loop.
    // These constant word views keep the existing cfg[field] connections
    // while allowing the loop to use a variable indexed part-select.
    reg  [1023:0] cfg_words;
    wire [31:0]   cfg [0:31];
    genvar cfg_word;
    generate
        for (cfg_word = 0; cfg_word < 32; cfg_word = cfg_word + 1) begin : g_cfg_words
            assign cfg[cfg_word] = cfg_words[cfg_word * 32 +: 32];
        end
    endgenerate
    integer f;

    wire is_pool = (cfg[F_TYPE] == 1);
    wire fuse = ENABLE_FUSE ? cfg[F_FUSE][0] : 1'b0;
    wire last_layer = cfg[F_LAST][0];
    wire src_is_1 = li[0];

    // ---------------- engines ----------------
    reg mac_start, pool_start;
    wire mac_busy, mac_done, pool_busy, pool_done;
    wire [RW-1:0] tap_addr, w_addr, coef_addr;
    reg  [L*32-1:0]  tap_q;
    reg  [P*L*8-1:0] w_q;
    reg  [P*32-1:0]  bias_q, mult_q;
    reg  [P*8-1:0]   shift_q;
    wire [L*AW-1:0]  act_addr;
    reg  [L*8-1:0]   act_q;
    wire [L*8-1:0]   act_data;
    wire [L*8-1:0]   rep_read_data;
    wire             mac_valid;
    wire [P-1:0]     mac_mask;
    wire [AW-1:0]    mac_chbase, mac_pix, mac_qrow;
    wire [7:0]       mac_qy, mac_ry, mac_qx, mac_rx;
    wire [P*8-1:0]   mac_data;

    mac_engine #(.L(L), .P(P), .AW(AW), .RW(RW)) mac (
        .clk(clk), .rst_n(rst_n), .start(mac_start),
        .cfg_in_h(cfg[F_IN_H][7:0]), .cfg_in_w(cfg[F_IN_W][7:0]),
        .cfg_out_c(cfg[F_OUT_C][15:0]), .cfg_out_h(cfg[F_OUT_H][7:0]),
        .cfg_out_w(cfg[F_OUT_W][7:0]), .cfg_stride(cfg[F_STRIDE][7:0]),
        .cfg_pad(cfg[F_PAD][7:0]), .cfg_relu(cfg[F_RELU][0]),
        .cfg_groups(cfg[F_GROUPS][15:0]), .cfg_tap_base(cfg[F_TAP][RW-1:0]),
        .cfg_w_base(cfg[F_WBASE][RW-1:0]), .cfg_coef_base(cfg[F_COEF][RW-1:0]),
        .cfg_row_step(cfg[F_ROW_STEP][23:0]), .cfg_row_start(cfg[F_ROW_START][23:0]),
        .cfg_pool_s(fuse ? cfg[F_POOL_S][7:0] : 8'd1), .cfg_pool_w(cfg[F_POOL_W][AW-1:0]),
        .cfg_ocg_step(cfg[F_OCG_STEP][AW-1:0]),
        .busy(mac_busy), .done(mac_done),
        .tap_addr(tap_addr), .tap_data(tap_q),
        .w_addr(w_addr), .w_data(w_q),
        .coef_addr(coef_addr), .bias_data(bias_q), .mult_data(mult_q), .shift_data(shift_q),
        .act_addr(act_addr), .act_data(act_data),
        .out_valid(mac_valid), .out_mask(mac_mask), .out_chbase(mac_chbase),
        .out_pix(mac_pix), .out_qy(mac_qy), .out_ry(mac_ry), .out_qx(mac_qx),
        .out_rx(mac_rx), .out_qrow(mac_qrow), .out_data(mac_data)
    );

    wire [15:0] pool_in_addr [0:POOL_LANES-1];
    wire signed [7:0] pool_in_data [0:POOL_LANES-1];
    wire pool_we;
    wire [15:0] pool_out_addr;
    wire signed [7:0] pool_out_data;

    pool_engine #(.LANES(POOL_LANES), .SYNC_READ(FM_REPLICAS != 0)) pool (
        .clk(clk), .rst_n(rst_n), .start(pool_start),
        .cfg_channels(cfg[F_IN_C][7:0]), .cfg_in_h(cfg[F_IN_H][7:0]),
        .cfg_in_w(cfg[F_IN_W][7:0]), .cfg_k(cfg[F_K][7:0]), .cfg_stride(cfg[F_STRIDE][7:0]),
        .busy(pool_busy), .done(pool_done),
        .in_addr(pool_in_addr), .in_data(pool_in_data),
        .out_we(pool_we), .out_addr(pool_out_addr), .out_data(pool_out_data)
    );

    wire [NW-1:0]    fuse_we;
    wire [NW*AW-1:0] fuse_addr;
    wire [NW*8-1:0]  fuse_wdata;
    wire [NW*8-1:0]  fuse_old;

    pool_fuse #(.P(P), .AW(AW), .SPAN(SPAN)) fuser (
        .valid(mac_valid && fuse), .mask(mac_mask), .chbase(mac_chbase),
        .plane(cfg[F_PLANE][AW-1:0]),
        .qy(mac_qy), .ry(mac_ry), .qx(mac_qx), .rx(mac_rx), .qrow(mac_qrow),
        .pool_k(cfg[F_POOL_K][7:0]), .pool_s(cfg[F_POOL_S][7:0]),
        .pool_h(cfg[F_POOL_H][7:0]), .pool_w(cfg[F_POOL_W][7:0]),
        .data(mac_data), .old_data(fuse_old),
        .we(fuse_we), .addr(fuse_addr), .wdata(fuse_wdata)
    );

    // ---------------- memory read ports ----------------
    integer i, n;

    // synchronous ROM and activation reads for the MAC pipeline
    always @(posedge clk) begin
        tap_q <= tap_rom[tap_addr];
        w_q <= w_rom[w_addr];
        bias_q <= bias_rom[coef_addr];
        mult_q <= mult_rom[coef_addr];
        shift_q <= shift_rom[coef_addr];
    end

    // Default (FM_REPLICAS=0): the pool and fusion paths get their own
    // asynchronous read ports. The synthesis profile instead reads one replica
    // per MAC lane, plus one synchronous copy for the unfused, serial pool pass.
    genvar gr;
    generate
        if (FM_REPLICAS == 0) begin : legacy_fm_reads
            assign act_data = act_q;
            for (gr = 0; gr < L; gr = gr + 1) begin : mac_read
                always @(posedge clk)
                    act_q[gr*8 +: 8] <= src_is_1 ? fm1[act_addr[gr*AW +: AW]] : fm0[act_addr[gr*AW +: AW]];
            end
            for (gr = 0; gr < POOL_LANES; gr = gr + 1) begin : pool_read
                assign pool_in_data[gr] = src_is_1 ? fm1[pool_in_addr[gr]] : fm0[pool_in_addr[gr]];
            end
            for (gr = 0; gr < NW; gr = gr + 1) begin : rmw_read
                assign fuse_old[gr*8 +: 8] = src_is_1 ? fm0[fuse_addr[gr*AW +: AW]] : fm1[fuse_addr[gr*AW +: AW]];
            end
        end else begin : replicated_fm_reads
            assign act_data = rep_read_data;
            assign pool_in_data[0] = rep_read_data[7:0];
            for (gr = 1; gr < POOL_LANES; gr = gr + 1) begin : unused_pool_lanes
                assign pool_in_data[gr] = 8'sd0;
            end
            for (gr = 0; gr < L; gr = gr + 1) begin : mac_read
                feature_ram_replica #(.DEPTH(FM_DEPTH), .AW(AW)) copy (
                    .clk(clk), .read_fm1(src_is_1), .pool_read((gr == 0) && pool_busy),
                    .mac_read_addr(act_addr[gr*AW +: AW]), .pool_read_addr(pool_in_addr[0]),
                    .read_data(rep_read_data[gr*8 +: 8]),
                    .image_we(img_we && state == S_IDLE), .image_addr(img_addr), .image_data(img_data),
                    .mac_we(mac_valid && mac_mask[0] && !fuse), .mac_write_fm0(src_is_1),
                    .mac_write_addr(mac_chbase + mac_pix), .mac_write_data(mac_data[7:0]),
                    .pool_we(pool_we), .pool_write_fm0(src_is_1),
                    .pool_write_addr(pool_out_addr), .pool_write_data(pool_out_data)
                );
            end
            assign fuse_old = {NW*8{1'b0}};
        end
    endgenerate

    // ---------------- writes and argmax ----------------
    reg [AW-1:0] waddr;
    reg signed [7:0] wval;
    reg signed [7:0] best;
    reg have_best;
    reg [15:0] best_index;

    generate
        if (FM_REPLICAS == 0) begin : legacy_fm_writes
            always @(posedge clk) begin
                if (img_we && state == S_IDLE)
                    fm0[img_addr] <= img_data;
                if (mac_valid && !fuse) begin
                    for (n = 0; n < P; n = n + 1) begin
                        if (mac_mask[n]) begin
                            waddr = mac_chbase + n * cfg[F_PLANE] + mac_pix;
                            if (src_is_1) fm0[waddr] <= mac_data[n*8 +: 8];
                            else          fm1[waddr] <= mac_data[n*8 +: 8];
                        end
                    end
                end
                for (n = 0; n < NW; n = n + 1) begin
                    if (fuse_we[n]) begin
                        if (src_is_1) fm0[fuse_addr[n*AW +: AW]] <= fuse_wdata[n*8 +: 8];
                        else          fm1[fuse_addr[n*AW +: AW]] <= fuse_wdata[n*8 +: 8];
                    end
                end
                if (pool_we) begin
                    if (src_is_1) fm0[pool_out_addr] <= pool_out_data;
                    else          fm1[pool_out_addr] <= pool_out_data;
                end
            end
        end else begin : replicated_fm_writes
            if (P != 1 || ENABLE_FUSE != 0 || POOL_LANES != 1 || FM_REPLICAS != L) begin : invalid_ram_profile
                initial $fatal(1, "replicated feature RAM requires P=1, ENABLE_FUSE=0, POOL_LANES=1, and FM_REPLICAS=L");
            end
        end
    endgenerate

    // The last layer is fully connected (1x1 plane), so channel = chbase + n.
    // Channels arrive in ascending order; strict > keeps the first maximum,
    // which matches numpy/torch argmax.
    reg signed [7:0] scan_best;
    reg scan_have;
    reg [15:0] scan_index;
    always @(posedge clk) begin
        if (!rst_n || (start && state == S_IDLE)) begin
            have_best <= 1'b0;
            best <= -8'sd128;
            best_index <= 0;
        end else if (mac_valid && last_layer && !fuse) begin
            scan_best = best;
            scan_have = have_best;
            scan_index = best_index;
            for (n = 0; n < P; n = n + 1) begin
                wval = mac_data[n*8 +: 8];
                if (mac_mask[n] && (!scan_have || wval > scan_best)) begin
                    scan_best = wval;
                    scan_have = 1'b1;
                    scan_index = mac_chbase[15:0] + n[15:0];
                end
            end
            best <= scan_best;
            have_best <= scan_have;
            best_index <= scan_index;
        end
    end

    // ---------------- layer sequencer ----------------
    assign busy = (state != S_IDLE);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            li <= 0;
            done <= 1'b0;
            layer_done <= 1'b0;
            layer_index <= 0;
            cycle_count <= 0;
            class_valid <= 1'b0;
            class_index <= 0;
            mac_start <= 1'b0;
            pool_start <= 1'b0;
        end else begin
            done <= 1'b0;
            layer_done <= 1'b0;
            mac_start <= 1'b0;
            pool_start <= 1'b0;
            if (state != S_IDLE)
                cycle_count <= cycle_count + 32'd1;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        li <= 0;
                        cycle_count <= 0;
                        class_valid <= 1'b0;
                        state <= S_LOAD;
                    end
                end
                S_LOAD: begin
                    for (f = 0; f < 32; f = f + 1)
                        cfg_words[f * 32 +: 32] <= desc[li * 32 + f];
                    state <= S_GO;
                end
                S_GO: begin
                    if (is_pool) pool_start <= 1'b1;
                    else         mac_start <= 1'b1;
                    state <= S_RUN;
                end
                S_RUN: begin
                    if ((is_pool && pool_done) || (!is_pool && mac_done))
                        state <= S_NEXT;
                end
                S_NEXT: begin
                    // the last result was written on the previous edge
                    layer_done <= 1'b1;
                    layer_index <= li;
                    if (last_layer) begin
                        done <= 1'b1;
                        class_valid <= have_best;
                        class_index <= best_index;
                        state <= S_IDLE;
                    end else begin
                        li <= li + 8'd1;
                        state <= S_LOAD;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule

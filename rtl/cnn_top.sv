`timescale 1ns/1ps

// End-to-end INT8 MNIST CNN.
// Conv 8x3x3, pool, conv 16x3x3, pool, FC 400x64, FC 64x10.
// One image is loaded into feature memory A before start. The penultimate
// activations are streamed on debug_*, and the ten logits on out_*.
module cnn_top #(
    parameter integer PARALLEL = 1,
    parameter integer FC_PARALLEL = 1,
    parameter integer POOL_LANES = 1,
    parameter CONV1_W_FILE = "build/cnn/conv1_w.mem",
    parameter CONV1_B_FILE = "build/cnn/conv1_b.mem",
    parameter CONV1_M_FILE = "build/cnn/conv1_m.mem",
    parameter CONV1_S_FILE = "build/cnn/conv1_s.mem",
    parameter CONV2_W_FILE = "build/cnn/conv2_w.mem",
    parameter CONV2_B_FILE = "build/cnn/conv2_b.mem",
    parameter CONV2_M_FILE = "build/cnn/conv2_m.mem",
    parameter CONV2_S_FILE = "build/cnn/conv2_s.mem",
    parameter FC1_W_FILE = "build/cnn/fc1_w.mem",
    parameter FC1_B_FILE = "build/cnn/fc1_b.mem",
    parameter FC1_M_FILE = "build/cnn/fc1_m.mem",
    parameter FC1_S_FILE = "build/cnn/fc1_s.mem",
    parameter FC2_W_FILE = "build/cnn/fc2_w.mem",
    parameter FC2_B_FILE = "build/cnn/fc2_b.mem",
    parameter FC2_M_FILE = "build/cnn/fc2_m.mem",
    parameter FC2_S_FILE = "build/cnn/fc2_s.mem"
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire               img_we,
    input  wire [9:0]         img_addr,
    input  wire signed [7:0]  img_data,
    output wire               busy,
    output reg                done,
    output wire [3:0]         layer_index,
    output reg [31:0]         cycle_count,
    output wire               debug_valid,
    output wire [6:0]         debug_index,
    output wire signed [7:0]  debug_data,
    output wire               out_valid,
    output wire [3:0]         out_index,
    output wire signed [7:0]  out_data,
    output reg                class_valid,
    output reg [3:0]          class_index
);
    localparam integer C1 = 8;
    localparam integer C2 = 16;
    localparam integer K = 3;
    localparam integer H1 = 26;
    localparam integer P1 = 13;
    localparam integer H2 = 11;
    localparam integer P2 = 5;
    localparam integer FLAT = C2 * P2 * P2;
    localparam integer HIDDEN = 64;
    localparam integer CLASSES = 10;
    localparam integer FM_DEPTH = C1 * H1 * H1;
    localparam [3:0] S_IDLE = 0, S_CONV1 = 1, S_POOL1 = 2, S_CONV2 = 3;
    localparam [3:0] S_POOL2 = 4, S_FC1 = 5, S_FC2 = 6, S_DRAIN = 7, S_HOLD = 8;

    reg [3:0] state;
    reg start_pending;
    reg src_a;
    reg signed [7:0] best_logit;
    reg have_class;

    reg signed [7:0] fm_a [0:FM_DEPTH-1];
    reg signed [7:0] fm_b [0:FM_DEPTH-1];
    reg signed [7:0] hidden [0:HIDDEN-1];
    reg signed [7:0] conv1_w [0:C1*K*K-1];
    reg signed [7:0] conv2_w [0:C2*C1*K*K-1];
    reg signed [7:0] fc1_w [0:HIDDEN*FLAT-1];
    reg signed [7:0] fc2_w [0:CLASSES*HIDDEN-1];
    reg signed [31:0] conv1_b [0:C1-1];
    reg signed [31:0] conv2_b [0:C2-1];
    reg signed [31:0] fc1_b [0:HIDDEN-1];
    reg signed [31:0] fc2_b [0:CLASSES-1];
    reg signed [31:0] conv1_m [0:C1-1];
    reg signed [31:0] conv2_m [0:C2-1];
    reg signed [31:0] fc1_m [0:HIDDEN-1];
    reg signed [31:0] fc2_m [0:CLASSES-1];
    reg [7:0] conv1_s [0:C1-1];
    reg [7:0] conv2_s [0:C2-1];
    reg [7:0] fc1_s [0:HIDDEN-1];
    reg [7:0] fc2_s [0:CLASSES-1];

    wire conv_layer = (state == S_CONV1) || (state == S_CONV2);
    wire second_conv = (state == S_CONV2);
    wire second_pool = (state == S_POOL2);
    wire second_fc = (state == S_FC2);
    wire conv_start = start_pending && conv_layer;
    wire pool_start = start_pending && ((state == S_POOL1) || (state == S_POOL2));
    wire fc_start = start_pending && ((state == S_FC1) || (state == S_FC2));

    wire conv_busy, conv_done, conv_we;
    wire [15:0] conv_in_addr [0:PARALLEL-1];
    wire [15:0] conv_w_addr [0:PARALLEL-1];
    wire signed [7:0] conv_in_data [0:PARALLEL-1];
    wire [15:0] conv_out_addr;
    wire signed [7:0] conv_out_data;
    wire [7:0] conv_oc;
    wire pool_busy, pool_done, pool_we;
    wire [15:0] pool_in_addr [0:POOL_LANES-1];
    wire signed [7:0] pool_in_data [0:POOL_LANES-1];
    wire [15:0] pool_out_addr;
    wire signed [7:0] pool_out_data;
    wire fc_busy, fc_done, fc_we;
    wire [15:0] fc_in_addr [0:FC_PARALLEL-1];
    wire [15:0] fc_w_addr [0:FC_PARALLEL-1];
    wire signed [7:0] fc_in_data [0:FC_PARALLEL-1];
    wire [15:0] fc_unit, fc_out_index;
    wire signed [7:0] fc_out_data;
    reg signed [7:0] conv_w_data [0:PARALLEL-1];
    reg signed [31:0] conv_bias, conv_mult;
    reg [7:0] conv_shift;
    reg signed [7:0] fc_w_data [0:FC_PARALLEL-1];
    reg signed [31:0] fc_bias, fc_mult;
    reg [7:0] fc_shift;
    integer conv_lane, fc_lane;
    genvar conv_gi, pool_gi, fc_gi;

    wire [7:0] conv_in_c = second_conv ? C1[7:0] : 8'd1;
    wire [7:0] conv_out_c = second_conv ? C2[7:0] : C1[7:0];
    wire [7:0] conv_hw = second_conv ? P1[7:0] : 8'd28;
    wire [7:0] pool_c = second_pool ? C2[7:0] : C1[7:0];
    wire [7:0] pool_hw = second_pool ? H2[7:0] : H1[7:0];
    wire [15:0] fc_in_features = second_fc ? HIDDEN[15:0] : FLAT[15:0];
    wire [15:0] fc_out_features = second_fc ? CLASSES[15:0] : HIDDEN[15:0];

    generate
        for (conv_gi = 0; conv_gi < PARALLEL; conv_gi = conv_gi + 1) begin : conv_read
            assign conv_in_data[conv_gi] = src_a ? fm_a[conv_in_addr[conv_gi][12:0]]
                                                 : fm_b[conv_in_addr[conv_gi][12:0]];
        end
        for (pool_gi = 0; pool_gi < POOL_LANES; pool_gi = pool_gi + 1) begin : pool_read
            assign pool_in_data[pool_gi] = src_a ? fm_a[pool_in_addr[pool_gi][12:0]]
                                                 : fm_b[pool_in_addr[pool_gi][12:0]];
        end
        for (fc_gi = 0; fc_gi < FC_PARALLEL; fc_gi = fc_gi + 1) begin : fc_read
            assign fc_in_data[fc_gi] = second_fc ? hidden[fc_in_addr[fc_gi][5:0]]
                                                 : fm_a[fc_in_addr[fc_gi][12:0]];
        end
    endgenerate

    always @(*) begin
        conv_bias = 32'sd0;
        conv_mult = 32'sd0;
        conv_shift = 8'd0;
        for (conv_lane = 0; conv_lane < PARALLEL; conv_lane = conv_lane + 1)
            conv_w_data[conv_lane] = 8'sd0;
        if (second_conv) begin
            for (conv_lane = 0; conv_lane < PARALLEL; conv_lane = conv_lane + 1)
                conv_w_data[conv_lane] = conv2_w[conv_w_addr[conv_lane]];
            conv_bias = conv2_b[conv_oc];
            conv_mult = conv2_m[conv_oc];
            conv_shift = conv2_s[conv_oc];
        end else if (state == S_CONV1) begin
            for (conv_lane = 0; conv_lane < PARALLEL; conv_lane = conv_lane + 1)
                conv_w_data[conv_lane] = conv1_w[conv_w_addr[conv_lane]];
            conv_bias = conv1_b[conv_oc];
            conv_mult = conv1_m[conv_oc];
            conv_shift = conv1_s[conv_oc];
        end
        if (second_fc) begin
            for (fc_lane = 0; fc_lane < FC_PARALLEL; fc_lane = fc_lane + 1)
                fc_w_data[fc_lane] = fc2_w[fc_w_addr[fc_lane]];
            fc_bias = fc2_b[fc_unit[3:0]];
            fc_mult = fc2_m[fc_unit[3:0]];
            fc_shift = fc2_s[fc_unit[3:0]];
        end else begin
            for (fc_lane = 0; fc_lane < FC_PARALLEL; fc_lane = fc_lane + 1)
                fc_w_data[fc_lane] = fc1_w[fc_w_addr[fc_lane]];
            fc_bias = fc1_b[fc_unit[5:0]];
            fc_mult = fc1_m[fc_unit[5:0]];
            fc_shift = fc1_s[fc_unit[5:0]];
        end
    end

    assign busy = (state != S_IDLE) && (state != S_HOLD);
    assign layer_index = state;
    assign debug_valid = (state == S_FC1) && fc_we;
    assign debug_index = fc_out_index[6:0];
    assign debug_data = fc_out_data;
    assign out_valid = (state == S_FC2) && fc_we;
    assign out_index = fc_out_index[3:0];
    assign out_data = fc_out_data;

    conv_engine #(.PARALLEL(PARALLEL)) conv (
        .clk(clk), .rst_n(rst_n), .start(conv_start),
        .cfg_in_c(conv_in_c), .cfg_out_c(conv_out_c),
        .cfg_in_h(conv_hw), .cfg_in_w(conv_hw), .cfg_k(K[7:0]),
        .cfg_stride(8'd1), .cfg_pad(8'd0), .cfg_relu(1'b1),
        .busy(conv_busy), .done(conv_done),
        .in_addr(conv_in_addr), .in_data(conv_in_data),
        .w_addr(conv_w_addr), .w_data(conv_w_data),
        .bias(conv_bias), .multiplier(conv_mult), .shift(conv_shift),
        .active_channel(conv_oc), .out_we(conv_we),
        .out_addr(conv_out_addr), .out_data(conv_out_data)
    );

    pool_engine #(.LANES(POOL_LANES)) pool (
        .clk(clk), .rst_n(rst_n), .start(pool_start),
        .cfg_channels(pool_c), .cfg_in_h(pool_hw), .cfg_in_w(pool_hw),
        .cfg_k(8'd2), .cfg_stride(8'd2),
        .busy(pool_busy), .done(pool_done),
        .in_addr(pool_in_addr), .in_data(pool_in_data),
        .out_we(pool_we), .out_addr(pool_out_addr), .out_data(pool_out_data)
    );

    fc_engine #(.PARALLEL(FC_PARALLEL)) fc (
        .clk(clk), .rst_n(rst_n), .start(fc_start),
        .cfg_in_features(fc_in_features), .cfg_out_features(fc_out_features),
        .cfg_relu(~second_fc),
        .busy(fc_busy), .done(fc_done),
        .in_addr(fc_in_addr), .in_data(fc_in_data),
        .w_addr(fc_w_addr), .w_data(fc_w_data),
        .bias(fc_bias), .multiplier(fc_mult), .shift(fc_shift),
        .active_unit(fc_unit), .out_we(fc_we),
        .out_index(fc_out_index), .out_data(fc_out_data)
    );

    initial begin
        $readmemh(CONV1_W_FILE, conv1_w);
        $readmemh(CONV1_B_FILE, conv1_b);
        $readmemh(CONV1_M_FILE, conv1_m);
        $readmemh(CONV1_S_FILE, conv1_s);
        $readmemh(CONV2_W_FILE, conv2_w);
        $readmemh(CONV2_B_FILE, conv2_b);
        $readmemh(CONV2_M_FILE, conv2_m);
        $readmemh(CONV2_S_FILE, conv2_s);
        $readmemh(FC1_W_FILE, fc1_w);
        $readmemh(FC1_B_FILE, fc1_b);
        $readmemh(FC1_M_FILE, fc1_m);
        $readmemh(FC1_S_FILE, fc1_s);
        $readmemh(FC2_W_FILE, fc2_w);
        $readmemh(FC2_B_FILE, fc2_b);
        $readmemh(FC2_M_FILE, fc2_m);
        $readmemh(FC2_S_FILE, fc2_s);
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            start_pending <= 1'b0;
            src_a <= 1'b1;
            done <= 1'b0;
            cycle_count <= 0;
            class_valid <= 1'b0;
            class_index <= 0;
            best_logit <= -8'sd128;
            have_class <= 1'b0;
        end else begin
            done <= 1'b0;
            if (img_we && state == S_IDLE)
                fm_a[img_addr] <= img_data;
            if (conv_we) begin
                if (src_a)
                    fm_b[conv_out_addr[12:0]] <= conv_out_data;
                else
                    fm_a[conv_out_addr[12:0]] <= conv_out_data;
            end
            if (pool_we) begin
                if (src_a)
                    fm_b[pool_out_addr[12:0]] <= pool_out_data;
                else
                    fm_a[pool_out_addr[12:0]] <= pool_out_data;
            end
            if (state == S_FC1 && fc_we)
                hidden[fc_out_index[5:0]] <= fc_out_data;
            if (state == S_FC2 && fc_we && (!have_class || fc_out_data > best_logit)) begin
                have_class <= 1'b1;
                best_logit <= fc_out_data;
                class_index <= fc_out_index[3:0];
            end

            if (start && (state == S_IDLE || state == S_HOLD)) begin
                state <= S_CONV1;
                start_pending <= 1'b1;
                src_a <= 1'b1;
                cycle_count <= 0;
                class_valid <= 1'b0;
                have_class <= 1'b0;
                best_logit <= -8'sd128;
            end else begin
                if (state != S_IDLE && state != S_HOLD)
                    cycle_count <= cycle_count + 32'd1;
                if (start_pending)
                    start_pending <= 1'b0;
                if (state == S_CONV1 && conv_done) begin
                    state <= S_POOL1;
                    src_a <= 1'b0;
                    start_pending <= 1'b1;
                end else if (state == S_POOL1 && pool_done) begin
                    state <= S_CONV2;
                    src_a <= 1'b1;
                    start_pending <= 1'b1;
                end else if (state == S_CONV2 && conv_done) begin
                    state <= S_POOL2;
                    src_a <= 1'b0;
                    start_pending <= 1'b1;
                end else if (state == S_POOL2 && pool_done) begin
                    state <= S_FC1;
                    src_a <= 1'b1;
                    start_pending <= 1'b1;
                end else if (state == S_FC1 && fc_done) begin
                    state <= S_FC2;
                    start_pending <= 1'b1;
                end else if (state == S_FC2 && fc_done) begin
                    state <= S_DRAIN;
                end else if (state == S_DRAIN) begin
                    class_valid <= have_class;
                    done <= 1'b1;
                    state <= S_HOLD;
                end
            end
        end
    end
endmodule

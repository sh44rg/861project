`timescale 1ns/1ps

// Width-scaled AlexNet. The schedule matches single-tower torchvision AlexNet:
// 11x11 stride 4 pad 2, 3x3 stride 2 pool, 5x5 pad 2, pool, three 3x3 pad 1,
// pool, then three fully connected layers. Widths are 4, 8, 16, 16, 16 and
// the classifier is 64, 64, 10. The input is 64x64x3.
// One conv engine, one pool engine, and one FC engine are reused. Feature
// maps ping-pong. FC2 is streamed on debug_*, and the ten logits on out_*.
module alexnet_top #(
    parameter integer PARALLEL = 1,
    parameter integer FC_PARALLEL = 1,
    parameter integer POOL_LANES = 1,
    parameter CONV1_W_FILE = "build/alexnet/conv1_w.mem",
    parameter CONV1_B_FILE = "build/alexnet/conv1_b.mem",
    parameter CONV1_M_FILE = "build/alexnet/conv1_m.mem",
    parameter CONV1_S_FILE = "build/alexnet/conv1_s.mem",
    parameter CONV2_W_FILE = "build/alexnet/conv2_w.mem",
    parameter CONV2_B_FILE = "build/alexnet/conv2_b.mem",
    parameter CONV2_M_FILE = "build/alexnet/conv2_m.mem",
    parameter CONV2_S_FILE = "build/alexnet/conv2_s.mem",
    parameter CONV3_W_FILE = "build/alexnet/conv3_w.mem",
    parameter CONV3_B_FILE = "build/alexnet/conv3_b.mem",
    parameter CONV3_M_FILE = "build/alexnet/conv3_m.mem",
    parameter CONV3_S_FILE = "build/alexnet/conv3_s.mem",
    parameter CONV4_W_FILE = "build/alexnet/conv4_w.mem",
    parameter CONV4_B_FILE = "build/alexnet/conv4_b.mem",
    parameter CONV4_M_FILE = "build/alexnet/conv4_m.mem",
    parameter CONV4_S_FILE = "build/alexnet/conv4_s.mem",
    parameter CONV5_W_FILE = "build/alexnet/conv5_w.mem",
    parameter CONV5_B_FILE = "build/alexnet/conv5_b.mem",
    parameter CONV5_M_FILE = "build/alexnet/conv5_m.mem",
    parameter CONV5_S_FILE = "build/alexnet/conv5_s.mem",
    parameter FC1_W_FILE = "build/alexnet/fc1_w.mem",
    parameter FC1_B_FILE = "build/alexnet/fc1_b.mem",
    parameter FC1_M_FILE = "build/alexnet/fc1_m.mem",
    parameter FC1_S_FILE = "build/alexnet/fc1_s.mem",
    parameter FC2_W_FILE = "build/alexnet/fc2_w.mem",
    parameter FC2_B_FILE = "build/alexnet/fc2_b.mem",
    parameter FC2_M_FILE = "build/alexnet/fc2_m.mem",
    parameter FC2_S_FILE = "build/alexnet/fc2_s.mem",
    parameter FC3_W_FILE = "build/alexnet/fc3_w.mem",
    parameter FC3_B_FILE = "build/alexnet/fc3_b.mem",
    parameter FC3_M_FILE = "build/alexnet/fc3_m.mem",
    parameter FC3_S_FILE = "build/alexnet/fc3_s.mem"
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire               img_we,
    input  wire [13:0]        img_addr,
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
    localparam integer C1 = 4;
    localparam integer C2 = 8;
    localparam integer C3 = 16;
    localparam integer C4 = 16;
    localparam integer C5 = 16;
    localparam integer HIDDEN = 64;
    localparam integer CLASSES = 10;
    localparam integer FLAT = C5;
    localparam integer FM_DEPTH = 3 * 64 * 64;
    localparam [3:0] S_IDLE = 0, S_C1 = 1, S_P1 = 2, S_C2 = 3, S_P2 = 4;
    localparam [3:0] S_C3 = 5, S_C4 = 6, S_C5 = 7, S_P3 = 8;
    localparam [3:0] S_F1 = 9, S_F2 = 10, S_F3 = 11, S_DRAIN = 12, S_HOLD = 13;

    reg [3:0] state;
    reg start_pending;
    reg src_a;
    reg signed [7:0] best_logit;
    reg have_class;

    reg signed [7:0] fm_a [0:FM_DEPTH-1];
    reg signed [7:0] fm_b [0:FM_DEPTH-1];
    reg signed [7:0] hidden1 [0:HIDDEN-1];
    reg signed [7:0] hidden2 [0:HIDDEN-1];

    reg signed [7:0] conv1_w [0:C1*3*11*11-1];
    reg signed [7:0] conv2_w [0:C2*C1*5*5-1];
    reg signed [7:0] conv3_w [0:C3*C2*3*3-1];
    reg signed [7:0] conv4_w [0:C4*C3*3*3-1];
    reg signed [7:0] conv5_w [0:C5*C4*3*3-1];
    reg signed [7:0] fc1_w [0:HIDDEN*FLAT-1];
    reg signed [7:0] fc2_w [0:HIDDEN*HIDDEN-1];
    reg signed [7:0] fc3_w [0:CLASSES*HIDDEN-1];

    reg signed [31:0] conv1_b [0:C1-1];
    reg signed [31:0] conv2_b [0:C2-1];
    reg signed [31:0] conv3_b [0:C3-1];
    reg signed [31:0] conv4_b [0:C4-1];
    reg signed [31:0] conv5_b [0:C5-1];
    reg signed [31:0] fc1_b [0:HIDDEN-1];
    reg signed [31:0] fc2_b [0:HIDDEN-1];
    reg signed [31:0] fc3_b [0:CLASSES-1];
    reg signed [31:0] conv1_m [0:C1-1];
    reg signed [31:0] conv2_m [0:C2-1];
    reg signed [31:0] conv3_m [0:C3-1];
    reg signed [31:0] conv4_m [0:C4-1];
    reg signed [31:0] conv5_m [0:C5-1];
    reg signed [31:0] fc1_m [0:HIDDEN-1];
    reg signed [31:0] fc2_m [0:HIDDEN-1];
    reg signed [31:0] fc3_m [0:CLASSES-1];
    reg [7:0] conv1_s [0:C1-1];
    reg [7:0] conv2_s [0:C2-1];
    reg [7:0] conv3_s [0:C3-1];
    reg [7:0] conv4_s [0:C4-1];
    reg [7:0] conv5_s [0:C5-1];
    reg [7:0] fc1_s [0:HIDDEN-1];
    reg [7:0] fc2_s [0:HIDDEN-1];
    reg [7:0] fc3_s [0:CLASSES-1];

    reg [7:0] conv_in_c, conv_out_c, conv_hw, conv_k, conv_stride, conv_pad;
    reg [7:0] pool_c, pool_hw, pool_k, pool_stride;
    reg signed [7:0] conv_w_data [0:PARALLEL-1];
    reg signed [31:0] conv_bias, conv_mult;
    reg [7:0] conv_shift;
    reg signed [7:0] fc_w_data [0:FC_PARALLEL-1];
    reg signed [31:0] fc_bias, fc_mult;
    reg [7:0] fc_shift;
    integer conv_lane, fc_lane;
    genvar conv_gi, pool_gi, fc_gi;

    wire conv_layer = (state == S_C1) || (state == S_C2) || (state == S_C3) ||
                      (state == S_C4) || (state == S_C5);
    wire pool_layer = (state == S_P1) || (state == S_P2) || (state == S_P3);
    wire fc_layer = (state == S_F1) || (state == S_F2) || (state == S_F3);
    wire conv_start = start_pending && conv_layer;
    wire pool_start = start_pending && pool_layer;
    wire fc_start = start_pending && fc_layer;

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

    wire [15:0] fc_in_features = (state == S_F1) ? FLAT[15:0] : HIDDEN[15:0];
    wire [15:0] fc_out_features = (state == S_F3) ? CLASSES[15:0] : HIDDEN[15:0];
    wire fc_relu = (state != S_F3);

    generate
        for (conv_gi = 0; conv_gi < PARALLEL; conv_gi = conv_gi + 1) begin : conv_read
            assign conv_in_data[conv_gi] = src_a ? fm_a[conv_in_addr[conv_gi][13:0]]
                                                 : fm_b[conv_in_addr[conv_gi][13:0]];
        end
        for (pool_gi = 0; pool_gi < POOL_LANES; pool_gi = pool_gi + 1) begin : pool_read
            assign pool_in_data[pool_gi] = src_a ? fm_a[pool_in_addr[pool_gi][13:0]]
                                                 : fm_b[pool_in_addr[pool_gi][13:0]];
        end
        for (fc_gi = 0; fc_gi < FC_PARALLEL; fc_gi = fc_gi + 1) begin : fc_read
            assign fc_in_data[fc_gi] =
                (state == S_F3) ? hidden2[fc_in_addr[fc_gi][5:0]] :
                (state == S_F2) ? hidden1[fc_in_addr[fc_gi][5:0]] :
                fm_a[fc_in_addr[fc_gi][13:0]];
        end
    endgenerate

    assign busy = (state != S_IDLE) && (state != S_HOLD);
    assign layer_index = state;
    assign debug_valid = (state == S_F2) && fc_we;
    assign debug_index = fc_out_index[6:0];
    assign debug_data = fc_out_data;
    assign out_valid = (state == S_F3) && fc_we;
    assign out_index = fc_out_index[3:0];
    assign out_data = fc_out_data;

    conv_engine #(.PARALLEL(PARALLEL)) conv (
        .clk(clk), .rst_n(rst_n), .start(conv_start),
        .cfg_in_c(conv_in_c), .cfg_out_c(conv_out_c),
        .cfg_in_h(conv_hw), .cfg_in_w(conv_hw), .cfg_k(conv_k),
        .cfg_stride(conv_stride), .cfg_pad(conv_pad), .cfg_relu(1'b1),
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
        .cfg_k(pool_k), .cfg_stride(pool_stride),
        .busy(pool_busy), .done(pool_done),
        .in_addr(pool_in_addr), .in_data(pool_in_data),
        .out_we(pool_we), .out_addr(pool_out_addr), .out_data(pool_out_data)
    );

    fc_engine #(.PARALLEL(FC_PARALLEL)) fc (
        .clk(clk), .rst_n(rst_n), .start(fc_start),
        .cfg_in_features(fc_in_features), .cfg_out_features(fc_out_features),
        .cfg_relu(fc_relu),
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
        $readmemh(CONV3_W_FILE, conv3_w);
        $readmemh(CONV3_B_FILE, conv3_b);
        $readmemh(CONV3_M_FILE, conv3_m);
        $readmemh(CONV3_S_FILE, conv3_s);
        $readmemh(CONV4_W_FILE, conv4_w);
        $readmemh(CONV4_B_FILE, conv4_b);
        $readmemh(CONV4_M_FILE, conv4_m);
        $readmemh(CONV4_S_FILE, conv4_s);
        $readmemh(CONV5_W_FILE, conv5_w);
        $readmemh(CONV5_B_FILE, conv5_b);
        $readmemh(CONV5_M_FILE, conv5_m);
        $readmemh(CONV5_S_FILE, conv5_s);
        $readmemh(FC1_W_FILE, fc1_w);
        $readmemh(FC1_B_FILE, fc1_b);
        $readmemh(FC1_M_FILE, fc1_m);
        $readmemh(FC1_S_FILE, fc1_s);
        $readmemh(FC2_W_FILE, fc2_w);
        $readmemh(FC2_B_FILE, fc2_b);
        $readmemh(FC2_M_FILE, fc2_m);
        $readmemh(FC2_S_FILE, fc2_s);
        $readmemh(FC3_W_FILE, fc3_w);
        $readmemh(FC3_B_FILE, fc3_b);
        $readmemh(FC3_M_FILE, fc3_m);
        $readmemh(FC3_S_FILE, fc3_s);
    end

    always @(*) begin
        conv_in_c = 8'd3;
        conv_out_c = C1[7:0];
        conv_hw = 8'd64;
        conv_k = 8'd11;
        conv_stride = 8'd4;
        conv_pad = 8'd2;
        pool_c = C1[7:0];
        pool_hw = 8'd15;
        pool_k = 8'd3;
        pool_stride = 8'd2;
        case (state)
            S_C2: begin
                conv_in_c = C1[7:0];
                conv_out_c = C2[7:0];
                conv_hw = 8'd7;
                conv_k = 8'd5;
                conv_stride = 8'd1;
                conv_pad = 8'd2;
            end
            S_C3: begin
                conv_in_c = C2[7:0];
                conv_out_c = C3[7:0];
                conv_hw = 8'd3;
                conv_k = 8'd3;
                conv_stride = 8'd1;
                conv_pad = 8'd1;
            end
            S_C4: begin
                conv_in_c = C3[7:0];
                conv_out_c = C4[7:0];
                conv_hw = 8'd3;
                conv_k = 8'd3;
                conv_stride = 8'd1;
                conv_pad = 8'd1;
            end
            S_C5: begin
                conv_in_c = C4[7:0];
                conv_out_c = C5[7:0];
                conv_hw = 8'd3;
                conv_k = 8'd3;
                conv_stride = 8'd1;
                conv_pad = 8'd1;
            end
            S_P2: begin
                pool_c = C2[7:0];
                pool_hw = 8'd7;
            end
            S_P3: begin
                pool_c = C5[7:0];
                pool_hw = 8'd3;
            end
            default: begin
            end
        endcase
    end

    always @(*) begin
        conv_bias = 32'sd0;
        conv_mult = 32'sd0;
        conv_shift = 8'd0;
        for (conv_lane = 0; conv_lane < PARALLEL; conv_lane = conv_lane + 1)
            conv_w_data[conv_lane] = 8'sd0;
        case (state)
            S_C1: begin
                for (conv_lane = 0; conv_lane < PARALLEL; conv_lane = conv_lane + 1)
                    conv_w_data[conv_lane] = conv1_w[conv_w_addr[conv_lane]];
                conv_bias = conv1_b[conv_oc];
                conv_mult = conv1_m[conv_oc];
                conv_shift = conv1_s[conv_oc];
            end
            S_C2: begin
                for (conv_lane = 0; conv_lane < PARALLEL; conv_lane = conv_lane + 1)
                    conv_w_data[conv_lane] = conv2_w[conv_w_addr[conv_lane]];
                conv_bias = conv2_b[conv_oc];
                conv_mult = conv2_m[conv_oc];
                conv_shift = conv2_s[conv_oc];
            end
            S_C3: begin
                for (conv_lane = 0; conv_lane < PARALLEL; conv_lane = conv_lane + 1)
                    conv_w_data[conv_lane] = conv3_w[conv_w_addr[conv_lane]];
                conv_bias = conv3_b[conv_oc];
                conv_mult = conv3_m[conv_oc];
                conv_shift = conv3_s[conv_oc];
            end
            S_C4: begin
                for (conv_lane = 0; conv_lane < PARALLEL; conv_lane = conv_lane + 1)
                    conv_w_data[conv_lane] = conv4_w[conv_w_addr[conv_lane]];
                conv_bias = conv4_b[conv_oc];
                conv_mult = conv4_m[conv_oc];
                conv_shift = conv4_s[conv_oc];
            end
            S_C5: begin
                for (conv_lane = 0; conv_lane < PARALLEL; conv_lane = conv_lane + 1)
                    conv_w_data[conv_lane] = conv5_w[conv_w_addr[conv_lane]];
                conv_bias = conv5_b[conv_oc];
                conv_mult = conv5_m[conv_oc];
                conv_shift = conv5_s[conv_oc];
            end
            default: begin
            end
        endcase
    end

    always @(*) begin
        fc_bias = 32'sd0;
        fc_mult = 32'sd0;
        fc_shift = 8'd0;
        for (fc_lane = 0; fc_lane < FC_PARALLEL; fc_lane = fc_lane + 1)
            fc_w_data[fc_lane] = 8'sd0;
        case (state)
            S_F1: begin
                for (fc_lane = 0; fc_lane < FC_PARALLEL; fc_lane = fc_lane + 1)
                    fc_w_data[fc_lane] = fc1_w[fc_w_addr[fc_lane]];
                fc_bias = fc1_b[fc_unit[5:0]];
                fc_mult = fc1_m[fc_unit[5:0]];
                fc_shift = fc1_s[fc_unit[5:0]];
            end
            S_F2: begin
                for (fc_lane = 0; fc_lane < FC_PARALLEL; fc_lane = fc_lane + 1)
                    fc_w_data[fc_lane] = fc2_w[fc_w_addr[fc_lane]];
                fc_bias = fc2_b[fc_unit[5:0]];
                fc_mult = fc2_m[fc_unit[5:0]];
                fc_shift = fc2_s[fc_unit[5:0]];
            end
            S_F3: begin
                for (fc_lane = 0; fc_lane < FC_PARALLEL; fc_lane = fc_lane + 1)
                    fc_w_data[fc_lane] = fc3_w[fc_w_addr[fc_lane]];
                fc_bias = fc3_b[fc_unit[3:0]];
                fc_mult = fc3_m[fc_unit[3:0]];
                fc_shift = fc3_s[fc_unit[3:0]];
            end
            default: begin
            end
        endcase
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
                    fm_b[conv_out_addr[13:0]] <= conv_out_data;
                else
                    fm_a[conv_out_addr[13:0]] <= conv_out_data;
            end
            if (pool_we) begin
                if (src_a)
                    fm_b[pool_out_addr[13:0]] <= pool_out_data;
                else
                    fm_a[pool_out_addr[13:0]] <= pool_out_data;
            end
            if (state == S_F1 && fc_we)
                hidden1[fc_out_index[5:0]] <= fc_out_data;
            if (state == S_F2 && fc_we)
                hidden2[fc_out_index[5:0]] <= fc_out_data;
            if (state == S_F3 && fc_we && (!have_class || fc_out_data > best_logit)) begin
                have_class <= 1'b1;
                best_logit <= fc_out_data;
                class_index <= fc_out_index[3:0];
            end

            if (start && (state == S_IDLE || state == S_HOLD)) begin
                state <= S_C1;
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
                if (state == S_C1 && conv_done) begin
                    state <= S_P1;
                    src_a <= 1'b0;
                    start_pending <= 1'b1;
                end else if (state == S_P1 && pool_done) begin
                    state <= S_C2;
                    src_a <= 1'b1;
                    start_pending <= 1'b1;
                end else if (state == S_C2 && conv_done) begin
                    state <= S_P2;
                    src_a <= 1'b0;
                    start_pending <= 1'b1;
                end else if (state == S_P2 && pool_done) begin
                    state <= S_C3;
                    src_a <= 1'b1;
                    start_pending <= 1'b1;
                end else if (state == S_C3 && conv_done) begin
                    state <= S_C4;
                    src_a <= 1'b0;
                    start_pending <= 1'b1;
                end else if (state == S_C4 && conv_done) begin
                    state <= S_C5;
                    src_a <= 1'b1;
                    start_pending <= 1'b1;
                end else if (state == S_C5 && conv_done) begin
                    state <= S_P3;
                    src_a <= 1'b0;
                    start_pending <= 1'b1;
                end else if (state == S_P3 && pool_done) begin
                    state <= S_F1;
                    src_a <= 1'b1;
                    start_pending <= 1'b1;
                end else if (state == S_F1 && fc_done) begin
                    state <= S_F2;
                    start_pending <= 1'b1;
                end else if (state == S_F2 && fc_done) begin
                    state <= S_F3;
                    start_pending <= 1'b1;
                end else if (state == S_F3 && fc_done) begin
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

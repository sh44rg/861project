`timescale 1ns/1ps

// Byte-stream boundary for host-side DMA integration.
// The host sends exactly IMAGE_BYTES signed INT8 values in CHW order. The
// accelerator starts automatically after the final accepted byte and emits
// one 16-bit class index. A PCIe/XDMA shell and width adapter live outside
// this module; this is the user-logic stream endpoint, not a PCIe endpoint.
module cnn_accel_stream_top #(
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
    parameter integer FM_REPLICAS = 0,
    parameter integer ENABLE_FUSE = 1,
    parameter integer IMAGE_BYTES = 3072,
    parameter MEM_DIR = "build/run/"
) (
    input  wire        clk,
    input  wire        rst_n,

    input  wire [7:0]  s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,

    output wire [15:0] m_axis_tdata,
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,

    output wire        busy
);
    localparam integer COUNT_W = (IMAGE_BYTES <= 1) ? 1 : $clog2(IMAGE_BYTES);
    localparam [1:0] ST_INPUT = 2'd0, ST_RUN = 2'd1, ST_OUTPUT = 2'd2;

    reg [1:0] state;
    reg [COUNT_W-1:0] image_count;
    reg [15:0] class_index_reg;
    reg result_valid;

    wire core_busy;
    wire core_done;
    wire [15:0] core_class_index;
    wire [AW-1:0] image_addr = image_count;
    wire input_fire = s_axis_tvalid && s_axis_tready;
    wire core_start = input_fire && (image_count == IMAGE_BYTES - 1);

    assign s_axis_tready = rst_n && (state == ST_INPUT);
    assign m_axis_tdata = class_index_reg;
    assign m_axis_tvalid = result_valid;
    assign busy = (state != ST_INPUT) || core_busy;

    cnn_accel #(
        .L(L), .P(P), .POOL_LANES(POOL_LANES), .AW(AW), .RW(RW),
        .SPAN(SPAN), .MAX_LAYERS(MAX_LAYERS), .FM_DEPTH(FM_DEPTH),
        .W_ROWS(W_ROWS), .T_ROWS(T_ROWS), .C_ROWS(C_ROWS),
        .FM_REPLICAS(FM_REPLICAS), .ENABLE_FUSE(ENABLE_FUSE), .MEM_DIR(MEM_DIR)
    ) core (
        .clk(clk), .rst_n(rst_n), .start(core_start),
        .img_we(input_fire), .img_addr(image_addr),
        .img_data(s_axis_tdata), .busy(core_busy), .done(core_done),
        .layer_done(), .layer_index(), .cycle_count(), .class_valid(),
        .class_index(core_class_index)
    );

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= ST_INPUT;
            image_count <= 0;
            class_index_reg <= 0;
            result_valid <= 1'b0;
        end else begin
            case (state)
                ST_INPUT: begin
                    result_valid <= 1'b0;
                    if (input_fire) begin
                        if (image_count == IMAGE_BYTES - 1) begin
                            image_count <= 0;
                            state <= ST_RUN;
                        end else begin
                            image_count <= image_count + 1'b1;
                        end
                    end
                end
                ST_RUN: begin
                    if (core_done) begin
                        class_index_reg <= core_class_index;
                        result_valid <= 1'b1;
                        state <= ST_OUTPUT;
                    end
                end
                ST_OUTPUT: begin
                    if (result_valid && m_axis_tready) begin
                        result_valid <= 1'b0;
                        state <= ST_INPUT;
                    end
                end
                default: begin
                    state <= ST_INPUT;
                    image_count <= 0;
                    result_valid <= 1'b0;
                end
            endcase
        end
    end

    initial begin
        if (IMAGE_BYTES < 1 || IMAGE_BYTES > (1 << AW))
            $error("IMAGE_BYTES must fit the cnn_accel image address space");
    end
endmodule

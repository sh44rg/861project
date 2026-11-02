`timescale 1ns/1ps

// One-image ready/valid workload for behavioral and synthesized simulations.
module tb_cnn_accel_stream_power #(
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
    parameter integer TIMEOUT_CYCLES = 50000000,
    parameter integer IMAGE_BYTES = 3072,
    parameter MEM_DIR = "build/run/"
);
    reg clk = 1'b0;
    always #2 clk = ~clk;

    reg rst_n = 1'b0;
    reg [7:0] s_axis_tdata = 0;
    reg s_axis_tvalid = 1'b0;
    wire s_axis_tready;
    wire [15:0] m_axis_tdata;
    wire m_axis_tvalid;
    reg m_axis_tready = 1'b1;
    wire busy;
    reg [7:0] image [0:IMAGE_BYTES-1];
    reg [31:0] sizes [0:15];
    integer index;
    integer accepted;
    reg [1023:0] image_path;

    cnn_accel_stream_top #(
        .L(L), .P(P), .POOL_LANES(POOL_LANES), .AW(AW), .RW(RW),
        .SPAN(SPAN), .MAX_LAYERS(MAX_LAYERS), .FM_DEPTH(FM_DEPTH),
        .W_ROWS(W_ROWS), .T_ROWS(T_ROWS), .C_ROWS(C_ROWS),
        .FM_REPLICAS(FM_REPLICAS), .ENABLE_FUSE(ENABLE_FUSE),
        .IMAGE_BYTES(IMAGE_BYTES), .MEM_DIR(MEM_DIR)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready), .m_axis_tdata(m_axis_tdata),
        .m_axis_tvalid(m_axis_tvalid), .m_axis_tready(m_axis_tready),
        .busy(busy)
    );

    initial begin
        image_path = {MEM_DIR, "image.mem"};
        $readmemh({MEM_DIR, "sizes.mem"}, sizes);
        $readmemh(image_path, image);
        repeat (4) @(negedge clk);
        rst_n = 1'b1;
        // Give XSim some cycles to settle reset and I/O in the primitive-level netlist.
        repeat (20) @(posedge clk);
        @(negedge clk);
        s_axis_tvalid = 1'b0;
        @(posedge clk);

        accepted = 0;
        index = 0;
        while (index < IMAGE_BYTES) begin
            @(negedge clk);
            s_axis_tdata = image[index];
            s_axis_tvalid = 1'b1;
            @(posedge clk);
            if (s_axis_tready) begin
                index = index + 1;
                accepted = accepted + 1;
            end
        end

        @(negedge clk);
        s_axis_tvalid = 1'b0;
        wait (m_axis_tvalid);
        if (accepted != IMAGE_BYTES)
            $fatal(1, "stream accepted %0d of %0d input bytes", accepted, IMAGE_BYTES);
        if (m_axis_tdata !== sizes[8][15:0])
            $fatal(1, "class mismatch: expected %0d got %0d", sizes[8], m_axis_tdata);
        $display("PASS stream inference: %0d bytes, class %0d", accepted, m_axis_tdata);
        @(posedge clk);
        #1 $finish;
    end

    initial begin
        repeat (TIMEOUT_CYCLES) @(posedge clk);
        $fatal(1, "SAIF workload timed out: index=%0d accepted=%0d ready=%b valid=%b output_valid=%b busy=%b",
               index, accepted, s_axis_tready, s_axis_tvalid, m_axis_tvalid, busy);
    end
endmodule

`timescale 1ns/1ps

// Self-checking bench for cnn_accel, for any compiled model and input.
// When each hardware layer finishes, its whole output buffer is compared with
// the PyTorch integer reference (exp.mem). The last two layers are written to
// MEM_DIR/hw_penultimate.txt and hw_logits.txt for the demo.
module tb_cnn_accel;
    parameter integer L = 32;
    parameter integer P = 32;
    parameter integer POOL_LANES = 9;
    parameter integer MAX_LAYERS = 16;
    parameter integer FM_DEPTH = 65536;
    parameter integer W_ROWS = 4096;
    parameter integer T_ROWS = 1024;
    parameter integer C_ROWS = 256;
    parameter integer FM_REPLICAS = 0;
    parameter integer ENABLE_FUSE = 1;
    parameter integer RW = 20;
    parameter integer TIMEOUT = 50000000;
    parameter integer TIMEOUT_CYCLES = TIMEOUT;
    parameter MEM_DIR = "build/run/";
    localparam integer AW = 17;
    localparam integer EXP_MAX = 1 << 18;

`ifdef FLAT_MEM
    `define TB_MEM(name) name
`else
    `define TB_MEM(name) {MEM_DIR, name}
`endif

    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    reg img_we = 0;
    reg [AW-1:0] img_addr = 0;
    reg signed [7:0] img_data = 0;
    wire busy, done, layer_done, class_valid;
    wire [7:0] layer_index;
    wire [31:0] cycle_count;
    wire [15:0] class_index;

    reg [31:0] sizes [0:15];
    reg [7:0] image [0:FM_DEPTH-1];
    reg [7:0] expected [0:EXP_MAX-1];
    reg [31:0] exp_index [0:2*MAX_LAYERS-1];
    integer i, j, offset, count, bad, errors, last_mark, fd, layers;
    reg signed [7:0] got;

    always #5 clk = ~clk;

    cnn_accel #(
        .L(L), .P(P), .POOL_LANES(POOL_LANES), .MAX_LAYERS(MAX_LAYERS), .RW(RW),
        .FM_DEPTH(FM_DEPTH), .W_ROWS(W_ROWS), .T_ROWS(T_ROWS), .C_ROWS(C_ROWS),
        .FM_REPLICAS(FM_REPLICAS), .ENABLE_FUSE(ENABLE_FUSE),
        .MEM_DIR(MEM_DIR)
    ) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .img_we(img_we), .img_addr(img_addr), .img_data(img_data),
        .busy(busy), .done(done), .layer_done(layer_done), .layer_index(layer_index),
        .cycle_count(cycle_count), .class_valid(class_valid), .class_index(class_index)
    );

    always @(posedge clk) begin
        if (layer_done) begin
            offset = exp_index[2 * layer_index];
            count = exp_index[2 * layer_index + 1];
            bad = 0;
            for (i = 0; i < count; i = i + 1) begin
                // layer i writes fm[(i + 1) % 2]
                got = layer_index[0] ? dut.fm0[i] : dut.fm1[i];
                if (got !== $signed(expected[offset + i])) begin
                    if (bad < 5)
                        $display("  FAIL layer %0d [%0d]: expected %0d got %0d",
                                 layer_index, i, $signed(expected[offset + i]), got);
                    bad = bad + 1;
                end
            end
            $display("layer %0d: %0d/%0d INT8 values match the PyTorch reference, %0d cycles",
                     layer_index, count - bad, count, cycle_count - last_mark);
            last_mark = cycle_count;
            errors = errors + bad;
            if (layer_index + 2 == layers || layer_index + 1 == layers) begin
                fd = $fopen(layer_index + 1 == layers ? `TB_MEM("hw_logits.txt")
                                                      : `TB_MEM("hw_penultimate.txt"), "w");
                for (i = 0; i < count; i = i + 1)
                    $fwrite(fd, "%0d\n", layer_index[0] ? dut.fm0[i] : dut.fm1[i]);
                $fclose(fd);
            end
        end
        if (done) begin
            if (!class_valid || class_index !== sizes[8][15:0]) begin
                $display("  FAIL class: expected %0d got %0d", sizes[8], class_index);
                errors = errors + 1;
            end
            if (errors == 0)
                $display("PASS cnn_accel class=%0d label=%0d cycles=%0d (L=%0d P=%0d)",
                         class_index, $signed(sizes[9]), cycle_count, L, P);
            else
                $fatal(1, "FAIL cnn_accel: %0d mismatches", errors);
            $finish;
        end
    end

    initial begin
        errors = 0;
        last_mark = 0;
        $readmemh(`TB_MEM("sizes.mem"), sizes);
        layers = sizes[0];
        if (sizes[6] != L || sizes[7] != P)
            $fatal(1, "memory files were compiled for L=%0d P=%0d but the bench has L=%0d P=%0d",
                   sizes[6], sizes[7], L, P);
        if (sizes[10] > FM_DEPTH || layers > MAX_LAYERS || sizes[5] > EXP_MAX)
            $fatal(1, "compiled model does not fit the bench memory parameters");
        $readmemh(`TB_MEM("image.mem"), image, 0, sizes[4] - 1);
        $readmemh(`TB_MEM("exp.mem"), expected, 0, sizes[5] - 1);
        $readmemh(`TB_MEM("exp_index.mem"), exp_index, 0, 2 * layers - 1);
        repeat (2) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);
        for (j = 0; j < sizes[4]; j = j + 1) begin
            img_we <= 1;
            img_addr <= j;
            img_data <= image[j];
            @(posedge clk);
        end
        img_we <= 0;
        start <= 1;
        @(posedge clk);
        start <= 0;
        repeat (TIMEOUT_CYCLES) @(posedge clk);
        $fatal(1, "cnn_accel timeout");
    end
endmodule

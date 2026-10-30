`timescale 1ns/1ps

// One feature-map copy for one MAC-lane read replica. Both buffers expose one
// synchronous read port and one write port; image, MAC, and pool writes are
// mutually exclusive in the accelerator schedule and share a write mux.
module feature_ram_replica #(
    parameter integer DEPTH = 65536,
    parameter integer AW = 17
) (
    input  wire                  clk,
    input  wire                  read_fm1,
    input  wire                  pool_read,
    input  wire [AW-1:0]         mac_read_addr,
    input  wire [15:0]           pool_read_addr,
    output reg  signed [7:0]     read_data,
    input  wire                  image_we,
    input  wire [AW-1:0]         image_addr,
    input  wire signed [7:0]     image_data,
    input  wire                  mac_we,
    input  wire                  mac_write_fm0,
    input  wire [AW-1:0]         mac_write_addr,
    input  wire signed [7:0]     mac_write_data,
    input  wire                  pool_we,
    input  wire                  pool_write_fm0,
    input  wire [15:0]           pool_write_addr,
    input  wire signed [7:0]     pool_write_data
);
    // Keep each independent ping-pong store in block RAM when its geometry
    // permits. Vivado otherwise prefers LUT RAM for the small per-replica
    // memories, which makes a large lane count consume distributed LUTs.
    (* ram_style = "block" *) reg signed [7:0] fm0 [0:DEPTH-1];
    (* ram_style = "block" *) reg signed [7:0] fm1 [0:DEPTH-1];
    wire [AW-1:0] read_addr = pool_read ? pool_read_addr : mac_read_addr;
    wire write_valid = image_we || mac_we || pool_we;
    wire [AW-1:0] write_addr = image_we ? image_addr : mac_we ? mac_write_addr : pool_write_addr;
    wire signed [7:0] write_data = image_we ? image_data : mac_we ? mac_write_data : pool_write_data;
    wire write_fm0 = image_we || (mac_we && mac_write_fm0) || (pool_we && pool_write_fm0);

    always @(posedge clk) begin
        read_data <= read_fm1 ? fm1[read_addr] : fm0[read_addr];
        if (write_valid) begin
            if (write_fm0) fm0[write_addr] <= write_data;
            else           fm1[write_addr] <= write_data;
        end
    end
endmodule

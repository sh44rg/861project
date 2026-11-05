`timescale 1ns/1ps
module audit_stream_tb;
reg clk=0; always #2.5 clk=~clk;
reg rst_n=0; reg [7:0] s_axis_tdata=0; reg s_axis_tvalid=0;
wire s_axis_tready; wire [15:0] m_axis_tdata; wire m_axis_tvalid; wire busy;
reg [7:0] image [0:783]; integer i; integer cycles=0; integer inference_cycles=0;
cnn_accel_stream_top dut(.clk(clk),.rst_n(rst_n),.s_axis_tdata(s_axis_tdata),
.s_axis_tvalid(s_axis_tvalid),.s_axis_tready(s_axis_tready),.m_axis_tdata(m_axis_tdata),
.m_axis_tvalid(m_axis_tvalid),.m_axis_tready(1'b1),.busy(busy));
always @(posedge clk) cycles<=cycles+1;
initial begin
$readmemh("/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/build/claims_2026-11-05/lenet5_ram/image.mem",image);
// Let the device's global startup reset release before applying the request.
#200; repeat(5) @(negedge clk); rst_n=1;
for(i=0;i<784;i=i+1) begin
 @(negedge clk);s_axis_tvalid=1;s_axis_tdata=image[i];
 @(posedge clk);while(!s_axis_tready) @(posedge clk);
end
@(negedge clk);s_axis_tvalid=0;inference_cycles=cycles;
wait(m_axis_tvalid); #1;
if(m_axis_tdata!==16'd7) $fatal(1,"POST_SYNTH_FAIL expected=7 actual=%0d",m_axis_tdata);
$display("POST_SYNTH_PASS model=lenet5 image=0 bytes=784 class=%0d cycles_after_input=%0d",m_axis_tdata,cycles-inference_cycles);
$finish;
end
initial begin repeat(137674) @(posedge clk);$fatal(1,"POST_SYNTH_TIMEOUT");end
endmodule

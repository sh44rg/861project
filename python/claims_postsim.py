"""Run the synthesized CNN netlist with a real input image through the public stream ports."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from claims_report import ROOT,OUT,BUILD

def command_run(command,cwd,log,timeout):
    with log.open('w') as stream:
        p=subprocess.Popen(command,cwd=cwd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            return dict(returncode=p.returncode,status='timeout')
    return dict(returncode=p.returncode,status='completed' if p.returncode==0 else 'failed')

def run(tag):
    synth=OUT/'synthesis'/tag
    out=OUT/'post_synthesis_simulation'/tag;out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return
    mem=BUILD/tag;ref=json.loads((mem/'reference.json').read_text())
    image=(mem/'image.mem').read_text().splitlines();count=len(image)
    # No DUT generic overrides: the synthesized netlist has fixed parameters.
    bench=f'''`timescale 1ns/1ps
module audit_stream_tb;
reg clk=0; always #2.5 clk=~clk;
reg rst_n=0; reg [7:0] s_axis_tdata=0; reg s_axis_tvalid=0;
wire s_axis_tready; wire [15:0] m_axis_tdata; wire m_axis_tvalid; wire busy;
reg [7:0] image [0:{count-1}]; integer i; integer cycles=0; integer inference_cycles=0;
cnn_accel_stream_top dut(.clk(clk),.rst_n(rst_n),.s_axis_tdata(s_axis_tdata),
.s_axis_tvalid(s_axis_tvalid),.s_axis_tready(s_axis_tready),.m_axis_tdata(m_axis_tdata),
.m_axis_tvalid(m_axis_tvalid),.m_axis_tready(1'b1),.busy(busy));
always @(posedge clk) cycles<=cycles+1;
initial begin
$readmemh("{mem}/image.mem",image);
// Let the device's global startup reset release before applying the request.
#200; repeat(5) @(negedge clk); rst_n=1;
for(i=0;i<{count};i=i+1) begin
 @(negedge clk);s_axis_tvalid=1;s_axis_tdata=image[i];
 @(posedge clk);while(!s_axis_tready) @(posedge clk);
end
@(negedge clk);s_axis_tvalid=0;inference_cycles=cycles;
wait(m_axis_tvalid); #1;
if(m_axis_tdata!==16'd{ref['prediction']}) $fatal(1,"POST_SYNTH_FAIL expected={ref['prediction']} actual=%0d",m_axis_tdata);
$display("POST_SYNTH_PASS model={ref['model']} image=0 bytes={count} class=%0d cycles_after_input=%0d",m_axis_tdata,cycles-inference_cycles);
$finish;
end
initial begin repeat({max(100000,ref['params']['TIMEOUT_CYCLES']+count+1000)}) @(posedge clk);$fatal(1,"POST_SYNTH_TIMEOUT");end
endmodule
'''
    (out/'audit_stream_tb.sv').write_text(bench)
    base=Path('/home/meesa/Vivado/2026.1/Vivado')
    commands=[(['xvlog','--relax',str(synth/'netlist.v'),str(base/'data/verilog/src/glbl.v')],'compile_netlist.log',180),
              (['xvlog','-sv','audit_stream_tb.sv'],'compile_bench.log',120),
              (['xelab','audit_stream_tb','glbl','-L','unisims_ver','-L','unimacro_ver','-L','secureip','-s','audit_gate','-debug','off'],'elaborate.log',300),
              (['xsim','audit_gate','-runall'],'simulation.log',600)]
    start=time.monotonic();result={}
    for cmd,name,timeout in commands:
        print(tag,name,flush=True)
        result=command_run(cmd,out,out/name,timeout)
        if result['status']!='completed':result['stage']=name;break
    simlog=out/'simulation.log'
    result.update(tag=tag,seconds=round(time.monotonic()-start,1),
                  passed=simlog.exists() and 'POST_SYNTH_PASS' in simlog.read_text(errors='replace') and result['status']=='completed',
                  expected_class=ref['prediction'],test_image=0,comparison='streamed final class only; functional netlist, no routing/SDF')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    import sys
    for tag in sys.argv[1:]:run(tag)

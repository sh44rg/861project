"""Run a bounded, resumable Vivado claim matrix without altering the implementation."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'claims_2026-11-05'
BUILD = ROOT / 'build' / 'claims_2026-11-05'
sys.path.insert(0, str(ROOT / 'python'))

def word(x):
    return '{' + str(x).replace('}', '\\}') + '}'

def job(tag, top, params, slides, files=None, **extra):
    return dict(tag=tag, top=top, params=params, slides=slides,
                files=files or [top+'.sv'], **extra)

def module_jobs():
    jobs = [job('requant_int32', 'requant_relu', {}, [3])]
    for p in (16, 32):
        jobs.append(job(f'pool_fuse_p{p}', 'pool_fuse', {'P':p}, [6,8]))
    for l,p,pack in [(1,1,0),(32,1,0),(32,32,0),(32,32,1),(64,16,1),
                     (8,4,1),(16,8,1),(32,8,1),(32,16,1),(64,32,1),(128,16,1),(128,32,1)]:
        jobs.append(job(f'cnn_mac_l{l}_p{p}_pack{pack}', 'mac_engine', {'L':l,'P':p,'PACK':pack},
                        [4,5,6,7,8], ['requant_relu.sv','mac_engine.sv']))
    for opc in (1,8):
        jobs.append(job(f'gpt_rms_opc{opc}', 'rmsnorm_unit',
                        {'DIM':64,'EXTERNAL_X':1,'OPC':opc,'NORM_SCALE':26}, [12,13,16]))
    for lanes,rows,tokens in [(4,1,1),(64,1,1),(32,2,1),(64,2,1),(64,4,1),
                              (64,4,4),(64,4,5),(64,4,16)]:
        jobs.append(job(f'gpt_matvec_l{lanes}_r{rows}_b{tokens}', 'matvec_stream',
                        {'MAX_IN':172,'MAX_OUT':512,'LANES':lanes,'ROWS':rows,'TOKENS':tokens,
                         'WEIGHT_AW':20,'EXTERNAL_X':1}, [11,13,14,15,16]))
    for context in (16,24,64):
        jobs.append(job(f'gpt_attention_ctx{context}', 'attention_unit',
                        {'HEAD_DIM':8,'MAX_CONTEXT':context,'SCORE_DIVISOR':32}, [11,14,16]))
    for width in (1,4):
        jobs.append(job(f'gpt_argmax_w{width}', 'argmax_unit', {'INDEX_WIDTH':16,'WIDTH':width}, [11,14,16]))
    jobs.append(job('gpt_sequencer', 'op_sequencer', {'N_LAYERS':5}, [11,16]))
    for context,batch in ((24,1),(24,5),(64,16),(512,1)):
        jobs.append(job(f'gpt_controller_ctx{context}_b{batch}', 'generate_ctrl',
                        {'SEQ':context,'VOCAB':512,'PROMPT_DEPTH':context,'BATCH':batch}, [15,16]))
    return jobs

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    snap = OUT/'source_snapshot'
    snap.mkdir(exist_ok=True)
    hashes={}
    for f in sorted((ROOT/'rtl').glob('*.sv')):
        shutil.copy2(f,snap/f.name)
        hashes[str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
    (OUT/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    jobs=module_jobs()
    import compile as compiler
    import torch
    torch.set_num_threads(2)
    cnn_files=['requant_relu.sv','mac_engine.sv','pool_fuse.sv','pool_engine.sv',
               'feature_ram_replica.sv','cnn_accel.sv','cnn_accel_stream_top.sv']
    for model in ('mlp','lenet5','alexnet'):
        for profile in ('optimized','ram'):
            mem=BUILD/f'{model}_{profile}'
            cfg = dict(lanes=32,par=32,fuse=True,flatten=True,pool_lanes=9,fm_replicas=0) if profile=='optimized' else dict(lanes=8,par=1,fuse=False,flatten=True,pool_lanes=1,fm_replicas=8)
            ref=compiler.compile_image(model,0,mem,**cfg)
            params=dict(ref['params'])
            params.pop('TIMEOUT_CYCLES',None)
            params.update(IMAGE_BYTES=len((mem/'image.mem').read_text().splitlines()),MEM_DIR='"'+str(mem)+'/'+'"')
            jobs.append(job(f'{model}_{profile}', 'cnn_accel_stream_top',params,[2,3,4,6,7,16,17,18],cnn_files,
                            model=model,profile=profile,memory=str(mem),timeout=900))
    from pack_transformer import pack
    from transformer_sim import build_params
    meta_path=ROOT/'build/gpt/stories260k/model.json'
    meta=json.loads(meta_path.read_text())
    prompt=[1,403,407,261,378]
    mem=BUILD/'gpt_ctx24_r4'
    pack(meta_path,mem,prompt,24,context_len=24,rows=4)
    par=build_params(meta,mem,prompt,24,24,8,True,True,True,8,4,1)
    params={k:v for k,v in par.items() if k not in ['CHECK_ALL_LOGITS','DUMP_LAYERS','PROFILE','TIMEOUT_CYCLES','N_PROMPT','N_FORWARD','MEM_DIR','EXP_FILE']}
    for key,name in [('MULT_FILE','multiplier.mem'),('SHIFT_FILE','shift.mem'),('EMBED_FILE','embedding.mem'),('ROPE_COS_FILE','rope_cos.mem'),('ROPE_SIN_FILE','rope_sin.mem'),('SILU_FILE','silu.mem'),('EXP_FILE','exp.mem')]:
        params[key]='"'+str(mem/name)+'"'
    params['W_PREFIX']='"'+str(mem/'w.lane')+'"'
    jobs.append(job('gpt_full_ctx24_l64_r4', 'transformer_top',params,[11,12,13,14,16,17,18],
                    ['matvec_stream.sv','rmsnorm_unit.sv','attention_unit.sv','argmax_unit.sv','op_sequencer.sv','transformer_top.sv'],
                    model='stories260k',memory=str(mem),timeout=1200))
    (OUT/'manifest.json').write_text(json.dumps(dict(part='xcu250-figd2104-2L-e',period_ns=5.0,
        description='5 ns synthesis target; 0.5 ns assumed I/O budgets; no placement/routing. Module ports remain externally visible.',
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),jobs=jobs),indent=2)+'\n')
    print(f'Prepared {len(jobs)} synthesis configurations',flush=True)

def parse_result(directory):
    result={}
    report=(directory/'utilization.rpt').read_text() if (directory/'utilization.rpt').exists() else ''
    for field,label in [('LUT','CLB LUTs'),('FF','CLB Registers'),('DSP','DSPs'),('BRAM_tiles','Block RAM Tile'),('URAM','URAM')]:
        match=re.search(r'^\|\s*'+re.escape(label)+r'\*?\s*\|\s*([\d.,]+)',report,re.M)
        if match:result[field]=float(match[1].replace(',',''))
    p=directory/'timing_metrics.txt'
    if p.exists():
        for line in p.read_text().splitlines():
            if '=' in line:
                key,val=line.split('=',1)
                try:val=float(val)
                except ValueError:pass
                result[key]=val
    return result

def available_gb():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):return int(line.split()[1])/1024**2
    return 100

def run_job(j):
    out=OUT/'synthesis'/j['tag'];out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    if (out/'COMPLETE').exists():
        result=dict(tag=j['tag'],status='completed',returncode=0,seconds=None,
                    reason='Recovered completed reports after runner restart',**parse_result(out))
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    period=5.0
    xdc=out/'constraints.xdc'
    xdc.write_text(('create_clock -name claim_clk -period 5.000 [get_ports clk]\n' if j['top'] not in ('requant_relu','pool_fuse') else 'create_clock -name claim_clk -period 5.000\n')+
        'set claim_inputs [get_ports -filter {DIRECTION == IN && NAME != clk && NAME != rst_n}]\n'
        'set claim_outputs [get_ports -filter {DIRECTION == OUT}]\n'
        'set_input_delay -clock claim_clk -max 0.500 $claim_inputs\n'
        'set_output_delay -clock claim_clk -max 0.500 $claim_outputs\n'+
        ('set_false_path -from [get_ports rst_n]\n' if j['top'] not in ('requant_relu','pool_fuse') else ''))
    cfg=out/'config.tcl'
    cfg.write_text(f'set top {word(j["top"])}\nset out {word(out)}\nset period {period}\nset constraints {word(xdc)}\n'+
        'set sources [list '+' '.join(word(OUT/'source_snapshot'/f) for f in j['files'])+']\n'+
        'set generics [list '+' '.join(word(f'{k}={v}') for k,v in j['params'].items())+']\n')
    command=['vivado','-mode','batch','-nojournal','-log',str(out/'vivado.log'),'-source',str(ROOT/'scripts/claims_synth.tcl'),'-tclargs',str(cfg)]
    start=time.monotonic();status='failed';reason='';low_count=0;peak=0
    print('START '+j['tag'],flush=True)
    with (out/'console.log').open('w') as log:
        proc=subprocess.Popen(command,cwd=out,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while proc.poll() is None:
            time.sleep(2)
            # Keep enough physical memory for the desktop and other work.
            low_count=low_count+1 if available_gb()<1.5 else 0
            if time.monotonic()-start>j.get('timeout',600):reason='time limit exceeded'
            if low_count>=3:reason='stopped before exhausting available physical memory'
            if reason:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                break
        if (out/'COMPLETE').exists() and proc.returncode==0:status='completed'
    result=dict(tag=j['tag'],status=status,returncode=proc.returncode,seconds=round(time.monotonic()-start,1),reason=reason,**parse_result(out))
    if status!='completed' and not reason:
        errors=[line for line in (out/'console.log').read_text(errors='replace').splitlines() if 'ERROR:' in line]
        result['reason']='\n'.join(errors[-6:]) or 'No completion marker; inspect console.log'
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RESULT '+json.dumps(result),flush=True)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--select');args=ap.parse_args()
    if args.prepare:prepare();return
    manifest=json.loads((OUT/'manifest.json').read_text())
    jobs=manifest['jobs']
    if args.select:jobs=[j for j in jobs if re.search(args.select,j['tag'])]
    for j in jobs:
        run_job(j)
        results=[json.loads(p.read_text()) for p in sorted((OUT/'synthesis').glob('*/result.json'))]
        (OUT/'synthesis_summary.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()

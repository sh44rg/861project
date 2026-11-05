"""Fresh model/optimization checks accompanying the synthesis claim matrix."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
OUT=ROOT/'reports/claims_2026-11-05/verification'
BUILD=ROOT/'build/claims_2026-11-05'
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import numpy as np
import torch
torch.set_num_threads(2)
import compile as compiler
import sim
import transformer_sim
from pack_transformer import pack

# The existing helpers use unlimited make jobs. Bound compilation for this audit.
original_run=subprocess.run
def bounded_run(command,*args,**kwargs):
    if isinstance(command,list) and command and str(command[0])=='verilator':
        command=list(command)
        if '-j' in command:command[command.index('-j')+1]='2'
    return original_run(command,*args,**kwargs)
subprocess.run=bounded_run

def save(tag,data):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/(tag+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    print(tag,json.dumps({k:v for k,v in data.items() if k!='log'}),flush=True)

def cnn():
    configs=[('mlp_final','mlp',{}),('lenet5_final','lenet5',{}),('alexnet_final','alexnet',{}),
        ('alexnet_A0','alexnet',dict(lanes=1,par=1,fuse=False,flatten=False,pool_lanes=1)),
        ('alexnet_A1','alexnet',dict(lanes=32,par=1,fuse=False,flatten=False)),
        ('alexnet_A2','alexnet',dict(fuse=False,flatten=False)),
        ('alexnet_A3','alexnet',dict(fuse=False)),('lenet5_unfused','lenet5',dict(fuse=False)),
        ('alexnet_l64_p16','alexnet',dict(lanes=64,par=16)),
        ('alexnet_l128_p32','alexnet',dict(lanes=128,par=32))]
    for tag,model,cfg in configs:
        if (OUT/(tag+'.json')).exists():continue
        print('START '+tag,flush=True)
        start=time.monotonic();mem=BUILD/('verify_'+tag)
        ref=compiler.compile_image(model,0,mem,**cfg)
        result=sim.run(mem,'verilator')
        (mem/'simulation.log').write_text(result['log'])
        save(tag,dict(model=model,params=ref['params'],test_image=0,seconds=round(time.monotonic()-start,1),
                      **{k:v for k,v in result.items() if k!='log'},log_file=str(mem/'simulation.log')))

def gpt():
    model=ROOT/'build/gpt/stories260k/model.json';meta=json.loads(model.read_text())
    prompt=[1,403,407,261,378]
    for rows,opc in [(1,1),(1,8),(2,8),(4,8)]:
        tag=f'gpt_r{rows}_opc{opc}_24passes'
        if (OUT/(tag+'.json')).exists():continue
        print('START '+tag,flush=True);start=time.monotonic();mem=BUILD/('verify_'+tag)
        pack(model,mem,prompt,24,context_len=24,rows=rows)
        par=transformer_sim.build_params(meta,mem,prompt,24,24,8,True,True,True,opc,rows,1)
        log=transformer_sim.run_verilator(par,mem)
        (mem/'simulation.log').write_text(log)
        match=re.search(r'PASS transformer_top forwards=(\d+) total_cycles=(\d+)',log)
        save(tag,dict(passed=bool(match),seconds=round(time.monotonic()-start,1),
                      params=par,passes=24,core_cycles=int(match[2]) if match else None,
                      log_file=str(mem/'simulation.log'),
                      expected_logits_sha256=hashlib.sha256((mem/'logits_all.mem').read_bytes()).hexdigest()))
    for batch,forwards,prompt_ids in [(1,24,prompt),(4,24,prompt),(5,24,prompt),(16,60,(prompt*8))]:
        tag=f'gpt_generate_b{batch}_prompt{len(prompt_ids)}'
        if (OUT/(tag+'.json')).exists():continue
        print('START '+tag,flush=True);start=time.monotonic();mem=BUILD/('verify_'+tag)
        context=max(32,forwards+1)
        pack(model,mem,prompt_ids,forwards,context_len=context,rows=4)
        par=transformer_sim.build_params(meta,mem,prompt_ids,forwards,context,8,True,False,False,8,4,batch)
        par={k:v for k,v in par.items() if k in transformer_sim.ONCHIP_PARAMS}
        log=transformer_sim.run_verilator(par,mem,True);(mem/'simulation.log').write_text(log)
        save(tag,dict(passed='PASS transformer_generate' in log,params=par,
                      seconds=round(time.monotonic()-start,1),log_file=str(mem/'simulation.log'),
                      run_lines=[line for line in log.splitlines() if line.startswith(('run ','onchip_loop','PASS'))]))

def quality():
    import datasets,nets,qnet
    for model in ('mlp','lenet5','alexnet'):
        tag=model+'_test_accuracy'
        if (OUT/(tag+'.json')).exists():continue
        print('START '+tag,flush=True);start=time.monotonic()
        spec,layers=qnet.load(model)
        _,_,images,labels=datasets.load(spec['dataset'])
        fmodel=nets.build_torch(spec)
        fmodel.load_state_dict(torch.load(ROOT/'models'/model/'model.pt',map_location='cpu'))
        fmodel.eval();fp=[];ip=[]
        with torch.no_grad():
            for begin in range(0,len(images),32):
                batch=images[begin:begin+32]
                fp.extend(fmodel(torch.from_numpy(datasets.normalise(spec['dataset'],batch))).argmax(1).numpy().tolist())
                logits=qnet.int_forward(layers,spec,datasets.quantise_input(spec['dataset'],batch))
                ip.extend(logits.reshape(len(batch),-1).argmax(1).tolist())
                if begin%1024==0:print(f'{model} accuracy {begin}/{len(images)}',flush=True)
        save(tag,dict(images=len(images),float_accuracy=float(np.mean(np.array(fp)==labels)),
                      int8_accuracy=float(np.mean(np.array(ip)==labels)),float_int8_agreement=float(np.mean(np.array(fp)==ip)),
                      seconds=round(time.monotonic()-start,1)))
    tag='gpt_quality_6400positions'
    if not (OUT/(tag+'.json')).exists():
        import calibrate
        from llama_float import Tokenizer
        print('START '+tag,flush=True);start=time.monotonic()
        seq=calibrate.load_sequences(ROOT/'data/tinystories/valid.txt',Tokenizer(ROOT/'checkpoints/tok512.bin',512),512,slice(2000,2050),128)
        result=calibrate.evaluate(ROOT/'checkpoints/stories260K.bin',ROOT/'build/gpt/stories260k/model.json',seq)
        save(tag,dict(**result,stories=50,story_slice=[2000,2050],max_tokens_per_story=128,
                      seconds=round(time.monotonic()-start,1)))

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for name in sys.argv[1:] or ['cnn','gpt','quality']:
        try:globals()[name]()
        except Exception:
            (OUT/(name+'_error.txt')).write_text(traceback.format_exc());traceback.print_exc()

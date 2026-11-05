"""Repeat the slide-17 image/random-layer regression in the audit output directory."""
import json
from pathlib import Path
import time
import numpy as np
import claims_verify as audit
import datasets
import nets
import regress

def main():
    out=audit.OUT
    for model in ('mlp','lenet5','alexnet'):
        path=out/f'{model}_regression200.json'
        if path.exists():continue
        start=time.monotonic()
        _,_,images,_=datasets.load(nets.SPECS[model]['dataset'])
        indices=np.random.default_rng(2026).choice(len(images),size=200,replace=False)
        directory=audit.BUILD/f'regress_{model}'
        results=[]
        for i,index in enumerate(indices,1):
            ref=audit.compiler.compile_image(model,int(index),directory)
            r=audit.sim.run(directory,'verilator')
            results.append(dict(index=int(index),passed=r['passed'],prediction=r['class'],label=ref['label'],cycles=r['cycles']))
            if not r['passed']:(out/f'{model}_failure_{index}.log').write_text(r['log'])
            if i%20==0:print(model,i,'/200',round(time.monotonic()-start,1),'seconds',flush=True)
        audit.save(model+'_regression200',dict(images=200,bit_exact=sum(r['passed'] for r in results),
                   hardware_correct=sum(r['prediction']==r['label'] for r in results),seed=2026,
                   seconds=round(time.monotonic()-start,1),cases=results))
    path=out/'random_layers200.json'
    if not path.exists():
        start=time.monotonic();results=[]
        for seed in range(1,201):
            cfg=regress.RANDOM_CONFIGS[seed%6]
            directory=audit.BUILD/f'random_{seed%6}'
            ref=audit.compiler.compile_random(seed,directory,**cfg)
            r=audit.sim.run(directory,'icarus')
            results.append(dict(seed=seed,config=cfg,passed=r['passed'],cycles=r['cycles']))
            if not r['passed']:(out/f'random_failure_{seed}.log').write_text(r['log'])
            if seed%10==0:print('random',seed,'/200',round(time.monotonic()-start,1),'seconds',flush=True)
        audit.save('random_layers200',dict(cases=results,bit_exact=sum(r['passed'] for r in results),
                    count=200,configurations=6,seconds=round(time.monotonic()-start,1)))

if __name__=='__main__':main()

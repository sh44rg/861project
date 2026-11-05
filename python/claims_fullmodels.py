"""Start full-model synthesis after the independent module queues drain."""
import json
import time
from claims_report import OUT,run_job
from claims_postsim import run as post_simulate

manifest=json.loads((OUT/'manifest.json').read_text())
modules=[j for j in manifest['jobs'] if not j.get('model')]
while any(not (OUT/'synthesis'/j['tag']/'result.json').exists() for j in modules):
    time.sleep(5)
for job in manifest['jobs']:
    if not job.get('model'):continue
    result=run_job(job)
    if result['status']=='completed' and job['top']=='cnn_accel_stream_top':
        post_simulate(job['tag'])
print('Full-model synthesis and available CNN netlist simulations finished.',flush=True)

"""Build the reviewable report index and claim-to-evidence tables from completed runs."""
import csv
import io
import json
from pathlib import Path
import re
from claims_report import OUT,ROOT

def read(path):
    return json.loads(path.read_text()) if path.exists() else {}

def main():
    manifest=read(OUT/'manifest.json')
    results={p.parent.name:read(p) for p in (OUT/'synthesis').glob('*/result.json')}
    verification={p.stem:read(p) for p in (OUT/'verification').glob('*.json')}
    (OUT/'synthesis_summary.json').write_text(json.dumps(list(results.values()),indent=2)+'\n')
    fields=['tag','status','LUT','FF','DSP','BRAM_tiles','URAM','worst_constrained_slack_ns','period_ns','seconds','reason']
    with (OUT/'synthesis_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for job in manifest['jobs']:w.writerow(results.get(job['tag'],dict(tag=job['tag'],status='pending')))
    claims=[]
    def c(slides,claim,kind,synth=(),verify=(),note=''):
        claims.append(dict(slides=slides,claim=claim,evidence_type=kind,synthesis=list(synth),verification=list(verify),note=note))
    c('1,4,11','Shared CNN engine and shared GPT matvec architecture','RTL + synthesis',
      ['cnn_mac_l32_p32_pack1','gpt_matvec_l64_r4_b1'],note='Two different engines, one reused within each workload family.')
    c('2,18','AlexNet 89,453,719 -> 88,206 cycles; 1,014x','fresh behavioral simulation',
      ['alexnet_optimized'],['alexnet_A0','alexnet_final'], 'Scalar baseline is now simulated as well as modeled. Cycle ratio assumes equal clock.')
    c('2,13,18','GPT 72,602 -> 1,985 average cycles; 36.6x','fresh behavioral simulation',
      ['gpt_full_ctx24_l64_r4'],['gpt_historical_baseline','gpt_r4_opc8_24passes'],
      'Averages over 24 forward passes, not fixed generated-token latency. Historical baseline uses the original single-scale arithmetic; optimized run is calibrated.')
    c('2','AlexNet 89M MACs / 1.3M weights; GPT geometry','model metadata / compiler',
      note='Exact CNN values: 89,257,216 dense MACs and 1,312,704 weights. GPT: 5 layers, dim 64, hidden 172, 8 Q / 4 KV heads, vocabulary 512.')
    c('3','MLP 98.28/98.28; LeNet 99.22/99.23; AlexNet 89.79/89.85 accuracy','fresh full-test software evaluation',
      verify=['mlp_test_accuracy','lenet5_test_accuracy','alexnet_test_accuracy'],note='10,000 test images/model. Synthesis does not measure accuracy.')
    c('3','INT32 requantizer uses four DSPs','fresh Vivado synthesis',['requant_int32'],note='Current 32-bit design tested. No artificial 64-bit baseline was invented for the approximately-16-DSP comparison.')
    c('3','INT8 tensor/rounding/ReLU contract','RTL inspection + functional simulation',verify=['mlp_final','lenet5_final','alexnet_final'],
      note='INT8 stored weights/activations; INT32 bias/accumulation and INT64 product; ReLU is conditional. GPT has a separate contract.')
    c('4,9','Output-stationary, as in Eyeriss','literature/RTL attribution',note='Correction: our accumulation is output-stationary; Eyeriss is row-stationary. Synthesis cannot establish literature attribution.')
    c('5','A1 14x; A2 411x / 29x incremental','fresh behavioral simulation',
      ['cnn_mac_l1_p1_pack0','cnn_mac_l32_p1_pack0','cnn_mac_l32_p32_pack0'],['alexnet_A0','alexnet_A1','alexnet_A2'],
      'A0 -> A1 also changes POOL_LANES from 1 to 9; cannot attribute the whole gain to MAC lanes alone.')
    c('6','Flattening: 217,691 -> 110,423 cycles','fresh behavioral simulation',
      ['cnn_mac_l32_p32_pack1'],['alexnet_A2','alexnet_A3'], 'Compiler schedule changes; unchanged MAC parameters do not produce a separate module-area saving.')
    c('6','Fusion: 110,423 -> 88,206; buffers 65,536 -> 14,400 bytes','fresh behavioral simulation / compiler',
      ['pool_fuse_p32','alexnet_optimized'],['alexnet_A3','alexnet_final'], 'Memory figures are per ping-pong bank; before physical replication.')
    c('6','121 runtime dividers removed by tap tables','historical design claim',
      ['cnn_mac_l32_p32_pack1'],note='Current RTL is synthesized, but no matched fresh before/after 121-divider synthesis experiment is claimed.')
    c('6,7,18','40.0/78.9/98.8% utilization and 93.6% busy','derived metric',
      verify=['alexnet_A2','alexnet_A3','alexnet_final','alexnet_l128_p32'],note='Dense MACs/(cycles*L*P), not measured lane activity; includes padding and eliminated outputs.')
    c('7','64x16 is about 2% slower than 32x32','fresh behavioral simulation + synthesis',
      ['cnn_mac_l32_p32_pack1','cnn_mac_l64_p16_pack1'],['alexnet_final','alexnet_l64_p16'])
    c('7','4096 multipliers: AlexNet scaling; LeNet 29% efficiency','fresh behavioral simulation + synthesis',
      ['cnn_mac_l128_p32_pack1'],['alexnet_l128_p32','lenet5_final'],note='The slide efficiency is a dense-equivalent metric.')
    c('7','512 BRAM36 for 64 replicated read lanes cannot fit one chosen SLR budget','analytical memory mapping',
      note='A proposed mapping, not an inferred BRAM measurement. Full-model reports show what Vivado actually maps. Shell/SLR budget is distinct from full-device resources.')
    c('8,9','Packing 1152 -> 640 DSP; 64.0K -> 68.7K LUT','fresh Vivado comparison against historical Yosys',
      ['cnn_mac_l32_p32_pack0','cnn_mac_l32_p32_pack1'],note='Native Vivado inference may map unpacked INT8 multiplies to LUTs. No USE_DSP attributes were added to force the slide result.')
    c('8','All 16.7M INT8 triples and random layers verify packing','mathematical test + RTL counterexample',
      verify=['random_layers200'],note='The exhaustive Python identity test passes but omits the RTL 26-bit packed-operand truncation. wb=-128, wa=-1, a=1 produces +128 rather than -128. Saved CNN weights exclude -128.')
    c('9','Research attribution / original contribution labels','literature/implementation review',note='No synthesis result can establish novelty; use the separate slides_audit.md corrections.')
    c('10','Network Slimming 15.95% fewer MACs; 89.78 -> 86.94 accuracy','historical FP32 software experiment',
      note='No pruned RTL/checkpoint in the current hardware flow; no post-synthesis result exists for this screen.')
    c('10','W6 90.62%; W4 87.11%; W8 89.45%','fresh software precision screen',
      verify=['alexnet_lowbit_sparse_seed861'],note='256 validation examples, original seed 861; current arithmetic/ROM remains INT8. No W6/W4 hardware was synthesized.')
    c('10','43.3% sparse MAC skips and HWC read savings','fresh software opportunity estimates',
      verify=['alexnet_lowbit_sparse_seed861'],note='43.3% is independence-based; neither compressed sparse hardware nor HWC read hardware is implemented.')
    c('11','Sequencer 25 LUT; 20 attention units; tables','fresh Vivado module synthesis',
      ['gpt_sequencer','gpt_attention_ctx16','gpt_attention_ctx24','gpt_full_ctx24_l64_r4'],note='25 LUT is a Yosys estimate, not a Vivado requirement. Attention table uses the actual calibrated exp ROM.')
    c('12,18','Tuned GPT approximately 90% agreement / 3.66 perplexity','fresh 6400-position software evaluation',
      verify=['gpt_quality_6400positions'],note='Current export reproduces 89.78125% / 3.665747; slide 90.0% comes from a different historical export.')
    c('12','Single scale 1.4% / 112; p99.99 80.9% / 4.28; dev residual sweep','fresh software quality comparisons; historical dev sweep',
      verify=['gpt_quality_single_scale','gpt_quality_p9999'],note='These are software quality claims, not post-synthesis claims. p99.99 recalibration uses 100 stories; evaluation uses 50 disjoint held-out stories. The 40-configuration historical dev sweep is not claimed as rerun.')
    c('13','11922 -> 5715 from G3-G5; attention/RoPE historical breakdown','historical intermediate architectures',
      ['gpt_matvec_l4_r1_b1','gpt_matvec_l64_r1_b1','gpt_attention_ctx24'],
      ['gpt_r1_opc1_24passes'], 'Fresh final G3-G5 configuration should reproduce 5715 per pass. Intermediate individual G3/G4/G5 designs are not reconstructed by toggling unrelated modern parameters.')
    c('13','G8: 5715 -> 5099 cycles, 10.8%, +1.6K LUT','fresh simulation and matched OPC synthesis',
      ['gpt_rms_opc1','gpt_rms_opc8'],['gpt_r1_opc1_24passes','gpt_r1_opc8_24passes'],note='Fresh Vivado area difference supersedes the historical Yosys +1.6K for this tool/constraint set.')
    c('14','Rows 1/2/4: 5099/3023/1985 cycles; +12.5K LUT/+213 DSP','fresh simulation and module synthesis',
      ['gpt_matvec_l64_r1_b1','gpt_matvec_l64_r2_b1','gpt_matvec_l64_r4_b1'],
      ['gpt_r1_opc8_24passes','gpt_r2_opc8_24passes','gpt_r4_opc8_24passes'])
    c('14','32 lanes x 2 rows equals 64 lanes x 1 row','synthesis / historical cycle equivalence',
      ['gpt_matvec_l32_r2_b1','gpt_matvec_l64_r1_b1'],note='No assertion that equal multiplier count implies equal Vivado area or timing.')
    c('14','Attention 12720/47640=27%; operation profile','fresh profiled behavioral simulation',
      ['gpt_attention_ctx24'],['gpt_r4_opc8_24passes'])
    c('14','Four rows is the maximum and memory stays the same','layout contract / synthesis',
      ['gpt_matvec_l64_r1_b1','gpt_matvec_l64_r4_b1'],note='Four rows is the current unpadded output-layout limit. Rebanking preserves logical bytes, not necessarily physical BRAM count.')
    c('15','On-chip loop: five cycles/core start plus two','fresh generation simulation + controller synthesis',
      ['gpt_controller_ctx24_b1'],['gpt_generate_b1_prompt5'],note='Control overhead, not measured host/PCIe wall-time savings.')
    c('15','Prompt head skipping saves 540 cycles','fresh four-row generation simulation',
      verify=['gpt_generate_b1_prompt5'],note='540 applies to the historical one-row configuration; four rows save 156 per earlier prompt head.')
    c('15','5-token batching: 47016 -> 42200; 40-token: 134616 -> 90068','fresh batching simulation + matched module synthesis',
      ['gpt_matvec_l64_r4_b4','gpt_matvec_l64_r4_b5','gpt_matvec_l64_r4_b16','gpt_controller_ctx24_b5','gpt_controller_ctx64_b16'],
      ['gpt_generate_b4_prompt5','gpt_generate_b5_prompt5','gpt_generate_b16_prompt40'],
      '42200 uses BATCH=5; 90068 uses BATCH=16. The 40-token fresh prompt repeats the five-token prompt; cycle work is fixed by lengths. 66K LUT/1137 DSP described matvec BATCH=4 only.')
    c('16','GPT module table and 90K LUT / 844 DSP whole-core estimate','fresh module and whole-core attempts',
      ['gpt_matvec_l64_r4_b1','gpt_rms_opc8','gpt_attention_ctx24','gpt_argmax_w4','gpt_sequencer','gpt_full_ctx24_l64_r4'],
      note='Do not substitute the sum for a successful whole-core synthesis. Historical table mixed OPC=1/context16 with OPC=8/24-pass performance.')
    c('16','200 MHz; routed MLP meets 8 ns but not 6 ns','fresh 5 ns synthesis timing; historical route claim',
      ['mlp_ram','lenet5_ram','alexnet_ram'],note='No new routing was performed. A post-synthesis slack is not a routed clock guarantee.')
    c('16','Feature-buffer multiport limitations and KV scaling','full-model attempts + context-size module synthesis',
      ['mlp_optimized','lenet5_optimized','alexnet_optimized','gpt_attention_ctx16','gpt_attention_ctx24','gpt_attention_ctx64','gpt_full_ctx24_l64_r4'])
    c('16','stories15M 63.3%, perplexity 6.53 vs 2.61','historical reference-only result',
      note='No stories15M checkpoint is present in the current workspace. It was never an RTL synthesis claim; no replacement model is substituted.')
    c('17','600 image and 200 random-layer checks','fresh behavioral regressions',
      verify=['mlp_regression200','lenet5_regression200','alexnet_regression200','random_layers200'])
    c('17','70 Python tests; bit-exact transformer checks','fresh suite and integer reference comparison',
      verify=['gpt_independent_torch'],note='Current suite has 75 tests. See python_tests.log; independent PyTorch comparison checks all 12288 logits and 3072 final residual values in the 24-pass run.')
    c('17','Injected faults all caught except equivalent mutant','historical mutation campaign',note='Current functional suite was rerun; historical mutation injection campaign was not recreated. Synthesis does not verify fault detection coverage.')
    c('18','Contributions and team fields','presentation metadata',note='No synthesis evidence applies; placeholders remain in the PDF.')
    (OUT/'claim_matrix.json').write_text(json.dumps(claims,indent=2)+'\n')
    with (OUT/'claim_matrix.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(claims[0]));w.writeheader()
        for row in claims:w.writerow({**row,'synthesis':'; '.join(row['synthesis']),'verification':'; '.join(row['verification'])})
    completed=sum(r['status']=='completed' for r in results.values())
    failed=sum(r['status']!='completed' for r in results.values())
    lines=['# Fresh model and post-synthesis claim reports','',
      f'Prepared from the current project on 5 November 2026. **{completed}/{len(manifest["jobs"])} synthesis configurations completed; {failed} unsuccessful attempts; {len(manifest["jobs"])-len(results)} pending.**', '',
      'The implementation was not altered to force the slide numbers. Vivado 2026.1 targets `xcu250-figd2104-2L-e` in out-of-context synthesis at **5 ns (200 MHz)**. Data inputs/outputs have assumed 0.5 ns budgets; reset is a false path. Combinational modules use a virtual clock. These I/O constraints expose paths omitted by older internal-clock-only reports, so their WNS values are not directly comparable. Routing, clock placement, board I/O, and board power are not established.', '',
      'Each successful synthesis folder contains utilization, hierarchical utilization, timing, timing-coverage and DRC reports, a synthesized checkpoint, exact parameters/constraints, and the Vivado log. Failed or stopped jobs retain their error/resource-limit evidence. Source snapshots and hashes are included. Early jobs with invalid conditional XDC commands were superseded and are excluded from all results below.', '',
      '[Claim matrix CSV](claim_matrix.csv) · [Synthesis CSV](synthesis_summary.csv) · [Run manifest](manifest.json) · [Python test log](python_tests.log)', '',
      '**Whole-model synthesis attempts**','',
      'Optimized CNN = L32/P32, flattened reduction, fused pooling. RAM profile = L8/P1, eight synchronous feature replicas, unfused pooling. TinyStories full-core = DIM64/HIDDEN172, 5 layers, L64/R4, RMS_OPC8, context24, calibrated ROMs. The RAM profile is a separate configuration, not proof that the 32×32 design fits.', '',
      '| Model/profile | Status | LUT | FF | DSP | BRAM tiles | WNS, ns | Reports |',
      '|---|---|---:|---:|---:|---:|---:|---|']
    def table(j):
        r=results.get(j['tag'],{});tag=j['tag'];folder=f'synthesis/{tag}'
        vals=[str(r.get(k,'—')) for k in ('LUT','FF','DSP','BRAM_tiles','worst_constrained_slack_ns')]
        links=f'[utilization]({folder}/utilization.rpt), [timing]({folder}/timing.rpt)' if r.get('status')=='completed' else f'[log]({folder}/console.log)' if r else 'pending'
        return '| '+tag+' | '+r.get('status','pending')+' | '+' | '.join(vals)+' | '+links+' |'
    for j in manifest['jobs']:
        if j.get('model'):lines.append(table(j))
    lines+=['','**Module measurements**','','| Configuration | Status | LUT | FF | DSP | BRAM tiles | WNS, ns | Reports |','|---|---|---:|---:|---:|---:|---:|---|']
    for j in manifest['jobs']:
        if not j.get('model'):lines.append(table(j))
    lines+=['','**Fresh model correctness and quality**','','| Evaluation | Result | Evidence |','|---|---|---|']
    for tag,r in verification.items():
        if tag.endswith('test_accuracy'):desc=f'{r["images"]} images: FP32 {r["float_accuracy"]*100:.2f}%, INT8 {r["int8_accuracy"]*100:.2f}%'
        elif 'perplexity_int8' in r:desc=f'{r["positions"]} positions: agreement {r["top1_agreement"]*100:.5f}%, perplexity {r["perplexity_int8"]:.6f} vs FP32 {r["perplexity_fp32"]:.6f}'
        elif 'bit_exact' in r:desc=f'{r["bit_exact"]}/{r.get("images",r.get("count"))} bit-exact'
        elif 'core_cycles' in r:desc=f'PASS={r.get("passed")}, {r["core_cycles"]} core cycles / {r["passes"]} passes'
        elif 'cycles' in r and isinstance(r['cycles'],int):desc=f'PASS={r.get("passed")}, {r["cycles"]} cycles'
        elif 'average_cycles' in r:desc=f'PASS={r.get("passed")}, {r["average_cycles"]} average cycles, historical revision {r["revision"]}'
        else:desc=f'PASS={r.get("passed")}; see parameters and measured run lines'
        lines.append(f'| {tag} | {desc} | [JSON](verification/{tag}.json) |')
    lines+=['','**Post-synthesis functional simulation**','',
      'These runs simulate the synthesized CNN netlist with a real test image through its public stream ports. They check the final class, not all internal tensors. They are functional netlist simulations without routed delays/SDF.','']
    for p in sorted((OUT/'post_synthesis_simulation').glob('*/result.json')):
        r=read(p);lines.append(f'- **{p.parent.name}**: passed={r["passed"]}, status={r["status"]}; [result]({p.relative_to(OUT)}) / [simulation log]({p.parent.relative_to(OUT)}/simulation.log).')
    lines+=['','**Claim-by-claim coverage**','']
    for n,row in enumerate(claims,1):
        lines += [f'{n}. **Slides {row["slides"]}: {row["claim"]}.** Evidence: {row["evidence_type"]}. {row["note"]}']
        refs=[f'[{tag}](synthesis/{tag}/result.json)' for tag in row['synthesis'] if tag in results]
        refs += [f'[{tag}](verification/{tag}.json)' for tag in row['verification'] if tag in verification]
        if refs:lines.append('   '+', '.join(refs)+'.')
        lines.append('')
    lines+=['**Scope limits**','',
      'Historical mutation campaigns, software-only pruning/low-bit/sparsity experiments, research attributions and team contributions cannot be established by synthesizing the current dense INT8 RTL. They are explicitly identified rather than assigned invented post-synthesis reports. The four-model accuracy/cycle checks are separate from synthesis, and module sums are not a substitute for a completed whole-core result.', '',
      'Re-run commands and scripts: `python/claims_report.py --prepare`, `python/claims_report.py`, `python/claims_verify.py`, `python/claims_regress.py`, `python/claims_postsim.py <completed-CNN-tag>`, and `python/claims_summarize.py`. Run from `Files` with `.venv/bin/python`. Results are resumable; preserve prior outputs when changing a configuration.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(f'Report: {completed} completed, {failed} unsuccessful, {len(manifest["jobs"])-len(results)} pending')

if __name__=='__main__':main()

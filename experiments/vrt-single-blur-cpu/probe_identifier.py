import os, subprocess, json, sys
from pathlib import Path
def query(q):
    return subprocess.check_output(['nvidia-smi',q,'--format=csv,noheader,nounits'],text=True).splitlines()
busy=set(query('--query-compute-apps=gpu_uuid'))
gpu=next(u for u,m,a in (s.split(', ') for s in query('--query-gpu=uuid,memory.used,utilization.gpu')) if u not in busy and int(m)<500 and int(a)==0)
os.environ['CUDA_VISIBLE_DEVICES']=gpu
sys.path[:0]=['scripts/run','src']
import compare_identifier_baselines as b
import cv2
p=Path('experiments/vrt-single-blur-cpu')
d=p/'spatial_gaussian_sigma1.5'
cfg=b.load_config(Path('configs/ablations/innovation1/A.yaml'))
loop=b.build_loop(cfg)
ident=getattr(loop,'loop',loop).identifier
report=dict(gpu=gpu,adapter=str(ident.cfg['lora_path']),results={})
calls=[]
def record(evidence,prompt):
    raw=ident._predict(evidence,prompt)
    calls.append(dict(indices=list(evidence.frame_indices),labels=dict(ident.parse(raw))))
    return raw
ident.predictor=record
try:
    for label,folder in [('gt',Path('/data0/rrj/datasets/agentic-video-identifier-reds-v4/holdout/043-v4-test-08/gt')),('blur',d/'input/sequence'),('vrt',d/'output')]:
        files=sorted(folder.glob('*.png'))
        if label=='gt':files=files[8:20]
        frames=[cv2.imread(str(f)) for f in files]
        assert len(frames)==12 and all(x.shape==(720,1280,3) for x in frames)
        calls=[]
        ident.evaluate(frames,fps=24.,sample_stride=ident.cfg['sample_stride'])
        report['results'][label]=calls
        print(label,calls,flush=True)
    (p/'identifier.json').write_text(json.dumps(report,indent=2,default=str))
    print(gpu)
finally:
    loop.close()

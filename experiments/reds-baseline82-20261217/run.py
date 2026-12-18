import csv, json, sys, time, subprocess, os, fcntl
from pathlib import Path
out=Path(__file__).resolve().parent
repo=out.parents[1]
sys.path.insert(0,str(repo/'scripts/run'))
import compare_identifier_baselines as b
from statistics import mean
root=Path('/data0/rrj/datasets/moavd-inspired-reds-v1')
source=out.parent/'reds-psnr-sample-20261217'/'scores.csv'
rows={r['id']:r for r in map(json.loads,(root/'manifest.jsonl').open())}
samples=list(csv.DictReader(source.open()))
assert len(samples)==len({s['id'] for s in samples})==82
ck=repo/'experiments/identifier-qwen-reds236-run2-fourlevel/epoch-015/identifier.yaml'
config=b.config_for('four',ck)
b.Identifier(config['agents']['identifier'])
pairs=[]
for s in samples:
    r=rows[s['id']]
    gt=root/r['gt']
    v=root/r['input']
    assert str(v)==s['input'] and str(gt)==s['gt'] and len(list(v.glob('*.png')))==r['frame_count'] and len(list(gt.glob('*.png')))==r['gt_frame_count']
    pairs.append((dict(r,video=str(v),severity=r['severities'],timing={'retained_indices':r['retained_indices']},clean_resize={'output_hw':r['gt_shape'][:2]}),gt))
protocol={'sample':b.fingerprint(source),'checkpoint':b.fingerprint(ck),'adapter':b.fingerprint(Path(config['agents']['identifier']['lora_path'])/'adapter_model.safetensors'),'pipeline':b.fingerprint(b.PIPELINE),'toolbox':b.fingerprint(repo/'configs/baseline_p0.yaml'),'script':b.fingerprint(b.__file__),'mode':'linear offline low trigger real tools diagnostic stub','ids':[s['id'] for s in samples]}
print('preflight OK',len(pairs),ck,flush=True)
def summarize():
    records=[]
    for row,gt in pairs:
        file=out/'four'/(row['id']+'.json')
        if not file.exists(): continue
        r=json.loads(file.read_text())
        idx=set(row['retained_indices'])
        missing=[i for i in range(row['gt_frame_count']) if i not in idx]
        def score(key):
            m=r.get(key)
            if not m:return None
            return b.psnr([m[i] for i in missing] if missing else m)
        x,y=score('input_mse'),score('output_mse')
        records.append(dict(id=row['id'],combo='+'.join(row['operations']),status=r['status'],metric='missing' if missing else 'all',input_db=x,output_db=y,gain_db=None if y is None else y-x,plan=r['initial_plan'],completed=r['completed_tasks'],alignment=r.get('alignment'),full_gain_db=None if y is None else b.psnr(r['output_mse'])-b.psnr(r['input_mse'])))
    if records:
        with (out/'gains.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
        by_type={}
        for op in sorted(set(o for r,g in pairs for o in r['operations'])):
            grp=[r for r in records if op in r['combo'].split('+')]
            vals=[r['gain_db'] for r in grp if r['gain_db'] is not None]
            by_type[op]=dict(count=len(grp),scored=len(vals),mean_db=mean(vals) if vals else None,worse=sum(v<-.01 for v in vals),no_plan=sum(not r['plan'] for r in grp if r['gain_db'] is not None))
        b.write_record(out/'by_type.json',by_type)
if '--report' in sys.argv:
    summarize()
    sys.exit()
lock=(out/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if '--worker' in sys.argv:
    b.cv2.setNumThreads(1)
    try:
        b.run_locked(out,root/'manifest.jsonl',pairs,{'four':config},protocol)
    finally:
        summarize()
    sys.exit()
def idle():
    def query(q):
        return subprocess.check_output(['nvidia-smi','--query-'+q,'--format=csv,noheader,nounits'],text=True).splitlines()
    busy=set(query('compute-apps=gpu_uuid'))
    return {u for line in query('gpu=uuid,memory.free,utilization.gpu') for u,m,p in [line.split(', ')] if u not in busy and int(m)>40000 and int(p)<10}
prior=set()
while True:
    free=idle()
    ready=free & prior
    if ready:
        gpu=sorted(ready)[0]
        os.environ['CUDA_VISIBLE_DEVICES']=gpu
        print('starting',gpu,flush=True)
        os.execv(sys.executable,[sys.executable,'-Bu',__file__,'--worker'])
    print(time.ctime(),'waiting',sorted(free),flush=True)
    prior=free
    time.sleep(30)

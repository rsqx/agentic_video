from pathlib import Path
import sys, os, fcntl, json, subprocess, time, copy, statistics
from collections import Counter
out=Path(__file__).resolve().parent
repo=out.parents[1]
os.chdir(repo)
prev=out.parent/'reds-baseline82-20261217'
sys.path.insert(0,str(repo/'scripts/run'))
import compare_identifier_baselines as b
root=Path('/data0/rrj/datasets/moavd-inspired-reds-v1')
manifest=root/'manifest.jsonl'
ck=repo/'experiments/identifier-qwen-reds236-run2-fourlevel/epoch-015/identifier.yaml'
rows=[r for r in map(json.loads,manifest.open()) if r['split']=='test']
assert len(rows)==len({r['id'] for r in rows})==400
pairs=[]
for r in rows:
    gt=root/r['gt']
    clip=root/r['input']
    ix=r['retained_indices']
    assert len(ix)==r['frame_count']==len(list(clip.glob('*.png')))
    assert len(list(gt.glob('*.png')))==r['gt_frame_count']==ix[-1]+1
    assert ix[0]==0 and all(abs(k/r['fps']-i/r['gt_fps'])<1e-5 for k,i in enumerate(ix))
    pairs.append((dict(r,video=str(clip),severity=r['severities'],timing={'retained_indices':ix},clean_resize={'output_hw':r['gt_shape'][:2]}),gt))
variants={'linear':(False,False),'reflection':(True,True),'no_rollback':(False,True),'no_reschedule':(True,False)}
def cfg(name):
    c=b.config_for('four',ck)
    rollback,reschedule=variants[name]
    if name!='linear':
        base=b.load_config(b.PIPELINE,identifier_path=ck)
        c['agents']['assessor']=copy.deepcopy(base['agents']['assessor'])
        c['agents']['router'].update(execution_mode='reflection',with_retrieval=False,with_rollback=rollback,with_reschedule=reschedule)
    return c
def protocol(name):
    return dict(variant=name,flags=variants[name][:] and list(variants[name]),ids=[r['id'] for r in rows],manifest=b.fingerprint(manifest),pipeline=b.fingerprint(b.PIPELINE),toolbox=b.fingerprint(repo/'configs/baseline_p0.yaml'),adapter=b.fingerprint(Path(cfg(name)['agents']['identifier']['lora_path'])/'adapter_model.safetensors'),checkpoint=b.fingerprint(ck),runner=b.fingerprint(__file__),evaluate=b.fingerprint(b.__file__),router='offline, low trigger, no retrieval',metric='RGB frame PSNR, bicubic spatial alignment, linear interpolation, missing frames reported separately')
def complete(folder,ids):
    return (folder/'summary.json').is_file() and all((folder/'four'/(i+'.json')).is_file() for i in ids)
def aggregate():
    records={}
    for name in variants:
        records[name]={}
        for r in rows:
            x=json.loads((out/name/'four'/(r['id']+'.json')).read_text())
            if x['output_mse'] is None:continue
            idx=set(r['retained_indices'])
            missing=[i for i in range(r['gt_frame_count']) if i not in idx]
            def score(k):
                return b.psnr([x[k][i] for i in missing] if missing else x[k])
            records[name][r['id']]=dict(gain=score('output_mse')-score('input_mse'),full_gain=b.psnr(x['output_mse'])-b.psnr(x['input_mse']),status=x['status'],no_plan=not x['initial_plan'])
    common=set.intersection(*(set(v) for v in records.values()))
    groups={'all':rows,'same_geometry':[r for r in rows if r['same_geometry']],'geometry_changed':[r for r in rows if not r['same_geometry']]}
    for op in sorted({op for r in rows for op in r['operations']}):groups[op]=[r for r in rows if op in r['operations']]
    result={}
    for key,group in groups.items():
        ids=[r['id'] for r in group if r['id'] in common]
        result[key]={'total':len(group),'paired':len(ids)}
        for name,values in records.items():
            v=[values[i] for i in ids]
            result[key][name]=dict(scored=sum(r['id'] in values for r in group),mean_gain=statistics.mean(t['gain'] for t in v) if v else None,full_gain=statistics.mean(t['full_gain'] for t in v) if v else None,worse=sum(t['gain']<-.01 for t in v),no_plan=sum(t['no_plan'] for t in v),status=dict(Counter(t['status'] for t in v)))
    b.write_record(out/'paired.json',result)
if '--worker' in sys.argv:
    name=sys.argv[-1]
    b.cv2.setNumThreads(1)
    folder=out/name
    folder.mkdir(exist_ok=True)
    b.run_locked(folder,manifest,pairs,{'four':cfg(name)},protocol(name))
    sys.exit()
lock=(out/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for name in variants:
    c=cfg(name)
    loop=b.build_loop(c)
    loop.close()
    print(name,c['agents']['router']['execution_mode'],c['agents']['assessor']['type'],flush=True)
    p=protocol(name)
    frozen=out/(name+'.json')
    if frozen.exists() and json.loads(frozen.read_text())!=p:raise RuntimeError('configuration changed')
    b.write_record(frozen,p)
print('preflight',len(rows),Counter(r['same_geometry'] for r in rows),flush=True)
if '--check' in sys.argv:sys.exit()
def state(stage,**details):
    b.write_record(out/'state.json',dict(stage=stage,time=time.ctime(),pid=os.getpid(),**details))
def go():
    ids=json.loads((prev/'protocol.json').read_text())['ids']
    assert len(set(ids))==82
    gpu='GPU-719f554c-85eb-0c60-6eff-2f9f059a9a71'
    os.environ['CUDA_VISIBLE_DEVICES']=gpu
    def idle():
        def query(q):
            return subprocess.check_output(['nvidia-smi','-i','5','--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
        assert query('gpu=uuid')==gpu
        return not query('compute-apps=pid') and int(query('gpu=memory.free'))>=40000
    def waitgpu(label):
        while not idle():
            state('waiting_gpu5',variant=label)
            time.sleep(15)
    while not complete(prev,ids):
        state('waiting_82',records=len(list((prev/'four').glob('*.json'))))
        with (prev/'queue.lock').open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(10)
                continue
        if complete(prev,ids):break
        waitgpu('resume82')
        if not complete(prev,ids):
            subprocess.run([sys.executable,'-Bu',str(prev/'run.py'),'--worker'],check=True)
    for name in variants:
        if complete(out/name,[r['id'] for r in rows]):continue
        for attempt in range(1,4):
            waitgpu(name)
            state('running',variant=name,attempt=attempt)
            with (out/(name+'.log')).open('a') as log:
                rc=subprocess.call([sys.executable,'-Bu',__file__,'--worker',name],stdout=log,stderr=subprocess.STDOUT)
            if rc==0 and complete(out/name,[r['id'] for r in rows]):break
            time.sleep(30)
        else:raise RuntimeError(name+' failed three attempts')
    aggregate()
    state('complete')
try:go()
except Exception as e:
    state('failed',error=str(e))
    raise

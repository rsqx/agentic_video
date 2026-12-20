from pathlib import Path
import os,sys,json,time,fcntl,subprocess,statistics,traceback
gpu=os.environ.get('INNOV1_GPU_UUID','GPU-719f554c-85eb-0c60-6eff-2f9f059a9a71')
os.environ['CUDA_VISIBLE_DEVICES']=gpu
out=Path(__file__).resolve().parent
sys.path[:]=[x for x in sys.path if Path(x).resolve()!=out]
root=out.parents[1]
os.chdir(root)
sys.path.insert(0,str(root/'scripts/run'))
import compare_identifier_baselines as b
from baseline.orchestrator.local_restoration.windows import validate_settings
b.cv2.setNumThreads(1)
prev=out.parent/'reds-test400-ablation-20261218'
out=out/'v4'
manifest=root/'data/benchmark/identifier-reds-v4/test_temporal_same_geometry.jsonl'
pairs=b.temporal_pairs(manifest)
assert len(pairs)==len(set(r['id'] for r,g in pairs))==222
groups=list("ABCDEF")+[f"{x}{i}" for x in "ST" for i in range(5)]
paths={n:root/f'configs/ablations/innovation1/{n}.yaml' for n in groups}
configs={n:b.load_config(p) for n,p in paths.items()}
active={}
for n,c in configs.items():
    c.setdefault("inference", {})["preserve_geometry"] = True
    assert c['agents']['router']['type']=='offline' and c['agents']['router']['execution_mode']=='linear'
    assert 'epoch-015' in c['agents']['identifier']['lora_path']
    if n!='A':assert validate_settings(c['orchestrator'])['planning_scope']=='local'
    active[n]=next(k for k in groups if configs[k]==c)
names=list(dict.fromkeys(active.values()))
def save(name,obj):b.write_record(out/name,obj)
def state(stage,**kw):save('state.json',dict(stage=stage,pid=os.getpid(),time=time.ctime(),**kw))
def worker(n):
    folder=out/n
    folder.mkdir(exist_ok=True)
    loop=b.build_loop(configs[n])
    for i,(r,g) in enumerate(pairs):
        dest=folder/(r['id']+'.json')
        if dest.exists():continue
        frames,fps=b.read_media(Path(r['video']))
        gt,rate=b.read_media(g)
        assert len(gt)==len(frames)==r['gt_frame_count'] and fps==rate and gt[0].shape==frames[0].shape
        entry=dict(id=r['id'],input_psnr=b.psnr(b.score_frames(frames,gt)))
        start=time.monotonic()
        try:
            res=loop.restore_frames(frames,fps)
            assert len(res.frames)==len(gt) and res.fps==rate and res.frames[0].shape==gt[0].shape
            entry.update(status=res.summary['status'],summary=res.summary,
                         psnr=b.psnr(b.score_frames(res.frames,gt)))
            del res
        except Exception as exc:
            traceback.print_exc()
            if i==0 or 'out of memory' in str(exc).lower():raise
            entry.update(status='error',error=str(exc))
        entry['seconds']=time.monotonic()-start
        b.write_record(dest,entry)
        print(n,i+1,r['id'],entry['status'],entry.get('psnr'))
        del frames,gt
    loop.close()
def aggregate(done):
    scores={}
    for n in done:
        scores[n]={}
        for p in (out/n).glob('*.json'):
            x=json.loads(p.read_text())
            if x['status']=='complete' and 'psnr' in x:scores[n][x['id']]=x['psnr']
    common=set.intersection(*(set(v) for v in scores.values()))
    save('paired.json',dict(paired=len(common),groups={n:dict(complete=len(scores[k]),psnr=statistics.mean(scores[k][i] for i in common) if common else None) for n,k in active.items() if k in scores}))
def _index_of(uuid):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True,timeout=15).splitlines()
    for row in rows:
        idx,u=row.split(', ')
        if u.strip()==uuid:return idx.strip()
    return None
def idle():
    # The card is chosen by the outside waiter; here we only re-confirm that it is
    # still free enough to hold the Identifier + the real Assessor (~32 GiB).
    def query(q):
        idx=_index_of(gpu)
        if idx is None:raise subprocess.SubprocessError('uuid not found')
        return subprocess.check_output(['nvidia-smi','-i',idx,'--query-'+q,'--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    try:return int(query('gpu=memory.free'))>=30000
    except subprocess.SubprocessError:return False
if '--worker' in sys.argv:
    worker(sys.argv[-1])
    sys.exit()

for r,g in pairs:
    assert r['same_geometry'] and len(list(Path(r['video']).glob('*.png')))==len(list(g.glob('*.png')))==r['gt_frame_count'],r['id']
protocol=dict(preserve_geometry=True,groups=active,manifest=b.fingerprint(manifest),configs={n:b.fingerprint(p) for n,p in paths.items()},gpu=gpu)
if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==protocol

print('Preflight',len(pairs),active)
if '--check' in sys.argv:sys.exit()
out.mkdir(exist_ok=True)
lock=(out/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (out/'protocol.json').exists():
    assert json.loads((out/'protocol.json').read_text())==protocol
save('protocol.json',protocol)
try:
    while (prev/'state.json').is_file():
        prior=json.loads((prev/'state.json').read_text())
        if prior['stage'] in ('complete','failed','cancelled'):break
        state('waiting_previous',previous=prior)
        time.sleep(30)
    done=[]
    for n in names:
        for attempt in range(3):
            state('waiting_gpu5',group=n)
            while not idle():time.sleep(20)
            time.sleep(5)
            if not idle():
                while not idle():time.sleep(20)
            state('running',group=n,attempt=attempt+1)
            with (out/(n+'.log')).open('a') as log:
                rc=subprocess.call([sys.executable,'-Bu',__file__,'--worker',n],stdout=log,stderr=subprocess.STDOUT)
            if rc==0:break
            time.sleep(30)
        else:raise RuntimeError(n+' failed')
        done.append(n)
        aggregate(done)
    state('finished',groups=done)
except Exception as e:
    state('failed',error=str(e))
    raise


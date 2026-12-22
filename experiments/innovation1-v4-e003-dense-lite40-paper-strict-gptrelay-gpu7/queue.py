from pathlib import Path
import os,sys,json,time,fcntl,subprocess,statistics,traceback
gpu=os.environ.get('INNOV1_GPU_UUID')
if not gpu:
    raise RuntimeError('Set INNOV1_GPU_UUID through scripts/gpu/wait_for_memory_below.py')
os.environ['CUDA_VISIBLE_DEVICES']=gpu
out=Path(__file__).resolve().parent
sys.path[:]=[x for x in sys.path if Path(x).resolve()!=out]
root=out.parents[1]
os.chdir(root)
sys.path.insert(0,str(root/'scripts/run'))
import compare_identifier_baselines as b
from baseline.tools.gpu_memory import manage_gpu, infrastructure_failures
from baseline.benchmark.geometry_scoring import align_input
from baseline.orchestrator.local_restoration.windows import validate_settings
b.cv2.setNumThreads(1)
prev=None
out=Path(os.environ.get('INNOV1_OUTPUT_DIR',str(out/'v4'))).resolve()
manifest=Path(__file__).resolve().with_name('selected_40.jsonl')
pairs=b.temporal_pairs(manifest)
assert len(pairs)==len(set(r['id'] for r,g in pairs))==40
groups=['A','F']
paths={'A':root/'configs/ablations/innovation1/A_paper_strict.yaml',
       'F':root/'configs/ablations/innovation1/F_paper_strict.yaml'}
configs={n:b.load_config(p) for n,p in paths.items()}
active={}
for n,c in configs.items():
    c.setdefault("inference", {})["preserve_geometry"] = True
    router=c['agents']['router']
    assert router['type']=='gpt_relay' and router['protocol']=='paper_strict'
    assert c['selected_llm_backend']=='gpt_relay'
    assert router['execution_mode']=='reflection' and router['acceptance']=='identifier'
    assert router['with_rollback'] is True and router['rollback_recovers_best'] is False
    assert router['with_reschedule'] is True and router['max_reflection_rounds']==5
    assert 'identifier-reds-v4-train14/epoch-003/adapter' in c['agents']['identifier']['lora_path']
    if n!='A':assert validate_settings(c['orchestrator'])['planning_scope']=='local'
    active[n]=next(k for k in groups if configs[k]==c)
names=list(dict.fromkeys(active.values()))
requested_groups=None
for arg in sys.argv[1:]:
    if arg.startswith('--groups='):
        requested_groups=[name for name in arg.split('=',1)[1].split(',') if name]
        break
if requested_groups is not None:
    unknown=set(requested_groups)-set(names)
    if unknown:raise ValueError(f'unknown groups {sorted(unknown)}; available {names}')
    names=[name for name in names if name in requested_groups]
def save(name,obj):b.write_record(out/name,obj)
def state(stage,**kw):save('state.json',dict(stage=stage,pid=os.getpid(),time=time.ctime(),**kw))
def quarantine(n, entry):
    folder=out/'retry'/n
    folder.mkdir(parents=True,exist_ok=True)
    b.write_record(folder/(entry['id']+'-'+str(time.time_ns())+'.json'),entry)

def align_to_gt(frames, gt, row):
    target_shape=tuple(row["gt_shape"])
    if frames[0].shape != target_shape:
        frames, spatial, _=align_input("sr", frames, gt)
    else:
        spatial={"mode":"strict","shape":list(frames[0].shape)}
    retained=row["timing"]["retained_indices"]
    if len(frames) != len(gt):
        frames, temporal, reference=align_input("vfi",frames,gt,retained)
        assert len(frames)==len(reference)==len(gt)
    else:
        temporal={"mode":"strict","frame_count":len(frames),
                  "retained_indices":list(retained)}
    return frames, {"spatial":spatial,"temporal":temporal}

def worker(n):
    os.environ.setdefault('GPU_MEMORY_GUARD_GIB','2')
    folder=out/n
    folder.mkdir(exist_ok=True)
    loop=manage_gpu(b.build_loop(configs[n]))
    for i,(r,g) in enumerate(pairs):
        dest=folder/(r['id']+'.json')
        if dest.exists():
            previous=json.loads(dest.read_text())
            if (previous.get('status') == 'complete' and 'psnr' in previous
                    and not infrastructure_failures(previous.get('summary',{}))):
                continue
            quarantine(n, previous)
            # Keep the old file until write_record atomically replaces it.
        print('start',n,i+1,r['id'],flush=True)
        frames,fps=b.read_media(Path(r['video']))
        gt,rate=b.read_media(g)
        assert len(gt)==r["gt_frame_count"] and len(frames)==r["frame_count"]
        assert fps==r["fps"] and rate==r["gt_fps"]
        assert list(frames[0].shape)==r["input_shape"] and list(gt[0].shape)==r["gt_shape"]
        assert len(r["timing"]["retained_indices"])==len(frames)
        aligned_input,input_alignment=align_to_gt(frames,gt,r)
        assert len(aligned_input)==len(gt)
        entry=dict(id=r["id"],source_id=r["source_id"],operations=r["operations"],
                   severities=r["severities"],scenario=r["scenario"],
                   input_psnr=b.psnr(b.score_frames(aligned_input,gt)),
                   input_alignment=input_alignment)
        start=time.monotonic()
        try:
            res=loop.restore_frames(frames,fps)
            assert len(res.frames)==len(frames) and res.fps==fps
            assert res.frames[0].shape==frames[0].shape
            aligned_output,output_alignment=align_to_gt(res.frames,gt,r)
            entry.update(status=res.summary["status"],summary=res.summary,
                         psnr=b.psnr(b.score_frames(aligned_output,gt)),
                         output_alignment=output_alignment)
            del res
        except Exception as exc:
            traceback.print_exc()
            if i==0 or 'out of memory' in str(exc).lower() or 'cachingallocator' in str(exc).lower():raise
            entry.update(status='error',error=str(exc))
        entry['seconds']=time.monotonic()-start
        failures=infrastructure_failures(entry.get('summary',{}))
        if failures:
            quarantine(n, entry)
            raise RuntimeError(f"{n} {r['id']} retry required: {failures}")
        b.write_record(dest,entry)
        print(n,i+1,r['id'],entry['status'],entry.get('psnr'))
        del frames,gt
    loop.close()
def aggregate(done):
    records={}
    for name in done:
        records[name]={}
        for path in (out/name).glob("*.json"):
            row=json.loads(path.read_text())
            if (row.get("status")=="complete" and "psnr" in row
                    and not infrastructure_failures(row.get("summary",{}))):
                records[name][row["id"]]=row
    common=set.intersection(*(set(rows) for rows in records.values()))
    groups={}
    for name, rows in records.items():
        selected=[rows[case] for case in common]
        by_degradation={}
        for degradation in ("noise","compression","blur","dark","low resolution",
                            "low frame rate","rain","haze"):
            active=[row for row in selected
                    if row.get("severities",{}).get(degradation,"none")!="none"]
            by_degradation[degradation]={
                "samples":len(active),
                "mean_input_psnr":statistics.mean(r["input_psnr"] for r in active) if active else None,
                "mean_output_psnr":statistics.mean(r["psnr"] for r in active) if active else None,
                "mean_gain_db":statistics.mean(r["psnr"]-r["input_psnr"] for r in active) if active else None}
        groups[name]={"complete":len(rows),
                      "overall_input_psnr":statistics.mean(r["input_psnr"] for r in selected) if selected else None,
                      "overall_output_psnr":statistics.mean(r["psnr"] for r in selected) if selected else None,
                      "overall_gain_db":statistics.mean(r["psnr"]-r["input_psnr"] for r in selected) if selected else None,
                      "by_degradation":by_degradation}
    save("paired.json",dict(paired=len(common),groups=groups))
def _index_of(uuid):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True,timeout=15).splitlines()
    for row in rows:
        idx,u=row.split(', ')
        if u.strip()==uuid:return idx.strip()
    return None
def idle():
    # The shared outside waiter leases any card below the 10 GiB use threshold.
    def query(q):
        idx=_index_of(gpu)
        if idx is None:raise subprocess.SubprocessError('uuid not found')
        return subprocess.check_output(['nvidia-smi','-i',idx,'--query-'+q,'--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    try:return int(query('gpu=memory.used'))<5000
    except subprocess.SubprocessError:return False
if '--worker' in sys.argv:
    worker(sys.argv[-1])
    sys.exit()
if '--aggregate-only' in sys.argv:
    aggregate(['A','F'])
    state('finished',groups=['A','F'])
    sys.exit()

for r,g in pairs:
    assert len(list(Path(r["video"]).glob("*.png")))==r["frame_count"],r["id"]
    assert len(list(g.glob("*.png")))==r["gt_frame_count"],r["id"]
    assert len(r["timing"]["retained_indices"])==r["frame_count"],r["id"]
    indices=r["timing"]["retained_indices"]
    assert indices[0]==0 and indices[-1]==r["gt_frame_count"]-1,r["id"]
    assert r["gt_shape"]==[720,1280,3],r["id"]
degradation_counts={name:sum(r["severities"].get(name,"none")!="none" for r,g in pairs)
                    for name in ("noise","compression","blur","dark","low resolution",
                                 "low frame rate","rain","haze")}
assert all(degradation_counts.values()), degradation_counts
protocol=dict(dataset="full_8_degradation_temporal_v4_lite_paper_strict",samples=40,
              execution_protocol="paper_strict",router_type="gpt_relay",
              router_backend="gpt_relay / gpt-6.1-sol",
              input_psnr_alignment="bicubic spatial + linear temporal to GT",
              output_psnr_alignment="same deterministic alignment to GT",
              preserve_tool_input_geometry=True,
              degradations=["noise","compression","blur","dark","low resolution",
                            "low frame rate","rain","haze"],
              degradation_sample_counts=degradation_counts,
              psnr_note="For LR/VFI inputs, apply logged bicubic spatial and linear temporal alignment to both input and pipeline output. These categories are diagnosed, while geometry-changing restoration tools are infeasible in the current fixed-window protocol.",
              groups=active,manifest=b.fingerprint(manifest),configs={n:b.fingerprint(p) for n,p in paths.items()},gpu=gpu,
              operational_fixes=["FastLLVE excluded after observed >22 GiB transient allocation OOM",
                                 "RainVIDSS timeout increased to 1800 seconds",
                                 "retry incomplete and error records",
                                 "require GPU memory.used below 5000 MiB",
                                 "allow 8 attempts with bounded backoff"])
if (out/'protocol.json').exists():
    previous=json.loads((out/'protocol.json').read_text())
    previous.pop('gpu',None)  # GPU may change after an idle-card lease is reselected.
    current=dict(protocol)
    current.pop('gpu',None)
    assert previous==current

print('Preflight',len(pairs),'active_degradations',degradation_counts,active)
if '--check' in sys.argv:sys.exit()
out.mkdir(exist_ok=True)
lock=(out/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (out/'protocol.json').exists():
    previous=json.loads((out/'protocol.json').read_text())
    previous.pop('gpu',None)
    current=dict(protocol)
    current.pop('gpu',None)
    assert previous==current
save('protocol.json',protocol)
try:
    done=[]
    if names==['F']:
        existing=[]
        for path in (out/'A').glob('*.json'):
            try:row=json.loads(path.read_text())
            except (OSError,json.JSONDecodeError):continue
            if row.get('status')=='complete' and 'psnr' in row and not infrastructure_failures(row.get('summary',{})):
                existing.append(row['id'])
        if len(existing)==len(pairs):done=['A']
    for n in names:
        for attempt in range(8):
            state('waiting_gpu',group=n,gpu=gpu,attempt=attempt+1)
            while not idle():time.sleep(20)
            time.sleep(5)
            if not idle():
                while not idle():time.sleep(20)
            state('running',group=n,attempt=attempt+1)
            with (out/(n+'.log')).open('a') as log:
                rc=subprocess.call([sys.executable,'-Bu',__file__,'--worker',n],stdout=log,stderr=subprocess.STDOUT)
            if rc==0:break
            # Do not terminate the queue after three transient card-contention failures.
            time.sleep(min(300,30*(attempt+1)))
        else:raise RuntimeError(n+' failed after 8 attempts')
        done.append(n)
        aggregate(done)
    state('finished',groups=done)
except Exception as e:
    state('failed',error=str(e))
    raise


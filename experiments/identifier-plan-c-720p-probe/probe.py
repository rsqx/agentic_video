"""One isolated REDS LoRA optimizer step. No checkpoint writes."""
import sys,os,subprocess,time,fcntl,json,traceback
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parents[1]
os.chdir(root)
sys.path.insert(0,str(root/'src'))
def record(stage,**kw):
    v=dict(stage=stage,time=time.ctime(),pid=os.getpid(),**kw)
    print(json.dumps(v),flush=True)
    p=out/('worker.json' if '--worker' in sys.argv else 'state.json')
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2))
    tmp.replace(p)
def free():
    def query(q):
        return subprocess.check_output(['nvidia-smi','--query-'+q,'--format=csv,noheader,nounits'],text=True,timeout=12)
    active=query('compute-apps=gpu_uuid')
    rows=query('gpu=index,uuid,memory.free,utilization.gpu')
    return {uuid:int(idx) for idx,uuid,mem,util in (r.split(', ') for r in rows.strip().splitlines()) if uuid not in active and int(mem)>43000 and int(util)<10}
def probe(worker):
    import yaml,cv2,numpy as np,torch
    from transformers import AutoProcessor
    from baseline.agents.identifier import Identifier,VIDEO_DEGRADATIONS,sample_video
    from baseline.training.identifier import supervised_inputs,configure_lora
    from baseline.data.degradations import synthesize_video
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    cfg=yaml.safe_load(Path('configs/train_identifier_reds236_v2.yaml').read_text())
    c=cfg['identifier']
    c.update(max_pixels=1003520,max_video_frames=8,sample_stride=8,lora_path=None)
    opts=cfg['training']
    opts.update(max_length=8192,gradient_checkpointing='--gc' in sys.argv)
    src=Path('/data0/rrj/datasets/REDS/train_sharp/012')
    frames=[cv2.imread(str(src/f'{i:08d}.png')) for i in range(100)]
    assert all(f is not None and f.shape==(720,1280,3) for f in frames)
    frames,rate,info=synthesize_video(frames,24,['blur','compression'],'medium',42)
    sample=dict(frames=frames,fps=rate,labels={k:'medium' if k in ['blur','compression'] else 'none' for k in VIDEO_DEGRADATIONS})
    processor=AutoProcessor.from_pretrained(c['model_path'],local_files_only=True,min_pixels=c['min_pixels'],max_pixels=c['max_pixels'])
    x=supervised_inputs(processor,sample,c,max_length=8192)
    if isinstance(x,tuple):
        features,labels=x
        x=dict(features,labels=labels)
    t,h,w=map(int,x['video_grid_thw'][0].tolist())
    v=processor.video_processor
    ev=sample_video(frames,rate,c['sample_stride'],c['max_video_frames'])
    details=dict(source='012',input_wh=[1280,720],indices=list(map(int,ev.indices)) if hasattr(ev,'indices') else list(range(0,100,15)),grid=[t,h,w],width=w*v.patch_size,height=h*v.patch_size,tokens=t*h*w//v.merge_size**2,sequence=int(x['input_ids'].numel()),target=int((x['labels']!=-100).sum()),gc=opts['gradient_checkpointing'])
    print(details,flush=True)
    assert details['target']>0 and t==4 and 4000<details['tokens'] and details['sequence']<=8192
    if not worker:
        (out/'processor.json').write_text(json.dumps(details,indent=2))
        return
    if os.environ['CUDA_VISIBLE_DEVICES'] not in free():
        sys.exit(75)
    assert torch.cuda.device_count()==1
    torch.cuda.reset_peak_memory_stats()
    peaks={}
    def log(stage,**kw):
        torch.cuda.synchronize()
        peaks[stage]=round(torch.cuda.max_memory_allocated()/2**30,3)
        record(stage,peak_gib=peaks,reserved_gib=round(torch.cuda.max_memory_reserved()/2**30,3),**kw)
    rt=Identifier(c)
    rt._load()
    model=configure_lora(rt.model,opts)
    model.train()
    model.config.use_cache=False
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=opts['learning_rate'],weight_decay=opts.get('weight_decay',.01))
    x={k:z.to('cuda') if torch.is_tensor(z) else z for k,z in x.items()}
    log('loaded')
    loss=model(**x).loss
    assert torch.isfinite(loss).item()
    log('forward',loss=float(loss.detach()))
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    assert grad.item()>0
    log('backward',grad=float(grad))
    optimizer.step()
    log('optimizer')
    if torch.cuda.max_memory_allocated()<=24*2**30:
        record('below_24_gib',peak_gib=peaks)
        sys.exit(76)
    optimizer.zero_grad(set_to_none=True)
    record('passed',peak_gib=peaks,loss=float(loss.detach()),grad=float(grad),gc=opts['gradient_checkpointing'],reserved_gib=round(torch.cuda.max_memory_reserved()/2**30,3))
if '--worker' in sys.argv:
    try:
        probe(True)
    except Exception as e:
        traceback.print_exc()
        record('failed',error=repr(e))
        sys.exit(77 if 'out of memory' in str(e).lower() else 1)
    sys.exit()
lock=(out/'probe.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ['CUDA_VISIBLE_DEVICES']=''
probe(False)
record('waiting_free_gpu')
gc=False
while True:
    cards=free()
    time.sleep(4 if cards else 20)
    ready=sorted(set(cards)&set(free()))
    if not ready:continue
    uuid=ready[0]
    record('running',gpu=cards[uuid],gc=gc)
    cmd=[sys.executable,'-Bu',__file__,'--worker']+(['--gc'] if gc else [])
    rc=subprocess.call(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid))
    if rc==75:continue
    if rc==77 and not gc:
        gc=True
        record('waiting_retry_checkpointing')
        continue
    record('complete' if rc==0 else 'error',gpu=cards[uuid],rc=rc,gc=gc)
    break

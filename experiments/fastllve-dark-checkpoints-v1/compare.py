#!/usr/bin/env python3
"""Compare local FastLLVE checkpoints on the same synthetic dark clip."""
import hashlib, json, math, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
os.environ.pop('PYTHONPATH',None)
SRC=ROOT/'experiments/video-toolbox-sweep-043-v1'
OUT=Path(__file__).resolve().parent/'results'
CKPTS={n:Path(f'/data0/rrj/checkpoints/fastllve/{n}.pth') for n in ('indoor','outdoor','smid')}
MIN_FREE=24576

def inventory():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20).splitlines()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=20).splitlines()
    busy=set()
    for line in apps:
        p=[x.strip() for x in line.split(',')]
        if len(p)>1 and p[1].isdigit(): busy.add(p[0])
    result=[]
    for line in rows:
        i,u,f,v=[x.strip() for x in line.split(',')]
        result.append(dict(index=int(i),uuid=u,free_mib=int(f),util=int(v),busy=u in busy))
    return result

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def metrics(frames,ref):
    import cv2, numpy as np
    if len(frames)!=len(ref) or frames[0].shape!=ref[0].shape: raise ValueError('output/reference alignment mismatch')
    p,s=[],[]; c1,c2=(.01*255)**2,(.03*255)**2
    for a,b in zip(frames,ref,strict=True):
        x,y=a.astype(np.float64),b.astype(np.float64); mse=float(np.mean((x-y)**2)); p.append(10*math.log10(255**2/mse) if mse else float('inf'))
        mx,my=cv2.GaussianBlur(x,(11,11),1.5),cv2.GaussianBlur(y,(11,11),1.5)
        vx=cv2.GaussianBlur(x*x,(11,11),1.5)-mx*mx; vy=cv2.GaussianBlur(y*y,(11,11),1.5)-my*my
        cov=cv2.GaussianBlur(x*y,(11,11),1.5)-mx*my
        s.append(float(np.mean(((2*mx*my+c1)*(2*cov+c2))/((mx*mx+my*my+c1)*(vx+vy+c2)))))
    return {'psnr':float(np.mean(p)),'ssim':float(np.mean(s)),'psnr_frame_std':float(np.std(p)),'ssim_frame_std':float(np.std(s)),'frame_count':len(frames)}

def temporal(frames):
    import numpy as np
    a=np.stack(frames).astype(np.float32); y=a[...,0]*.114+a[...,1]*.587+a[...,2]*.299; m=y.mean((1,2)); d=np.abs(np.diff(m))
    return {'luma_mean':float(y.mean()),'frame_luma_std':float(m.std()),'adjacent_luma_delta_mean':float(d.mean()),'adjacent_luma_delta_p95':float(np.percentile(d,95))}

def main():
    import yaml
    from baseline.media import read_media,write_frames
    from baseline.video_io import write_video
    from baseline.tools.local import LOCAL_REGISTRY
    inp,fps=read_media(SRC/'inputs/dark/frames'); ref,rfps=read_media(SRC/'gt/frames')
    if len(inp)!=25 or len(ref)!=25 or fps!=rfps: raise RuntimeError(f'unexpected input/reference protocol {len(inp)} {fps} {len(ref)} {rfps}')
    cfg=yaml.safe_load((ROOT/'configs/baseline_p0.yaml').read_text())['toolbox']['models']['fastllve']
    while True:
        gpus=inventory(); free=[g for g in gpus if g['free_mib']>=MIN_FREE and g['util']==0 and not g['busy']]
        if free: break
        print(json.dumps({'stage':'waiting_gpu','min_free_mib':MIN_FREE,'gpus':gpus}),flush=True); time.sleep(30)
    gpu=max(free,key=lambda g:g['free_mib']); os.environ['CUDA_VISIBLE_DEVICES']=str(gpu['index'])
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'input':str(SRC/'inputs/dark/frames'),'reference':str(SRC/'gt/frames'),'frames':25,'fps':fps,'dark_multiplier':.4,'gpu':gpu,'min_free_mib':MIN_FREE,'checkpoints':{n:{'path':str(p),'sha256':sha(p)} for n,p in CKPTS.items()}}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n'); rows=[]
    for name,path in CKPTS.items():
        g=next(x for x in inventory() if x['index']==gpu['index'])
        if g['free_mib']<MIN_FREE or g['util']!=0 or g['busy']: raise RuntimeError(f'GPU guard failed before {name}: {g}')
        tool=LOCAL_REGISTRY['fastllve']({**cfg,'checkpoint':str(path)})
        if tool.availability()['status']=='unavailable': raise RuntimeError(tool.availability()['reason'])
        start=time.monotonic(); out,outfps=tool.run(inp,fps=fps,return_fps=True)
        if outfps!=fps: raise RuntimeError(f'FPS mismatch: {outfps}')
        folder=OUT/name/'frames'; write_frames(folder,out,outfps); video=OUT/name/'restored.mp4'; write_video(video,out,outfps)
        row={'checkpoint':name,'path':str(path),'sha256':sha(path),'seconds':time.monotonic()-start,'metrics':metrics(out,ref),'temporal_luma':temporal(out),'video':str(video),'frames':str(folder)}
        rows.append(row); (OUT/f'{name}.json').write_text(json.dumps(row,indent=2)+'\n'); print(json.dumps({'stage':'complete',**row}),flush=True)
    (OUT/'summary.json').write_text(json.dumps({'protocol':protocol,'results':rows},indent=2)+'\n')

if __name__=='__main__': main()

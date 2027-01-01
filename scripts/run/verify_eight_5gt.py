import test_all_video_restoration_models as b
import os,sys,time,json,subprocess,yaml,cv2,av
import numpy as np
from pathlib import Path
from baseline.data.degradations import synthesize_video
from baseline.tools.local import LOCAL_REGISTRY
from baseline.video_io import write_video
cv2.setNumThreads(3)
root=Path('experiments/eight-5gt-1230')
models=yaml.safe_load(Path('experiments/all-video-restoration-v1-gpu3/toolbox.yaml').read_text())['toolbox']['models']
cases=dict(zip(['haze','rain','dark','compression','blur','low resolution','low frame rate','noise'],
'dehazeformer s2vd_nturain fastllve avernet dstnet_gopro vrt_sr gimmvfi_r_arb vrt_denoise'.split()))
def run(op):
    name=cases[op]
    cfg=models[name].copy()
    if op=='low frame rate':cfg['target_fps']=24
    if op=='noise':cfg['sigma']=15
    tool=LOCAL_REGISTRY[name](cfg)
    print(op,name,tool.availability())
    d=root/op.replace(' ','_')
    d.mkdir(parents=True,exist_ok=True)
    rows=[]
    for sid in ['012','039','043','095','180']:
        p=d/sid
        p.mkdir(exist_ok=True)
        f=p/'scores.json'
        if not f.exists():
            gt=b.load_frames('/data0/rrj/datasets/REDS/train_sharp/'+sid,25)
            seed=20261230+int(sid)
            x,fps,t=synthesize_video(gt,24,[op],'medium',seed,recipe='white-v2')
            write_video(p/'input.mp4',x,fps)
            while True:
                u,m=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
                if int(m)>=(24576 if name=='fastllve' else 12288):break
                print('waiting',m);time.sleep(30)
            os.environ['CUDA_VISIBLE_DEVICES']=u
            print('start',sid,m)
            start=time.monotonic()
            if op=="dark":
                y=[]
                for a in range(0,25,5):
                    lo=max(0,a-2)
                    out,rate=tool.run(x[lo:a+7],fps=fps,return_fps=True)
                    y.extend(out[a-lo:a-lo+5])
            else:
                y,rate=tool.run(x,fps=fps,return_fps=True)
            sec=time.monotonic()-start
            assert len(y)==25 and abs(rate-24)<.1 and all(i.shape==j.shape for i,j in zip(y,gt))
            write_video(p/'output.mp4',y,rate)
            mask=list(range(25))
            if op=='low resolution':x=[cv2.resize(i,gt[0].shape[1::-1],interpolation=cv2.INTER_CUBIC) for i in x]
            if op=='low frame rate':
                ids=t['retained_indices']
                mask=[i for i in mask if i not in ids]
                x=[x[np.argmin(np.abs(np.array(ids)-i))] for i in range(25)]
            def score(v):
                a=b.frame_metrics([v[i] for i in mask],[gt[i] for i in mask])
                return [a['psnr'],a['ssim']]
            row=dict(id=sid,model=name,seed=seed,timing=t,seconds=sec,before=score(x),after=score(y),mask=mask)
            with av.open(str(p/'pair.mp4'),'w') as out:
                st=out.add_stream('libx264',rate=12)
                st.width,st.height,st.pix_fmt=1920,540,'yuv420p'
                st.options={'crf':'16','preset':'veryfast','threads':'4'}
                for a,c in zip(x,y):
                    frame=cv2.resize(np.hstack([a,c]),(1920,540),interpolation=cv2.INTER_AREA)
                    for k,label in enumerate([sid+'  Input',name+'  Restored']):
                        for color,w in [(0,5),(255,2)]:cv2.putText(frame,label,(15+960*k,35),0,.85,(color,)*3,w,cv2.LINE_AA)
                    out.mux(st.encode(av.VideoFrame.from_ndarray(frame,format='bgr24')))
                out.mux(st.encode())
            f.write_text(json.dumps(row,indent=2))
        r=json.loads(f.read_text())
        rows.append(r['before']+r['after'])
        print(sid,np.round(rows[-1],5))
    np.savetxt(d/'summary.csv',rows,delimiter=',',header='before_db,before_ssim,after_db,after_ssim')
    print('mean',np.mean(rows,axis=0))
    with av.open(str(d/'compare.mp4'),'w') as out:
        for j,sid in enumerate(['012','039','043','095','180']):
            with av.open(str(d/sid/'pair.mp4')) as src:
                if j==0:
                    st=out.add_stream('libx264',rate=12)
                    st.width,st.height,st.pix_fmt=1920,540,'yuv420p'
                    st.options={'crf':'16','preset':'veryfast','threads':'4'}
                for i,frame in enumerate(src.decode(video=0)):
                    frame.pts=None
                    frame.pict_type=0
                    out.mux(st.encode(frame))
        out.mux(st.encode())
    with av.open(str(d/'compare.mp4')) as src:assert sum(1 for _ in src.decode(video=0))==125
    print('done',d)
for op in list(cases)[int(sys.argv[1]) if len(sys.argv)>1 else 0:]:
    run(op)
    if op!='noise':input('next?\n')

"""Compare VRT on isolated spatial and temporal blur generated from REDS GT."""
import argparse, json, os, subprocess, tempfile, time, shutil
from pathlib import Path
import cv2, numpy as np, yaml
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from baseline.tools.local import _worker_env, resolve_path
from baseline.media import read_media

MANIFEST = ROOT / "data/benchmark/identifier-reds-v4/test_temporal_same_geometry.jsonl"
CONFIG = ROOT / "configs/ablations/innovation1/A.yaml"

def score(a, b):
    vals=[]; ss=[]
    for x,y in zip(a,b):
        err=np.mean((x.astype(np.float32)-y.astype(np.float32))**2)
        vals.append(-10*np.log10(err/65025.0+1e-8))
        xx=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype(np.float32); yy=cv2.cvtColor(y,cv2.COLOR_BGR2GRAY).astype(np.float32)
        mux,muy=xx.mean(),yy.mean(); vx,vy=xx.var(),yy.var(); cov=((xx-mux)*(yy-muy)).mean()
        ss.append((2*mux*muy+6.5025)*(2*cov+58.5225)/((mux*mux+muy*muy+6.5025)*(vx+vy+58.5225)))
    return float(np.mean(vals)), float(np.mean(ss))

def write_mp4(path, frames, fps=24):
    h,w=frames[0].shape[:2]; out=cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
    for f in frames: out.write(f)
    out.release()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                    help='Inference device. CPU hides CUDA from the worker process.')
    ap.add_argument('--gpu', default='5',
                    help='Physical GPU index used when --device=cuda or auto (default: 5).')
    ap.add_argument('--threads', type=int, default=4,
                    help='CPU thread limit for OpenMP/BLAS and VRT DataLoader.')
    ap.add_argument('--case', choices=('all', 'spatial', 'temporal'), default='all',
                    help='Run just the spatial Gaussian case for a quick CPU check.')
    ap.add_argument('--out',type=Path,default=Path('experiments/vrt-single-blur-v1'))
    args=ap.parse_args()
    if args.threads < 1:
        ap.error('--threads must be >= 1')
    args.out=args.out.resolve()
    rows={json.loads(x)['id']:json.loads(x) for x in MANIFEST.read_text().splitlines()}
    row=rows['043-v4-test-08-temporal']; gtall=[cv2.imread(str(p)) for p in sorted(Path(row['gt']).glob('*.png'))]
    start=8; gt=gtall[start:start+12]
    args.out.mkdir(parents=True,exist_ok=True); write_mp4(args.out/'gt.mp4',gt)
    cases={}
    # Current generator's spatial Gaussian branch, isolated and without any other degradation.
    spatial=[]
    for f in gt: spatial.append(cv2.GaussianBlur(f,(0,0),1.5))
    cases['spatial_gaussian_sigma1.5']=spatial
    # Paper-style motion blur proxy: temporal average of seven neighboring sharp frames.
    temporal=[]
    for i in range(start,start+12):
        stack=np.stack(gtall[i-3:i+4]).astype(np.float32)
        temporal.append(np.clip(stack.mean(0),0,255).round().astype(np.uint8))
    cases['temporal_average_7frames']=temporal
    if args.case == 'spatial':
        cases = {'spatial_gaussian_sigma1.5': cases['spatial_gaussian_sigma1.5']}
    elif args.case == 'temporal':
        cases = {'temporal_average_7frames': cases['temporal_average_7frames']}
    cfg=yaml.safe_load(CONFIG.read_text())['toolbox']['models']['vrt_deblur']
    # Match the successful spatial-tile sweep and avoid the much larger
    # production default tile that can be evicted on a shared GPU.
    cfg=dict(cfg, tile=[40,160,160], tile_overlap=[2,8,8])
    results=[]
    for name,frames in cases.items():
        folder=args.out/name; folder.mkdir(exist_ok=True); inp=(folder/'input').resolve(); out=(folder/'output').resolve(); shutil.rmtree(inp, ignore_errors=True); inp.mkdir(parents=True, exist_ok=True)
        sequence=inp/'sequence'; sequence.mkdir(exist_ok=True)
        for i,f in enumerate(frames): cv2.imwrite(str(sequence/f'{i:06d}.png'),f)
        # Keep the degraded clip even when model loading or inference fails.
        write_mp4(args.out/f'{name}_input.mp4',frames)
        env=_worker_env(cfg)
        # VRT selects CUDA only when torch.cuda.is_available() is true. Hiding
        # CUDA devices makes the same upstream inference path run on CPU.
        if args.device == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
            env.pop('PYTORCH_CUDA_ALLOC_CONF', None)
            env.pop('PYTORCH_ALLOC_CONF', None)
        else:
            env['CUDA_VISIBLE_DEVICES'] = args.gpu
            env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        env.update(OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
                   MKL_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
        cmd=[str(resolve_path(cfg['python'])),'-Bu',str(ROOT/'src/baseline/tools/worker.py'),'--name','vrt_deblur','--config',json.dumps(cfg),'--input',str(inp),'--output',str(out)]
        log=(folder/'worker.log').open('w'); t=time.time(); p=subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT); log.close()
        if p.returncode:
            results.append({'case':name,'status':'failed','returncode':p.returncode,'log':str(folder/'worker.log')}); continue
        restored,_=read_media(out); before=score(frames,gt); after=score(restored,gt); write_mp4(args.out/f'{name}_restored.mp4',restored)
        results.append({'case':name,'status':'ok','device':args.device,'input_psnr_db':before[0],'input_ssim':before[1],'output_psnr_db':after[0],'output_ssim':after[1],'gain_db':after[0]-before[0],'seconds':time.time()-t,'input_video':str((args.out/f'{name}_input.mp4').resolve()),'output_video':str((args.out/f'{name}_restored.mp4').resolve()),'log':str((folder/'worker.log').resolve())})
    (args.out/'results.json').write_text(json.dumps({'protocol':'single_blur_only','source':'043-v4-test-08-temporal GT frames 8:20','device':args.device,'case':args.case,'threads':args.threads,'results':results},indent=2))
    print(json.dumps(results,indent=2))
if __name__=='__main__': main()

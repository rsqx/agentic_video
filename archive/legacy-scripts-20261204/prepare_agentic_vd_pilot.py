"""Independent native-1080p proxy pilot; never an exact MoA-VD reproduction."""
import argparse
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path
import av
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from baseline.data.degradations import synthesize_video, PARAMETERS

ORDER = ['haze', 'rain', 'dark', 'blur', 'noise', 'low resolution', 'low frame rate', 'compression']
SEED = 20261125

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def read_source(row):
    kwargs = dict(format='rawvideo', options={'video_size':'1920x1080','pixel_format':'yuv420p','framerate':'120'}) if row['path'].endswith('.yuv') else {}
    frames = []
    with av.open(row['path'], **kwargs) as container:
        stream = container.streams.video[0]
        fps = 120.0 if row['path'].endswith('.yuv') else float(stream.average_rate)
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format='bgr24'))
            if len(frames) == 100:
                break
    if len(frames) != 100 or any(f.shape != (1080,1920,3) for f in frames):
        raise ValueError('Source not 100-frame native 1080p: '+row['path'])
    return frames, fps

def make_plan(root):
    paths = sorted(Path('/data0/rrj/datasets/xiph-derf').glob('*1080*.y4m')) + sorted(Path('/data0/rrj/datasets/uvg').glob('*.yuv'))
    # Exclude edited trailer; all selected sources have separate scene identities.
    paths = [p for p in paths if 'sintel' not in p.name.lower()]
    if len(paths) != 30:
        raise ValueError(f'Expected 30 candidates, got {len(paths)}')
    rng = random.Random(SEED)
    rng.shuffle(paths)
    sources = [{'source_id':p.stem, 'path':str(p), 'split':'train' if i<23 else 'val' if i<26 else 'test', 'origin':'UVG' if p.suffix=='.yuv' else 'Xiph-Derf', 'native_resolution':[1920,1080], 'source_4k':False} for i,p in enumerate(paths)]
    pools = {n:list(itertools.combinations(ORDER,n)) for n in (2,3)}
    held = {}
    for n,pool in pools.items():
        rng.shuffle(pool)
        held[n] = pool[:max(1,len(pool)//5)]
        pools[n] = pool[len(held[n]):]
    plan=[]
    for i,source in enumerate(sources):
        cases=[]
        # 4 single, 3 double, 3 triple per source; rotate singles for coverage.
        for j in range(10):
            n=1 if j<4 else 2 if j<7 else 3
            pool=held.get(n) if source['split']=='test' and n>1 else pools.get(n)
            ops=[ORDER[(i*4+j)%8]] if n==1 else list(pool[(i*3+j)%len(pool)])
            cases.append({'case_id':source['source_id']+f'__v{j:02d}', 'operations':ops, 'severity': ['low','medium','high'][(i+j)%3], 'seed':SEED+i*10+j, 'combination_unseen':n>1 and source['split']=='test'})
        plan.append({**source,'cases':cases})
    root.mkdir(parents=True,exist_ok=False)
    protocol={'name':'agentic-vd-pilot-v1','seed':SEED,'paper_exact_recipe':False,'sources':30,'clean_clips':30,'degraded_clips':300,'source_frames':100,'fps_policy':'native; lowfps divides FPS without retiming','resolution_policy':'native 1080p, lowres truly downsampled','order':ORDER,'parameters':PARAMETERS,'heldout_combinations':{str(n):held[n] for n in held},'source_isolation':'source sequence; no 4K-origin claim; semantic near-duplicate review remains manual','limitations':['Proxy rain streaks and gradient haze; not physically accurate','Recipe labels are not human-rated severity','Test singles are seen types; only double/triple combinations are held out','Native FPS differs across sources','No time-varying degradation in this version'],'storage':'lossless PNG compression=1; GT shared by all variants','builder_sha256':digest(Path(__file__))}
    dump(root/'protocol.json',protocol)
    dump(root/'plan.json',plan)
    return plan

def save_clip(path, frames, fps):
    path.mkdir(parents=True,exist_ok=True)
    hashes=[]
    for i,frame in enumerate(frames):
        p=path/f'{i:06d}.png'
        if not cv2.imwrite(str(p),frame,[cv2.IMWRITE_PNG_COMPRESSION,1]):
            raise RuntimeError('write failed')
        decoded=cv2.imread(str(p))
        if not np.array_equal(frame,decoded):
            raise RuntimeError('lossless roundtrip failed')
        hashes.append(digest(p))
    meta={'fps':fps,'frame_count':len(frames),'shape':list(frames[0].shape),'sha256':hashes}
    dump(path/'metadata.json',meta)
    return meta

def valid_clip(path):
    m=json.loads((path/'metadata.json').read_text())
    ps=sorted(path.glob('*.png'))
    if len(ps)!=m['frame_count'] or len(ps)!=len(m['sha256']):
        raise ValueError('count mismatch '+str(path))
    for p,h in zip(ps,m['sha256']):
        f=cv2.imread(str(p))
        if digest(p)!=h or f is None or list(f.shape)!=m['shape']:
            raise ValueError('corrupt clip '+str(path))
    return m

def build(root,plan,source_limit):
    for source in plan[:source_limit]:
        sid=source['source_id']
        frames,fps=read_source(source)
        pixel_hash=hashlib.sha256(b''.join(hashlib.sha256(f.tobytes()).digest() for f in frames)).hexdigest()
        gt=root/'gt'/sid
        if not (gt/'metadata.json').exists():
            save_clip(gt,frames,fps)
        else:
            valid_clip(gt)
        source_meta={k:v for k,v in source.items() if k!='cases'}
        source_meta.update(source_sha256=digest(Path(source['path'])),decoded_window_sha256=pixel_hash,source_fps=fps,frame_indices=list(range(100)))
        dump(gt/'source.json',source_meta)
        for case in source['cases']:
            dest=root/'inputs'/case['case_id']
            if (dest/'case.json').exists():
                valid_clip(dest)
                print(json.dumps({'case':case['case_id'],'status':'verified_resume'}),flush=True)
                continue
            out,out_fps,timing=synthesize_video(frames,fps,case['operations'],case['severity'],case['seed'])
            meta=save_clip(dest,out,out_fps)
            row={**case,'source_id':sid,'split':source['split'],'video':str(dest),'gt':str(gt),'source_fps':fps,'fps':out_fps,'frame_count':len(out),'shape':meta['shape'],'timing':timing,'labels':{op:case['severity'] if op in case['operations'] else 'none' for op in ORDER}}
            dump(dest/'case.json',row)
            dump(root/'progress.json', {'clean_clips':len(list((root/'gt').glob('*/source.json'))),'degraded_clips':len(list((root/'inputs').glob('*/case.json'))),'expected_degraded':300,'complete':False})
            print(json.dumps({'case':case['case_id'],'status':'created','frames':len(out)}),flush=True)
            del out
        del frames
    rows=[]
    for source in plan:
        gt=root/'gt'/source['source_id']
        if (gt/'source.json').exists():
            m=json.loads((gt/'metadata.json').read_text())
            rows.append({'case_id':source['source_id']+'__clean','source_id':source['source_id'],'split':source['split'],'video':str(gt),'gt':str(gt),'operations':[],'fps':m['fps'],'frame_count':100,'shape':m['shape'],'labels':dict.fromkeys(ORDER,'none')})
        for case in source['cases']:
            p=root/'inputs'/case['case_id']/'case.json'
            if p.exists(): rows.append(json.loads(p.read_text()))
    (root/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    dump(root/'progress.json',{'clips':len(rows),'expected':330,'complete':len(rows)==330})

def audit(root,plan):
    rows=[json.loads(l) for l in (root/'manifest.jsonl').read_text().splitlines()]
    errors=[]; counts={}; digests={}; gt_done=set()
    if len({r['case_id'] for r in rows}) != len(rows): errors.append('duplicate case IDs')
    held={tuple(c) for cs in json.loads((root/'protocol.json').read_text())['heldout_combinations'].values() for c in cs}
    for r in rows:
        m=valid_clip(Path(r['video']))
        if r['frame_count']!=m['frame_count'] or r['shape']!=m['shape'] or r['fps']!=m['fps']: errors.append(r['case_id']+' manifest mismatch')
        counts[r['split']]=counts.get(r['split'],0)+1
        if r['operations']:
            t=r['timing']; idx=t['retained_indices']
            if len(idx)!=r['frame_count'] or any(i<0 or i>=100 for i in idx) or idx!=sorted(set(idx)): errors.append(r['case_id']+' timing')
            if len(r['operations'])>1 and ((tuple(r['operations']) in held)!=(r['split']=='test')): errors.append(r['case_id']+' combo leak')
        if r['source_id'] not in gt_done:
            gt_done.add(r['source_id']); s=json.loads((Path(r['gt'])/'source.json').read_text())
            for key in ('source_sha256','decoded_window_sha256'):
                k=(key,s[key]); previous=digests.setdefault(k,r['split'])
                if previous!=r['split']: errors.append('source leak '+r['source_id'])
    if counts != {'train':253,'val':33,'test':44}: errors.append('unexpected split counts')
    report={'ready':len(rows)==330 and not errors,'clips':len(rows),'frames':sum(r['frame_count'] for r in rows),'splits':counts,'sources':len(gt_done),'errors':errors,'all_images_decoded_and_hashed':True,'limitations':json.loads((root/'protocol.json').read_text())['limitations']}
    dump(root/'audit.json',report); print(json.dumps(report,indent=2),flush=True)
    if not report['ready']: raise SystemExit(2)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--source-limit',type=int,default=30); p.add_argument('--audit',action='store_true'); a=p.parse_args()
    cv2.setNumThreads(2)
    plan=json.loads((a.output/'plan.json').read_text()) if (a.output/'plan.json').exists() else make_plan(a.output)
    if a.audit: audit(a.output,plan)
    else: build(a.output,plan,a.source_limit)

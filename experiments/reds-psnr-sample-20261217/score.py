from pathlib import Path
import json,csv,math,collections,statistics,concurrent.futures
import cv2
root=Path('/data0/rrj/datasets/moavd-inspired-reds-v1')
out=Path(__file__).resolve().parent
cv2.setNumThreads(1)
groups=collections.defaultdict(list)
for line in (root/'manifest.jsonl').read_text().splitlines():
    r=json.loads(line)
    groups[tuple(sorted(r['operations']))].append(r)
def rank(r):
    return (sum(v!='medium' for v in r['severities'].values()),['test','val','train'].index(r['split']),r['id'])
def evaluate(key):
    r=min(groups[key],key=rank)
    a=sorted((root/r['input']).glob('*.png'))
    b=sorted((root/r['gt']).glob('*.png'))
    ix=r['retained_indices']
    assert len(a)==len(ix)==r['frame_count'] and len(b)==r['gt_frame_count']==ix[-1]+1 and ix[0]==0
    assert all(abs(i/r['gt_fps']-j/r['fps'])<1e-5 for j,i in enumerate(ix))
    def frame(j):
        x=cv2.imread(str(a[j]))
        assert list(x.shape)==r['input_shape']
        if x.shape[:2]!=tuple(r['gt_shape'][:2]):
            x=cv2.resize(x,tuple(r['gt_shape'][1::-1]),interpolation=cv2.INTER_CUBIC)
        return x
    scores=[]
    missing=[]
    left=frame(0)
    for j,t in enumerate(ix):
        end=ix[j+1] if j+1<len(ix) else t+1
        right=frame(j+1) if j+1<len(ix) else left
        for k in range(t,end):
            w=(k-t)/(end-t)
            x=left if k==t else cv2.addWeighted(left,1-w,right,w,0)
            y=cv2.imread(str(b[k]))
            assert list(y.shape)==r['gt_shape']==list(x.shape)
            mse=cv2.norm(x,y,cv2.NORM_L2SQR)/x.size
            score=-10*math.log10(mse/65025+1e-8)
            scores.append(score)
            if k!=t: missing.append(score)
        left=right
    assert len(scores)==len(b)
    return dict(n=len(key),combo='+'.join(key),id=r['id'],split=r['split'],order='+'.join(r['operations']),levels='+'.join(r['severities'][i] for i in r['operations']),psnr_db=round(statistics.mean(scores),4),missing_db=round(statistics.mean(missing),4) if missing else '',input_frames=len(a),gt_frames=len(b),input=str(root/r['input']),gt=str(root/r['gt']),params=json.dumps(r['operation_parameters']))
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    results=list(pool.map(evaluate,sorted(groups,key=lambda k:(len(k),k))))
assert len(results)==82
with (out/'scores.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
print('frames',sum(x['gt_frames'] for x in results),'splits',collections.Counter(x['split'] for x in results))
for n in (1,2,3):
    rows=sorted((r for r in results if r['n']==n),key=lambda r:r['psnr_db'],reverse=True)
    print(n,len(rows))
    for r in (rows if n==1 else rows[:5]+rows[-2:]):
        print(*list(r.values())[1:8])

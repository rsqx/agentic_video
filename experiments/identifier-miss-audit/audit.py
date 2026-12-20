"""Read-only analysis of saved video8 predictions. Run from repo root."""
from pathlib import Path
import csv,json,collections as C,statistics,sys
out=Path(__file__).resolve().parent
exp=Path('experiments')
def index(p):
    return {r['id']:r for r in map(json.loads,Path(p).open())}
tasks={'blur':'motion deblurring','compression':'video_decompression','low resolution':'super-resolution','low frame rate':'video_frame_interpolation','dark':'brightening','noise':'denoising','rain':'deraining','haze':'dehazing'}
levels=['low','medium','high']
temporal=index('data/benchmark/moavd-inspired-reds-temporal-v1/test_same_geometry.jsonl')
rows=[]
for dataset,folder,expected in [('static',exp/'reds-baseline82-20261217/four',82),('temporal',exp/'innovation1-temporal-gpu5-20261218/A',222)]:
    files=sorted(folder.glob('*.json'))
    assert len(files)==expected
    for p in files:
        raw=json.loads(p.read_text())
        r=raw.get('summary',raw)
        assert len(r['evaluations'])==1
        pred=dict(r['evaluations'][0])
        assert set(pred)==set(tasks) and set(pred.values())<=set(levels+['none'])
        case=temporal[raw['id']] if dataset=='temporal' else r
        actual=case.get('severities',case.get('severity'))
        assert set(case['operations'])==set(actual)
        plan=set(r['initial_plan'])
        done=set(r['completed_tasks'])
        for k,t in tasks.items():
            hit=pred[k]!='none'
            present=k in actual
            coverage=1. if present else 0.
            if dataset=='temporal':
                coverage=sum(seg['source_end']-seg['source_start'] for seg in case['segments'] if k in seg['operations'])/case['gt_frame_count']
                assert (coverage>0)==present
            rows.append(dict(dataset=dataset,id=raw['id'],split=raw['id'].split('-')[1],n=len(actual),category=k,
              actual=actual.get(k,'none'),prediction=pred[k],true_positive=int(hit and present),miss=int(present and not hit),
              false_positive=int(hit and not present),detected=int(hit),planned=int(t in plan),executed=int(t in done),
              coverage=coverage,combo='+'.join(case['operations'])))
def save(name,rs):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rs[0])
        w.writeheader()
        w.writerows(rs)
save('per_label.csv',rows)
def summarize(s):
    total=lambda k:sum(r[k] for r in s)
    pos=[r for r in s if r['actual']!='none']
    tp=total('true_positive')
    fp=total('false_positive')
    return dict(positive=len(pos),TP=tp,FN=total('miss'),FP=fp,recall=round(tp/len(pos),4) if pos else None,precision=round(tp/(tp+fp),4) if tp+fp else None,
        planned=sum(r['planned'] for r in pos),completed=sum(r['executed'] for r in pos))
summary=[]
for name,g in [('static',[r for r in rows if r['dataset']=='static']),('static_test',[r for r in rows if r['dataset']=='static' and r['split']=='test']),('temporal',[r for r in rows if r['dataset']=='temporal'])]:
    print(name,summarize(g),'detection/plan mismatches',sum(r['detected']!=r['planned'] for r in g))
    clips=C.defaultdict(list)
    for r in g:clips[r['id']].append(r)
    for n in [1,2,3]:
        sub=[r for r in g if r['n']==n]
        if not sub:continue
        sets=[v for v in clips.values() if v[0]['n']==n]
        print('n',n,len(sets),summarize(sub),'all found',sum(not any(r['miss'] for r in v) for v in sets),'exact',sum(not any(r['miss'] or r['false_positive'] for r in v) for v in sets))
    for k in tasks:
        s=[r for r in g if r['category']==k]
        sm=summarize(s)
        v=[]
        for l in levels:
            sl=summarize([r for r in s if r['actual']==l])
            v.append(str(sl['TP'])+'/'+str(sl['positive']))
        intervals=[]
        for full in (False,True):
            sl=summarize([r for r in s if (r['coverage']==1)==full])
            intervals.append(str(sl['TP'])+'/'+str(sl['positive']))
        summary.append(dict(dataset=name,category=k,**sm,**dict(zip(levels,v)),partial=intervals[0],full=intervals[1]))
        if name!='static_test': print(k,sm['TP'],sm['positive'],'fp',sm['FP'],'by level',v,'partial/full',intervals)
    if name=='static':
        print('single',[(r['id'],r['category'],r['actual'],r['prediction']) for r in g if r['n']==1 and r['actual']!='none'])
        print('typical',[(r['id'],r['combo'],r['category'],r['actual']) for r in g if r['miss'] and r['actual']=='high'][:5])
save('summary.csv',summary)
train=Path('/data0/rrj/datasets/agentic-video-identifier-reds-v2/train.jsonl')
if train.exists():
    labels=C.Counter();counts=C.Counter();size=C.Counter();combos=C.Counter()
    for r in map(json.loads,train.open()):
        ops=tuple(sorted(r['operations']))
        counts[len(ops)]+=1
        labels.update(ops)
        combos[ops]+=1
        size[str(r.get('clean_resize',{}).get('output_hw'))]+=1
    print('train inventory',counts,labels,size.most_common(2),combos.most_common(16))

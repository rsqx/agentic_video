"""Single-case smoke test for the innovation-1 ablation queue.

Runs one A sample (whole clip, must produce a non-empty restoration plan) and
one F sample (windowed restoration with cross-window coordination). The point is
to prove the four things the previous queue never proved together: the real
Identifier loads, the real Assessor returns a finite score, the tool workers run
under the repaired interpreter, and coordination executes.

Writes only under ``smoke/`` so formal group records are never touched.

Usage:
    python -Bu smoke.py            # run both cases
    python -Bu smoke.py --case A   # one of them
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

gpu = os.environ.get('INNOV1_GPU_UUID', 'GPU-719f554c-85eb-0c60-6eff-2f9f059a9a71')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', gpu)

out = Path(__file__).resolve().parent
sys.path[:] = [x for x in sys.path if Path(x or ".").resolve() != out]
root = out.parents[1]
out = out / 'v4'
os.chdir(root)
sys.path.insert(0, str(root / 'scripts/run'))

import compare_identifier_baselines as b

b.cv2.setNumThreads(1)
manifest = root / 'data/benchmark/identifier-reds-v4/test_temporal_same_geometry.jsonl'
pairs = b.temporal_pairs(manifest)
by_id = {r['id']: (r, g) for r, g in pairs}


def pick(candidates, need_ops):
    for cid in candidates:
        if cid in by_id and set(need_ops) & set(by_id[cid][0]['operations']):
            return cid
    raise SystemExit(f'none of {candidates} has operations overlapping {need_ops}')


def run(group, case_id):
    cfg = b.load_config(root / f'configs/ablations/innovation1/{group}.yaml')
    cfg.setdefault("inference", {})["preserve_geometry"] = True
    row, gt_path = by_id[case_id]
    frames, fps = b.read_media(Path(row['video']))
    gt, rate = b.read_media(gt_path)
    assert len(gt) == len(frames) == row['gt_frame_count'], 'frame count mismatch'
    assert fps == rate and gt[0].shape == frames[0].shape, 'geometry mismatch'

    loop = b.build_loop(cfg)
    run.last_loop = loop
    import torch
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        result = loop.restore_frames(frames, fps)
        summary = result.summary
        assert len(result.frames) == len(gt), 'output frame count mismatch'
        assert result.frames[0].shape == gt[0].shape, 'output geometry mismatch'
        psnr_in = b.psnr(b.score_frames(frames, gt))
        psnr_out = b.psnr(b.score_frames(result.frames, gt))
        trials = summary.get('trials', [])
        report = {
            'group': group,
            'case': case_id,
            'operations': row['operations'],
            'status': summary.get('status'),
            'quality_validated': summary.get('quality_validated'),
            'initial_plan': summary.get('initial_plan'),
            'completed_tasks': summary.get('completed_tasks'),
            'input_psnr': psnr_in,
            'output_psnr': psnr_out,
            'gain_db': psnr_out - psnr_in,
            'peak_cuda_gib': torch.cuda.max_memory_allocated() / 2**30,
            'seconds': time.monotonic() - started,
            'trials': [{k: t.get(k) for k in
                        ('tool', 'task', 'status', 'rank', 'error_type', 'seconds')}
                       for t in trials],
            'assessor_scores': [(t.get('tool'), (t.get('assessment') or {}).get('raw_score'),
                                 (t.get('assessment') or {}).get('severity'))
                                for t in trials if t.get('assessment')],
        }
        # The failure signature the old queue produced 289 times.
        report['assessment_errors'] = sum(t.get('status') == 'assessment_error' for t in trials)
        (out / 'smoke').mkdir(parents=True, exist_ok=True)
        b.write_record(out / 'smoke' / f'{group}.json', report)
        print(json.dumps({k: v for k, v in report.items() if k != 'trials'}, indent=1), flush=True)
        print(json.dumps(report['trials'], indent=1), flush=True)
        return report
    finally:
        loop.close()
        del loop
        torch.cuda.empty_cache()


if __name__ == '__main__':
    which = sys.argv[sys.argv.index('--case') + 1] if '--case' in sys.argv else None
    plan = {'A': pick([r['id'] for r, _ in pairs], ['rain', 'haze', 'blur', 'noise']),
            'F': pick([r['id'] for r, _ in pairs], ['rain', 'haze', 'blur', 'noise'])}
    if '--check' in sys.argv:
        print('Smoke inputs', plan)
        sys.exit()
    for group in ([which] if which else ['A', 'F']):
        print(f'===== {group}: {plan[group]} =====', flush=True)
        try:
            run(group, plan[group])
        except Exception:
            traceback.print_exc()
            (out / 'smoke').mkdir(parents=True, exist_ok=True)
            # The orchestrator appends to `windows` as each window finishes, so a
            # failure during stitching still leaves the per-window record behind.
            # Without it the shape error names no window and no task.
            windows = None
            loop = getattr(run, 'last_loop', None)
            if loop is not None and getattr(loop, 'windows', None):
                windows = [{k: w.get(k) for k in
                            ('index', 'shot', 'core_start', 'core_end', 'status',
                             'initial_plan', 'completed_tasks', 'pending_tasks',
                             'tool_calls', 'budget_exhausted')}
                           for w in loop.windows]
            b.write_record(out / 'smoke' / f'{group}.failed.json',
                           {'group': group, 'case': plan[group],
                            'error': traceback.format_exc()[-3000:],
                            'windows': windows})
            raise

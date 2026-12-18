# Standard model testing

A protocol-checked test suite for the three things this project claims:
the **Identifier** reads degradations correctly, the **Assessor** agrees with
human MOS, and the **whole system** improves degraded video without changing
its geometry.

No suite trains anything. No suite downloads anything. All metric formulas come
from the existing implementations — this package only orchestrates them.

```
scripts/run/run_standard_tests.py            unified CLI
src/baseline/benchmark/protocol.py       paths, hashing, leakage, resumable runs
src/baseline/benchmark/identifier.py     Identifier test
src/baseline/benchmark/assessor.py       Assessor test
src/baseline/benchmark/system.py         whole-system test (primary module)

## 严重度专项集（2026-12-14 新增）

`data/benchmark/moavd-inspired-reds-severity-v1/` 由
`scripts/data/prepare_severity_switch_dataset.py` 从冻结的
`moavd-inspired-reds-v1` 派生。存在理由：现有 `moavd-inspired-reds-temporal-v1`
的每一个事件都**增删算子**，同集合、仅等级变化的样本数为 0，因此
`planning_scope: state_change` 的等级触发在那批数据上永远不触发。

构造：任务集合固定为 `dark + noise`（两者始终活跃），参数在片段中点切换。

| 场景 | 前半段 | 后半段 | 期望 |
|---|---|---|---|
| `flat` | medium/medium | medium/medium | 不触发（对照） |
| `dark_up` | low/medium | high/medium | 触发一次 |
| `noise_up` | medium/low | medium/high | 触发一次 |
| `opposite` | low/high | high/low | 触发一次（一升一降） |

每段都从**干净帧**独立合成再拼接（不从上一段串行叠加，否则后半段会带着前半段的
噪声，标签就是错的）。源按父数据集既有的 val/test 划分隔离，和 Identifier 训练源
不重叠。标签仅用于评测，不进任何 checkpoint。

构建与校验：

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/data/prepare_severity_switch_dataset.py \
  --parent data/benchmark/moavd-inspired-reds-v1 \
  --output data/benchmark/moavd-inspired-reds-severity-v1
# 输出 audit.json：ready 必须为 true，flat 场景不得声明事件，切换场景必须恰好一个
```

## 数据集（2026-12-14 变更）

`configs/benchmark_standard.yaml` 的 system 数据集改为 **in-suite DAVIS 退化**
（`gt_sources: [data/DAVIS/DAVIS-GT/*]`，30 段）。原 `gt-composite-reds236-test-v2`
及其 REDS-236 test 源都已删除，无法重建；幸存的两套 MoA-VD/REDS manifest 是不同
schema（逐操作 severities、无 `degraded_path`/`combo_seen`/行哈希），不能直接喂
`gt_composite_v1`。`benchmark_standard_ms512.yaml` 同样去掉已删除的 ms512 manifest，
改用同一 DAVIS 源，作为“原生尺寸”对照。

两条注意事项：

- DAVIS 在原生 480p 上退化，正是 Identifier 低估 noise/blur/compression 的条件
  （recall 0.46/0.19/0.21）。这套配置适合机制与闭环检查，**不能**用来复现
  resize-then-degrade 的修复效果。
- `dataset.gt_sources` 必须是**路径列表**（元素可含 glob）。写成裸字符串会被逐字符
  当作路径：preflight 报 `no_gt_sources`，`build_cases` 现在对字符串直接报错；匹配
  不到任何文件的 glob 也会报错，而不是静默少源。
src/baseline/benchmark/restoration.py    alias of `system` (name from the spec)
src/baseline/benchmark/reporting.py      statistics and Markdown reports
configs/benchmark_standard.yaml          assets, data roles and limits
tests/test_standard_benchmark.py         CPU acceptance for every invariant
```

## Quick start

```bash
# 1. Check assets, provenance, isolation and modes. Reads files; loads no model.
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /data1/rrj/conda_envs/agentic_video/bin/python -B \
  scripts/run/run_standard_tests.py preflight

# 2. Smoke runs first (small, fresh output directories).
python -B scripts/run/run_standard_tests.py identifier --max-samples 8 \
  --output experiments/benchmark/identifier/smoke
python -B scripts/run/run_standard_tests.py assessor --max-samples 8 \
  --output experiments/benchmark/assessor/smoke
python -B scripts/run/run_standard_tests.py system --max-cases 2 \
  --output experiments/benchmark/system/smoke

# 3. Formal runs (each requires an idle GPU and the project resource rules).
python -B scripts/run/run_standard_tests.py identifier --formal
python -B scripts/run/run_standard_tests.py assessor --formal --nonlinear-plcc
python -B scripts/run/run_standard_tests.py system --formal

# 4. One report from the finished run directories.
python -B scripts/run/run_standard_tests.py report \
  --runs experiments/benchmark/identifier/reds236-run1-e011 \
         experiments/benchmark/assessor/run4-e021-finevd-val \
         experiments/benchmark/system/davis-30 \
  --output experiments/benchmark/STANDARD_REPORT.md
```

`preflight` exits `0` when there are no errors (warnings are fine), `2` when an
error would make a formal result invalid.

`--max-samples`/`--max-cases` always produce mode `smoke`; combining them with
`--formal` is refused. A formal system run needs at least
`min_formal_sources` (20) independent sources.

## The artifact set

Every run directory is self-describing and refuses to be mixed with another
protocol:

| file | contents |
|---|---|
| `protocol.json` | suite kind, mode, dataset role, metric definitions, PSNR spec |
| `resolved_config.yaml` | the exact configuration used |
| `provenance.json` | checkpoint/adapter/processor/config/manifest hashes |
| `predictions.jsonl` / `cases.jsonl` | one record per sample or case, written as it completes |
| `failures.jsonl` | every execution failure, with its own detail |
| `metrics.json` | the summary |
| `report.md` | the human-readable report |

Resume validates the protocol, resolved config and every asset hash first
(`--resume`). Any drift — a changed checkpoint, manifest or protocol — is
refused, so numbers from two different protocols can never share a directory.

## Preflight

Verifies, before any GPU work:

* model, adapter, processor and data paths exist;
* the actual checkpoint, effective config, code and manifests are hashed;
* the data source, MOS scale and Identifier label protocol;
* train/val/test **source-video** isolation — same-source clips and different
  degradations of one source are one group and must all sit in one split;
* whether the test data was used for training or checkpoint selection;
* the formal/smoke mode.

Leakage blocks formal testing. Validation-only data is reported as
`validation`, never as an independent `test`.

## Identifier

Real generation (`Identifier.evaluate`), no teacher forcing, on the existing
independent REDS test split.

* five-level labels are kept as they are — no remap to a paper's four levels;
* `very low` is the absent control; presence is `level != 'very low'`;
* per-class accuracy/balanced accuracy/macro-F1, severity MAE (denominator
  stated: valid predictions only), presence precision/recall/F1, exact match
  over all eight labels, parse-failure/missing-category/illegal-label rates,
  and a confusion matrix with an `invalid` column;
* **invalid or missing answers stay in every accuracy denominator** — they are
  wrong answers, not exclusions. Presence recall counts them as misses;
  specificity uses only valid answers;
* groups: clean / single / mixed, and severity;
* unseen combinations are reported as `confirmed` only from the accepted audit
  report of `scripts/eval/audit_unseen_combination_data.py`; absence from the train
  manifest is labelled `weak_evidence`, never guessed as unseen.

## Assessor

Predicted MOS versus human MOS, per corpus, never pooled across different MOS
scales.

* SRCC, PLCC (raw), KRCC, MAE, RMSE, valid N, failures, coverage, from
  `baseline.iqa_metrics.quality_metrics`;
* the MOS scale, direction and any transform are recorded; an observed MOS
  outside the declared range is refused, and an in-range but ten-fold narrower
  corpus is flagged as a probable wrong-scale declaration;
* `--nonlinear-plcc` fits the five-parameter logistic; the fit scope is stated,
  and a fit on the evaluated data is marked as *descriptive calibration*;
* constant predictions, too few samples or a failed fit give `null` **with a
  reason**, never `0`;
* every prediction is persisted; one unreadable video is a recorded failure and
  does not lose the batch;
* the primary run (`assessor-run4-e021`) and the control (`assessor-run2-e030`)
  use identical data and inference protocol, so their difference is the model.

FineVD `val` is role `validation`: run2 and run4 both selected checkpoints on
it. It is reported as validation, not as an independent test. LSVQ `test`
serves as the `external_test` corpus for the comparison backend.

## Whole-system test

Independent clean GT → fixed-parameter synthetic degradation → the full
Identifier + Router + Tools + Assessor loop → lossless output → comparison with
GT. GT is never visible to the pipeline.

* v1 is restricted to **same size and same FPS** restoration. `low resolution`
  and `low frame rate` recipes change geometry or the timeline and are refused
  by preflight; they need separate protocols. An output that was accidentally
  resized or retimed is recorded as a protocol violation, never silently
  resized;
* the standard set starts with 20–50 independent sources: a clean control,
  singles (noise, blur, compression, rain, haze, low light) and mixes (with
  recorded operations, order and seed);
* **data source.** By default the suite reads the audited
  `gt_composite_v1` dataset (`dataset.manifest`) described in
  [GT_COMPOSITE_DATASET.md](GT_COMPOSITE_DATASET.md). It re-runs that dataset's
  audit before selecting cases — splits are recomputed from their seeds and
  sources re-hashed — and refuses a dataset that does not reproduce. Every cell
  is scored, because no checkpoint was trained on this dataset; the report
  carries `cell` and `combo_seen` subgroups so seen and unseen combinations are
  compared rather than assumed. `dataset.gt_sources` (degrade clean clips in
  this suite) remains available for quick ad-hoc runs, but it has no audited
  splits and cannot support an unseen-combination claim;
* per case: input and output PSNR/SSIM/LPIPS against GT, paired ΔPSNR/ΔSSIM/
  LPIPS, improvement/tie/degradation fractions with tolerances, execution
  status (complete/incomplete/error/timeout/OOM/protocol_violation), behaviour
  counts (tool calls, rejections, rollbacks, reschedules), timing and peak
  memory;
* **main statistics include every case with a valid final output, including
  `incomplete` and rolled-back cases.** Complete-only is a supplementary table
  with its own denominator;
* execution errors are counted separately and never zero-filled; improvement
  is also reported over all attempted cases with the unmeasurable count;
* input, output and delta means always share one paired case subset;
* confidence intervals come from a **source-grouped bootstrap** (2000
  resamples); grouped cases from one video are not treated as independent;
* GT, PSNR or any test result never influences runtime tool selection.

### PSNR protocol

Fixed and recorded in `protocol.json`:

* RGB, uint8 `0..255` → `[0,1]`;
* per-frame PSNR → within-video mean → equal-weight video mean;
* `sample_stride = 1`, strict size/frame-count/FPS alignment, lossless frames,
  no border crop.

Exact-frame reconstruction has PSNR `+inf`. It is stored as `null` with
`psnr_infinite: true`, counted in the report, and excluded from means — never
clipped to a fixed high score and never silently treated as missing.

> **pyiqa caveat.** `pyiqa`'s PSNR returns exactly `80.0` for identical frames
> because it clips the log at the 8-bit precision floor. That value is a
> *ceiling artifact*, not a measurement. `baseline.evaluation.evaluate_frames`
> marks such frames `perfect` with `psnr = null`; read `psnr_infinite` rather
> than treating `80.0` as a real score. Non-identical pristine frames can also
> exceed 80.

Real videos without GT get a separate no-reference table (MANIQA/CLIPIQA/MUSIQ)
and no PSNR. A metric whose local weights are missing (for example TOPIQ) is
recorded as unavailable — it is never downloaded automatically.

## Statistics notes

* Bootstrap is over **sources**, not cases: three degradations of one video are
  one cluster.
* `delta_ci95` is `null` when fewer than two source groups exist; the point
  estimate is still reported.
* Tolerances (default PSNR 0.01, SSIM 1e-4, LPIPS 1e-4) define better/tie/
  worse; they are recorded in `metrics.json`.
* Fractions are given over the measured set and over all attempted cases; the
  difference is the unmeasurable count.

## Acceptance tests (CPU)

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /data1/rrj/conda_envs/agentic_video/bin/python -B -m pytest \
  tests/test_standard_benchmark.py -q
```

They cover: illegal Identifier output counted wrong; leakage blocked; MOS scale
error; constant prediction and failed fit as `null` with a reason; incomplete
output in the main statistics; paired denominators; size and timeline mismatch
rejected; no GT gives no PSNR; perfect-frame PSNR status; resume without double
counting; resume refused on config or protocol drift.

The dataset generator has its own acceptance file (40 tests, CPU only, no model
weights):

```bash
/data1/rrj/conda_envs/agentic_video/bin/python -m pytest \
  tests/test_gt_composite_dataset.py -q
```

It additionally covers: byte-identical regeneration with a fixed seed; GT pixels
equal to the clean source with matching count/shape/FPS; parameters matching
severity; leakage by id, by content hash and by combination; tampered manifest,
combination split or protocol failing the audit; a corrupted case or source
rejected; `input_quality` being the input-vs-GT PSNR; balanced case counts; and
the system suite refusing an unauditable dataset.

## Running on the shared machine

* Formal runs need an idle card; wait for one instead of sharing a busy GPU.
* A run longer than 30 minutes must keep >24 GiB on one card and >25% GPU
  utilisation over a 5-minute window, or the configuration is changed. If that
  cannot be met, several runs may share one card; combined use above 2/3 of the
  card waives the single-run memory rule.
* CPU-only smoke runs are safe to start at any time, but they are slow: the
  full-reference metrics load pyiqa and the no-reference metrics (MANIQA) take
  about 76 s per video on CPU, so a system smoke test is not a CPU test.

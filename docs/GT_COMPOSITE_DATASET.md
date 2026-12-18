# GT composite dataset (`gt_composite_v1`)

An independent, audited dataset for testing the **whole system** under several
degradations at once, where the clean frame is the ground truth. It builds no
new model and touches no existing data: the `video8` Identifier protocol, its
manifests and every historical experiment snapshot are read-only inputs to
nothing here.

```
scripts/data/prepare_gt_composite_dataset.py   CLI: plan, generate, verify
src/baseline/benchmark/gt_dataset.py       planning, synthesis, audit, provenance
tests/test_gt_composite_dataset.py         CPU acceptance (40 tests)
```

Reused, not re-implemented:

| concern | module |
|---|---|
| degradation synthesis | `baseline.data.degradations.synthesize_video` / `synthesize` |
| combination identity and folding | `baseline.data.unseen_combinations.all_combinations` / `fold_combinations` |
| source discovery and content hashing | `baseline.data.identifier.discover_sources` / `source_digest` |
| lossless frame IO | `baseline.media.write_frames` / `read_media` |
| PSNR/SSIM | `baseline.iqa.IQAMetrics` |

## What v1 covers, and what it deliberately does not

Allowed (same resolution, same frame rate):

```
noise   compression   blur   dark   rain   haze
```

Excluded, with the reason recorded in `protocol.json`:

| operation | why not v1 |
|---|---|
| `low resolution` | super-resolution changes the spatial size; a same-resolution output would be a resize, so PSNR would absorb resize error rather than restoration quality |
| `low frame rate` | frame interpolation changes the timeline; the restored clip would need retiming and the metric would absorb interpolation error |

Both need their own protocol with its own alignment contract and metric. Putting
them in v1 would silently change what a PSNR delta means. Every case is
frame-count and FPS aligned with its GT, and the generator refuses any recipe
that changes either.

## The order of operations

The whole point of the pipeline is that **the split is fixed before any frame
exists**:

1. discover sources, hash their full content (`source_sha256`);
2. collapse identical content into one group, whatever the file names;
3. split *sources* by group — `train`, `val`, `test`, `unused` — from the seed;
4. fold the *combination pool* into seen/unseen from the same seed;
5. plan every case (cell, source, combination, order, seed, parameters);
6. synthesize into a private staging directory and re-decode it;
7. write the manifest, protocol, provenance and the audit report.

Steps 3 and 4 are recorded in `source_split.json` and `combination_split.json`,
and the audit **recomputes both from the seed** rather than trusting them. A
dataset generated first and assigned combinations afterwards cannot pass, because
the stored fold would not reproduce.

## Cells

| cell | sources | combinations |
|---|---|---|
| `train` | train sources | seen, single + `combo_sizes` |
| `val` | val sources | seen, single + `combo_sizes` |
| `test_seen_combo` | test sources | seen, single + `combo_sizes` |
| `test_unseen_combo` | **the same** test sources | unseen only |

The two test cells must draw the same source pool: that is what makes the
seen-vs-unseen comparison about the combination axis rather than about a
different set of videos. `--splits` refuses unequal `test_seen_combo` and
`test_unseen_combo` counts.

Singles are **controls**, not part of the held-out pool: the combination pool
only holds sizes ≥ 2, so a single degradation is present in every cell and is
never reported as combination leakage.

### `combo_set` vs `combo_sequence`

Every case records both:

* `combo_set` — the unordered set, e.g. `["blur", "noise"]`;
* `combo_sequence` — the order actually applied, e.g. `["noise", "blur"]`.

`--combo-identity set` (default) holds out whole sets, so *every* order of an
unseen set is unseen. `--combo-identity sequence` holds out individual orders,
so a set may appear in training in one order and in the test cell in another —
set-level isolation is then violated by construction.

The audit treats the **declared held-out axis as a hard failure** and the other
axis as a warning. With `set`, a passing dataset means "this combination was
never seen"; with `sequence` it means only "this order was never seen".

## Storage

* PNG frame sequences, lossless, both `gt/` and `input/` — **JPEG is forbidden**
  and the audit fails if the protocol ever permits it;
* GT is the clean source frames, never routed through a codec: H.264 is an
  *intermediate* of the `compression` operation only, and every stored frame is
  lossless;
* the only allowed change to GT is trimming at most one row/column so H.264's
  yuv420p accepts the clip; the alignment is recorded per case and re-derived by
  the audit;
* each case is written to a staging directory and atomically renamed, so an
  interrupted run never leaves a half-written case that looks complete;
* per-case `metadata.json` records the source hash, operations, parameters, seed,
  decode information and the content hashes of both frame directories.

## Manifest fields

One JSON object per line in `manifest.jsonl`:

```
case_id            source_id            source_path            source_sha256
gt_path            degraded_path        split                  frame_count
fps                height               width                  operations
combo_set          combo_sequence       combo_seen             severity
seed               retained_indices     protocol_version       has_gt
parameters         control              gt_sha256              input_sha256
input_quality
```

`parameters` is per operation: `{"parameter": "noise_sigma", "value": 15,
"severity": "medium"}`. Values come straight from
`baseline.data.degradations.PARAMETERS` for the declared severity; nothing is
re-scaled here.

`input_quality` is the **input-versus-GT** PSNR/SSIM computed before any
restoration. It is never an output score, and its key names say so. A case whose
input PSNR is ≥ 40 dB is reported as a weak-degradation warning: the degraded
input is nearly identical to GT and the test would have nothing to restore.
pyiqa clamps PSNR at 80 dB, so a near-exact copy is flagged `ceiling_reached`
instead of being read as a real 80 dB measurement.

## Data isolation

Two independent audits run on every dataset:

* **by `source_id`** — one id may not appear in both a training cell and a test
  cell;
* **by `source_sha256`** — identical content under a different filename is still
  a leak. Sources are grouped by content *before* the split, so a renamed copy
  cannot end up on both sides in the first place, and the audit catches a
  hand-edited manifest that claims otherwise anyway.

Combination isolation is separate: the unseen cell may not share a combination
with `train`/`val` on the held-out axis, and no combination may appear in both
test cells. `test_seen_combo` sharing combinations with `train` is expected and
counted, not reported as leakage.

Tampering is a hard failure, never a warning: a row whose `combo_seen` disagrees
with the recomputed fold, a `combination_split.json` whose lists do not
reproduce from its seed, a protocol that admits an excluded operation, or a
source whose content no longer hashes to the recorded digest all fail the audit.

## Artifacts

```
protocol.json          what the dataset is: operations, sizes, severities, storage rules
provenance.json        hashes of protocol/manifest, code modules, library versions
manifest.jsonl         one row per case (see above)
source_split.json      source -> cell map, plus the seed that reproduces it
combination_split.json seen/unseen combination lists, plus the seed that reproduces them
audit.json             the latest audit report
cases/<case_id>/       gt/  input/  metadata.json
```

## Commands

```bash
PY=/data1/rrj/conda_envs/agentic_video/bin/python

# 1. Planning fixture: how many cases each cell would get, writes nothing.
$PY -B scripts/data/prepare_gt_composite_dataset.py \
  --sources data/DAVIS/DAVIS-GT --output data/benchmark/gt-composite-v1 \
  --splits train=16,val=4,test_seen_combo=4,test_unseen_combo=4 \
  --frames 16 --fps 24 --combo-sizes 2 3 --severity medium --seed 20261031 \
  --dry-run

# 2. Fix the split and the case plan without generating frames (reviewable).
$PY -B scripts/data/prepare_gt_composite_dataset.py \
  --sources data/DAVIS/DAVIS-GT --output data/benchmark/gt-composite-v1 \
  --splits train=16,val=4,test_seen_combo=4,test_unseen_combo=4 \
  --frames 16 --fps 24 --combo-sizes 2 3 --severity medium --seed 20261031 \
  --plan-only

# 3. Generate, re-decode every case as it is written, and audit.
$PY -B scripts/data/prepare_gt_composite_dataset.py \
  --sources data/DAVIS/DAVIS-GT --output data/benchmark/gt-composite-v1 \
  --splits train=16,val=4,test_seen_combo=4,test_unseen_combo=4 \
  --frames 16 --fps 24 --combo-sizes 2 3 --severity medium --seed 20261031

# 4. Full verification: recompute splits, rehash sources, re-decode GT against
#    the clean source and compare pixels.
$PY -B scripts/data/prepare_gt_composite_dataset.py --output data/benchmark/gt-composite-v1 --verify

# 5. Resume after an interruption; complete cases are skipped, drifted ones refused.
$PY -B scripts/data/prepare_gt_composite_dataset.py \
  --sources data/DAVIS/DAVIS-GT --output data/benchmark/gt-composite-v1 \
  --splits train=16,val=4,test_seen_combo=4,test_unseen_combo=4 \
  --frames 16 --fps 24 --combo-sizes 2 3 --severity medium --seed 20261031 --resume
```

Exit status: `0` when the audit has no errors, `2` otherwise (warnings do not
fail a run).

Options: `--manifest` (explicit source list instead of a directory), `--limit`
(case cap, planning fixtures), `--source-limit` (N sources, truncated before the
split), `--combo-identity {set,sequence}`, `--combos-per-size`,
`--unseen-fraction`, `--device`, `--quiet`.

## Resume

A case is skipped only when its directory, `metadata.json` **and** both content
hashes are intact and agree with the plan. A directory that exists but has
drifted metadata, a missing frame directory or a changed hash is refused, not
overwritten: overwriting would silently mix two datasets in one tree.

The split files are reused on resume. Re-deriving the split from a smaller or
larger source list would move sources between cells and collide with existing
cases, so a resume that would change the source split counts, the combination
fold, the identity or the unseen fraction is refused outright.

## Tests

`tests/test_gt_composite_dataset.py` builds a tiny synthetic corpus and checks,
without a GPU or any model weights:

* byte-identical reproduction with a fixed seed, and different pixels/order for
  a different seed;
* GT pixels equal the clean source, and GT/degraded agree in count, shape and FPS;
* parameters match the severity table;
* source leakage by id, by content hash (renamed copy), and combination leakage
  across the seen/unseen boundary are all detected;
* manifest, combination-split and protocol tampering fail the audit;
* a missing stored frame and a corrupted source are rejected;
* resume neither regenerates nor double-counts, and refuses a drifted case;
* `input_quality` equals the input-vs-GT PSNR, not an output score;
* single/double/triple counts are balanced per source and across cells.

```bash
$PY -m pytest tests/test_gt_composite_dataset.py -q
```

## Relationship to the standard test suite

This dataset is the intended input for the **system** test in
`docs/STANDARD_TESTING.md`. It is independent of the `video8` Identifier data and
of the `unseen_combo_v1` dataset; it reuses only the definitions of the
degradations and of combination identity, so the two protocols cannot drift
apart on what "the same combination" means.

Generation is CPU-only. Running the system evaluation on the generated dataset
is a separate, GPU-bound step and must follow the project's resource rules:
confirm the card is idle, keep a long run above half the card's memory and above
25% utilisation in a 5-minute window.

### Choosing which cases a partial run uses

`--max-cases` truncates the case list, and this dataset's manifest lists every
single-degradation case first. A small subset therefore contains **only
singles** — the cases least likely to trigger a restoration tool, because an
Identifier that reads them as `low` never builds an agenda. `dataset.case_order`
decides what a truncation keeps:

| `case_order` | order | first 12 of 80 |
|---|---|---|
| `manifest` (default) | the dataset's own order | twelve singles |
| `composites_first` | most operations first, then `case_id` | twelve 3-op cases |
| `stratified` | rotate 3-op → 2-op → 1-op → repeat | four of each |

Ordering happens **before** truncation, the choice is recorded in
`protocol.json` as `case_order` and `operations_per_case`, and it is part of the
dataset cache key — so two orders can never silently share a run directory.
A full run (`--formal`) is unaffected.

```bash
# informative partial run: 12 cases, all three strata represented
$PY -B scripts/run/run_standard_tests.py system --max-cases 12 --case-order stratified \
  --output experiments/benchmark/system/partial12-gtc
```

### Unattended launching

`scripts/gpu/wait_for_gpu_and_run_standard_system.py` runs `preflight` first, waits
for a card with **zero compute processes** (two consecutive confirmations plus a
re-check immediately before launch), pins it with `CUDA_VISIBLE_DEVICES`, and
records every poll in `gpu_samples.jsonl`. It exits `3` on a resource blockage or
a failed preflight — never as a successful run.

```bash
$PY -B scripts/gpu/wait_for_gpu_and_run_standard_system.py --formal \
  --output experiments/benchmark/system/gt-composite-v1
```

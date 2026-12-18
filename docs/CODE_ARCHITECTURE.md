# Video baseline architecture

```text
src/baseline/
├── agents/          # Inference agents and shared model definitions/loaders
├── orchestrator/    # Runtime scheduling, candidate selection, rollback, experience
├── tools/           # Runtime restoration adapters and isolated workers
├── training/
│   ├── assessor.py  # MOS training, validation, checkpoint export and resume
│   ├── identifier.py # Qwen LoRA SFT, validation, checkpoint export and resume
│   └── budget.py    # Read-only audit of actual vs paper training budget
├── data/
│   ├── assessor.py  # KoNViD labels, validation and manifests
│   ├── identifier.py # Source-isolated instruction datasets and manifests
│   ├── degradations.py # Reproducible synthetic degradation generation
│   ├── unseen_combinations.py # Held-out degradation-combination protocol (4 cells)
│   ├── unseen_audit.py # Source/content/combination isolation audit for that protocol
│   ├── restoration_candidates.py # Restoration proxy dataset: grouped split, label kinds
│   └── audit.py     # Identifier data audit
├── experience.py    # video_experience_v1 records: failure taxonomy, single path vs exploration
├── experience_audit.py # Library audit, evaluation freeze, frozen-library pinning
├── experience_distill.py # Versioned distillation request/response with an offline stand-in
├── config.py        # Shared configuration
├── media.py         # Shared lossless media interface
├── video_io.py      # Shared video IO
├── iqa.py           # Shared quality metric helpers
├── evaluation.py    # Runtime output/GT metrics
├── experiments.py   # Batch inference and ablations
├── reproduction.py  # Snapshot freeze/verify
├── audit.py         # Runtime evidence audit
└── gpu_wait.py      # Inference launch and resource monitoring
```

Router default: the standard system suite asks the real Router (`system.router` is
an online type; the pipeline config's `selected_llm_backend` picks the registry entry
and therefore the endpoint/key). `offline` remains available and is what the ablation
runner forces for controlled comparisons; an online run and an offline run are different
protocols and must not be pooled.

Runtime: `scripts/run/run_baseline.py` → `orchestrator.factory.build_loop` → agents and tools.
`orchestrator.type` defaults to `baseline` (`ThreeAgentLoop`). This setting selects the
orchestrator independently of experiment variants such as `reflection` or `full`.
A new orchestrator can be registered in the factory and use the existing CLI and
benchmark. Its `run(video_path, output_dir)` returns the video path, sets
`last_summary`, and writes the existing summary and requested lossless frames.
`close()` releases its resources.

`orchestrator.type: local_restoration` (`orchestrator/local_restoration/`) runs the
same loop on shot-local windows: a window reads `core + halo_frames` on each side and
owns only its core, so every frame is submitted exactly once and the stitched clip
keeps the input's frame count, shape and FPS. A tool that retimes a window is refused
rather than stitched. The package is imported only when it is the selected type, and
its settings are validated before any agent or tool is constructed. `planning_scope`
selects where the plan comes from: `local` lets each window diagnose and plan on its
core, `global` calls `plan_shot()` once on the whole shot and passes that plan to every
window (`summary.shot_plan`, `windows[*].plan_source == "shared"`). A third scope,
`state_change`, diagnoses every window but asks the Router only when the routed task
set changed or a task's severity rose by `state_change.severity_delta` levels (default
2) against the plan of the last successfully scheduled window of the same shot
(`severity_direction: up` counts only a rise, the default; `both` also re-plans when
the margin collapses); a
clean window returns an empty plan, makes no Router call, and clears that reference so
the next active window re-plans. Reused plans are validated against the current task
set, only Router-produced plans become the reference, and `windows[*].plan_decision`
records the action, reason, reference window, level delta and structured per-task
evidence (current/reference levels, signed deltas, added/removed tasks, window/shot and
the half-open core range). `state_change.router_context: true` (default false) also
passes that evidence to the Router's initial `schedule` call as `plan_state`, and only
for that call: the executor clears it immediately afterwards, stable/clean windows make
no Router call, and when the option is off the payload has no `plan_state` key at all,
so an offline or non-state_change run serialises exactly the previous prompt.
`severity_reachability()` checks the configured threshold against the resolved level
vocabulary and trigger: a four-level list with `trigger_level: medium` spans only one
level, so `severity_delta: 2` can never fire on a severity change there (use `1`, or
`trigger_level: low`). The resolved check is recorded as `summary.severity_reachability`.
A clean window also reports which tasks it dropped before clearing its reference, and an
uncomparable severity keeps both sides plus the error. Windows are cut
per shot: `restore_frames(..., shot_boundaries=[...])` (CLI: `--shot-boundaries`)
takes the first frame index of each shot after the first, a core never straddles a
cut and a halo is clipped at the cut, and `summary.shots` plus `windows[*].shot`
record the mapping. With `shot_detection.enabled`, the orchestrator can infer hard
cuts and record their scores. Explicit boundaries take precedence, including an
empty list. When neither is supplied, the clip is treated as a single shot.

`adaptive_segmentation.enabled` adds an Identifier pass over short observations
within each shot. Consecutive observations confirm a change in routed tasks or
severity. The severity release threshold keeps a candidate active while evidence
remains above it. With screening enabled, exposure and high-frequency changes
select extra observations between periodic Identifier checks. Boundary refinement
uses bounded Identifier probes around a confirmed boundary. The execution grid
restarts at the resulting segment boundary and each tool still reads the core
plus its shot-local halo. The summary includes observations, refinement probes
and confirmed boundaries.

`max_tool_calls` is one allowance for the whole shot set, deducted immediately before
each actual `tool.run`; a failed attempt still spends, while a cached failure, a
round with no candidate, or an empty plan never reaches a tool and spends nothing.
Running out is reported as `budget_exhausted` (trial status and transition), is not
cached, and leaves the task pending with the frames already accepted, so the run's
status is `incomplete`. Each run starts from a fresh allowance. `summary.cost` reports
attempted tool/identifier/assessor/router calls; the benchmark's own `tool_calls`
excludes failed invocations, so equal-budget comparisons read this field.

`scripts/run/make_local_restoration_ablations.py` writes the A-E YAMLs: whole clip, the
shared plan, independent windows, coordinated windows, and C's windows with the
state-change plan rule (C is E's control -- same windows, halo and allowance -- so
C->E isolates "reuse the plan until the content changes"). All of them use the base
asset paths, including when the generated YAMLs are in a different directory.
`coordination.enabled: true` probes same-shot temporal boundaries using normalized
low-resolution local RGB and edge features over a four-frame band. It reruns the
union of adjacent cores from the original input under the shared tool budget. The
candidate commits only with matching frame geometry, an improved target seam, no
increase in above-threshold risk at affected neighboring boundaries, and quality
within the configured tolerance on both cores. A rejected attempt leaves the current
stitch in place. Attempts blocked by budget are marked pending. Boundary records
include the final score after accepted repairs. `motion_compensation` optionally
compares input and output on the same flow-aligned pixels and records luminance,
chroma, texture and motion components. Unreliable input alignment uses the RGB
and edge probe. `repair_band_frames` adds a narrow repair candidate. Eligible
candidates are ranked using seam improvement, quality change and tool-call cost.
Replacement edges and affected neighboring seams are checked before commit.
The repair pass can follow either `local` or `state_change` planning, and uses the
recorded first-pass plans. Coordination requires an Assessor backend that
implements video MOS `assess` and returns `quality_0_100`.

Use `scripts/run/run_baseline.py --orchestrator-config configs/local_restoration_adaptive.yaml`
with the base inference configuration and input/output options to select these
features. For an isolated segmentation comparison, the ablation script's
`--adaptive-settings` reads the segmentation block and creates F from E. Its
regional metrics use the executed core boundaries, scoring each paired output at
the candidate's boundary coordinates.

`ThreeAgentLoop.restore_frames(frames, fps, work=None, initial_plan=None,
core_range=None, budget=None, plan_decider=None)` runs the same restoration loop on decoded BGR frames and returns
frames, output FPS, and a summary. It does not encode a video or write a summary file.
Pass a dedicated `work` directory if `save_intermediates` is enabled and snapshots are
needed. `core_range=(start, end)` marks the frames the call owns inside `frames`: tools
receive the whole input, while diagnosis, candidate scoring, verification and the
rollback comparison read only the owned range. `initial_plan` skips this call's
diagnosis and planning and executes the given plan instead. An empty shared plan
keeps the input frames. `plan_shot(frames, fps)` produces that plan for a whole
shot without running any tool. `plan_decider` is called after the core diagnosis with
`{agenda, severities, levels}`: returning `None` lets the Router schedule, returning a
list reuses it for this window (validated against the window's legal tasks,
`plan_source == "state_change"`), and returning an empty list means this window has
no work -- no Router call and no tool.

Windowed summaries record whether any window planned a task and count calls at
the tool invocation, including calls that raise and excluding cached failures.
Trial artifacts are relative to the clip summary. The offline tool oracle
compares each window's core with the corresponding frames of the input, GT,
and round snapshot.

Training: scripts/train/train_assessor.py or train_identifier.py → baseline.training → shared model definitions and baseline.data. Inference does not import training loops. Model definitions stay in agents because both training and inference use them. Data preparation is separate because experiments also consume synthetic test data.

CLI script names, YAML configuration, checkpoint layout and resume arguments are unchanged. The two legacy agents/*_training.py aliases have been removed. Training imports must use baseline.training.assessor or baseline.training.identifier. Four old data module paths remain thin aliases; new code uses baseline.data.

Experience has two separate paths. `orchestrator/experience.ExperienceStore` reads video
libraries (`baseline.experience`, `video_experience_v1`) by default; the legacy image-domain
statistics in `src/memory/schedule_experience.json` load only with `use_image_history=True`
and are reported as `domain="image"`. `orchestrator/experience.build_experience` is the old
image distiller and stays only for that historical path.

src/memory experience JSON, llm CustomAPI/BaseLLM and utils encoding/logging remain active dependencies. Legacy image workflow lives in archive/agenticir-image-20261031; its historical sources and prior experiment snapshots are not migrated. Create a new source snapshot for new formal runs.

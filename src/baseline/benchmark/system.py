"""Whole-system test: degrade independent clean GT, run the real agent loop, compare.

Chain exercised per case::

    clean GT frames
      -> fixed-parameter synthetic degradation (spatial, same size/FPS)
      -> the project's real pipeline (Identifier + Router + Tools + Assessor)
      -> lossless final output
      -> PSNR/SSIM/LPIPS against GT

The restoration loop is not reimplemented: each case runs
``scripts/run/run_baseline.py`` with the exported agent configs, exactly as
``baseline.experiments.run_experiments`` does. Metric computation delegates to
``baseline.experiments.score_media`` -> ``baseline.evaluation.evaluate_frames``.

Protocol rules enforced here (not left to the report):

* v1 covers same-resolution, same-FPS restoration. A case whose output changes
  the frame count, resolution or FPS is recorded as ``protocol_violation``; it is
  never silently resized/aligned and counted as a normal success.
* The main statistics include every case with a valid final output, including
  ``incomplete`` pipelines and rollbacks. ``complete``-only numbers are a
  separate, supplementary view with their own denominator.
* Input, output and delta means use the same paired case subset.
* Exact reconstruction gives PSNR +inf; ``evaluate_frames`` represents this as
  ``None`` plus ``psnr_infinite``/``perfect`` status. It is counted and reported,
  never clipped to a fixed ceiling and never dropped as missing.
* Execution errors are counted separately; they never fabricate an output
  quality or contribute a zero.
* The pipeline never receives GT, PSNR or any test metric; the only inputs are
  the degraded video and the agent configuration.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time


from baseline.benchmark.protocol import (
    ProtocolError, RunDirectory, build_protocol, file_sha256, text_sha256,
    write_json,
)

# v1 recipes are spatial and fixed-size. ``low resolution`` (super-resolution)
# and ``low frame rate`` (interpolation) change size/time axes and need their
# own protocol, so they are rejected here rather than silently resized.
SAME_GEOMETRY_OPERATIONS = {"noise", "blur", "compression", "rain", "haze", "dark"}
CLASS_OF_RECIPE = {"clean": "clean"}


def _geometry(operations):
    if not operations:
        return "clean"
    return "single" if len(operations) == 1 else "mixed"


def order_cases(cases, order):
    """Deterministic case order; a truncated subset must not be luck-of-the-draw.

    ``manifest`` keeps the dataset's own order, which happens to list every
    single before any composite: a small ``--max-cases`` subset is then all
    singles, the cases least likely to trigger a restoration tool.

    ``composites_first`` sorts by descending operation count, then ``case_id``:
    the subset is the hardest cases, but loses the single/composite contrast.

    ``stratified`` rotates one case at a time across operation-count strata
    (most operations first), so any prefix keeps every stratum represented —
    a partial run can still separate single, 2-op and 3-op behaviour. This is
    the useful default for a partial run.
    """
    key = lambda case: -len(case.get("combo_set") or case.get("operations") or [])
    if order in (None, "", "manifest"):
        return list(cases)
    if order == "composites_first":
        return sorted(cases, key=lambda case: (key(case), case["id"]))
    if order != "stratified":
        raise ProtocolError(f"Unknown case order: {order!r}")
    strata = {}
    for case in sorted(cases, key=lambda case: case["id"]):
        strata.setdefault(len(case.get("combo_set") or case.get("operations") or []),
                          []).append(case)
    ordered = []
    for _, members in sorted(strata.items(), reverse=True):
        ordered.append(list(members))
    rotated, depth = [], 0
    while len(rotated) < len(cases):
        for stratum in ordered:
            if depth < len(stratum):
                rotated.append(stratum[depth])
        depth += 1
    return rotated


def _aligned_frames(frames, *, multiple=8):
    """Crop to even multiples of 8 so H.264 and frame tools accept the clip."""
    height, width = frames[0].shape[:2]
    height, width = height // multiple * multiple, width // multiple * multiple
    if min(height, width) < multiple:
        raise ProtocolError("Source clip is too small")
    cropped = [frame[:height, :width].copy() for frame in frames]
    if cropped[0].shape[:2] != (height, width):
        raise ProtocolError("Crop failed")
    return cropped


def build_cases(config, output_root):
    """Materialize degraded inputs and GT once; deterministic per case seed.

    Two sources of cases, never mixed in one run:

    ``dataset.manifest``  an audited ``gt_composite_v1`` dataset. Its GT and
                          degraded frames are used in place; the dataset is
                          re-audited here (splits recomputed, hashes checked)
                          instead of trusting its manifest.
    ``dataset.gt_sources`` clean clips that this function degrades itself.
    """
    dataset = config["dataset"]
    provided = [key for key in ("manifest", "geometry_manifest", "gt_sources")
                if dataset.get(key)]
    if len(provided) > 1:
        raise ProtocolError(f"dataset gives conflicting sources {provided}; "
                            "choose exactly one")
    if not provided:
        raise ProtocolError("dataset needs one of manifest, geometry_manifest "
                            "or gt_sources")
    if dataset.get("manifest"):
        return cases_from_gt_manifest(config)
    if dataset.get("geometry_manifest"):
        return cases_from_geometry_manifest(config)

    from baseline.data.degradations import synthesize_video
    from baseline.media import read_media, write_frames

    gt_sources = dataset.get("gt_sources")
    if not gt_sources:
        raise ProtocolError("dataset needs either 'manifest' or 'gt_sources'")
    if isinstance(gt_sources, (str, Path)):
        # A plain string would be iterated character by character, silently
        # turning every letter into a source path; refuse it explicitly.
        raise ProtocolError("dataset.gt_sources must be a list of paths, got a "
                            f"single value {gt_sources!r}")
    # Each entry may be a directory or a glob. A glob has to be expanded
    # before resolve(): Path("a/*").resolve() keeps the literal "*" and then
    # reads nothing, which is exactly how an "only 1 source" failure appears.
    expanded, literal = [], []
    for pattern in gt_sources:
        text_pattern = Path(pattern).expanduser()
        matches = sorted(text_pattern.parent.glob(text_pattern.name))
        if matches:
            expanded.extend(matches)
        else:
            literal.append(text_pattern)
    if literal:
        raise ProtocolError(f"gt_sources matched nothing: {[str(p) for p in literal]}")
    sources = sorted({path.resolve() for path in expanded})
    if dataset.get("source_limit"):
        sources = sources[:dataset["source_limit"]]
    if len(sources) < int(dataset.get("min_sources", 1)):
        raise ProtocolError(f"Need at least {dataset['min_sources']} sources")
    window = int(dataset.get("frames", 16))
    severities = dataset.get("severities", ["medium"])
    recipes = dataset["recipes"]          # [{"name", "operations", "severity"?}]
    seed_base = int(dataset.get("seed", 0))
    case_rows = []
    for source_index, source in enumerate(sources):
        frames, fps = read_media(source, fps=dataset.get("fps", 24.0))
        if len(frames) < window:
            raise ProtocolError(f"Source too short for {window} frames: {source}")
        frames = _aligned_frames(frames[:window])
        source_key = f"{source.name}-{text_sha256(str(source))[:12]}"
        for recipe in recipes:
            operations = list(recipe.get("operations") or [])
            if not set(operations) <= SAME_GEOMETRY_OPERATIONS:
                raise ProtocolError(f"Recipe {recipe.get('name')} is outside the v1 "
                                    f"same-geometry protocol: {operations}")
            levels = operations if operations else ["clean"]
            for severity in (recipe.get("severities") or (severities if operations else ["clean"])):
                case_id = f"{source.name}-{recipe['name']}-{severity}".replace(" ", "_")
                case_dir = output_root / case_id
                if case_dir.exists():
                    raise ProtocolError(f"Case directory already exists: {case_dir}")
                seed = int.from_bytes(hashlib.sha256(
                    f"{seed_base}:{source_key}:{recipe['name']}:{severity}".encode()).digest()[:4], "big")
                if operations:
                    degraded, case_fps, timing = synthesize_video(frames, fps, operations, severity, seed)
                else:
                    degraded, case_fps, timing = [f.copy() for f in frames], fps, {
                        "retained_indices": list(range(len(frames))), "operations": []}
                if case_fps != fps or len(degraded) != len(frames):
                    # Same-geometry recipe must not alter the time axis.
                    raise ProtocolError(f"Recipe {recipe['name']} changed FPS/frame count; "
                                        "give it a separate protocol")
                write_frames(case_dir / "gt", frames, fps)
                write_frames(case_dir / "input", degraded, case_fps)
                case_rows.append({
                    "id": case_id, "case": case_id,
                    "input": str(case_dir / "input"), "gt": str(case_dir / "gt"),
                    "source_key": source_key, "source": str(source),
                    "recipe": recipe["name"], "operations": operations,
                    "severity": severity, "geometry": _geometry(operations),
                    "seed": seed, "fps": fps, "frame_count": len(frames),
                    "shape": list(frames[0].shape), "degradation_timing": timing,
                })
    return case_rows


def cases_from_gt_manifest(config):
    """Cases from an audited ``gt_composite_v1`` dataset, used in place.

    The dataset is re-audited before any case is selected: the source and
    combination splits are recomputed from their seeds, every row is checked
    against them, and the source content is re-hashed. A dataset that does not
    reproduce is refused rather than turned into cases, because the only thing
    that makes its test cells meaningful is that audit.

    Which cells are used is explicit, because the cell names mean different
    things in different uses of this dataset:

    * no checkpoint here was trained on ``gt_composite_v1`` — the system is a
      pretrained pipeline — so every cell is an evaluation cell for the system,
      and the default is all four;
    * the combination axis is what the dataset is built to isolate: ``train``,
      ``val`` and ``test_seen_combo`` hold seen combinations, ``test_unseen_combo``
      holds unseen ones. Both sides are reported separately (``cell`` and
      ``combo_seen`` subgroups), so a seen/unseen difference is read from the
      report, not inferred from a cell name;
    * a caller that genuinely wants only the held-out source pool sets
      ``dataset.cells: [test_seen_combo, test_unseen_combo]``.
    """
    from baseline.benchmark import gt_dataset as dataset_module
    from baseline.batch_case import validated_shot_boundaries

    dataset = config["dataset"]
    root = Path(dataset["manifest"]).expanduser().resolve().parent
    report = dataset_module.audit_dataset(root, verify_pixels=False,
                                          verify_sources=bool(dataset.get("verify_sources", True)))
    if not report["ready"]:
        raise ProtocolError(
            f"gt_composite dataset failed its audit: {report['errors'][:5]}")
    rows = dataset_module.load_manifest(Path(dataset["manifest"]))
    cells = tuple(dataset.get("cells") or dataset_module.CELLS)
    unknown = sorted(set(cells) - set(dataset_module.CELLS))
    if unknown:
        raise ProtocolError(f"Unknown dataset cells: {unknown}")
    rows = [row for row in rows if row["split"] in cells]
    if dataset.get("case_limit"):
        # ``case_limit`` truncates the *ordered* list; ordering first keeps a
        # limited run reproducible and, for composites_first, informative.
        ordered = order_cases(rows, dataset.get("case_order") or "manifest")
        rows = ordered[:int(dataset["case_limit"])]
    window = dataset.get("frames")
    if window is not None and any(row["frame_count"] != int(window) for row in rows):
        raise ProtocolError("dataset.frames disagrees with the dataset manifest")

    cases = []
    for row in rows:
        operations = list(row["operations"])
        if not set(operations) <= SAME_GEOMETRY_OPERATIONS:
            raise ProtocolError(f"{row['case_id']}: operation outside the same-geometry protocol")
        cases.append({
            "id": row["case_id"], "case": row["case_id"],
            "input": str(root / row["degraded_path"]),
            "gt": str(root / row["gt_path"]),
            "source_key": f"sha256:{row['source_sha256']}",
            "source": row["source_path"],
            "source_id": row["source_id"],
            "recipe": "+".join(sorted(row["combo_set"])) or "clean",
            "operations": operations,
            "combo_set": list(row["combo_set"]),
            "combo_sequence": list(row["combo_sequence"]),
            "combo_seen": bool(row["combo_seen"]),
            "cell": row["split"],
            "control": bool(row.get("control")),
            "severity": row["severity"],
            "geometry": _geometry(operations),
            "seed": row["seed"],
            "fps": row["fps"],
            "frame_count": row["frame_count"],
            "shape": [row["height"], row["width"], 3],
            "gt_sha256": row["gt_sha256"],
            "input_sha256": row["input_sha256"],
            "input_quality": row.get("input_quality"),
            "degradation_timing": None,
        })
        if "shot_boundaries" in row:
            cases[-1]["shot_boundaries"] = validated_shot_boundaries(
                row["shot_boundaries"], row["frame_count"])
    if not cases:
        raise ProtocolError(f"No cases in cells {cells}")
    for case in cases:
        for key in ("input", "gt"):
            if not Path(case[key]).is_dir():
                raise ProtocolError(f"{case['id']}: prepared {key} data missing: {case[key]}")
    return cases


def cases_from_geometry_manifest(config):
    """Cases from an audited ``gt_geometry_v1`` dataset (SR or VFI).

    These are not composite cases and must not be scored as if they were: the
    input differs from GT on exactly one axis, so it is aligned explicitly by
    ``geometry_scoring`` before any delta is computed, while the pipeline output
    is still scored strictly against GT. The case record carries the geometry
    so ``evaluate_case`` routes the pair to that scorer instead of the
    same-geometry one.
    """
    from baseline.benchmark import geometry_protocols as geometry

    dataset = config["dataset"]
    manifest_path = Path(dataset["geometry_manifest"]).expanduser().resolve()
    root = manifest_path.parent
    report = geometry.audit_dataset(root)
    if not report["ready"]:
        raise ProtocolError(
            f"gt_geometry dataset failed its audit: {report['errors'][:5]}")
    rows = geometry.load_manifest(root)
    kinds = tuple(dataset.get("kinds") or ("sr", "vfi"))
    unknown = sorted(set(kinds) - set(geometry.PROTOCOLS))
    if unknown:
        raise ProtocolError(f"Unknown geometry kinds: {unknown}")
    rows = [row for row in rows if row["kind"] in kinds]
    if dataset.get("case_limit"):
        rows = rows[:int(dataset["case_limit"])]
    cases = []
    for row in rows:
        cases.append({
            "id": row["case_id"], "case": row["case_id"],
            "input": row["degraded_path"], "gt": row["gt_path"],
            "source_key": f"source:{row['source_id']}",
            "source": row["source_path"], "source_id": row["source_id"],
            "recipe": row["kind"], "operations": list(row["operations"]),
            "severity": row["severity"],
            "geometry": row["geometry"],
            # The only field the scorer needs to reconstruct the input axis.
            "geometry_spec": {"kind": row["kind"],
                              "retained_indices": row.get("retained_indices")},
            # Per-case, not per-run: one dataset may mix SR and VFI.
            "same_resolution": row["kind"] != "sr",
            "same_fps": row["kind"] != "vfi",
            "seed": row["seed"], "fps": row["fps"],
            "frame_count": row["frame_count"], "shape": row["shape"],
            "input_frame_count": row["input_frame_count"],
            "input_shape": row["input_shape"], "input_fps": row["input_fps"],
            "degradation_timing": None,
        })
    if not cases:
        raise ProtocolError("No geometry cases selected")
    for case in cases:
        for key in ("input", "gt"):
            if not Path(case[key]).is_dir():
                raise ProtocolError(
                    f"{case['id']}: prepared {key} data missing: {case[key]}")
    return cases


def _sha_of_case(row):
    identity = {key: row[key] for key in
                ("source", "recipe", "severity", "seed", "frame_count", "shape")}
    # A dataset case also has a concrete application order; two cases that differ
    # only in order are different inputs, so a resume must not treat them as one.
    if row.get("combo_sequence"):
        identity["combo_sequence"] = row["combo_sequence"]
    if row.get("geometry_spec"):
        identity["geometry_spec"] = row["geometry_spec"]
    if "shot_boundaries" in row:
        identity["shot_boundaries"] = row["shot_boundaries"]
    return text_sha256(json.dumps(identity, sort_keys=True))


def verify_alignment(output_path, gt_path):
    """Strict spatial/temporal alignment; a mismatch is a protocol violation."""
    from baseline.media import read_media
    output, output_fps = read_media(output_path)
    reference, reference_fps = read_media(gt_path)
    problems = []
    if len(output) != len(reference):
        problems.append(f"frame_count {len(output)} != {len(reference)}")
    if output[0].shape != reference[0].shape:
        problems.append(f"shape {list(output[0].shape)} != {list(reference[0].shape)}")
    if not math.isclose(output_fps, reference_fps, rel_tol=1e-5, abs_tol=.01):
        problems.append(f"fps {output_fps} != {reference_fps}")
    return {"ok": not problems, "problems": problems,
            "frame_count": len(output), "reference_frame_count": len(reference),
            "shape": list(output[0].shape), "reference_shape": list(reference[0].shape),
            "fps": output_fps, "reference_fps": reference_fps}


def _classify_failure(returncode, log_text, timed_out):
    if timed_out:
        return "timeout"
    if "CUDA out of memory" in log_text or "OutOfMemoryError" in log_text:
        return "oom"
    return f"exit_{returncode}"


def run_pipeline(input_path, output_dir, cfg_path, timeout, *, log, shot_args=()):
    """Run one case in its own process group; bound wall time and clean up.

    ``input_path`` is the prepared case data (read-only, possibly inside the
    dataset directory); ``output_dir`` is inside the run directory. They are
    passed separately because a case's prepared frames are not under its work
    directory — only the pipeline's own output is.
    """
    command = [os.sys.executable, "-u", "-B",
               str(Path(__file__).resolve().parents[3] / "scripts/run/run_baseline.py"),
               "--config", str(cfg_path), "--input", str(input_path),
               "--output", str(output_dir), *shot_args]
    with Path(log).open("w") as stream:
        process = subprocess.Popen([str(part) for part in command], cwd=str(
            Path(__file__).resolve().parents[3]), stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True)
        started = time.perf_counter()
        try:
            code = process.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(process)
            code = None
        finally:
            elapsed = time.perf_counter() - started
            if process.poll() is None:
                _kill_group(process)
    return {"command": command, "returncode": code, "timed_out": timed_out,
            "seconds": elapsed, "log": str(log)}


def _kill_group(process):
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=60)
    except (subprocess.TimeoutExpired, ChildProcessError):
        pass
    except Exception:
        pass


def _summary(work, input_path):
    """``ThreeAgentLoop`` writes to ``<output>/<input.stem>/summary.json``.

    The name comes from the case's prepared input, not from a literal, so a
    dataset case and a locally synthesized case are found the same way.
    """
    path = Path(work) / Path(input_path).stem / "summary.json"
    if not path.is_file():
        return None, path
    return json.loads(path.read_text()), path


def _read_log(path):
    path = Path(path)
    if not path.is_file():
        return ""
    with path.open(errors="replace") as stream:
        return stream.read()[-20000:]


def score_pair(input_path, output_path, gt_path, *, device, seed, geometry=None):
    """Input/output metrics against the same GT; formulas come from the project.

    ``geometry`` (from a ``gt_geometry_v1`` case) changes how the *input* is put
    on the GT axis; the output check stays strict either way.
    """
    if geometry:
        from baseline.benchmark.geometry_scoring import score_geometry_pair
        return score_geometry_pair(input_path, output_path, gt_path,
                                   geometry=geometry, device=device, seed=seed)
    from baseline.experiments import score_media
    result = {}
    for name, path in (("input", input_path), ("output", output_path)):
        report = score_media(path, gt_path, device=device, alignment="strict",
                             sample_stride=1, seed=seed)
        result[f"{name}_metrics"] = report
    return result


def delta_block(record):
    """Paired deltas on exactly the same frames/denominators as the two means."""
    input_metrics = (record.get("input_metrics") or {}).get("metrics") or {}
    output_metrics = (record.get("output_metrics") or {}).get("metrics") or {}
    delta, status = {}, {}
    for metric in ("psnr", "ssim", "lpips"):
        before, after = input_metrics.get(metric), output_metrics.get(metric)
        if before is None or after is None:
            status[metric] = "not_defined"
            delta[metric] = None
            continue
        value = after - before
        delta[metric] = value
        status[metric] = "defined"
    # Direction-aware improvement for the report: +PSNR, +SSIM, -LPIPS.
    if delta["psnr"] is not None:
        delta["psnr_gain"] = delta["psnr"]
    if delta["lpips"] is not None:
        delta["lpips_reduction"] = -delta["lpips"]
    return {"delta": delta, "delta_status": status,
            "input_psnr_infinite": (record.get("input_metrics") or {}).get("psnr_infinite"),
            "output_psnr_infinite": (record.get("output_metrics") or {}).get("psnr_infinite")}


def evaluate_case(case, work_dir, *, pipeline_config, device, timeout, seed):
    """Prepare config, run the real loop, verify alignment and score the result.

    ``case["input"]``/``case["gt"]`` are read-only prepared data; ``work_dir`` is
    inside the run directory and receives the pipeline output and its log, so a
    deleted run directory never leaves stale outputs that a later run could read.
    """
    from baseline.experiments import experiment_config
    from baseline.batch_case import (coordination_fields, planning_fields,
                                     shot_cli_args, validated_shot_boundaries)
    from baseline.benchmark.protocol import severity_reachability_summary
    case_dir = Path(work_dir)
    case_dir.mkdir(parents=True, exist_ok=False)
    variant = pipeline_config.get("variant", "reflection")
    cfg = experiment_config(pipeline_config, variant)
    cfg.setdefault("inference", {})["save_lossless"] = True
    cfg_path = case_dir / "pipeline_config.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    record = {
        "id": case["id"], "source_key": case["source_key"], "source": case["source"],
        "recipe": case["recipe"], "operations": case["operations"],
        "geometry": case["geometry"], "severity": case["severity"],
        "seed": case["seed"], "frame_count": case["frame_count"],
        "shape": case["shape"], "input": case["input"], "gt": case["gt"],
        "config_sha256": file_sha256(cfg_path),
        "variant": variant,
        # Copied onto every case so a report can compare two policies row by
        # row without re-reading protocol.json, and so a case analysed on its
        # own still says which gate produced it.
        "closed_loop_policy": _policy_record(cfg),
        "status": "error", "output_exists": False,
    }
    # Dataset cases carry the combination identity they were built with. These
    # are recorded so the report can separate seen from unseen combinations
    # without re-reading the dataset manifest.
    for key in ("cell", "combo_set", "combo_sequence", "combo_seen", "control"):
        if key in case:
            record[key] = case[key]
    run_options = {}
    if "shot_boundaries" in case:
        boundaries = validated_shot_boundaries(case["shot_boundaries"], case["frame_count"])
        record["shot_boundaries"] = boundaries
        run_options["shot_args"] = shot_cli_args(cfg, boundaries)
    run = run_pipeline(case["input"], case_dir / "pipeline", cfg_path, timeout,
                       log=case_dir / "pipeline.log", **run_options)
    record["command"] = " ".join(str(part) for part in run["command"])
    record["pipeline_seconds"] = run["seconds"]
    log_text = _read_log(run["log"])
    failure = None
    if run["timed_out"]:
        failure = "timeout"
    summary, summary_path = _summary(case_dir / "pipeline", case["input"])
    if summary is not None:
        record.update(coordination_fields(summary))
        record.update(planning_fields(summary))
        record.update({
            "pipeline_status": summary.get("status"),
            "mode": summary.get("mode"),
            "timing": summary.get("timing"),
            "completed_tasks": summary.get("completed_tasks", []),
            "pending_tasks": summary.get("pending_tasks", []),
            "initial_plan": summary.get("initial_plan", []),
            "trials": summary.get("trials", []),
            "state_transitions": summary.get("state_transitions", []),
            "tool_calls": summary.get("tool_calls", sum(
                t.get("status") in ("accepted", "rejected", "scored", "executed")
                for t in summary.get("trials", []))),
            "rejections": sum(t.get("status") == "rejected" for t in summary.get("trials", [])),
            "rollbacks": sum(t.get("action") == "rollback"
                             for t in summary.get("state_transitions", [])),
            # Reported separately from rollbacks rather than folded in: the two
            # leave different videos behind, and a run comparison that mixed
            # them would hide which one produced the output.
            "recoveries": sum(t.get("action") == "recover_best"
                               for t in summary.get("state_transitions", [])),
            "reschedules": sum(t.get("action") == "rescheduled"
                               for t in summary.get("state_transitions", [])),
            "no_op": summary.get("no_op", not summary.get("initial_plan", [])),
            "input_fps": summary.get("input_fps"), "output_fps": summary.get("fps"),
            "input_frame_count": summary.get("input_frame_count"),
            "output_frame_count": summary.get("frame_count"),
        })
        lossless = summary.get("lossless_output")
        record["lossless_output"] = lossless
        pipeline_status = summary.get("status")
        if not lossless or not Path(lossless).is_dir():
            failure = failure or "no_lossless_output"
        elif pipeline_status == "error":
            failure = failure or "pipeline_error"
        else:
            # ``incomplete`` (pending tasks, rollbacks) still produced a final
            # output and belongs in the main statistics as a valid case.
            record["output_exists"] = True
            record["status"] = pipeline_status
    elif failure is None:
        failure = _classify_failure(run["returncode"], log_text, run["timed_out"])
    if failure is not None or not record["output_exists"]:
        record["status"] = "error"
        record["failure"] = failure or "unknown"
        record["failure_detail"] = (summary or {}).get("error") or _tail(log_text)
        return record

    alignment = verify_alignment(record["lossless_output"], case["gt"])
    record["alignment"] = alignment
    if not alignment["ok"]:
        record["status"] = "protocol_violation"
        record["protocol_violation"] = alignment["problems"]
        return record
    try:
        scored = score_pair(case["input"], record["lossless_output"], case["gt"],
                            device=device, seed=seed,
                            geometry=case.get("geometry_spec"))
    except Exception as error:
        record["status"] = "error"
        record["failure"] = "metrics_error"
        record["failure_detail"] = f"{type(error).__name__}: {error}"
        return record
    record.update(scored)
    record.update(delta_block(record))
    return record


def _tail(text, limit=1200):
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return " | ".join(lines[-6:])[-limit:]


def run(config, *, output, resume=False, max_cases=None, device=None,
        progress=None):
    """Build the case set, run every case, and persist as each finishes.

    ``config`` is the flattened ``system`` entry with ``_path``/``_sha256``
    attached, which is what ``run_standard_tests.py`` passes — the same shape
    the Identifier and Assessor suites take. It is not the whole benchmark
    config, so ``config["system"]`` must never be indexed here.
    """
    from baseline.config import load_config
    system = config
    benchmark_cfg = {"path": config["_path"], "sha256": config["_sha256"]}
    run_dir = RunDirectory(output, resume=resume)
    case_order = (system.get("dataset") or {}).get("case_order") or "manifest"
    # Materialize the case set in a sibling cache so a failed protocol check does
    # not leave a half-initialized run directory. Anchoring: each fully prepared
    # case is only evaluated after the run directory has been initialized.
    selection_key = f"{case_order}-" + ("all" if max_cases is None else f"first{int(max_cases)}")
    cache = _dataset_cache(run_dir, selection_key)
    cases_file, used_file = cache / "cases.jsonl", cache / "used_cases.jsonl"
    if cases_file.is_file():
        cases = [json.loads(line) for line in cases_file.read_text().splitlines() if line.strip()]
        for case in cases:
            # Prepared frames must still exist; missing data is never quietly
            # rebuilt into a directory whose records claim the old inputs.
            if not Path(case["input"]).is_dir() or not Path(case["gt"]).is_dir():
                raise ProtocolError(f"Prepared case data is missing: {case['id']}; "
                                    "delete the dataset cache and rebuild it")
    else:
        cache.mkdir(parents=True, exist_ok=True)
        cases = build_cases(system, cache / "cases")
        cases_file.write_text("".join(json.dumps(case) + "\n" for case in cases))
    # Order before truncating: ``--max-cases`` is a subset of a fixed plan, not
    # of whatever the builder happened to emit first.
    cases = order_cases(cases, case_order)
    if max_cases is not None:
        cases = cases[:max_cases]
    if not cases:
        raise ProtocolError("No system cases selected")
    _record_selection(cases, used_file)
    sources = {case["source_key"] for case in cases}

    pipeline_config = load_config(Path(system["pipeline_config"]),
                                  assessor_path=system.get("assessor_config"),
                                  identifier_path=system.get("identifier_config"))
    pipeline_config = dict(pipeline_config)
    if system.get("router"):
        pipeline_config["agents"]["router"]["type"] = system["router"]
    if system.get("closed_loop_protocol"):
        pipeline_config["agents"]["router"]["protocol"] = system["closed_loop_protocol"]
    if device:
        for agent in ("identifier", "assessor"):
            pipeline_config["agents"][agent]["device"] = device
    resolved = {"pipeline": _strip_secrets(pipeline_config),
                "pipeline_config_path": system["pipeline_config"],
                "assessor_config": system.get("assessor_config"),
                "identifier_config": system.get("identifier_config")}
    assets = _asset_hashes(system)
    mode = "smoke" if max_cases is not None else "formal"
    if mode == "formal" and len(sources) < int(system.get("min_formal_sources", 20)):
        raise ProtocolError(
            f"Formal system test needs at least {system.get('min_formal_sources', 20)} "
            f"independent sources, got {len(sources)}; use --max-cases for a smoke run")
    dataset_block = {
        "source_count": len(sources), "sources": sorted(
            {case["source"] for case in cases}),
        "cases": len(cases),
        "recipes": sorted({case["recipe"] for case in cases}),
        "severities": sorted({case["severity"] for case in cases}),
        "geometry": sorted({case["geometry"] for case in cases}),
        # Derived per case: a geometry dataset mixes SR (spatial only) and VFI
        # (time only), so a run-wide True would contradict its own cases.
        "same_resolution": all(case.get("same_resolution", True) for case in cases),
        "same_fps": all(case.get("same_fps", True) for case in cases),
        "sr_or_vfi_separate_protocol": True,
        # Recorded because a partial run's headline number depends on it: with
        # ``manifest`` order a ``--max-cases`` subset is all singles.
        "case_order": case_order,
        "operations_per_case": {str(size): sum(
            len(case.get("combo_set") or case.get("operations") or []) == size
            for case in cases) for size in sorted({
                len(case.get("combo_set") or case.get("operations") or [])
                for case in cases})},
    }
    # One entry per run. Without it an E-group report cannot tell a null result
    # from a configuration whose threshold could never fire.
    dataset_block["severity_reachability"] = severity_reachability_summary(
        pipeline_config)
    if (system.get("dataset", {}).get("geometry_manifest")
            and not system.get("dataset", {}).get("manifest")):
        manifest_path = Path(
            system["dataset"]["geometry_manifest"]).expanduser().resolve()
        dataset_block.update({
            "gt_dataset": {"manifest": str(manifest_path),
                           "sha256": file_sha256(manifest_path),
                           "protocol_version": "gt_geometry_v1",
                           "audited_before_use": True,
                           "gt_never_degraded_by_this_suite": True},
            "protocols": sorted({case["geometry_spec"]["kind"] for case in cases}),
            "synthesis": {"implementation": "baseline.benchmark.geometry_protocols",
                          "fixed_parameters": True,
                          "input_alignment": {
                              "sr": "bicubic upscale to GT size (explicit, recorded)",
                              "vfi": "linear interpolation to the dense timeline"}},
        })
    elif system.get("dataset", {}).get("manifest"):
        manifest_path = Path(system["dataset"]["manifest"]).expanduser().resolve()
        dataset_block.update({
            "gt_dataset": {"manifest": str(manifest_path),
                           "sha256": file_sha256(manifest_path),
                           "protocol_version": "gt_composite_v1",
                           "audited_before_use": True,
                           "gt_never_degraded_by_this_suite": True},
            "cells": sorted({case["cell"] for case in cases}),
            "cell_counts": {cell: sum(case["cell"] == cell for case in cases)
                            for cell in sorted({case["cell"] for case in cases})},
            "combo_seen_counts": {"seen": sum(case["combo_seen"] for case in cases),
                                  "unseen": sum(not case["combo_seen"] for case in cases)},
            "synthesis": {"implementation": "baseline.benchmark.gt_dataset",
                          "fixed_parameters": True,
                          "fixed_before_generation": True},
        })
    else:
        dataset_block["synthesis"] = {"implementation": "baseline.data.degradations.synthesize_video",
                                      "fixed_parameters": True,
                                      "seed_base": dataset_seed(system)}
    protocol = build_protocol(
        "system", mode=mode,
        dataset=dataset_block,
        model={"pipeline_config": system["pipeline_config"],
               "assessor_config": system.get("assessor_config"),
               "identifier_config": system.get("identifier_config"),
               "variant": system.get("variant", "reflection"),
               "router": system.get("router", "offline"),
               # The loop policy is what the ablation ladder varies, and two
               # runs with different policies are not comparable. Recorded here
               # so a comparison cannot be made from the directory name alone.
               "closed_loop_policy": _policy_record(pipeline_config),
               "assets": assets},
        metrics=("psnr", "ssim", "lpips", "delta_psnr", "delta_ssim", "lpips_reduction"),
        selection_data=None,
        test_protocol={
            "psnr": {"color_space": "RGB", "value_range": "uint8 0..255 -> [0,1]",
                     "aggregation": "per-frame PSNR -> within-video mean -> equal-weight "
                                    "video mean", "sample_stride": 1,
                     "alignment": "strict (no resize, no retiming)",
                     "perfect_frames": "PSNR=+inf recorded as null + psnr_infinite, never clipped",
                     "border_crop": "none"},
            "lossless_output_required": True,
            "gt_never_seen_by_pipeline": True,
        },
        extra={"max_cases": max_cases, "case_order": case_order,
               "case_manifest_sha256": _sha(cases_file)})
    provenance = {"assets": assets,
                  "benchmark_config": benchmark_cfg,
                  "case_manifest": {"path": str(cases_file), "sha256": _sha(cases_file)},
                  "pipeline": {"path": system["pipeline_config"],
                               "sha256": file_sha256(system["pipeline_config"])},
                  # Config, weights and data fingerprints existed; the code did
                  # not. A run whose code changed midway is now detectable, and
                  # a resume across a code change is refused (see _check_drift).
                  "code": code_fingerprint(),
                  "python": _python_version()}
    run_dir.initialize(protocol, resolved, provenance)

    records_file = "cases.jsonl"
    done, malformed, duplicates = run_dir.read_records(records_file)
    if malformed or duplicates:
        raise ProtocolError(f"Existing records are not usable: malformed={malformed} "
                            f"duplicates={duplicates}")
    if resume:
        version_guard(run_dir, {case["id"]: _sha_of_case(case) for case in cases})
    pending = [case for case in cases if case["id"] not in done]
    for case in pending:
        record = evaluate_case(case, run_dir.path / "work" / case["id"],
                               pipeline_config=pipeline_config,
                               device=device or "cpu",
                               timeout=float(system.get("timeout", 3600)),
                               seed=int(system.get("metric_seed", 0)))
        record["case_sha256"] = _sha_of_case(case)
        run_dir.append(records_file, record)
        if record["status"] == "error":
            run_dir.append_failure({"phase": "system", "id": record["id"],
                                    "failure": record.get("failure"),
                                    "detail": record.get("failure_detail")})
        done[record["id"]] = record
        if progress:
            progress({"phase": "system", "id": record["id"], "status": record["status"],
                      "done": len(done), "total": len(cases)})
    ordered = [done[case["id"]] for case in cases if case["id"] in done]
    from baseline.benchmark.reporting import system_summary
    summary = system_summary(ordered, config=config, protocol=protocol,
                             tolerances=system.get("tolerances"))
    summary["protocol"] = {"mode": mode, "cases_requested": len(cases),
                           "cases_recorded": len(ordered),
                           "sources": len(sources),
                           "case_manifest_sha256": _sha(cases_file)}
    write_json(run_dir.file("metrics.json"), summary)
    from baseline.benchmark.reporting import write_report
    write_report("system", summary, run_dir.path, protocol=protocol)
    return summary


def version_guard(run_dir, case_hashes):
    """Refuse to resume when a case definition drifted (source/recipe/seed/window)."""
    done, _bad, _dup = run_dir.read_records("cases.jsonl")
    stale = [identifier for identifier, record in done.items()
             if case_hashes.get(identifier) is None
             or record.get("case_sha256") not in (None, case_hashes[identifier])]
    if stale:
        raise ProtocolError(f"Case definitions drifted since the earlier run: {sorted(stale)[:5]}")


def dataset_seed(system):
    return int(system.get("dataset", {}).get("seed", 0)) if isinstance(system.get("dataset"), dict) else 0


def _dataset_cache(run_dir, selection_key):
    path = run_dir.path.parent / f".{run_dir.path.name}-dataset-{selection_key}"
    return path


def _record_selection(cases, used_file):
    """Reject a cache whose recipe/source definitions differ from the request."""
    digest = text_sha256("".join(json.dumps(case, sort_keys=True) + "\n" for case in cases))
    if used_file.is_file():
        if used_file.read_text().strip() != digest:
            raise ProtocolError(
                f"{used_file.parent} was built from different cases; delete it and "
                "rerun to rebuild the prepared data")
    else:
        used_file.write_text(digest + "\n")


def _strip_secrets(config):
    """Resolved config for the artifact set; credentials never enter it."""
    import copy
    view = copy.deepcopy(config)
    view.pop("llm_cfg", None)
    return view


def _asset_hashes(system):
    from baseline.benchmark.protocol import asset_provenance
    assets = {}
    for key, kind in (("identifier_config", "file"), ("assessor_config", "file"),
                      ("pipeline_config", "file")):
        if system.get(key):
            assets[key] = asset_provenance(system[key], kind=kind)
    return assets


def _policy_record(pipeline_config):
    """The closed-loop switches that make two runs comparable or not.

    Defaults are resolved here exactly as the loop resolves them, so a config
    that omits a key reports the value the run actually used rather than
    ``null``. ``trigger_level`` is resolved against the Identifier's own level
    list, because ``medium`` names a position in a vocabulary, not a constant.
    """
    from baseline.agents.identifier import resolve_levels
    router = (pipeline_config.get("agents") or {}).get("router") or {}
    assessor = (pipeline_config.get("agents") or {}).get("assessor") or {}
    levels = resolve_levels((pipeline_config.get("agents") or {}).get("identifier") or {})
    trigger = router.get("trigger_level") or levels[min(2, len(levels) - 1)]
    from baseline.orchestrator.protocol_policy import resolve_protocol
    # The same resolver the loop uses. Calling it here means a contradictory
    # config fails the report too: an earlier version quietly rewrote one flag
    # on this side while the loop ran the engineering path under a paper label.
    resolved = resolve_protocol(
        router, acceptance=router.get("acceptance",
                                      assessor.get("acceptance", "identifier")),
        assessor_cfg=assessor)
    return {
        "protocol": resolved["protocol"],
        "protocol_resolution": resolved,
        "trigger_level": trigger,
        "trigger_index": levels.index(trigger),
        "acceptance": resolved["acceptance"],
        "rollback_recovers_best": resolved["rollback_recovers_best"],
        "with_rollback": resolved["with_rollback"],
        "execution_mode": resolved["execution_mode"],
        "recovery_min_gain": router.get("recovery_min_gain", 1),
        "severity_levels": levels,
    }


def code_fingerprint():
    """Identity of the pipeline code that produced a run.

    Weights and data were already hashed; the code was not. The full-80 run
    spans an edit to ``loop.py`` -- two trials carry records written by the
    earlier version -- and nothing in its artifacts says so. Hashing the package
    here does not prevent that, but it makes it visible and makes a resume
    across a code change fail instead of silently mixing two pipelines.

    Only ``src/baseline/**/*.py`` is hashed: the numbers must be reproducible
    from the code that ran, and test or script edits cannot change a score.
    """
    from baseline.benchmark.protocol import tree_sha256
    package = Path(__file__).resolve().parents[1]
    return {"package": "baseline", "path": str(package),
            "sha256": tree_sha256(package, suffixes={".py"}),
            "scope": "*.py under src/baseline (excludes tests and scripts)"}


def _python_version():
    import platform
    return platform.python_version()


def _sha(path):
    return file_sha256(path)


def no_reference_table(cases):
    """Real videos without GT: no-reference metrics only, never PSNR."""
    rows = []
    for record in cases:
        metrics = (record.get("output_metrics") or {}).get("metrics") or {}
        rows.append({"id": record.get("id"),
                     "reference": (record.get("output_metrics") or {}).get("reference"),
                     "maniqa": metrics.get("maniqa"), "clipiqa": metrics.get("clipiqa"),
                     "musiq": metrics.get("musiq"),
                     "psnr": metrics.get("psnr"),
                     "note": "no GT: PSNR/SSIM/LPIPS are not applicable and are not computed"
                     if metrics.get("psnr") is None else None})
    return rows

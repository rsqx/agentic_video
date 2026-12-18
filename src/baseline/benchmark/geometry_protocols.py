"""Independent SR and VFI protocols; ``gt_composite_v1`` excludes both.

``low resolution`` changes the spatial size and ``low frame rate`` changes the
time axis. Strict PSNR against a resized or retimed copy would absorb the very
operation being measured, so ``gt_composite_v1`` refuses them. Each gets a
protocol here in which exactly one axis of the input differs from GT:

- ``gt_sr_v1`` : input downscaled (same frame count and FPS); GT at target size.
- ``gt_vfi_v1``: input frame-dropped (lower FPS, endpoints kept); GT dense.

The pipeline output is always strict against GT: it must be back at the target
geometry. The input-side baseline cannot be compared as-is, so it is aligned
explicitly by ``geometry_scoring``, which records how.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from baseline.data.degradations import LEVELS, synthesize_video
from baseline.media import read_media, write_frames

PROTOCOL_VERSION = "gt_geometry_v1"
PROTOCOLS = {"sr": "gt_sr_v1", "vfi": "gt_vfi_v1"}
OPERATIONS = {"sr": ("low resolution",), "vfi": ("low frame rate",)}
GEOMETRY = {"sr": "spatial_scale", "vfi": "temporal_retime"}
MANIFEST = "manifest.jsonl"
PROTOCOL = "protocol.json"
AUDIT = "audit.json"

REQUIRED_FIELDS = (
    "case_id", "kind", "protocol_version", "geometry", "source_id", "source_path",
    "operations", "severity", "seed", "fps", "frame_count", "shape",
    "input_fps", "input_frame_count", "input_shape", "retained_indices",
    "retained_step", "scale", "frame_span_seconds", "input_span_seconds",
    "degraded_path", "gt_path", "source_digest",
    "pixel_digest_gt", "pixel_digest_input",
)


class GeometryProtocolError(RuntimeError):
    pass


def case_id(source_name, kind, severity):
    return f"{source_name}-{kind}-{severity}".replace(" ", "_")


def _seed(base, source, kind, severity):
    digest = hashlib.sha256(f"{base}:{source}:{kind}:{severity}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _pixel_digest(frames):
    """Digest of the decoded pixels, not the container.

    A manifest edited after the frames were written can keep every declared
    shape and still describe a different video. Hashing the pixels makes that a
    failed audit instead of a plausible-looking row.
    """
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def _retained_steps(retained):
    return sorted({later - earlier for earlier, later in zip(retained, retained[1:])})


def _validate(kind, clean, degraded, fps, case_fps, timing):
    if kind == "sr":
        if abs(case_fps - fps) > 1e-9 or len(degraded) != len(clean):
            raise GeometryProtocolError("SR changed the time axis")
        if degraded[0].shape == clean[0].shape:
            raise GeometryProtocolError("SR did not change the spatial size")
        if degraded[0].shape[0] >= clean[0].shape[0] or degraded[0].shape[1] >= clean[0].shape[1]:
            raise GeometryProtocolError("SR did not downsample both axes")
        height_ratio = clean[0].shape[0] / degraded[0].shape[0]
        width_ratio = clean[0].shape[1] / degraded[0].shape[1]
        if abs(height_ratio - width_ratio) > 1e-3:
            raise GeometryProtocolError(
                f"SR scale differs by axis ({height_ratio:.4f} vs {width_ratio:.4f})")
    elif kind == "vfi":
        if case_fps >= fps or len(degraded) >= len(clean):
            raise GeometryProtocolError("VFI did not change the time axis")
        if degraded[0].shape != clean[0].shape:
            raise GeometryProtocolError("VFI changed the spatial size")
        retained = timing["retained_indices"]
        if retained[0] != 0 or retained[-1] != len(clean) - 1:
            raise GeometryProtocolError("VFI dropped an endpoint")
        if retained != sorted(set(retained)):
            raise GeometryProtocolError("VFI retained a non-increasing or duplicated subset")
        steps = _retained_steps(retained)
        if len(steps) != 1:
            raise GeometryProtocolError(f"VFI retained a non-uniform subset (steps {steps})")
        if len(retained) != (len(clean) - 1) // steps[0] + 1:
            raise GeometryProtocolError("VFI retained count does not match the step")
        if abs(fps / case_fps - steps[0]) > 1e-6:
            raise GeometryProtocolError(
                f"VFI FPS ratio {fps / case_fps:.4f} != retained step {steps[0]}")
        for position, index in enumerate(retained):
            if not np.array_equal(degraded[position], clean[index]):
                raise GeometryProtocolError(
                    f"VFI input frame {position} is not the GT frame it claims to be")
    else:
        raise GeometryProtocolError(f"unknown kind {kind!r}")


def prepare(sources, output, *, kinds=("sr", "vfi"), severities=("medium",),
            frames=16, fps=24.0, seed=0, plan_only=False):
    """Write one case per (source, kind, severity); GT keeps the target geometry."""
    output = Path(output).expanduser().resolve()
    if output.exists() and not plan_only:
        raise GeometryProtocolError(f"Choose a fresh output directory: {output}")
    kinds = tuple(kinds)
    severities = tuple(severities)
    if not kinds:
        raise GeometryProtocolError("no kinds requested")
    if not severities:
        raise GeometryProtocolError("no severities requested")
    for kind in kinds:
        if kind not in PROTOCOLS:
            raise GeometryProtocolError(f"unknown kind {kind!r}; expected {tuple(PROTOCOLS)}")
    for severity in severities:
        if severity not in LEVELS:
            raise GeometryProtocolError(f"unknown severity {severity!r}")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 2:
        raise GeometryProtocolError(f"frames must be an integer >= 2, got {frames!r}")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 0 < fps < float("inf"):
        raise GeometryProtocolError(f"fps must be positive and finite, got {fps!r}")
    sources = [Path(p).expanduser().resolve() for p in sources]
    if not sources:
        raise GeometryProtocolError("no sources given")
    duplicated = sorted(name for name, count in Counter(p.name for p in sources).items()
                        if count > 1)
    if duplicated:
        # ``case_id`` is built from the source name; two sources sharing one
        # would silently overwrite each other's frames.
        raise GeometryProtocolError(f"duplicate source names would collide: {duplicated}")
    rows = []
    for source in sorted(sources):
        clip, source_fps = read_media(source, fps=fps)
        if len(clip) < frames:
            raise GeometryProtocolError(
                f"Source has {len(clip)} frames, need {frames}: {source}")
        clean = [frame.copy() for frame in clip[:frames]]
        height, width = clean[0].shape[:2]
        height, width = height // 8 * 8, width // 8 * 8
        if height < 16 or width < 16:
            raise GeometryProtocolError(
                f"Source is too small after the 8-pixel crop ({height}x{width}): {source}")
        clean = [frame[:height, :width].copy() for frame in clean]
        for kind in kinds:
            for severity in severities:
                case_seed = _seed(seed, source.name, kind, severity)
                degraded, case_fps, timing = synthesize_video(
                    clean, source_fps, list(OPERATIONS[kind]), severity, case_seed)
                target = clean
                if kind == "vfi":
                    # The operator trims the trailing partial interval. GT must
                    # end at the last retained frame, or a dense output could
                    # never match the endpoint span under strict alignment.
                    target = clean[:timing["retained_indices"][-1] + 1]
                _validate(kind, target, degraded, source_fps, case_fps, timing)
                cid = case_id(source.name, kind, severity)
                row = {
                    "case_id": cid, "kind": kind,
                    "protocol_version": PROTOCOLS[kind], "geometry": GEOMETRY[kind],
                    "source_id": source.name, "source_path": str(source),
                    "operations": list(OPERATIONS[kind]), "severity": severity,
                    "seed": case_seed, "fps": float(source_fps),
                    "frame_count": len(target), "shape": list(target[0].shape),
                    "input_fps": float(case_fps),
                    "input_frame_count": len(degraded),
                    "input_shape": list(degraded[0].shape),
                    "retained_indices": timing["retained_indices"],
                    "retained_step": (_retained_steps(timing["retained_indices"])[0]
                                      if kind == "vfi" else None),
                    "scale": (width / degraded[0].shape[1]) if kind == "sr" else 1.0,
                    "frame_span_seconds": (len(target) - 1) / float(source_fps),
                    "input_span_seconds": (len(degraded) - 1) / float(case_fps),
                    "degraded_path": f"cases/{cid}/input",
                    "gt_path": f"cases/{cid}/gt",
                    # Provenance of the *source* is separate from the digest of
                    # the generated assets: the latter proves nobody edited the
                    # dataset, the former proves which clip it came from.
                    "source_digest": _pixel_digest(clip),
                    "pixel_digest_gt": _pixel_digest(target),
                    "pixel_digest_input": _pixel_digest(degraded),
                }
                if not plan_only:
                    write_frames(output / "cases" / cid / "gt", target, source_fps)
                    write_frames(output / "cases" / cid / "input", degraded, case_fps)
                rows.append(row)
    if plan_only:
        return rows
    output.mkdir(parents=True, exist_ok=True)
    (output / MANIFEST).write_text("".join(json.dumps(row) + "\n" for row in rows))
    (output / PROTOCOL).write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "kinds": sorted({row["kind"] for row in rows}),
        "protocols": PROTOCOLS,
        "operations": {k: list(v) for k, v in OPERATIONS.items()},
        "geometry": GEOMETRY, "same_resolution": False, "same_fps": False,
        "alignment": {
            "output": "strict: output must equal GT frame count, shape and FPS",
            "input": {"sr": "bicubic upscale to GT size (explicit, recorded)",
                      "vfi": "linear interpolation to the dense timeline by default; "
                             "retained-frames-only is available and records coverage"}},
        "frames": frames, "fps": fps, "severities": list(severities),
        "counts": {k: sum(r["kind"] == k for r in rows) for k in kinds},
        "case_count": len(rows),
        "gt_never_degraded_by_this_suite": True,
        "not_a_relaxation_of": "gt_composite_v1 (separate protocol)",
    }, indent=2))
    return rows


def load_manifest(root, *, resolve=True):
    root = Path(root)
    rows = [json.loads(line) for line in (root / MANIFEST).read_text().splitlines()
            if line.strip()]
    if resolve:
        for row in rows:
            row["degraded_path"] = str(root / row["degraded_path"])
            row["gt_path"] = str(root / row["gt_path"])
    return rows


def _row_errors(row, index):
    """Structural and cross-field checks that need no pixels.

    A row's own numbers must agree with each other before its pixels are worth
    checking: a VFI row that declares input FPS equal to GT FPS already says it
    is not a frame-rate case, whatever the frames contain.
    """
    if not isinstance(row, dict):
        return [f"<row {index}>: row is not a JSON object"]
    cid = row.get("case_id") or f"<row {index}>"
    missing = [key for key in REQUIRED_FIELDS if key not in row]
    if missing:
        return [f"{cid}: missing fields {missing}"]
    kind = row.get("kind")
    if not isinstance(kind, str) or kind not in PROTOCOLS:
        return [f"{cid}: unknown kind {kind!r}"]
    errors = []
    # Every field below is used in arithmetic or comparisons; checking types
    # here keeps a hand-edited manifest from turning the audit into a traceback.
    for key in ("case_id", "protocol_version", "geometry", "source_id", "source_path",
                "severity", "degraded_path", "gt_path", "source_digest",
                "pixel_digest_gt", "pixel_digest_input"):
        if not isinstance(row[key], str):
            errors.append(f"{cid}: {key} must be a string")
    for key in ("frame_count", "input_frame_count", "seed"):
        if not isinstance(row[key], int) or isinstance(row[key], bool):
            errors.append(f"{cid}: {key} must be an integer")
    operations = row["operations"]
    if not (isinstance(operations, (list, tuple))
            and all(isinstance(op, str) for op in operations)):
        errors.append(f"{cid}: operations must be a list of strings")
    for key in ("fps", "input_fps", "scale", "frame_span_seconds", "input_span_seconds"):
        if (not isinstance(row[key], (int, float)) or isinstance(row[key], bool)
                or not math.isfinite(row[key])):
            errors.append(f"{cid}: {key} must be a finite number")
    if row["retained_step"] is not None and (
            not isinstance(row["retained_step"], int)
            or isinstance(row["retained_step"], bool)):
        errors.append(f"{cid}: retained_step must be an integer or null")
    if errors:
        return errors
    if row["protocol_version"] != PROTOCOLS[kind]:
        errors.append(f"{cid}: protocol_version {row['protocol_version']!r} "
                      f"!= {PROTOCOLS[kind]!r}")
    if row["geometry"] != GEOMETRY[kind]:
        errors.append(f"{cid}: geometry {row['geometry']!r} != {GEOMETRY[kind]!r}")
    if list(row["operations"]) != list(OPERATIONS[kind]):
        errors.append(f"{cid}: operations {row['operations']!r} "
                      f"!= {list(OPERATIONS[kind])!r}")
    if row["severity"] not in LEVELS:
        errors.append(f"{cid}: unknown severity {row['severity']!r}")
    shape, input_shape = row["shape"], row["input_shape"]
    if not (isinstance(shape, list) and len(shape) == 3
            and all(isinstance(v, int) and not isinstance(v, bool) for v in shape)):
        return errors + [f"{cid}: shape must be [height, width, channels] of integers"]
    if not (isinstance(input_shape, list) and len(input_shape) == 3):
        return errors + [f"{cid}: input_shape must be [height, width, channels]"]
    if row["frame_count"] < 2 or row["input_frame_count"] < 2:
        errors.append(f"{cid}: both sides need at least two frames")
    for key in ("fps", "input_fps"):
        if (not isinstance(row[key], (int, float)) or isinstance(row[key], bool)
                or not 0 < row[key] < float("inf")):
            errors.append(f"{cid}: {key} must be positive and finite")
    if errors:
        return errors
    if kind == "sr":
        if row["input_frame_count"] != row["frame_count"]:
            errors.append(f"{cid}: SR changed the frame count "
                          f"({row['input_frame_count']} vs {row['frame_count']})")
        if abs(row["input_fps"] - row["fps"]) > 1e-9:
            errors.append(f"{cid}: SR changed the FPS")
        if input_shape == shape:
            errors.append(f"{cid}: SR input kept the GT spatial size")
        elif input_shape[0] >= shape[0] or input_shape[1] >= shape[1]:
            errors.append(f"{cid}: SR input is not smaller than GT on both axes")
        else:
            width_ratio = shape[1] / input_shape[1]
            height_ratio = shape[0] / input_shape[0]
            if abs(width_ratio - height_ratio) > 1e-3:
                errors.append(f"{cid}: SR scale differs by axis "
                              f"({width_ratio:.4f} vs {height_ratio:.4f})")
            elif abs(row["scale"] - width_ratio) > 1e-3:
                errors.append(f"{cid}: declared scale {row['scale']} != {width_ratio:.6f}")
        if abs(row["frame_span_seconds"] - row["input_span_seconds"]) > 1e-6:
            errors.append(f"{cid}: SR changed the time span "
                          f"({row['input_span_seconds']}s vs {row['frame_span_seconds']}s)")
    else:
        if input_shape != shape:
            errors.append(f"{cid}: VFI changed the spatial size")
        if row["input_fps"] >= row["fps"]:
            errors.append(f"{cid}: VFI input FPS {row['input_fps']} is not below "
                          f"GT FPS {row['fps']}")
        retained = row["retained_indices"]
        if not (isinstance(retained, list)
                and all(isinstance(v, int) and not isinstance(v, bool) for v in retained)):
            return errors + [f"{cid}: retained_indices must be integers"]
        if retained != sorted(set(retained)):
            errors.append(f"{cid}: retained_indices are not strictly increasing")
        if len(retained) != row["input_frame_count"]:
            errors.append(f"{cid}: retained_indices count {len(retained)} != "
                          f"input_frame_count {row['input_frame_count']}")
        if retained and (retained[0] != 0 or retained[-1] != row["frame_count"] - 1):
            errors.append(f"{cid}: VFI endpoints were not kept")
        if any(index < 0 or index >= row["frame_count"] for index in retained):
            errors.append(f"{cid}: retained index outside the clip")
        if len(retained) > 1:
            steps = _retained_steps(retained)
            if len(steps) != 1:
                errors.append(f"{cid}: retained subset is not uniform (steps {steps})")
            else:
                if row["retained_step"] != steps[0]:
                    errors.append(f"{cid}: retained_step {row['retained_step']} "
                                  f"!= {steps[0]}")
                if len(retained) != (row["frame_count"] - 1) // steps[0] + 1:
                    errors.append(f"{cid}: retained count does not match the step")
                if abs(row["fps"] / row["input_fps"] - steps[0]) > 1e-6:
                    errors.append(f"{cid}: FPS ratio {row['fps'] / row['input_fps']:.4f}"
                                  f" != retained step {steps[0]}")
        if abs(row["frame_span_seconds"] - row["input_span_seconds"]) > 1e-6:
            errors.append(f"{cid}: VFI endpoints and FPS disagree on the time span")
    return errors


def _pixel_errors(row, inputs, gts):
    """Checks that need the decoded pixels: provenance and, for VFI, identity."""
    cid = row["case_id"]
    errors = []
    if _pixel_digest(gts) != row["pixel_digest_gt"]:
        errors.append(f"{cid}: gt pixels do not match the manifest digest")
    if _pixel_digest(inputs) != row["pixel_digest_input"]:
        errors.append(f"{cid}: input pixels do not match the manifest digest")
    if row["kind"] == "vfi":
        retained = row["retained_indices"]
        if len(retained) == len(inputs) and all(0 <= i < len(gts) for i in retained):
            for position, index in enumerate(retained):
                if not np.array_equal(inputs[position], gts[index]):
                    errors.append(f"{cid}: input frame {position} is not GT frame {index}")
                    break
    return errors


def audit_dataset(root):
    """Re-read every row; a declared geometry that the pixels contradict fails.

    Three layers, because each catches a different lie: fields (a row that names
    a protocol but omits what it measured), cross-field invariants (a row whose
    own numbers contradict each other), and pixels (a manifest edited after the
    frames were written, or an input that is not the GT frames it claims).
    """
    root = Path(root)
    errors, warnings = [], []
    try:
        rows = load_manifest(root, resolve=False)
        protocol = json.loads((root / PROTOCOL).read_text())
    except (OSError, json.JSONDecodeError) as error:
        return {"dataset": str(root), "ready": False,
                "errors": [f"{type(error).__name__}: {error}"], "warnings": []}
    if not isinstance(protocol, dict):
        return {"dataset": str(root), "ready": False,
                "errors": [f"protocol.json is {type(protocol).__name__}, not an object"],
                "warnings": []}
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        errors.append(f"protocol_version {protocol.get('protocol_version')!r} "
                      f"!= {PROTOCOL_VERSION!r}")
    if protocol.get("same_resolution") is not False or protocol.get("same_fps") is not False:
        errors.append("protocol.json must declare same_resolution=false and same_fps=false")
    if protocol.get("protocols") != PROTOCOLS:
        errors.append(f"protocol.json protocols {protocol.get('protocols')!r} "
                      f"!= {PROTOCOLS!r}")
    if not rows:
        errors.append("manifest has no rows")
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"<row {index}>: row is not a JSON object")
            continue
        cid = row.get("case_id")
        if not cid or cid in seen:
            errors.append(f"case_id missing or duplicated: {cid!r}")
            continue
        seen.add(cid)
        try:
            row_errors = _row_errors(row, index)
        except Exception as error:  # noqa: BLE001 - a malformed row is a finding
            errors.append(f"{cid}: malformed row: {type(error).__name__}: {error}")
            continue
        if row_errors:
            errors.extend(row_errors)
            continue
        source = Path(row["source_path"])
        if not source.exists():
            warnings.append(f"{cid}: source file not found ({source})")
        else:
            try:
                source_frames, _ = read_media(source)
                if _pixel_digest(source_frames) != row["source_digest"]:
                    errors.append(f"{cid}: source pixels do not match the manifest digest")
            except (OSError, ValueError) as error:
                errors.append(f"{cid}: source unreadable: {type(error).__name__}: {error}")
        try:
            inputs, input_fps = read_media(root / row["degraded_path"])
            gts, gt_fps = read_media(root / row["gt_path"])
        except (OSError, ValueError) as error:
            errors.append(f"{cid}: {type(error).__name__}: {error}")
            continue
        if not inputs or not gts:
            errors.append(f"{cid}: empty frame sequence")
            continue
        if len(inputs) != row["input_frame_count"]:
            errors.append(f"{cid}: input frame count {len(inputs)} != "
                          f"{row['input_frame_count']}")
        if len(gts) != row["frame_count"]:
            errors.append(f"{cid}: gt frame count {len(gts)} != {row['frame_count']}")
        if list(gts[0].shape) != row["shape"]:
            errors.append(f"{cid}: gt shape {list(gts[0].shape)} != {row['shape']}")
        if list(inputs[0].shape) != row["input_shape"]:
            errors.append(f"{cid}: input shape {list(inputs[0].shape)} != "
                          f"{row['input_shape']}")
        if abs(input_fps - row["input_fps"]) > 1e-6:
            errors.append(f"{cid}: input fps {input_fps} != {row['input_fps']}")
        if abs(gt_fps - row["fps"]) > 1e-6:
            errors.append(f"{cid}: gt fps {gt_fps} != {row['fps']}")
        errors.extend(_pixel_errors(row, inputs, gts))
    declared = protocol.get("kinds") or []
    actual = sorted({row.get("kind") for row in rows
                     if isinstance(row, dict) and row.get("kind")})
    if sorted(declared) != actual:
        errors.append(f"protocol.json kinds {declared!r} != manifest kinds {actual!r}")
    counts = protocol.get("counts") or {}
    for kind in actual:
        actual_count = sum(isinstance(row, dict) and row.get("kind") == kind
                           for row in rows)
        if counts.get(kind) != actual_count:
            errors.append(f"protocol.json counts[{kind!r}] {counts.get(kind)} "
                          f"!= {actual_count}")
    report = {"dataset": str(root), "protocol_version": protocol.get("protocol_version"),
              "rows": len(rows), "ready": not errors,
              "errors": errors, "warnings": warnings}
    try:
        (root / AUDIT).write_text(json.dumps(report, indent=2))
    except OSError as error:
        warnings.append(f"could not write {AUDIT}: {error}")
    return report

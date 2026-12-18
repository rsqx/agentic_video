"""Configuration, hashing, leakage checks and resumable artifact directories.

Every standard test writes the same artifact set and refuses to mix protocols:

    protocol.json        what was tested, under which protocol
    resolved_config.yaml the effective agent configuration after overlays
    provenance.json      checkpoint/config/manifest hashes actually used
    <records>.jsonl      one record per case, appended as it completes
    metrics.json         grouped metrics (written by ``reporting``)
    failures.jsonl       cases that could not be produced or measured
    report.md            human-readable report (written by ``reporting``)

Resuming appends to an existing run only after the stored protocol, resolved
config and provenance hashes match. A drifted run is refused rather than
silently mixing results produced under different settings.

Nothing in this module loads a model, touches a GPU or downloads anything.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[3]

# Artifact names are fixed so a consumer never has to guess.
PROTOCOL = "protocol.json"
RESOLVED_CONFIG = "resolved_config.yaml"
PROVENANCE = "provenance.json"
METRICS = "metrics.json"
REPORT = "report.md"
FAILURES = "failures.jsonl"
RECORDS = "records.jsonl"

TEST_MODES = ("formal", "smoke")
SUITE_KINDS = ("identifier", "assessor", "system")


class ProtocolError(RuntimeError):
    """A test request violates the protocol; formal results must not be produced."""


# --- hashing and JSON -------------------------------------------------------


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path, suffixes=None):
    """Hash a directory deterministically (sorted relative paths + contents).

    Missing intermediate files are part of the digest, so an adapter directory
    that gained or lost a shard yields a different value.
    """
    path = Path(path)
    if path.is_file():
        return file_sha256(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()
                   and (suffixes is None or p.suffix.lower() in suffixes))
    if not files:
        raise FileNotFoundError(f"No files under {path}")
    for file in files:
        relative = file.relative_to(path).as_posix()
        digest.update(relative.encode() + b"\0")
        digest.update(file_sha256(file).encode() + b"\n")
    return digest.hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False, sort_keys=False) + "\n")


def read_jsonl(path):
    rows, bad = [], []
    path = Path(path)
    if not path.is_file():
        return rows, bad
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            bad.append({"line": number, "error": str(error)})
    return rows, bad


def record_identity(row):
    """Stable key for a persisted record, for resume and duplicate detection.

    Identifier/system cases carry an ``id``. Assessor predictions are keyed by
    the source row (video, filename, MOS) because two corpora may reuse a
    filename and the label is part of the comparison.
    """
    if row.get("id") is not None:
        return row["id"]
    return f"{row.get('video')}|{row.get('filename')}|{row.get('mos')}"


def read_records(path):
    """Completed records keyed by case identity; torn trailing lines are ignored.

    A crash between ``write`` and ``fsync`` can leave a partial final line. It is
    reported through the caller's failure handling, never counted as a record.
    """
    rows, bad = read_jsonl(path)
    keyed, duplicates = {}, []
    for row in rows:
        identity = record_identity(row)
        if identity in keyed:
            duplicates.append(identity)
        keyed[identity] = row
    return keyed, bad, duplicates


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


# --- configuration ----------------------------------------------------------


def load_benchmark_config(path=None):
    path = Path(path) if path else ROOT / "configs/benchmark_standard.yaml"
    path = path.expanduser().resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ProtocolError(f"Benchmark config must be a mapping: {path}")
    config["_path"] = str(path)
    config["_sha256"] = file_sha256(path)
    return config


def _resolve(_root, value):
    """Expand ``~``/env vars and anchor relative paths at the project root."""
    import os
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path if path.is_absolute() else (_root / path)


def load_identifier_config(path):
    """Load an exported ``identifier.yaml`` and resolve its asset paths.

    Mirrors ``scripts/eval/evaluate_identifier.py``: relative model/adapter paths are
    anchored at ``project_root`` (the exported file itself only stores absolute
    paths today, but the same rule keeps hand-written overlays usable).
    """
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or not isinstance(config.get("identifier"), dict):
        raise ProtocolError(f"Identifier config requires an 'identifier' mapping: {path}")
    cfg = dict(config["identifier"])
    if cfg.get("type") != "qwen_vl_local" or cfg.get("schema") != "video8":
        raise ProtocolError("Identifier evaluation requires the real video8 qwen_vl_local model")
    root = Path(config.get("project_root", ROOT)).expanduser().resolve()
    for key in ("model_path", "lora_path", "processor_path"):
        if cfg.get(key):
            cfg[key] = str(_resolve(root, cfg[key]).resolve())
    return cfg, path, root


def load_assessor_config(path):
    """Assessor overlay for ``baseline.config.load_config`` (no LLM/backends needed)."""
    path = Path(path).expanduser().resolve()
    overlay = yaml.safe_load(path.read_text())
    if not isinstance(overlay, dict) or not isinstance(overlay.get("assessor"), dict):
        raise ProtocolError(f"Assessor config requires an 'assessor' mapping: {path}")
    return dict(overlay["assessor"]), path


# --- protocol artifact ------------------------------------------------------


def build_protocol(kind, *, mode, dataset, model, protocol=None, metrics=(),
                   selection_data=None, test_protocol=None, extra=None):
    """Assemble the JSON-serializable protocol record and validate its invariants.

    ``mode`` is ``formal`` or ``smoke``. A formal protocol must name a dataset
    that is not a model-selection split; the caller passes ``selection_data``
    (where the checkpoint was chosen) so that fact is recorded next to the data.
    """
    if kind not in SUITE_KINDS:
        raise ProtocolError(f"Unknown suite kind: {kind}")
    if mode not in TEST_MODES:
        raise ProtocolError(f"mode must be one of {TEST_MODES}")
    if not isinstance(dataset, dict):
        raise ProtocolError("protocol.dataset must be a mapping")
    record = {
        "schema": 1,
        "kind": kind,
        "mode": mode,
        "dataset": dataset,
        "model": model,
        "metrics": list(metrics),
        "selection_data": selection_data,
        "test_protocol": test_protocol,
        "extra": extra or {},
        # A test suite never trains and never selects a checkpoint.
        "training": False,
        "checkpoint_selection_used_test": False,
    }
    if kind == "assessor" and mode == "formal":
        role = dataset.get("role")
        if role not in ("test", "external_test", "independent", "validation"):
            # "val" is the most common mistake: FineVD val selected run2/run4.
            raise ProtocolError(
                f"Assessor formal testing requires independent data, got role={role!r}. "
                "Validation data must be reported as 'validation', never as an independent test.")
        if role == "validation":
            # Allowed, but every artifact must call it validation. The checkpoint
            # may have been selected on this split, so it is not a held-out test.
            record["dataset"] = {**dataset, "reported_as": "validation"}
            record["extra"].setdefault("dataset_role_warning",
                                       "validation split, not an independent test")
    return record


# --- run directory ----------------------------------------------------------


class RunDirectory:
    """A fresh or resumable artifact directory with strict drift checks."""

    def __init__(self, path, *, resume=False):
        self.path = Path(path).expanduser().resolve()
        self.resume = bool(resume)

    # paths
    def file(self, name):
        return self.path / name

    def exists(self):
        return self.path.is_dir() and self.file(PROTOCOL).is_file()

    def initialize(self, protocol, resolved_config, provenance):
        """Create the directory, or verify an existing one matches exactly."""
        if not self.exists():
            if self.path.exists():
                # An empty/garbage directory must not be adopted silently.
                leftovers = [p.name for p in self.path.iterdir()]
                if leftovers:
                    raise ProtocolError(
                        f"Refusing to write into a non-run directory: {self.path} ({leftovers})")
            self.path.mkdir(parents=True, exist_ok=True)
            write_json(self.file(PROTOCOL), protocol)
            self.file(RESOLVED_CONFIG).write_text(
                yaml.safe_dump(resolved_config, sort_keys=False))
            write_json(self.file(PROVENANCE), provenance)
            return {"fresh": True}
        if self.resume:
            self._check_drift(protocol, resolved_config, provenance)
            return {"fresh": False}
        raise ProtocolError(f"Run directory already exists; pass --resume to continue: {self.path}")

    def _check_drift(self, protocol, resolved_config, provenance):
        stored_protocol = json.loads(self.file(PROTOCOL).read_text())
        stored_provenance = json.loads(self.file(PROVENANCE).read_text())
        stored_config = yaml.safe_load(self.file(RESOLVED_CONFIG).read_text())
        if stored_protocol != protocol:
            raise ProtocolError("Stored protocol.json differs from the requested protocol; "
                                "use a fresh directory instead of mixing protocols")
        if stored_config != json.loads(json.dumps(resolved_config, default=str)):
            raise ProtocolError("Stored resolved_config.yaml differs from the requested config")
        if _hash_view(stored_provenance) != _hash_view(provenance):
            raise ProtocolError("Stored provenance hashes differ from the current assets "
                                "(checkpoint, adapter, processor, manifest or config changed)")

    # record appending with crash-safe ordering
    def append(self, name, record):
        path = self.file(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            import os
            os.fsync(stream.fileno())

    def read_records(self, name=RECORDS):
        return read_records(self.file(name))

    def failures(self):
        return self.file(FAILURES)

    def append_failure(self, record):
        self.append(FAILURES, record)


def _hash_view(provenance):
    """The subset of provenance that must not drift between resumed runs.

    Timings, durations and free-text notes are excluded; every content hash and
    the protocol-relevant settings are included.
    """
    def walk(node):
        if isinstance(node, dict):
            return {key: walk(value) for key, value in node.items()
                    if key not in ("timing", "duration_seconds", "started_at", "finished_at",
                                   "elapsed_seconds", "notes")}
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node
    return walk(provenance)


# --- provenance -------------------------------------------------------------


def asset_provenance(path, *, kind="dir"):
    """Describe one asset path; ``None`` when it is not configured."""
    if not path:
        return None
    path = Path(path).expanduser().resolve()
    if not path.exists():
        return {"path": str(path), "exists": False}
    digest = tree_sha256(path) if (kind == "dir" and path.is_dir()) else file_sha256(path)
    return {"path": str(path), "exists": True, "sha256": digest,
            "bytes": sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
            if path.is_dir() else path.stat().st_size}


def identifier_provenance(cfg, config_path):
    assets = {}
    for key, kind in (("model_path", "dir"), ("lora_path", "dir"), ("processor_path", "dir")):
        assets[key] = asset_provenance(cfg.get(key), kind=kind)
    training = Path(config_path).parent / "training.json"
    metadata = json.loads(training.read_text()) if training.is_file() else {}
    return {
        "config": {"path": str(config_path), "sha256": file_sha256(config_path)},
        "assets": assets,
        # The checkpoint's own training provenance, when it survived export.
        "checkpoint_training": metadata or None,
        "identifier_settings": {k: cfg.get(k) for k in
                                ("type", "schema", "dtype", "sample_stride", "max_video_frames",
                                 "reference_fps", "min_pixels", "max_pixels", "max_new_tokens",
                                 "max_parse_attempts", "severity_levels", "degradations")},
    }


def assessor_provenance(cfg, config_path, *, selection=None, manifests=()):
    assets = {}
    for key, kind in (("model_path", "dir"), ("spatial_model_path", "dir"),
                      ("motion_model_path", "file"), ("regression_checkpoint", "file"),
                      ("lora_path", "dir"), ("spatial_lora_path", "dir"),
                      ("processor_path", "dir")):
        assets[key] = asset_provenance(cfg.get(key), kind=kind)
    manifest_rows = {}
    for path in manifests:
        path = Path(path).expanduser().resolve()
        rows, bad = read_jsonl(path)
        manifest_rows[str(path)] = {"sha256": file_sha256(path), "rows": len(rows),
                                    "malformed_lines": bad}
    return {
        "config": {"path": str(config_path), "sha256": file_sha256(config_path)},
        "assets": assets,
        "manifests": manifest_rows,
        "selection": selection,
        "assessor_settings": {k: cfg.get(k) for k in
                              ("type", "dtype", "sample_frames", "motion_frames", "score_range",
                               "spatial_encoder", "language_backend")},
    }


# --- dataset / leakage checks -----------------------------------------------


def label_key(source_id, source_sha256, source_video=None):
    """Identity used to decide whether two rows share a source.

    The handler content hash is the primary key. When only a path is known
    (a raw test manifest without hashes) the resolved path is used instead, so
    aliases under a different name are still treated as one group.
    """
    if source_sha256:
        return f"sha256:{source_sha256}"
    if source_video:
        return f"path:{Path(source_video).expanduser().resolve()}"
    return f"id:{source_id}"


def groups_overlap(left_keys, right_keys):
    return sorted(set(left_keys) & set(right_keys))


def source_groups(rows):
    """Map source key -> list of row ids, for grouped bootstrap and reporting."""
    groups = {}
    for row in rows:
        key = label_key(row.get("source_id"), row.get("source_sha256"), row.get("source_video"))
        groups.setdefault(key, []).append(row.get("id"))
    return groups


def leakage_report(*, test_rows, training_manifests, allowed_shared=()):
    """Block formal testing when a test source also appears in training/selection.

    ``training_manifests`` maps a label (e.g. ``train``) to ``(rows, path)``.
    ``allowed_shared`` names the manifest labels (normally the test split's own
    hash) that may legitimately contain the same source objects.
    """
    test_fields = {field: {row[field] for row in test_rows if row.get(field)}
                   for field in ("source_id", "source_group", "source_sha256", "source_video", "video")}
    findings = []
    for name, (rows, path) in training_manifests.items():
        if name in allowed_shared:
            continue
        for field, values in test_fields.items():
            if not values:
                continue
            overlap = values & {row[field] for row in rows if row.get(field)}
            if overlap:
                findings.append({"against": name, "field": field, "path": str(path),
                                 "count": len(overlap), "examples": sorted(overlap)[:5]})
    return {"leakage_detected": bool(findings), "findings": findings,
            "test_sources": len(source_groups(test_rows)),
            "checked_against": [name for name in training_manifests if name not in allowed_shared]}


def check_identifier_disjoint(test_dataset, other_datasets):
    """Delegate to the project's own invariant checker (five identity fields)."""
    from baseline.data.identifier import assert_disjoint
    assert_disjoint(test_dataset, *[d for d in other_datasets if d is not None])


def test_mode_from(max_samples, *, formal_flag=False):
    """A limited evaluation can never claim to be a formal full test."""
    if max_samples is not None and formal_flag:
        raise ProtocolError("--max-samples selects a smoke subset; it cannot be a formal test")
    return "smoke" if max_samples is not None else "formal"


def identifier_manifest_protocol(manifest):
    """Read the dataset's own protocol.json (synthesis recipe) if present."""
    path = Path(manifest).expanduser().resolve().parent / "protocol.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


# --- preflight --------------------------------------------------------------

# The shipped configs are what the report claims was tested. A reference to a
# deleted checkpoint is a hard error: results from a replaced asset cannot be
# presented as results for the named model.
FORBIDDEN_REFERENCES = ("epoch-015", "e015")


def _check_path(item, findings):
    """Record one path's existence; returns its resolved string or ``None``."""
    if not item:
        return None
    path = Path(item).expanduser().resolve()
    if not path.exists():
        findings.append({"code": "missing_path", "path": str(path), "severity": "error"})
        return str(path)
    return str(path)


def _check_identifier(config, findings):
    manifest_protocol = identifier_manifest_protocol
    entry = config["identifier"]
    result = {"name": entry.get("name"), "config": entry.get("config")}
    if not entry.get("config"):
        findings.append({"code": "missing_identifier_config", "severity": "error"})
        return result
    try:
        cfg, config_path, root = load_identifier_config(entry["config"])
    except (ProtocolError, OSError, ValueError) as error:
        findings.append({"code": "invalid_identifier_config", "detail": str(error),
                         "severity": "error"})
        return result
    result["resolved_config"] = str(config_path)
    result["config_sha256"] = file_sha256(config_path)
    result["project_root"] = str(root)
    for key in ("model_path", "lora_path", "processor_path"):
        value = _check_path(cfg.get(key), findings)
        result[key] = value
        if key == "lora_path" and value:
            if not (Path(value) / "adapter_config.json").is_file():
                findings.append({"code": "adapter_incomplete", "path": value,
                                 "detail": "adapter_config.json missing", "severity": "error"})
            if "epoch-015" in value or any(token in value.split("/") for token in FORBIDDEN_REFERENCES):
                findings.append({"code": "forbidden_checkpoint", "path": value,
                                 "detail": "epoch-015 was deleted and must not be used",
                                 "severity": "error"})
    if cfg.get("type") != "qwen_vl_local" or cfg.get("schema") != "video8":
        findings.append({"code": "identifier_schema", "detail": "expected qwen_vl_local/video8",
                         "severity": "error"})
    levels = cfg.get("severity_levels") or ["none", "low", "medium", "high"]
    result["label_protocol"] = {
        "schema": cfg.get("schema"),
        "levels": levels,
        "degradations": cfg.get("degradations"),
        # The absent label is whichever level sits first in the declared list;
        # the four-level scale calls it "none", the legacy one "very low".
        "present_definition": f"level != {levels[0]!r}",
        "paper_four_level_remap": list(levels) == ["none", "low", "medium", "high"],
    }

    manifest = entry.get("manifest")
    result["manifest"] = _check_path(manifest, findings)
    if manifest and Path(manifest).expanduser().resolve().is_file():
        resolved = Path(manifest).expanduser().resolve()
        result["manifest_sha256"] = file_sha256(resolved)
        rows, bad = read_jsonl(resolved)
        result["manifest_rows"] = len(rows)
        result["manifest_malformed_lines"] = bad
        result["split"] = sorted({row.get("split") for row in rows if row.get("split")})
        result["synthesis_protocol"] = manifest_protocol(resolved)
        # Leakage: a formal run must keep test sources out of train/val.
        from baseline.data.identifier import IdentifierDataset
        try:
            test_dataset = IdentifierDataset(resolved)
        except (ValueError, FileNotFoundError) as error:
            findings.append({"code": "identifier_manifest_invalid", "detail": str(error),
                             "severity": "error"})
            return result
        metadata = {name: entry.get(f"{name}_manifest") or _training_manifest(config_path, name)
                    for name in ("train", "val")}
        leakage = {"checked": {}, "detected": False, "findings": []}
        for name, other in metadata.items():
            if not other:
                continue
            path = Path(other).expanduser().resolve()
            result[f"{name}_manifest"] = str(path)
            if not path.is_file():
                findings.append({"code": "missing_split_manifest", "path": str(path),
                                 "split": name, "severity": "error"})
                continue
            try:
                other_dataset = IdentifierDataset(path)
                from baseline.data.identifier import assert_disjoint
                assert_disjoint(test_dataset, other_dataset)
                leakage["checked"][name] = {"path": str(path), "sha256": file_sha256(path),
                                            "rows": len(other_dataset.rows), "disjoint": True}
            except (ValueError, FileNotFoundError) as error:
                leakage["detected"] = True
                leakage["findings"].append({"split": name, "path": str(path),
                                            "detail": str(error)})
                findings.append({"code": "source_leakage", "split": name,
                                 "detail": str(error), "severity": "error"})
        result["leakage"] = leakage
        # Selection provenance: whether the checkpoint was chosen on this test set.
        training = config_path.parent / "training.json"
        metadata_json = json.loads(training.read_text()) if training.is_file() else {}
        result["checkpoint_training"] = {
            "export": str(training) if training.is_file() else None,
            "test_used_for_selection": metadata_json.get("test_used_for_selection"),
            "smoke_run": metadata_json.get("smoke_run"),
            "train_manifest": metadata_json.get("train_manifest"),
            "val_manifest": metadata_json.get("val_manifest"),
            "test_manifest": metadata_json.get("test_manifest"),
        }
        if metadata_json.get("test_used_for_selection") not in (False, None):
            findings.append({"code": "selection_on_test", "detail": "checkpoint export says "
                             "the test split was used for selection", "severity": "error"})
    if entry.get("unseen_audit"):
        audit_path = Path(entry["unseen_audit"]).expanduser().resolve()
        result["unseen_audit"] = {"path": str(audit_path), "exists": audit_path.is_file()}
        if audit_path.is_file():
            audit = json.loads(audit_path.read_text())
            result["unseen_audit"].update(accepted=audit.get("accepted"),
                                          ready=audit.get("ready"),
                                          protocol=audit.get("protocol"),
                                          errors=(audit.get("errors") or [])[:5])
            if not audit.get("accepted"):
                findings.append({"code": "unseen_audit_not_accepted", "path": str(audit_path),
                                 "severity": "warning",
                                 "detail": "unseen combinations may not be reported as unseen"})
    result["mode"] = "formal (no sample limit); smoke runs must pass --max-samples"
    return result


def _training_manifest(config_path, split):
    training = Path(config_path).parent / "training.json"
    if not training.is_file():
        return None
    return json.loads(training.read_text()).get(f"{split}_manifest")


def _check_assessor(entry, label, findings):
    """Paths, selection provenance, MOS scale and leakage for one MOS backend."""
    result = {"name": entry.get("name"), "config": entry.get("config"),
              "manifest": entry.get("manifest"), "role": entry.get("role")}
    if not entry.get("config"):
        findings.append({"code": "missing_assessor_config", "label": label, "severity": "error"})
        return result
    try:
        cfg, config_path = load_assessor_config(entry["config"])
    except (ProtocolError, OSError, ValueError) as error:
        findings.append({"code": "invalid_assessor_config", "label": label,
                         "detail": str(error), "severity": "error"})
        return result
    result["resolved_config"] = str(config_path)
    result["config_sha256"] = file_sha256(config_path)
    result["backend"] = cfg.get("type")
    for key in ("model_path", "spatial_model_path", "motion_model_path",
                "regression_checkpoint", "lora_path", "spatial_lora_path"):
        _check_path(cfg.get(key), findings)
        result[key] = cfg.get(key)
    if cfg.get("regression_checkpoint") and not Path(cfg["regression_checkpoint"]).is_file():
        findings.append({"code": "missing_regression_checkpoint",
                         "path": cfg["regression_checkpoint"], "severity": "error"})
    if cfg.get("type") not in ("internlm_local", "internlm_lora", "finevq_local"):
        findings.append({"code": "assessor_backend", "detail": f"untrained backend {cfg.get('type')}",
                         "severity": "error"})

    manifest = entry.get("manifest")
    if not manifest:
        findings.append({"code": "missing_assessor_manifest", "label": label, "severity": "error"})
        return result
    path = Path(manifest).expanduser().resolve()
    if not path.is_file():
        findings.append({"code": "missing_path", "path": str(path), "severity": "error"})
        return result
    rows, bad = read_jsonl(path)
    result.update(manifest=str(path), manifest_sha256=file_sha256(path),
                  manifest_rows=len(rows), malformed_lines=bad)
    values = [row.get("mos") for row in rows if isinstance(row.get("mos"), (int, float))]
    declared = entry.get("mos_range", [0, 100])
    scale = {"range": declared, "observed": [min(values), max(values)] if values else None,
             "rows_without_mos": len(rows) - len(values)}
    result["mos_scale"] = scale
    if values and (scale["observed"][0] < declared[0] or scale["observed"][1] > declared[1]):
        findings.append({"code": "mos_scale_mismatch", "label": label,
                         "detail": f"observed {scale['observed']} outside declared {declared}",
                         "severity": "error"})
    if scale["rows_without_mos"]:
        findings.append({"code": "manifest_missing_mos", "label": label,
                         "count": scale["rows_without_mos"], "severity": "error"})

    role = entry.get("role")
    selection = entry.get("selection") or {}
    result["selection"] = selection
    if role == "validation":
        # Allowed, but it must be reported as validation, never as an independent test.
        result["reported_as"] = "validation"
        result["independent_test"] = False
        findings.append({"code": "validation_only", "label": label, "severity": "warning",
                         "detail": "this manifest selected the checkpoint or is not an "
                                   "independent test split; the report will say 'validation'"})
    elif role in ("test", "external_test", "independent"):
        result["reported_as"] = "test"
        result["independent_test"] = True
        if selection.get("selection_split") == "test":
            findings.append({"code": "selection_on_test", "label": label, "severity": "error",
                             "detail": "checkpoint was selected on the test split"})
    else:
        findings.append({"code": "unknown_role", "label": label, "role": role,
                         "severity": "error"})

    for train in entry.get("training_manifests") or []:
        train_path = Path(train["path"]).expanduser().resolve()
        if not train_path.is_file():
            findings.append({"code": "missing_training_manifest", "path": str(train_path),
                             "severity": "error"})
            continue
        train_rows, _ = read_jsonl(train_path)
        identities = {row.get("sha256") or row.get("source_id") or row.get("filename")
                      for row in train_rows}
        overlap = {row.get("sha256") or row.get("source_id") or row.get("filename")
                   for row in rows} & identities
        result.setdefault("leakage", {})[train.get("name", Path(train_path).stem)] = {
            "path": str(train_path), "rows": len(train_rows), "overlap": len(overlap),
            "examples": sorted(str(item) for item in overlap)[:5]}
        if overlap:
            findings.append({"code": "source_leakage", "label": label,
                             "against": train.get("name"), "count": len(overlap),
                             "severity": "error"})
    return result


def _check_system(entry, findings):
    result = {"name": entry.get("name")}
    for key in ("pipeline_config", "identifier_config", "assessor_config"):
        if entry.get(key):
            result[key] = _check_path(entry[key], findings)
    if not entry.get("pipeline_config"):
        findings.append({"code": "missing_pipeline_config", "severity": "error"})
    dataset = entry.get("dataset") or {}
    provided = [key for key in ("manifest", "geometry_manifest", "gt_sources")
                if dataset.get(key)]
    result["dataset_sources"] = provided
    if len(provided) > 1:
        findings.append({"code": "conflicting_dataset_sources", "severity": "error",
                         "detail": f"choose exactly one of {provided}"})
    if dataset.get("geometry_manifest"):
        # An audited gt_geometry_v1 dataset (SR or VFI). It is a different
        # protocol, not a variant of gt_composite_v1: the input differs from GT
        # on exactly one axis and the scorer aligns it explicitly.
        path = Path(str(dataset["geometry_manifest"])).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        result["gt_dataset"] = {"manifest": str(path), "exists": path.is_file(),
                                "protocol_version": "gt_geometry_v1"}
        if not path.is_file():
            findings.append({"code": "no_geometry_dataset", "severity": "error",
                             "detail": f"geometry dataset manifest missing: {path}"})
        else:
            from baseline.benchmark import geometry_protocols as geometry
            try:
                audit = geometry.audit_dataset(path.parent)
                kinds = tuple(dataset.get("kinds") or tuple(geometry.PROTOCOLS))
                rows = geometry.load_manifest(path.parent)
                selected = [row for row in rows if row["kind"] in kinds]
                result["gt_dataset"].update({
                    "rows": len(rows),
                    "kinds": sorted({row["kind"] for row in selected}),
                    "selected_cases": len(selected),
                    "sources": len({row["source_id"] for row in selected}),
                    "ready": audit["ready"],
                    "audit_errors": audit["errors"][:5],
                })
                if not audit["ready"]:
                    findings.append({"code": "geometry_dataset_not_ready",
                                     "severity": "error",
                                     "detail": audit["errors"][:5]})
                if not selected:
                    findings.append({"code": "no_cases_in_kinds", "severity": "error",
                                     "detail": f"kinds {kinds} are empty in {path}"})
            except Exception as error:  # noqa: BLE001 - unreadable is a finding
                findings.append({"code": "geometry_dataset_unreadable",
                                 "severity": "error",
                                 "detail": f"{type(error).__name__}: {error}"})
    elif dataset.get("manifest"):
        # An audited gt_composite_v1 dataset replaces the in-suite degradation.
        path = Path(str(dataset["manifest"])).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        result["gt_dataset"] = {"manifest": str(path), "exists": path.is_file()}
        if not path.is_file():
            findings.append({"code": "no_gt_dataset", "severity": "error",
                             "detail": f"dataset manifest missing: {path}"})
        else:
            from baseline.benchmark import gt_dataset as dataset_module
            try:
                rows = dataset_module.load_manifest(path)
                cells = tuple(dataset.get("cells")
                              or ("test_seen_combo", "test_unseen_combo"))
                selected = [row for row in rows if row["split"] in cells]
                result["gt_dataset"].update({
                    "rows": len(rows), "cells": list(cells),
                    "selected_cases": len(selected),
                    "sources": len({row["source_sha256"] for row in selected}),
                    "unseen_combinations": sum(not row["combo_seen"] for row in selected),
                })
                if not selected:
                    findings.append({"code": "no_cases_in_cells", "severity": "error",
                                     "detail": f"cells {cells} are empty in {path}"})
                if any(row["frame_count"] != int(dataset.get("frames", 16))
                       for row in selected):
                    findings.append({"code": "frame_window_mismatch", "severity": "error",
                                     "detail": "dataset.frames disagrees with the manifest"})
                allowed = {"noise", "blur", "compression", "rain", "haze", "dark"}
                outside = sorted({op for row in selected for op in row["operations"]} - allowed)
                if outside:
                    findings.append({"code": "recipe_outside_protocol", "operations": outside,
                                     "severity": "error"})
            except Exception as error:  # noqa: BLE001 - an unreadable dataset is a finding
                findings.append({"code": "gt_dataset_unreadable", "severity": "error",
                                 "detail": f"{type(error).__name__}: {error}"})
    elif dataset.get("gt_sources"):
        # One glob or a list of globs; a bare string is split nowhere, so a
        # list entry is what the suite's own builder expects.
        patterns = dataset["gt_sources"]
        if isinstance(patterns, str):
            patterns = [patterns]
        sources = sorted({path for pattern in patterns for path in Path().glob(str(pattern))})
        result["gt_sources_found"] = len(sources)
        if not sources:
            findings.append({"code": "no_gt_sources", "severity": "error",
                             "detail": f"gt_sources glob matched nothing: {dataset.get('gt_sources')}"})
    else:
        findings.append({"code": "no_dataset_source", "severity": "error",
                         "detail": "dataset needs manifest, geometry_manifest or gt_sources"})
    recipes = dataset.get("recipes") or []
    allowed = {"noise", "blur", "compression", "rain", "haze", "dark"}
    outside = sorted({op for recipe in recipes for op in recipe.get("operations") or []} - allowed)
    result["recipes"] = [recipe.get("name") for recipe in recipes]
    result["outside_v1_protocol"] = outside
    if outside:
        findings.append({"code": "recipe_outside_protocol", "operations": outside,
                         "detail": "v1 covers same-size/same-FPS restoration only; SR and "
                                   "frame interpolation need separate protocols",
                         "severity": "error"})
    if (not dataset.get("manifest") and not dataset.get("geometry_manifest")
            and int(dataset.get("frames", 0)) < 8):
        # Only the synthesizing path needs a frame window; a prepared dataset
        # carries its own and declares it in its manifest.
        findings.append({"code": "clip_too_short", "severity": "error"})
    result["mode"] = ("smoke when --max-cases is given; formal requires "
                      f">={entry.get('min_formal_sources', 20)} sources")
    result["router"] = entry.get("router")
    if entry.get("router") not in (None, "offline") and not _llm_key_available(
            entry.get("router"), pipeline_config=entry.get("pipeline_config")):
        findings.append({"code": "router_backend_key_missing", "router": entry.get("router"),
                         "severity": "warning",
                         "detail": "the LLM router backend needs an API key in the environment"})
    return result


def severity_reachability_summary(pipeline_config):
    """Whether a ``state_change`` threshold can fire under the resolved config.

    Returns ``None`` when the pipeline is not using that scope, so a whole-clip
    or per-window run does not carry a meaningless field.
    """
    from baseline.agents.identifier import resolve_levels
    from baseline.orchestrator.local_restoration.windows import severity_reachability

    orchestrator = (pipeline_config or {}).get("orchestrator") or {}
    if orchestrator.get("planning_scope") != "state_change":
        return None
    rule = orchestrator.get("state_change") or {}
    agents = (pipeline_config or {}).get("agents") or {}
    levels = resolve_levels(agents.get("identifier") or {})
    router = agents.get("router") or {}
    trigger = router.get("trigger_level") or levels[min(2, len(levels) - 1)]
    return severity_reachability(
        levels, trigger_level=trigger,
        severity_delta=rule.get("severity_delta", 2),
        severity_direction=rule.get("severity_direction", "up"))


def _llm_key_available(backend, pipeline_config=None):
    """Whether the configured backend's key variable is set (never read the key).

    An online Router is named by its *pipeline type* (``deepseek_custom``), which
    is not necessarily a registry alias, so the name alone is not enough to find
    the key: fall back to the pipeline config's ``selected_llm_backend`` and
    finally to the ``CUSTOM`` block of ``configs/llm.yaml`` that the client
    actually reads.
    """
    import os
    try:
        registry = yaml.safe_load((ROOT / "configs/llm_backends.yaml").read_text())["backends"]
    except (OSError, KeyError, yaml.YAMLError):
        registry = {}
    if backend in registry:
        return bool(registry[backend].get("api_key_env")
                    and os.environ.get(registry[backend]["api_key_env"]))
    chosen = None
    if pipeline_config is not None:
        try:
            doc = yaml.safe_load(Path(pipeline_config).expanduser().read_text()) or {}
            chosen = doc.get("selected_llm_backend")
        except (OSError, yaml.YAMLError, TypeError):
            chosen = None
    if chosen in registry:
        return bool(registry[chosen].get("api_key_env")
                    and os.environ.get(registry[chosen]["api_key_env"]))
    try:
        block = (yaml.safe_load((ROOT / "configs/llm.yaml").read_text()) or {}).get("CUSTOM") or {}
    except (OSError, yaml.YAMLError):
        return False
    name = str(block.get("API_KEY", "")).strip()
    name = name[2:-1] if name.startswith("${") and name.endswith("}") else name
    return bool(name and os.environ.get(name))


def preflight(config, *, check_models=True):
    """Inspect everything the suites will read, without loading a model.

    Returns a report with ``ok`` (no errors), ``warnings_only`` and a list of
    findings. Formal testing must not start when ``ok`` is false. ``check_models``
    is accepted for symmetry with future probing; hashing never imports torch.
    """
    findings = []
    report = {"benchmark_config": {"path": config.get("_path"), "sha256": config.get("_sha256")},
              "code": {"version": "standard-tests-v1",
                       "scripts": sorted(p.name for p in (ROOT / "scripts").glob("*.py")),
                       "benchmark_modules": sorted(p.name for p in
                                                   (ROOT / "src/baseline/benchmark").glob("*.py"))},
              "check_models": check_models}
    if config.get("identifier"):
        report["identifier"] = _check_identifier(config, findings)
    if config.get("assessor"):
        report["assessor"] = _check_assessor(config["assessor"], "primary", findings)
    comparison = config.get("assessor_comparison")
    if comparison:
        block = {"name": comparison.get("name"), "runs": []}
        primary = config.get("assessor", {})
        for manifest in comparison.get("manifests") or [{"manifest": primary.get("manifest")}]:
            entry = {**comparison, **{k: v for k, v in manifest.items() if k != "manifests"},
                     "training_manifests": primary.get("training_manifests", []),
                     "selection": primary.get("selection"),
                     "mos_range": manifest.get("mos_range", primary.get("mos_range", [0, 100]))}
            block["runs"].append(_check_assessor(entry, f"comparison:{manifest.get('corpus')}",
                                                 findings))
        report["assessor_comparison"] = block
    if config.get("system"):
        report["system"] = _check_system(config["system"], findings)

    # Cross-suite consistency: the system suite must run the same checkpoints the
    # dedicated suites test, or the report would describe two different systems.
    ident = report.get("identifier") or {}
    system = report.get("system") or {}
    if system.get("identifier_config") and ident.get("resolved_config"):
        if Path(system["identifier_config"]).resolve() != Path(ident["resolved_config"]).resolve():
            findings.append({"code": "system_uses_other_identifier",
                             "detail": "system suite identifier config differs from the "
                                       "identifier suite", "severity": "warning"})
    assess = report.get("assessor") or {}
    if system.get("assessor_config") and assess.get("resolved_config"):
        if Path(system["assessor_config"]).resolve() != Path(assess["resolved_config"]).resolve():
            findings.append({"code": "system_uses_other_assessor",
                             "detail": "system suite assessor config differs from the assessor suite",
                             "severity": "warning"})

    errors = [item for item in findings if item.get("severity") == "error"]
    warnings = [item for item in findings if item.get("severity") == "warning"]
    report.update(
        ok=not errors,
        warnings_only=not errors and bool(warnings),
        errors=errors,
        warnings=warnings,
        # Formal testing is blocked by any error; smoke runs may still be useful.
        formal_test_allowed=not errors,
        note="preflight never loads a model, allocates GPU memory or downloads anything; "
             "it hashes the exact files the suites will read.",
    )
    return report

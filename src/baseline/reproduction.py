"""Immutable, credential-free evidence snapshots for reproduction runs."""
import hashlib
from collections import Counter
import json
from pathlib import Path
import platform
import importlib.metadata


def fingerprint(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    before = path.stat()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Asset changed during freeze: {path}")
    return {"path": str(path), "bytes": after.st_size, "sha256": digest.hexdigest()}


def freeze(config, rows, root, *, manifest, hash_assets=False):
    """Always hash source/data/agent adapters; optionally hash all base/tool weights.

    Inventory mode is explicitly weaker than a complete weight freeze. Never
    include llm_cfg, API keys or environment variable values in this artifact.
    """
    root = Path(root).resolve()
    paths = {Path(manifest).resolve()}
    for directory in ("src/baseline", "scripts", "configs", "requirements"):
        paths.update(p for p in (root / directory).rglob("*") if p.is_file()
                     and p.suffix in (".py", ".yaml", ".yml", ".txt") and p.name != "llm.yaml")
    for name in ("pyproject.toml", "AGENTS.md", "CLAUDE.md"):
        if (root / name).is_file():
            paths.add(root / name)
    for row in rows:
        for key in ("input", "gt"):
            path = Path(row[key])
            paths.update(path.rglob("*") if path.is_dir() else [path])
    assets = set()
    for name in ("identifier", "assessor"):
        agent = config["agents"][name]
        for key in ("model_path", "spatial_model_path", "motion_model_path", "regression_checkpoint",
                    "lora_path", "spatial_lora_path", "processor_path"):
            if agent.get(key):
                p = Path(agent[key])
                if not p.exists():
                    raise FileNotFoundError(p)
                files = {f for f in p.rglob("*") if f.is_file()} if p.is_dir() else {p}
                (paths if key in ("regression_checkpoint", "lora_path", "spatial_lora_path", "processor_path") else assets).update(files)
    selected = {n for names in config["toolbox"]["image_tools"].values() for n in names}
    for name in selected:
        tool = config["toolbox"]["models"].get(name, {})
        if tool.get("repo"):
            repo = Path(tool["repo"])
            if not repo.is_absolute():
                repo = root / repo
            paths.update(repo.rglob("*.py"))
        for key in ("checkpoint", "raft_weights", "config", "architecture", "script"):
            if tool.get(key):
                p = Path(tool[key])
                if not p.is_absolute():
                    base = Path(tool.get("repo", root)) if key in ("config", "architecture", "script") else root
                    p = (base if base.is_absolute() else root / base) / p
                if not p.exists():
                    raise FileNotFoundError(p)
                assets.update(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else assets.add(p)
    paths = {p.resolve() for p in paths if p.is_file()}
    assets = {p.resolve() for p in assets} - paths
    if hash_assets:
        paths.update(assets)
    versions = {}
    for package in ("torch", "transformers", "peft", "numpy", "pyiqa", "opencv-python", "PyYAML"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"schema": 1, "weight_freeze": "full_sha256" if hash_assets else "inventory_only_for_base_and_tools",
            "strict_paper_reproduction": False, "python": platform.python_version(), "packages": versions,
            "files": [fingerprint(p) for p in sorted(paths)],
            "asset_inventory": [{"path": str(p), "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                                for p in sorted(assets)]}


def verify(snapshot):
    failures = []
    for row in snapshot["files"]:
        try:
            if fingerprint(row["path"])["sha256"] != row["sha256"]:
                failures.append(row["path"])
        except (OSError, RuntimeError):
            failures.append(row["path"])
    for row in snapshot.get("asset_inventory", []):
        try:
            stat = Path(row["path"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (row["bytes"], row["mtime_ns"]):
                failures.append(row["path"])
        except OSError:
            failures.append(row["path"])
    return {"ok": not failures, "changed_or_missing": failures, "weight_freeze": snapshot["weight_freeze"]}


def acceptance(records):
    """Execution evidence only; this cannot assert restoration quality or paper parity."""
    reasons = []
    if not records:
        reasons.append("No cases")
    trials = [t for r in records for t in r.get("trials", [])]
    if any(r.get("mode") != "model_agents" for r in records):
        reasons.append("Real model-agent mode not evidenced for every case")
    if any(r.get("status") != "complete" for r in records):
        reasons.append("Not all cases completed")
    if any("output_metrics" not in r for r in records):
        reasons.append("Missing output metrics")
    if not any(t.get("status") == "accepted" and t.get("verification") == "identifier" for t in trials):
        reasons.append("No accepted real restoration with Identifier verification")
    candidate_groups = [Counter((t.get("round"), t.get("task")) for t in r.get("trials", [])
                                if "assessment" in t) for r in records]
    if not any(any(count >= 2 for count in group.values()) for group in candidate_groups):
        reasons.append("No task in one round scored multiple candidates")
    if not any(t.get("action") == "rollback" for r in records for t in r.get("state_transitions", [])):
        reasons.append("Rollback not exercised; retain separate branch-test evidence")
    return {"execution_evidence_complete": not reasons, "reasons": reasons,
            "quality_validated": False, "paper_comparable": False}

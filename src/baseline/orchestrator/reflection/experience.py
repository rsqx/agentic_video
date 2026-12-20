"""Source-balanced marginal gains from validation-only reflection trajectories."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import warnings

from ..experience import PairedOrderExperience
from .lookahead import _ranks


def state(checks, levels, history):
    ranks = _ranks(checks, levels)
    if not ranks:
        return None
    return {"levels": list(levels), "severity": ranks, "history": list(history)}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _key(context, task, tool, parent=None):
    return json.dumps([context, task, tool, parent], sort_keys=True, allow_nan=False)


def extract(cases):
    """Keep both submitted and rejected candidates. A branch is scored as a pair."""
    records = []
    for case in cases:
        source = case.get("source_id")
        if case.get("split") != "val" or not source:
            raise ValueError("expected explicit validation split and source_id for every case")
        for trial in case["trials"]:
            context = trial.get("reflection_state")
            delta = trial.get("marginal_delta") or {}
            risk = trial.get("risk") or {}
            if (not context or trial.get("status") not in ("accepted", "rejected")
                    or not _number(delta.get("psnr")) or "retained" not in trial
                    or risk.get("status") not in ("measured", "partial")):
                continue
            branch = trial.get("lookahead") or {}
            records.append({
                "source_id": str(source), "case_id": case["id"], "split": "val",
                "window": trial.get("window"), "round": trial["round"],
                "state": context, "task": trial["task"], "tool": trial["tool"],
                "parent": branch.get("parent_tool"), "repair_task": branch.get("repair_task"),
                "retained": trial["retained"] and trial.get("coordination_committed", True),
                "status": trial["status"], "risk": risk, "gain_db": delta["psnr"],
                "ssim_delta": delta.get("ssim"), "seconds": (trial.get("seconds") or {}).get("tool"),
                "after": trial.get("verification_evaluations")})
    if not records:
        raise ValueError("no scored reflection trajectories with state and marginal PSNR")
    payload = {"kind": "reflection_validation", "schema_version": 1, "records": records}
    payload["content_sha256"] = PairedOrderExperience.checksum(payload)
    return payload


class ReflectionExperience:
    def __init__(self, policy):
        self.groups = defaultdict(lambda: defaultdict(list))
        self.minimum = policy.get("min_sources", 3)
        self.cost = policy.get("call_cost_db", 0.)
        self.digest = None
        path = policy.get("experience_path")
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text())
        except FileNotFoundError:
            warnings.warn(f"Missing reflection experience {path}, using rules", RuntimeWarning)
            return
        if (not isinstance(payload, dict) or payload.get("kind") != "reflection_validation"
                or payload.get("schema_version") != 1 or not isinstance(payload.get("records"), list)
                or payload.get("content_sha256") != PairedOrderExperience.checksum(payload)):
            raise ValueError("invalid reflection experience or checksum")
        self.digest = payload["content_sha256"]
        for row in payload["records"]:
            if (not isinstance(row, dict) or row.get("split") != "val"
                    or not isinstance(row.get("state"), dict)
                    or not all(isinstance(row.get(k), str) and row[k]
                               for k in ("source_id", "task", "tool"))
                    or not _number(row.get("gain_db")) or not isinstance(row.get("risk"), dict)):
                raise ValueError("invalid validation trajectory")
            key = _key(row["state"], row["task"], row["tool"], row.get("parent"))
            self.groups[key][row["source_id"]].append(row)

    def predict(self, context, task, tool, parent=None):
        if not context or not self.digest:
            return None
        groups = self.groups.get(_key(context, task, tool, parent), {})
        if len(groups) < self.minimum:
            return None
        values = [fmean(row["gain_db"] for row in rows) for rows in groups.values()]
        mean = fmean(values)
        margin = 2 * stdev(values) / math.sqrt(len(values))
        # This is a dispersion heuristic, not a calibrated probability.
        return {"sources": len(values), "gain_db": mean, "uncertainty_db": margin,
                "net_db": mean - self.cost, "confident": abs(mean - self.cost) > margin}

    def limits(self, context, trial, configured):
        """Tighten hard bounds using per-source peaks among improving examples."""
        if not context or not self.digest:
            return configured
        parent = (trial.get("lookahead") or {}).get("parent_tool")
        groups = self.groups.get(_key(context, trial["task"], trial["tool"], parent), {})
        limits = dict(configured)
        for name, ceiling in configured.items():
            peaks = []
            for rows in groups.values():
                values = [row["risk"].get(name) for row in rows if row["gain_db"] > 0]
                valid = [v for v in values if _number(v) and v >= 0]
                if valid:
                    peaks.append(max(valid))
            if len(peaks) >= self.minimum:
                quantile = sorted(peaks)[math.ceil(0.95 * len(peaks)) - 1]
                limits[name] = min(ceiling, quantile)
        return limits

    def stop(self, context, pending, candidates):
        """Abstain unless all remaining actions have reliably non-positive net gain."""
        if not self.digest or not context:
            return None
        estimates = []
        for task in pending:
            tools = candidates(task)
            if not tools:
                return None
            for tool in tools:
                estimate = self.predict(context, task, tool.tool_name)
                if not estimate or not estimate["confident"] or estimate["net_db"] > 0:
                    return None
                estimates.append({"task": task, "tool": tool.tool_name, **estimate})
        if estimates:
            return {"reason": "predicted_low_gain", "estimates": estimates}
        return None

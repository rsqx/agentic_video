"""Source-balanced marginal gains from validation-only reflection trajectories."""
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

from ..experience import PairedOrderExperience
from .lookahead import _ranks


def state(checks, levels, history):
    try:
        ranks = _ranks(checks, levels)
    except (TypeError, ValueError):
        return None
    if not ranks:
        return None
    return {"levels": list(levels), "severity": ranks, "history": list(history)}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _key(context, task, tool, parent=None):
    return json.dumps([context, task, tool, parent], sort_keys=True, allow_nan=False)


def _validate_record(row):
    if not isinstance(row, dict) or row.get("split") != "val":
        raise ValueError("invalid validation trajectory")
    context = row.get("state")
    if not context or not isinstance(context, dict):
        raise ValueError("missing reflection state")
    levels = context.get("levels")
    ranks = context.get("severity")
    history = context.get("history")
    if (not isinstance(levels, list) or len(levels) < 2
            or not all(isinstance(level, str) for level in levels)
            or len(set(levels)) != len(levels)
            or not isinstance(ranks, dict) or not ranks
            or any(type(rank) is not int or not 0 <= rank < len(levels) for rank in ranks.values())
            or not isinstance(history, list) or not all(isinstance(t, str) for t in history)):
        raise ValueError("invalid reflection state")
    if (not all(isinstance(row.get(k), str) and row[k] for k in ("source_id", "task", "tool"))
            or not _number(row.get("gain_db")) or not isinstance(row.get("risk"), dict)
            or type(row.get("retained")) is not bool):
        raise ValueError("invalid validation trajectory")


def extract(cases, protocol=None):
    """Keep both submitted and rejected candidates. A branch is scored as a pair."""
    records = []
    protocol_digest = PairedOrderExperience.checksum(protocol) if protocol else None
    for case in cases:
        pinned = "protocol_sha256" in case or (protocol and "assets_sha256" in protocol)
        if pinned and (not protocol_digest or case.get("protocol_sha256") != protocol_digest
                       or case.get("content_sha256") != PairedOrderExperience.checksum(case)):
            raise ValueError("incompatible trajectory protocol or corrupt case")
        source = case.get("source_id")
        if (case.get("split") != "val" or type(source) not in (str, int)
                or not str(source).strip()):
            raise ValueError("expected explicit validation split and source_id for every case")
        source = case.get("source_group") or source
        for trial in case["trials"]:
            context = trial.get("reflection_state")
            delta = trial.get("marginal_delta") or {}
            risk = trial.get("risk") or {}
            if (not context or trial.get("status") not in ("accepted", "rejected", "explored")
                    or not _number(delta.get("psnr")) or "retained" not in trial
                    or risk.get("status") not in ("measured", "partial")):
                continue
            branch = trial.get("lookahead") or {}
            records.append({
                "source_id": str(source), "case_id": case["id"], "split": "val",
                "window_complete": case.get("complete", True),
                "window": trial.get("window", case.get("window")), "round": trial["round"],
                "state": context, "task": trial["task"], "tool": trial["tool"],
                "parent": branch.get("parent_tool"), "repair_task": branch.get("repair_task"),
                "retained": trial["retained"] and trial.get("coordination_committed", True),
                "status": trial["status"], "risk": risk, "gain_db": delta["psnr"],
                "ssim_delta": delta.get("ssim"), "seconds": (trial.get("seconds") or {}).get("tool"),
                "after": trial.get("verification_evaluations")})
            _validate_record(records[-1])
            joint = trial.get("branch")
            if (trial["status"] == "explored" and joint
                    and joint["risk"].get("status") in ("measured", "partial")
                    and _number(joint["marginal_delta"].get("psnr"))):
                records.append({**records[-1], "state": joint["reflection_state"], "round": 1,
                                "parent": joint["parent_tool"], "task": joint["task"],
                                "repair_task": trial["task"], "risk": joint["risk"],
                                "gain_db": joint["marginal_delta"]["psnr"],
                                "ssim_delta": joint["marginal_delta"].get("ssim")})
                _validate_record(records[-1])
    if not records:
        raise ValueError("no scored reflection trajectories with state and marginal PSNR")
    payload = {"kind": "reflection_validation", "schema_version": 1, "records": records}
    if protocol is not None:
        payload["protocol"] = protocol
    payload["content_sha256"] = PairedOrderExperience.checksum(payload)
    return payload


class ReflectionExperience:
    def __init__(self, policy, *, payload=None):
        self.groups = defaultdict(lambda: defaultdict(list))
        self.minimum = policy.get("min_sources", 3)
        self.cost = policy.get("call_cost_db", 0.)
        self.risk_cost = policy.get("risk_cost_db", 0.)
        self.bounds = policy.get("risk_limits", {})
        self.digest = None
        path = policy.get("experience_path")
        if payload is None:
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
            _validate_record(row)
            key = _key(row["state"], row["task"], row["tool"], row.get("parent"))
            self.groups[key][row["source_id"]].append(row)

    def without_source(self, source):
        """Share immutable rows. Both predict() and limits() see only training sources."""
        from copy import copy

        subset = copy(self)
        subset.groups = {key: {s: rows for s, rows in group.items() if s != source}
                         for key, group in self.groups.items()}
        return subset

    def predict(self, context, task, tool, parent=None, *, calls=1):
        if not context or not self.digest:
            return None
        groups = self.groups.get(_key(context, task, tool, parent), {})
        if len(groups) < self.minimum:
            return None
        gains, risks, net_values = [], [], []
        for rows in groups.values():
            gain = fmean(row["gain_db"] for row in rows)
            losses = []
            for row in rows:
                values = [row["risk"].get(key) for key in self.bounds]
                if any(not _number(v) or v < 0 for v in values):
                    return None
                losses.append(any(v > bound for v, bound in zip(values, self.bounds.values())))
            risk_rate = fmean(losses)
            gains.append(gain)
            risks.append(risk_rate)
            net_values.append(gain - calls * self.cost - self.risk_cost * risk_rate)
        net = fmean(net_values)
        margin = 2 * stdev(net_values) / math.sqrt(len(net_values))
        # This is a dispersion heuristic, not a calibrated probability.
        return {"sources": len(gains), "gain_db": fmean(gains), "uncertainty_db": margin,
                "risk_rate": fmean(risks) if self.bounds else None,
                "net_db": net, "confident": abs(net) > margin}

    def limits(self, context, trial, configured):
        """Tighten hard bounds using per-source peaks among improving examples."""
        if not context or not self.digest:
            return configured
        parent = (trial.get("lookahead") or {}).get("parent_tool")
        groups = self.groups.get(_key(context, trial["task"], trial["tool"], parent), {})
        limits = dict(configured)
        current = trial.get("risk", {})
        motion = current.get("source_motion")
        coverage = current.get("alignment_coverage")

        def comparable(risk):
            # Match only input statistics, never candidate quality or GT.
            for key, value, tolerance in (("source_motion", motion, 0.02),
                                          ("alignment_coverage", coverage, 0.15)):
                if _number(value) and (not _number(risk.get(key))
                                       or abs(risk[key] - value) > tolerance):
                    return False
            return True

        for name, ceiling in configured.items():
            peaks = []
            for rows in groups.values():
                values = [row["risk"].get(name) for row in rows
                          if row["gain_db"] > 0 and comparable(row["risk"])]
                valid = [v for v in values if _number(v) and v >= 0]
                if valid:
                    peaks.append(max(valid))
            if len(peaks) >= self.minimum:
                quantile = sorted(peaks)[math.ceil(0.95 * len(peaks)) - 1]
                limits[name] = min(ceiling, quantile)
        return limits

    @staticmethod
    def decision(estimates):
        """One confident opportunity vetoes stopping, even with other unknowns."""
        known = [e for e in estimates if e and e["confident"]]
        if any(e["net_db"] > 0 for e in known):
            return "continue"
        if known and len(known) == len(estimates):
            return "stop"
        return "abstain"

    def forecast(self, context, pending, candidates, *, remaining=None, task_for=None,
                 failed_cache=(), version=None):
        """Before the parent runs, both calls in a repair path must be affordable."""
        if not self.digest or not context or remaining == 0:
            return {"decision": "abstain", "estimates": []}
        estimates = []

        def add(task, name, parent=None):
            result = self.predict(context, task, name, parent, calls=2 if parent else 1)
            estimates.append({"task": task, "tool": name, "parent": parent,
                              **(result or {"confident": False})})

        repairs = set()
        if task_for:
            for category, rank in context["severity"].items():
                if rank < len(context["levels"]) - 1:
                    repairs.add(task_for(category))
            repairs.difference_update(("super-resolution", "video_frame_interpolation"))
        for task in pending:
            tools = [t for t in candidates(task) if (version, task, t.tool_name) not in failed_cache]
            if not tools:
                estimates.append({"task": task, "confident": False})
            for tool in tools[:remaining]:
                add(task, tool.tool_name)
                # The MOS loop scores every parent before trying one repair.
                if remaining is not None and remaining <= len(tools):
                    continue
                for repair_task in sorted(repairs - {task}):
                    for repair in candidates(repair_task):
                        try:
                            if (hasattr(repair, "availability")
                                    and repair.availability()["status"] == "unavailable"):
                                continue
                        except Exception as exc:  # noqa: BLE001 - third-party availability probe
                            estimates.append({"task": task, "tool": repair.tool_name,
                                              "confident": False, "availability_error": str(exc)})
                            continue
                        add(task, repair.tool_name, tool.tool_name)
        return {"decision": self.decision(estimates), "estimates": estimates}

    def stop(self, context, pending, candidates, **kwargs):
        """Compatibility for callers interested only in a positive stop signal."""
        forecast = self.forecast(context, pending, candidates, **kwargs)
        if forecast["decision"] == "stop":
            return {"reason": "predicted_low_gain", **forecast}
        return None

"""Leave-one-video-source-out diagnostics for frozen validation experience."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baseline.orchestrator.reflection import resolve_policy
from baseline.orchestrator.reflection.acceptance import rejection_reasons
from baseline.orchestrator.reflection.experience import ReflectionExperience


def summarize(counts, bounds):
    def ratio(metric, denominator):
        return counts[metric] / counts[denominator] if counts[denominator] else None

    return {
        "counts": dict(counts),
        "coverage": ratio("matched", "actions"),
        "gain_mae_db": ratio("absolute_error_db", "matched"),
        "sign_accuracy": ratio("same_sign", "matched"),
        "fallback_rate": ratio("abstain", "decisions"),
        "false_stop_rate": ratio("false_stops", "stop"),
        "missed_gain_db": counts["missed_gain_db"],
        "mean_missed_gain_per_stop_db": ratio("missed_gain_db", "stop"),
        "risk_miss_rate": ratio("harmful_passed", "harmful") if bounds else None,
        "false_reject_rate": ratio("improving_rejected", "improving") if bounds else None,
    }


def fold(rows, db, adaptive):
    counts = Counter()
    decisions = defaultdict(list)
    for row in rows:
        state, parent = row["state"], row.get("parent")
        calls = 2 if parent else 1
        estimate = db.predict(state, row["task"], row["tool"], parent, calls=calls)
        gain = row["gain_db"]
        counts["actions"] += 1
        if estimate:
            counts["matched"] += 1
            counts["confident"] += int(estimate["confident"])
            counts["absolute_error_db"] += abs(estimate["gain_db"] - gain)
            counts["same_sign"] += int((estimate["gain_db"] > 0) == (gain > 0))

        trial = {"task": row["task"], "tool": row["tool"], "risk": row["risk"],
                 "lookahead": {"parent_tool": parent}}
        limits = db.limits(state, trial, db.bounds) if adaptive else db.bounds
        rejected = bool(rejection_reasons(row["risk"], limits))
        if db.bounds:
            if gain > 0:
                counts["improving"] += 1
                counts["improving_rejected"] += int(rejected)
            elif gain < 0:
                counts["harmful"] += 1
                counts["harmful_passed"] += int(not rejected)

        # A forced pair is an alternative to the original single-step paths.
        # The marginal second step belongs to a different state (history includes A).
        # Earlier forced-path libraries used the second step's round for pairs.
        decision_round = 1 if parent and row.get("status") == "explored" else row["round"]
        key = json.dumps([row["case_id"], row.get("window"), decision_round, state], sort_keys=True)
        violation = bool(db.bounds and rejection_reasons(row["risk"], db.bounds))
        actual = gain - calls * db.cost - db.risk_cost * violation
        decisions[key].append((estimate, actual, row.get("window_complete", True)))

    for actions in decisions.values():
        if not all(complete for _, _, complete in actions):
            counts["incomplete_decisions"] += 1
            continue
        decision = db.decision([estimate for estimate, _, _ in actions])
        counts["decisions"] += 1
        counts[decision] += 1
        if decision == "stop":
            best = max(actual for _, actual, _ in actions)
            counts["false_stops"] += int(best > 0)
            counts["missed_gain_db"] += max(0., best)
    return counts


def evaluate(payload, *, min_sources=3, call_cost_db=0., risk_cost_db=0.,
             risk_limits=None, adaptive=False):
    policy = resolve_policy({"reflection_policy": {
        "min_sources": min_sources, "call_cost_db": call_cost_db, "risk_cost_db": risk_cost_db,
        "risk_limits": risk_limits or {}}})
    if adaptive and not risk_limits:
        raise ValueError("adaptive evaluation requires risk limits")
    # Validate the complete payload before partitioning any records.
    library = ReflectionExperience(policy, payload=payload)
    by_source = defaultdict(list)
    for row in payload["records"]:
        by_source[row["source_id"]].append(row)
    if len(by_source) < 2:
        raise ValueError("leave-one-source-out evaluation requires at least two independent sources")
    total = Counter()
    results = {}
    for source, rows in sorted(by_source.items()):
        db = library.without_source(source)
        counts = fold(rows, db, adaptive)
        results[source] = summarize(counts, db.bounds)
        total.update(counts)
    return {"method": "leave_one_source_out", "source_count": len(by_source),
            "decision_scope": "observed alternatives grouped by case, window, round and state",
            "library_sha256": payload["content_sha256"], "protocol": payload.get("protocol"),
            "policy": {**policy, "adaptive_limits": adaptive},
            "overall": summarize(total, policy["risk_limits"]), "by_source": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-sources", type=int, default=3)
    parser.add_argument("--call-cost-db", type=float, default=0.)
    parser.add_argument("--risk-cost-db", type=float, default=0.)
    parser.add_argument("--risk-limits", type=json.loads, default={}, help="JSON mapping")
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    if args.library.resolve() == args.output.resolve():
        parser.error("choose an output distinct from the library")
    report = evaluate(json.loads(args.library.read_text()), min_sources=args.min_sources,
                      call_cost_db=args.call_cost_db, risk_cost_db=args.risk_cost_db,
                      risk_limits=args.risk_limits, adaptive=args.adaptive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps(report["overall"], allow_nan=False))


if __name__ == "__main__":
    main()

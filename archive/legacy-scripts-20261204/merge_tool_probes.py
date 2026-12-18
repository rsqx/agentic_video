"""Merge every probe run into one latest-per-tool summary.

Probe runs accumulate in `experiments/nontraining/tool-probes*`.  Older reports
counted tools per *task listing* and produced the stale "45 unique tools"
figure; the toolbox config defines **40** unique tool names, so the merge is
keyed on that configured set and every name is accounted for exactly once.

For each tool the newest record (by `checked_at`) wins.  Runs that never probed
a name do not erase a later or earlier verdict, and a tool with no record at all
is reported as `missing` rather than silently dropped.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def read_results(directory):
    """Load every decodable tool record from `<directory>/results.jsonl`."""
    path = Path(directory) / "results.jsonl"
    if not path.is_file():
        return []
    records = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            print(f"skip {path}:{lineno}: {error}", file=sys.stderr)
            continue
        if not isinstance(record, dict) or not record.get("tool"):
            print(f"skip {path}:{lineno}: not a tool record", file=sys.stderr)
            continue
        record["source"] = str(Path(directory))
        records.append(record)
    return records


def latest_per_tool(records):
    """Newest record per tool; `checked_at` is ISO-8601 UTC and sorts as text."""
    latest = {}
    for index, record in enumerate(records):
        key = (record.get("checked_at") or "", index)
        current = latest.get(record["tool"])
        if current is None or key >= current[0]:
            latest[record["tool"]] = (key, record)
    return {name: record for name, (_, record) in latest.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline_p0.yaml")
    parser.add_argument("--dirs", nargs="+", type=Path,
                        help="Probe run directories (default: experiments/nontraining/tool-probes*)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dirs = args.dirs or sorted((ROOT / "experiments/nontraining").glob("tool-probes*"))
    dirs = [d for d in dirs if (Path(d) / "results.jsonl").is_file()]
    if not dirs:
        parser.error("no probe directories with results.jsonl")

    configured = list(load_config(args.config)["toolbox"]["models"])
    merged = latest_per_tool([record for d in dirs for record in read_results(d)])

    available = sorted(n for n in configured if merged.get(n, {}).get("status") == "available")
    unavailable = sorted(n for n in configured if merged.get(n, {}).get("status") == "unavailable")
    missing = sorted(n for n in configured if n not in merged)
    unconfigured = sorted(n for n in merged if n not in configured)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config),
        "sources": [str(d) for d in dirs],
        "configured_tools": len(configured),
        "probed_tools": len(configured) - len(missing),
        "available": len(available),
        "unavailable": len(unavailable),
        "missing": len(missing),
        "available_tools": available,
        "unavailable_tools": unavailable,
        "missing_tools": missing,
        "unconfigured_tools": unconfigured,
        "tools": {name: merged[name] for name in configured if name in merged},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))

    lines = [
        "# Merged tool probe summary",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        f"- Configured unique tools: **{len(configured)}**",
        f"- Probed: {summary['probed_tools']}",
        f"- Available: **{len(available)}**",
        f"- Unavailable: **{len(unavailable)}**",
        f"- Never probed: {len(missing)}",
        "",
        "| Tool | Status | Source | Checked at | Reason |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in configured:
        record = merged.get(name)
        if record is None:
            lines.append(f"| `{name}` | missing | - | - | no probe record |")
            continue
        reason = str(record.get("reason", "")).splitlines()[0][:160].replace("|", "\\|")
        lines.append(f"| `{name}` | {record.get('status')} | `{Path(record['source']).name}` "
                     f"| {record.get('checked_at', '-')} | {reason} |")
    if unconfigured:
        lines += ["", f"Records for tools absent from the config: {', '.join(unconfigured)}"]
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")

    print(json.dumps({k: summary[k] for k in
                      ("configured_tools", "probed_tools", "available", "unavailable", "missing")}))
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())

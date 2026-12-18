"""Report paired REDS temporal v2 ablations and labelled boundary accuracy."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
DATASET = ROOT / "data/benchmark/local-restoration-reds-temporal-v2"


def read(path):
    return json.loads(path.read_text())


def summaries(suite, group, ids):
    results = {path.parents[1].name: read(path)
               for path in (RUN / suite / group / "linear").glob("*/*/summary.json")}
    if results.keys() != ids:
        raise ValueError(f"Missing or extra summaries in {suite}/{group}")
    return results


def matched_points(expected, predicted, tolerance=2):
    """Match the maximum number of sorted points without double counting."""
    matches = []
    labels = iter(sorted(expected))
    observed = iter(sorted(predicted))
    label, point = next(labels, None), next(observed, None)
    while label is not None and point is not None:
        if label < point - tolerance:
            label = next(labels, None)
        elif point < label - tolerance:
            point = next(observed, None)
        else:
            matches.append([label, point])
            label, point = next(labels, None), next(observed, None)
    return matches


def counts(items):
    return {
        "scored": sum("output" in item for item in items),
        "statuses": dict(Counter(item["status"] for item in items)),
        **{key: sum(item["agent_calls"].get(key, 0) for item in items if "output" in item)
           for key in ("identifier_calls", "segmentation_identifier_calls", "router_schedule_calls")},
        **{key: sum(item.get(key, 0) for item in items)
           for key in ("tool_calls", "coordination_tool_calls", "coordination_commits")},
    }


def finite_psnr_delta(control, candidate):
    before, after = control["output"]["mse"], candidate["output"]["mse"]
    return 10 * math.log10(before / after) if before > 0 and after > 0 else None


def fmt(value, precision=3):
    return "—" if value is None else f"{value:+.{precision}f}"


def main():
    rows = {row["id"]: row for row in map(json.loads, (DATASET / "manifest.jsonl").read_text().splitlines())
            if row["split"] == "test"}
    primary = read(RUN / "ablation/comparison.json")
    cut_report = read(RUN / "cuts/comparison.json")
    groups = primary["cases"]
    run_counts = {group: counts(list(cases.values())) for group, cases in groups.items()}
    cut_counts = counts(list(cut_report["cases"]["J"].values()))
    first = {group: summaries("ablation", group, rows.keys()) for group in groups}
    automatic = summaries("cuts", "J", rows.keys())
    seg, cuts = {}, {}
    for cid, row in rows.items():
        if automatic[cid].get("shot_boundary_source") != "automatic":
            raise ValueError(f"Automatic cut detector was bypassed: {cid}")
        for dest, label_key, predicted in (
            (seg, "expected_degradation_boundaries",
             [item["frame"] for item in first["F"][cid]["segmentation"]["boundaries"]]),
            (cuts, "expected_shot_boundaries",
             [item["frame"] for item in automatic[cid]["detected_shot_boundaries"]]),
        ):
            expected = row[label_key]
            dest[cid] = {"scenario": row["scenario"], "noise_model": row["noise_model"],
                         "expected": expected, "predicted": predicted,
                         "matches": matched_points(expected, predicted)}

    noise_breakdown = {}
    for a, b in ("CE", "EF", "HI", "AJ"):
        noise_breakdown[f"{a}_to_{b}"] = {}
        for model in ("gaussian", "poisson", "none"):
            cases = [cid for cid, row in rows.items() if row["noise_model"] == model]
            deltas = [finite_psnr_delta(groups[a][cid], groups[b][cid]) for cid in cases]
            finite = [value for value in deltas if value is not None]
            noise_breakdown[f"{a}_to_{b}"][model] = {
                "clips": len(cases), "finite_pairs": len(finite),
                "psnr_delta": mean(finite) if finite else None,
                "tool_call_delta": sum(groups[b][cid]["tool_calls"] - groups[a][cid]["tool_calls"]
                                       for cid in cases),
            }
    repair = {}
    for group in ("D", "G", "H", "I", "J"):
        records = [(cid, item) for cid, summary in first[group].items()
                   for item in summary.get("coordination", [])]
        repair[group] = {
            "statuses": dict(Counter(item["status"] for _, item in records)),
            "attempts": dict(Counter(f"{a.get('kind', 'full')}:{a['status']}"
                                     for _, item in records for a in item["attempts"])),
            "accepted": [{"case": cid, "frame": item["boundary"], "range": item.get("replacement_range"),
                          "score_before": item["output_score"], "score_after": item["final_output_score"],
                          "psnr_delta_vs_H": finite_psnr_delta(groups["H"][cid], groups[group][cid])}
                         for cid, item in records if item["status"] == "accepted"],
        }
    decisions = Counter(w["plan_decision"]["reason"] for summary in first["E"].values()
                        for w in summary["windows"])
    diagnostic = {"counts": run_counts, "automatic_cut_counts": cut_counts, "plan_reuse": dict(decisions),
                  "degradation_boundaries": seg, "automatic_cuts": cuts,
                  "noise_breakdown": noise_breakdown, "coordination": repair}
    (RUN / "diagnostics.json").write_text(json.dumps(diagnostic, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "# REDS 时变退化 v2 消融", "",
        "评测覆盖全部 62 个 test 样本。继续使用 CPU 暗光／噪声代理、离线 Router 和 linear。"
        "A–J 使用标注切镜位置，另用自动切镜清单运行 J。B–J 每个片段最多 12 次工具调用，"
        "整段基线 A 按自然成本执行。代理仅输出两个严重度等级。", "",
        "| 组别 | 已评分 | 完成 | Identifier（分段） | 初始规划 | 工具（修复） | 修复提交 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, c in run_counts.items():
        lines.append(f"| {group} | {c['scored']} | {c['statuses'].get('complete', 0)} | "
                     f"{c['identifier_calls']}（{c['segmentation_identifier_calls']}） | {c['router_schedule_calls']} | "
                     f"{c['tool_calls']}（{c['coordination_tool_calls']}） | {c['coordination_commits']} |")
    lines += [
        "", "## 同样本配对指标", "",
        "接缝误差在改进组的执行边界取相同的帧位置比较。PSNR 差值只使用两侧都有限的配对。", "",
        "| 对比 | PSNR 变化（dB） | 有限配对数 | 接缝误差变化 | 每例工具变化 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, scopes in primary["paired_comparisons"].items():
        item = scopes["all"]
        lines.append(f"| {name.replace('_to_', ' → ')} | {fmt(item['psnr_db']['mean_delta'])} "
                     f"| {item['psnr_db']['pairs']} | {fmt(item['seam_error']['mean_delta'], 6)} "
                     f"| {fmt(item['tool_calls'])} |")
    lines += ["", "## 按噪声模型分组", "",
              "| 对比 | 高斯 ΔPSNR | 泊松 ΔPSNR | 无加噪 ΔPSNR |",
              "|---|---:|---:|---:|"]
    for name, entries in noise_breakdown.items():
        values = [f"{fmt(g['psnr_delta'])} dB（{g['finite_pairs']}/{g['clips']}）" for g in entries.values()]
        lines.append(f"| {name.replace('_to_', ' → ')} | " + " | ".join(values) + " |")
    lines += ["", "## 自适应分段与自动切镜", "",
              "| 场景 | F 命中离散边界（±2 帧） | F 预测数 | F 对 E 的 ΔPSNR |",
              "|---|---:|---:|---:|"]
    for name, item in primary["paired_comparisons"]["E_to_F"].items():
        if name == "all":
            continue
        values = [r for r in seg.values() if r["scenario"] == name]
        hits = sum(len(r["matches"]) for r in values)
        labels = sum(len(r["expected"]) for r in values)
        predictions = sum(len(r["predicted"]) for r in values)
        lines.append(f"| {name} | {f'{hits}/{labels}' if labels else '—'} | {predictions} "
                     f"| {fmt(item['psnr_db']['mean_delta'])} dB |")
    lines += [
        "",
        f"自动切镜评测共 {cut_counts['scored']} 例。±2 帧内命中 "
        f"{sum(len(r['matches']) for r in cuts.values())}/{sum(len(r['expected']) for r in cuts.values())} 处，"
        f"共预测 {sum(len(r['predicted']) for r in cuts.values())} 处。"
        f"无切镜片段有预测 {sum(not r['expected'] and bool(r['predicted']) for r in cuts.values())} 例。", "",
        "## 跨窗协调", "",
    ]
    for group, stats in repair.items():
        lines.append(f"- {group} 边界状态 {stats['statuses']}，候选状态 {stats['attempts']}。")
    for item in repair["I"]["accepted"]:
        lines.append(f"- `{item['case']}` 在索引 {item['frame']} 提交，替换范围 {item['range']} 为半开区间，"
                     f"目标评分 {item['score_before']:.5f} → {item['score_after']:.5f}，"
                     f"整段 PSNR 相对 H 变化 {fmt(item['psnr_delta_vs_H'])} dB。")
    lines += ["", "- [配对比较明细](ablation/comparison.json)",
              "- [自动切镜明细](cuts/comparison.json)", "- [逐例边界和协调诊断](diagnostics.json)", "",
              "## 复跑命令", "",
              "在项目根目录运行。复跑时将输出指向空缺目录。", "",
              "```bash",
              "export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
              "py=/data1/rrj/conda_envs/agentic_video/bin/python",
              "runner=experiments/local-restoration-reds-temporal-v2-20261206/run.py",
              '"$py" -B -u "$runner" --suite ablation --jobs 6 --output experiments/reds-temporal-v2-ablation-rerun',
              '"$py" -B -u "$runner" --suite cuts --output experiments/reds-temporal-v2-cuts-rerun',
              "```", ""]
    (RUN / "REPORT.md").write_text("\n".join(lines))
    print(RUN / "REPORT.md")


if __name__ == "__main__":
    main()

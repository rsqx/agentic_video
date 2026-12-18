"""Summarize actual execution, labelled boundaries and paired quality."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
DATASET = ROOT / "data/benchmark/local-restoration-reds-temporal-v1"
GROUPS = "ABCDEFGHIJ"


def load(path):
    return json.loads(path.read_text())


def summaries(directory, group, rows):
    files = (directory / group / "linear").glob("*/*/summary.json")
    output = {path.parents[1].name: load(path) for path in files}
    if output.keys() != rows.keys():
        raise ValueError(f"Missing or extra summaries in {directory / group}")
    return output


def match_points(expected, observed, tolerance):
    """Match each prediction at most once to the nearest available label."""
    options = sorted((abs(actual - target), target, actual)
                     for target in expected for actual in observed
                     if abs(actual - target) <= tolerance)
    matched, used_expected, used_observed = [], set(), set()
    for error, target, actual in options:
        if target not in used_expected and actual not in used_observed:
            matched.append({"label": target, "prediction": actual, "error_frames": error})
            used_expected.add(target)
            used_observed.add(actual)
    return matched


def count_calls(cases):
    def totals(key):
        return sum(case["agent_calls"].get(key, 0) for case in cases)
    return {
        "statuses": dict(Counter(case["status"] for case in cases)),
        "scored": sum("output" in case for case in cases),
        "identifier": totals("identifier_calls"),
        "segmentation_identifier": totals("segmentation_identifier_calls"),
        "router_schedule": totals("router_schedule_calls"),
        "tools": sum(case["tool_calls"] for case in cases),
        "repair_tools": sum(case["coordination_tool_calls"] for case in cases),
        "commits": sum(case["coordination_commits"] for case in cases),
    }


def frame_task_coverage(row, summary):
    """Measure executed task coverage on each side of a dark-to-noise cut."""
    cut = row["expected_degradation_boundaries"][0]
    executed = [set() for _ in range(row["frame_count"])]
    for trial in summary["trials"]:
        if trial["status"] not in ("executed", "accepted") or "coordination_attempt" in trial:
            continue
        start, end = trial["core_range"]
        for tasks in executed[start:end]:
            tasks.add(trial["task"])
    return {
        "dark_frames": cut,
        "dark_brightened": sum("brightening" in tasks for tasks in executed[:cut]),
        "dark_denoised": sum("denoising" in tasks for tasks in executed[:cut]),
        "noisy_frames": row["frame_count"] - cut,
        "noisy_brightened": sum("brightening" in tasks for tasks in executed[cut:]),
        "noisy_denoised": sum("denoising" in tasks for tasks in executed[cut:]),
    }


def number(value, precision=4, signed=False):
    return "—" if value is None else format(value, f"{'+' if signed else ''}.{precision}f")


def main():
    rows = {}
    for line in (DATASET / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] == "test":
            rows[row["id"]] = row
    ablation = WORK / "ablation"
    cut_dir = WORK / "cuts"
    primary = load(ablation / "comparison.json")
    cut_report = load(cut_dir / "comparison.json")
    by_group = {group: summaries(ablation, group, rows) for group in GROUPS}
    cutoff = summaries(cut_dir, "J", rows)
    calls = {group: count_calls(list(primary["cases"][group].values())) for group in GROUPS}
    cuts_calls = count_calls(list(cut_report["cases"]["J"].values()))
    routes = {}
    for group in ("C", "E", "F"):
        for scenario in ("dark_to_noise_aligned", "dark_to_noise_offset"):
            tally = Counter()
            for case, row in rows.items():
                if row["scenario"] == scenario:
                    tally.update(frame_task_coverage(row, by_group[group][case]))
            routes.setdefault(group, {})[scenario] = dict(tally)

    tolerance = 2
    detected, segment_events = {}, {}
    for case, row in rows.items():
        automatic = cutoff[case]
        if automatic.get("shot_boundary_source") != "automatic":
            raise ValueError(f"Cut evaluation did not use automatic detection: {case}")
        cuts = [item["frame"] for item in automatic["detected_shot_boundaries"]]
        known_cuts = row["expected_shot_boundaries"]
        detected[case] = {"scenario": row["scenario"], "expected": known_cuts, "observed": cuts,
                          "matched": match_points(known_cuts, cuts, tolerance)}
        seg = by_group["F"][case]["segmentation"]["boundaries"]
        coarse = [item["coarse_frame"] for item in seg]
        refined = [item["frame"] for item in seg]
        labels = row["expected_degradation_boundaries"]
        segment_events[case] = {"scenario": row["scenario"], "expected": labels, "coarse": coarse,
                                "refined": refined, "coarse_matched": match_points(labels, coarse, tolerance),
                                "matched": match_points(labels, refined, tolerance),
                                "candidate_reasons": [item["reason"] for item in seg]}

    coord, accepted = {}, []
    for group in ("D", "G", "H", "I", "J"):
        boundaries, attempts, gates = Counter(), Counter(), Counter()
        for case, summary in by_group[group].items():
            for item in summary.get("coordination", []):
                boundaries[item["status"]] += 1
                if item["status"] == "accepted":
                    accepted.append({
                        "group": group, "case": case, "frame": item["boundary"],
                        "replacement_range": item.get("replacement_range"),
                        "score_before": item["output_score"],
                        "score_after": item["final_output_score"],
                    })
                for attempt in item["attempts"]:
                    attempts[f"{attempt.get('kind', 'full')}:{attempt['status']}"] += 1
                    for gate in ("seam_guard", "quality_guard"):
                        if gate in attempt:
                            gates[f"{gate}:{attempt[gate]}"] += 1
        coord[group] = {"boundaries": dict(boundaries), "attempts": dict(attempts), "gates": dict(gates)}
    decisions = Counter(window["plan_decision"]["reason"] for summary in by_group["E"].values()
                        for window in summary["windows"])
    extras = {
        "counts": calls, "automatic_cut_counts": cuts_calls, "match_tolerance_frames": tolerance,
        "automatic_cuts": detected, "degradation_boundaries": segment_events,
        "coordination": coord, "accepted_repairs": accepted,
        "frame_task_coverage_dark_to_noise": routes,
        "E_plan_decisions": dict(decisions),
    }
    (WORK / "diagnostics.json").write_text(json.dumps(extras, indent=2, allow_nan=False) + "\n")

    lines = [
        "# REDS 时变退化 v1 消融",
        "",
        "使用 38 个锁定的 test 样本，沿用上轮 CPU 暗光/噪声代理、离线 Router 和 linear 配置。"
        "主评测 A–J 使用输入清单给定的切镜位置，自动切镜在无切镜输入的独立运行中评估。"
        "B–J 每片工具预算 12 次，A 使用自然成本。代理只有两档严重度。"
        "同一任务的等级重规划、真实模型画质和在线耗时仍待验证。",
        "",
        "| 组别 | 有分数 | 完成 | 诊断（分段诊断） | 初始规划 | 工具（修复） | 修复提交 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, row in calls.items():
        lines.append(f"| {group} | {row['scored']} | {row['statuses'].get('complete', 0)} "
                     f"| {row['identifier']}（{row['segmentation_identifier']}） "
                     f"| {row['router_schedule']} | {row['tools']}（{row['repair_tools']}） | {row['commits']} |")

    lines += [
        "",
        "## 同样本配对差异",
        "",
        "接缝和边界带指标在同一帧位置比较两组输出。PSNR 差值使用两侧均为有限值的配对，"
        "相应的配对数随结果报告。并发墙钟时间保存在原始报告中。",
        "",
        "| 对比 | PSNR 变化（dB） | 有限 PSNR 配对数 | 接缝误差变化 | 每例工具调用变化 |",
        "|---|---:|---:|---:|---:|",
    ]
    for pair, scopes in primary["paired_comparisons"].items():
        item = scopes["all"]
        lines.append(f"| {pair.replace('_to_', ' → ')} | {number(item['psnr_db']['mean_delta'], 3, True)} "
                     f"| {item['psnr_db']['pairs']} | {number(item['seam_error']['mean_delta'], 6, True)} "
                     f"| {number(item['tool_calls'], 3, True)} |")

    lines += ["", "## 固定窗 E 对比自适应分段 F", "",
              "| 场景 | PSNR 变化（dB） | 接缝误差变化 | F 命中标注突变（±2 帧） | F 预测边界 |",
              "|---|---:|---:|---:|---:|"]
    for scenario, item in primary["paired_comparisons"]["E_to_F"].items():
        if scenario == "all":
            continue
        records = [record for record in segment_events.values() if record["scenario"] == scenario]
        hits = sum(len(record["matched"]) for record in records)
        expected = sum(len(record["expected"]) for record in records)
        count = sum(len(record["refined"]) for record in records)
        lines.append(f"| {scenario} | {number(item['psnr_db']['mean_delta'], 3, True)} "
                     f"| {number(item['seam_error']['mean_delta'], 6, True)} "
                     f"| {f'{hits}/{expected}' if expected else '—'} | {count} |")
    before = routes["E"]["dark_to_noise_offset"]
    after = routes["F"]["dark_to_noise_offset"]
    lines.extend([
        "",
        "在窗内从暗光转噪声的四例中，实际执行的误提亮噪声帧"
        f"从 {before['noisy_brightened']} 减到 {after['noisy_brightened']}"
        f"（共 {before['noisy_frames']} 个噪声帧），误去噪暗光帧"
        f"从 {before['dark_denoised']} 减到 {after['dark_denoised']}"
        f"（共 {before['dark_frames']} 个暗光帧）。"
        f"执行提亮的暗光帧从 {before['dark_brightened']} 变为 {after['dark_brightened']}。",
    ])
    labelled = sum(len(row["expected"]) for row in detected.values())
    found = sum(len(row["matched"]) for row in detected.values())
    predictions = sum(len(row["observed"]) for row in detected.values())
    fp_clips = sum(bool(row["observed"]) and not row["expected"] for row in detected.values())
    frames = [m["error_frames"] for row in detected.values() for m in row["matched"]]
    lines += [
        "",
        "## 独立自动切镜",
        "",
        f"J 组共 {cuts_calls['scored']} 例获得评分。±{tolerance} 帧容差下命中 "
        f"{found}/{labelled} 个真切镜，共 {predictions} 个预测，"
        f"{fp_clips} 个无切镜片段有预测。命中项平均绝对误差 {number(mean(frames) if frames else None, 2)} 帧。",
        "",
        "## 窄带修复实例",
        "",
    ]
    for repair in accepted:
        if repair["group"] != "I":
            continue
        case = repair["case"]
        before = primary["cases"]["H"][case]["output"]["mse"]
        after = primary["cases"]["I"][case]["output"]["mse"]
        psnr = 10 * math.log10(before / after) if min(before, after) > 0 else None
        lines.append(f"- `{case}` 在帧索引 {repair['frame']} 提交窄带修复，"
                     f"替换范围 {repair['replacement_range']} 为半开区间。"
                     f"内部接缝评分 {number(repair['score_before'])} → {number(repair['score_after'])}，"
                     f"I 相对 H 的整段 GT PSNR 变化 {number(psnr, 3, True)} dB。")
    lines += [
        "",
        "- [主评测详细比较](ablation/comparison.json)",
        "- [自动切镜详细结果](cuts/comparison.json)",
        "- [逐例切点、实际工具覆盖和协调诊断](diagnostics.json)",
        "",
        "## 运行命令",
        "",
        "```bash",
        "export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2",
        "runner=experiments/local-restoration-reds-temporal-v1-20261204/run.py",
        "py=/data1/rrj/conda_envs/agentic_video/bin/python",
        '"$py" -B -u "$runner" --suite ablation --jobs 4',
        '"$py" -B -u "$runner" --suite cuts',
        "```",
        "",
        "复跑时用 `--output` 指向新的目录。",
    ]
    (WORK / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(WORK / "REPORT.md")


if __name__ == "__main__":
    main()

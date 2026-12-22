"""Generate matched, CPU-plan-validated configs for innovation 3 on REDS V4."""
import hashlib
import sys
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "configs/ablations/innovation3"
BASE = ROOT / "configs/ablations/innovation1/A.yaml"
SUITE = OUT / "v4.yaml"
SUPPORT = OUT / "support.yaml"
PAIR_TOOLS = {
    "video_denoising": ["vrt_denoise"],
    "video_deblurring": ["vrt_deblur"],
}
FULL = ("refresh", "gate", "recovery", "stop", "repair", "cumulative", "cost")
GROUPS = {
    "main": {
        "router": "offline",
        "tools": {
            "video_denoising": ["vrt_denoise"],
            "video_deblurring": ["vrt_deblur"],
            "video_decompression": ["avernet"],
            "low_light_enhancement": ["mirnet"],
            "video_dehazing": ["mapnet"],
            "video_deraining": ["s2vd_nturain"],
        },
        "modules": {
            "refresh": {"post_commit": True},
            "gate": {"risk_gate": True,
                     "risk_limits": {"temporal_risk": 0.004, "content_risk": 0.20,
                                     "color_risk": 0.01, "motion_risk": 0.02}},
            "recovery": {"partial_recovery": True},
            "stop": {"early_stop": True, "min_gain_levels": 1, "patience": 1},
            "repair": {"lookahead": True},
            "cumulative": {"cumulative_limits": {
                "temporal_risk": 0.008, "content_risk": 0.30,
                "color_risk": 0.02, "motion_risk": 0.04}},
            "cost": {"cost_per_call": 0.1, "risk_penalty": 0.1},
        },
        "groups": {
            "R0": (), "R1": ("refresh",), "R2": ("refresh", "gate"),
            "R3": ("refresh", "gate", "recovery"),
            "R4": ("refresh", "gate", "recovery", "stop"),
            "R5": ("refresh", "gate", "recovery", "stop", "repair"),
            "R6": ("refresh", "gate", "recovery", "stop", "repair", "cumulative"),
            "R7": FULL,
            "L1": ("refresh", "gate", "stop", "repair", "cumulative", "cost"),
            "L2": ("refresh", "gate", "recovery", "repair", "cumulative"),
            "L3": ("refresh", "gate", "recovery", "stop", "cumulative", "cost"),
        },
        "contrasts": (
            ("R0", "R1", ("refresh",)), ("R1", "R2", ("gate",)),
            ("R2", "R3", ("recovery",)), ("R3", "R4", ("stop",)),
            ("R4", "R5", ("repair",)), ("R5", "R6", ("cumulative",)),
            ("R6", "R7", ("cost",)), ("L1", "R7", ("recovery",)),
            ("L2", "R7", ("stop", "cost")), ("L3", "R7", ("repair",))),
    },
    "experience": {
        "router": "offline", "tools": PAIR_TOOLS,
        "modules": {
            "refresh": {"post_commit": True},
            "gate": {"risk_gate": True,
                     "risk_limits": {"temporal_risk": 0.004, "content_risk": 0.20,
                                     "color_risk": 0.01, "motion_risk": 0.02}},
            "recovery": {"partial_recovery": True},
            "stop": {"early_stop": True, "min_gain_levels": 1, "patience": 1},
            "repair": {"lookahead": True},
            "cumulative": {"cumulative_limits": {
                "temporal_risk": 0.008, "content_risk": 0.30,
                "color_risk": 0.02, "motion_risk": 0.04}},
            "cost": {"cost_per_call": 0.1, "risk_penalty": 0.1},
            "prior": {"experience_path": "experiments/innovation3-v4/experience/library.json",
                      "min_sources": 3, "call_cost_db": 0.02, "risk_cost_db": 0.05},
            "adaptive": {"adaptive_limits": True},
        },
        "groups": {
            "E0": FULL,
            "E1": FULL + ("prior",),
            "E2": FULL + ("prior", "adaptive")},
        "contrasts": (("E0", "E1", ("prior",)), ("E1", "E2", ("adaptive",))),
    },
    "feedback": {
        "router": "deepseek_custom",
        "tools": {
            "video_denoising": ["vrt_denoise"],
            "video_deblurring": ["vrt_deblur"],
            "video_decompression": ["avernet"],
            "low_light_enhancement": ["mirnet"],
            "video_dehazing": ["mapnet"],
            "video_deraining": ["s2vd_nturain"],
        },
        "modules": {
            "refresh": {"post_commit": True},
            "gate": {"risk_gate": True,
                     "risk_limits": {"temporal_risk": 0.004, "content_risk": 0.20,
                                     "color_risk": 0.01, "motion_risk": 0.02}},
            "recovery": {"partial_recovery": True},
            "stop": {"early_stop": True, "min_gain_levels": 1, "patience": 1},
            "repair": {"lookahead": True},
            "cumulative": {"cumulative_limits": {
                "temporal_risk": 0.008, "content_risk": 0.30,
                "color_risk": 0.02, "motion_risk": 0.04}},
            "cost": {"cost_per_call": 0.1, "risk_penalty": 0.1},
            "feedback": {"failure_feedback": True},
        },
        "groups": {"F0": FULL, "F1": FULL + ("feedback",)},
        "contrasts": (("F0", "F1", ("feedback",)),),
    },
}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(base, suite, support, suite_name, group_name):
    group = suite["suites"][suite_name]
    names = group["groups"][group_name]
    policy = deepcopy(suite["shared"])
    for module in names:
        policy.update(deepcopy(group["modules"][module]))
    if suite_name == "feedback" and "feedback" in names:
        policy["failure_feedback"] = True
    if "prior" in names:
        path = ROOT / policy["experience_path"]
        policy["experience_path"] = str(path)
    cfg = deepcopy(base)
    cfg.pop("llm_cfg", None)
    cfg["agents"]["router"].update(
        type=group["router"], protocol="engineering", execution_mode="reflection",
        acceptance="identifier", order_policy="router", trigger_level="low",
        with_retrieval=False, with_rollback=True, rollback_recovers_best=True,
        with_reschedule=True, max_reflection_rounds=5)
    if suite_name == "feedback":
        cfg["selected_llm_backend"] = "deepseek"
    cfg["agents"]["router"].pop("schedule_experience_path", None)
    configured = group["tools"]
    cfg["toolbox"]["image_tools"] = {
        task: [name for name in names if name in cfg["toolbox"].get("models", {})]
        for task, names in configured.items()}
    if any(not names for names in cfg["toolbox"]["image_tools"].values()):
        raise ValueError(f"Unconfigured tools in {suite_name}/{group_name}")
    cfg["orchestrator"] = {"type": "baseline", "reflection_policy": policy}
    cfg["inference"]["preserve_geometry"] = True
    cfg.setdefault("innovation3_experiment", {}).update(
        suite=suite_name, group=group_name, modules=list(names),
        windows_per_source=4, window_frames=suite["window_frames"],
        max_tool_calls_per_window=suite["budget_per_window"],
        seed=suite["seed"], data_manifest=suite["manifests"][suite_name],
        suite_sha256=checksum(SUITE), support_sha256=checksum(SUPPORT))
    return cfg


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--suite", choices=tuple(GROUPS) + ("all",), default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    suite = yaml.safe_load(SUITE.read_text())
    support = yaml.safe_load(SUPPORT.read_text())
    if suite["support"] != str(SUPPORT.relative_to(ROOT)) or support["base"] != str(BASE.relative_to(ROOT)):
        raise ValueError("suite/base support paths disagree with this generator")
    sys.path.insert(0, str(ROOT / "src"))
    from baseline.config import load_config
    from baseline.orchestrator.reflection import resolve_policy
    base = yaml.safe_load(BASE.read_text())
    # Resolve the frozen model/tool paths once and copy them to each generated config.
    resolved = load_config(BASE)
    base["project_root"] = resolved["project_root"]
    for name in ("identifier", "assessor"):
        base["agents"][name] = resolved["agents"][name]
    base["llm"]["config"] = resolved["llm"]["config"]
    base.pop("toolbox_config", None)
    base["toolbox"] = resolved["toolbox"]

    selected = tuple(GROUPS) if args.suite == "all" else (args.suite,)
    count = 0
    for suite_name in selected:
        group = suite["suites"][suite_name]
        for group_name in group["groups"]:
            cfg = build(base, suite, support, suite_name, group_name)
            resolve_policy(cfg["orchestrator"])
            path = OUT / f"{suite_name}_{group_name}.yaml"
            expected = yaml.safe_dump(cfg, sort_keys=False)
            if not args.check:
                path.write_text(expected)
            if not path.is_file() or yaml.safe_load(path.read_text()) != cfg:
                raise ValueError(f"Generated config mismatch: {path}")
            count += 1
    print(f"Validated {count} group configurations")


if __name__ == "__main__":
    main()

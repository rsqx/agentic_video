from pathlib import Path
import sys
import yaml

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))
from baseline.config import load_config
from baseline.orchestrator.local_restoration.windows import validate_settings

out = root / "configs/ablations/innovation1"
checkpoint = root / "experiments/identifier-reds-v4-train14/epoch-003/identifier.yaml"
base = yaml.safe_load((out / "base.template").read_text())
identifier = base["agents"]["identifier"]
identifier.update(yaml.safe_load(checkpoint.read_text())["identifier"])
identifier.update(lora_trainable=False, severity_schema="four_level",
                  constrain_severity=True, resample_on_failure=True, max_parse_attempts=2,
                  severity_levels=["none", "low", "medium", "high"])
base["agents"]["router"].update(type="offline", trigger_level="low", execution_mode="linear")
template = yaml.safe_load((root / "configs/local_restoration_adaptive.yaml").read_text())["orchestrator"]


def variant(s=0, t=0, halo=2):
    segment = dict(enabled=False)
    if s:
        segment = template["adaptive_segmentation"].copy()
        if s < 4:
            segment.pop("screening_threshold")
            segment.pop("screening_stride")
        if s < 3:
            segment.update(confirmation_windows=1, refinement_frames=0)
            segment.pop("release_delta")
        if s == 1:
            # Four ranks allow at most three steps.
            segment["severity_delta"] = len(identifier["severity_levels"])
    repair = dict(enabled=False)
    if t:
        repair = dict(template["coordination"], motion_compensation=t >= 2,
                      max_repairs_per_boundary=2 if t >= 3 else 1,
                      repair_tool_call_penalty=0.005 if t == 4 else 0.0)
    return dict(type="local_restoration", planning_scope="local", window_frames=8,
                halo_frames=halo, max_tool_calls=None, shot_detection=template["shot_detection"],
                adaptive_segmentation=segment, coordination=repair)


groups = dict(A={"type": "baseline"}, B=variant(halo=0), C=variant(),
              D=variant(4), E=variant(0, 4), F=variant(4, 4))
groups.update({f"S{i}": variant(i) for i in range(5)})
groups.update({f"T{i}": variant(4, i) for i in range(5)})
out.mkdir(exist_ok=True)
for name, settings in groups.items():
    path = out / f"{name}.yaml"
    expected = dict(base, orchestrator=settings)
    local_identifier = dict(identifier, dense_short_clips=name != "A")
    expected["agents"] = dict(base["agents"], identifier=local_identifier)
    if "--check" not in sys.argv:
        path.write_text(yaml.safe_dump(expected, sort_keys=False))
    raw = yaml.safe_load(path.read_text())
    assert raw == expected, name
    cfg = load_config(path)
    assert cfg["agents"]["router"]["type"] == "offline"
    assert cfg["agents"]["identifier"]["lora_path"] == identifier["lora_path"]
    if name != "A":
        assert validate_settings(cfg["orchestrator"])["planning_scope"] == "local"
print("Validated", len(groups), "configs in", out)


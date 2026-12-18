"""Shared pyiqa conversion and lazy metric loading (BGR uint8 -> RGB [0,1])."""
import math
import os
from pathlib import Path
import numpy as np

# Registry of optional metrics. Each entry states the pyiqa variant, the paper
# it comes from, the direction, and whether a reference is required. Naming a
# generic "topiq" would be ambiguous: pyiqa exposes ten TOPIQ variants that
# differ in backbone, training set and full- vs no-reference, and they are not
# interchangeable. Only variants listed here are accepted.
OPTIONAL_METRICS = {
    "topiq_nr": {
        "pyiqa_name": "topiq_nr",
        "kind": "no_reference",
        "direction": "higher",
        "paper": "Chen et al., TOPIQ: A Top-down Approach from Semantics to Distortions "
                 "for Image Quality Assessment, TIP 2024",
        "variant_note": "no-reference, ResNet50 backbone, KonIQ-10k trained",
        "weights": "topiq_nr.pth",
    },
    "topiq_fr": {
        "pyiqa_name": "topiq_fr",
        "kind": "full_reference",
        "direction": "higher",
        "paper": "Chen et al., TOPIQ: A Top-down Approach from Semantics to Distortions "
                 "for Image Quality Assessment, TIP 2024",
        "variant_note": "full-reference (PIPAL-trained variant is topiq_fr-pipal)",
        "weights": "topiq_fr.pth",
    },
}


class MissingWeightsError(RuntimeError):
    """Raised when a requested metric exists but its checkpoint is not local."""


def weights_root():
    """Where pyiqa looks for checkpoints, following pyiqa's own preference."""
    explicit = os.environ.get("PYIQA_MODEL_PATH")
    if explicit:
        return Path(explicit).expanduser()
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        return Path(torch_home).expanduser() / "hub" / "pyiqa"
    return Path.home() / ".cache" / "torch" / "hub" / "pyiqa"


def weights_present(name):
    spec = OPTIONAL_METRICS.get(name)
    if spec is None:
        return False
    return (weights_root() / spec["weights"]).is_file()


def metric_spec(name):
    """Spec for an optional metric, with a precise error when unavailable."""
    spec = OPTIONAL_METRICS.get(name)
    if spec is None:
        raise ValueError(
            f"Unknown metric {name!r}. Optional metrics: {sorted(OPTIONAL_METRICS)}. "
            "Do not pass an unlisted TOPIQ variant: variants differ in backbone, "
            "training set and reference requirement.")
    if not weights_present(name):
        raise MissingWeightsError(
            f"{name} requires {spec['weights']} under {weights_root()}, which is absent. "
            f"This metric will not be silently skipped or substituted. Provision the "
            f"checkpoint or drop {name!r} from the request; {spec['paper']}.")
    return spec


def image_tensor(frame, device):
    import torch
    return torch.from_numpy(np.ascontiguousarray(frame[:, :, ::-1].transpose(2, 0, 1))).unsqueeze(0).to(
        device=device, dtype=torch.float32).div(255)


class IQAMetrics:
    def __init__(self, device="cpu", options=None):
        self.device = device
        self.options = options or {}
        self.models = {}

    def score(self, name, frame, reference=None):
        import torch
        import pyiqa
        spec = OPTIONAL_METRICS.get(name)
        if spec is not None:
            # Validate before constructing so a missing checkpoint produces our
            # message rather than an opaque download attempt.
            metric_spec(name)
            needs_reference = spec["kind"] == "full_reference"
            if needs_reference and reference is None:
                raise ValueError(f"{name} is a full-reference metric but no reference was given")
            if not needs_reference and reference is not None:
                raise ValueError(f"{name} is no-reference; a reference was passed, which would be ignored")
        if name not in self.models:
            self.models[name] = pyiqa.create_metric(name, device=self.device, **self.options.get(name, {}))
        with torch.inference_mode():
            args = [image_tensor(frame, self.device)]
            if reference is not None:
                args.append(image_tensor(reference, self.device))
            return float(self.models[name](*args).item())


def quality_band(score, score_range=(0, 100), lower_better=False):
    """Bucket a quality score into one of the declared severity band names.

    **The returned name is a quality band, not a degradation diagnosis.** It is
    the Assessor's view of how good the frame looks, bucketed on the same
    scale the Identifier uses. Reading it as "the Identifier says the noise is
    low" is exactly the field confusion this function's name is meant to
    prevent: the paper assigns the degradation diagnosis, and the decision to
    accept a restoration, to the Identifier. Bucketing an Assessor MOS is
    neither.

    New code should call this function directly. ``quality_to_severity`` is kept
    as an alias so existing callers keep working while the misleading name is
    phased out.

    Returns ``(band, quality_0_100)`` where ``quality_0_100`` is the
    orientation-corrected quality in 0-100 (higher is better), so
    ``lower_better`` metrics are flipped before bucketing.

    Band edges are the equal slices of the *degradation* axis, one per level in
    ``LEVELS``. The off-by-one at the top is intentional: the first level
    (``none`` / ``very low``) means absent/negligible degradation, so only the
    very best quality qualifies for it.
    """
    from baseline.agents.identifier import LEVELS
    lo, hi = map(float, score_range)
    if not all(math.isfinite(x) for x in (score, lo, hi)) or hi <= lo:
        raise ValueError("Expected a finite quality score and increasing score range")
    quality = float(np.clip((score - lo) / (hi - lo), 0, 1))
    if lower_better:
        quality = 1 - quality
    # One band per declared level: equal slices of the degradation axis.
    count = len(LEVELS)
    index = min(count - 1, int((1 - quality) * count + 1e-9))
    return LEVELS[index], quality * 100


def quality_to_severity(score, score_range=(0, 100), lower_better=False):
    """Historical alias for :func:`quality_band`. See its docstring first."""
    return quality_band(score, score_range, lower_better)

"""Selectable local video MOS backends, with explicit legacy IQA/stub modes."""
import math
from numbers import Real
import numpy as np
from baseline.iqa import IQAMetrics, quality_to_severity
from baseline.video_io import validate_frames


VIDEO_MOS_TYPES = ("internlm_local", "internlm_lora", "finevq_local")


class Assessor:
    def __init__(self, cfg, *, scorer=None, predictor=None):
        if cfg.get("type") not in ("stub", "pyiqa") + VIDEO_MOS_TYPES:
            raise NotImplementedError(f"Unsupported assessor: {cfg.get('type')}")
        self.cfg = cfg
        self.kind = cfg["type"]
        self.predictor = predictor
        self.backend = None
        self.scorer = scorer or IQAMetrics(cfg.get("device", "cpu"), cfg.get("metric_options"))
        self.last_assessment = None

    def evaluate(self, frames, sample_stride=8, focus=""):
        self.last_assessment = None
        validate_frames(frames)
        if isinstance(sample_stride, bool) or not isinstance(sample_stride, int) or sample_stride < 1:
            raise ValueError("Expected a positive integer sample stride")
        if self.kind in VIDEO_MOS_TYPES:
            return self.assess(frames, focus=focus)["severity"]
        if self.cfg["type"] == "stub":
            from baseline.agents.identifier import LEVELS
            # The absent band must be whatever the *configured* vocabulary calls
            # it: "none" on the four-level scale, "very low" on the legacy one.
            absent = (self.cfg.get("severity_levels") or LEVELS)[0]
            self.last_assessment = {"proxy": True, "severity": absent, "metric": "stub"}
            return absent
        metric = self.cfg.get("metric", "musiq")
        if metric not in ("musiq", "maniqa", "clipiqa"):
            raise ValueError("Assessor requires a no-reference metric: musiq/maniqa/clipiqa")
        score_range = self.cfg.get("score_range", [0, 100] if metric == "musiq" else [0, 1])
        scores = [self.scorer.score(metric, frame) for frame in frames[::sample_stride]]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite IQA score")
        mean = float(np.mean(scores))
        severity, normalized = quality_to_severity(mean, score_range, self.cfg.get("lower_better", False))
        self.last_assessment = {"proxy": True, "focus": focus, "metric": metric, "scores": scores,
                                "mean": mean, "quality_0_100": normalized, "severity": severity}
        return severity

    def assess(self, frames, *, focus=""):
        """Return video MOS. Severity is only a legacy quality-scale conversion.

        It is NOT a degradation diagnosis or a restoration-success decision.
        The paper assigns that decision to the Identifier.
        """
        self.last_assessment = None
        validate_frames(frames)
        if self.kind not in VIDEO_MOS_TYPES:
            raise ValueError("Structured video MOS requires a video MOS assessor")
        if not isinstance(focus, str):
            raise ValueError("focus must be a string")
        count = self.cfg.get("sample_frames", 8)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("sample_frames must be a positive integer")
        if self.kind == "internlm_lora" and not self.cfg.get("lora_path"):
            raise ValueError("internlm_lora requires assessor.lora_path")
        if self.kind == "finevq_local":
            from .finevq import frame_indices
            indices = frame_indices(len(frames), count)
        else:
            indices = np.linspace(0, len(frames) - 1, min(len(frames), count), dtype=int).tolist()
        # Keep complete temporal input separate from the sparse spatial samples.
        rgb = [np.ascontiguousarray(frame[:, :, ::-1]) for frame in frames]
        spatial = [rgb[index] for index in indices]
        if self.predictor is not None:
            score = self.predictor(spatial, rgb, focus)
        else:
            if self.backend is None:
                if self.kind == "finevq_local":
                    from .finevq import LocalFineVQBackend
                    self.backend = LocalFineVQBackend(self.cfg)
                else:
                    from .internlm_quality import LocalInternLMBackend
                    self.backend = LocalInternLMBackend(self.cfg)
            score = self.backend.predict(spatial, rgb, focus)
        if isinstance(score, (bool, np.bool_)) or not isinstance(score, Real) or not math.isfinite(score):
            raise ValueError("Video MOS must be a finite scalar")
        # Linear regression can exceed the target range; retain raw output for diagnostics.
        raw = float(score)
        score_range = self.cfg.get("score_range", [0, 100])
        severity, quality = quality_to_severity(raw, score_range)
        self.last_assessment = {"proxy": False, "backend": "finevq" if self.kind == "finevq_local" else "internlm", "focus": focus,
            "raw_score": raw, "quality_0_100": quality, "severity": severity,
            "severity_is_quality_proxy": True, "spatial_frame_indices": indices,
            "motion_frame_count": len(rgb)}
        if self.kind == "finevq_local":
            self.last_assessment.update(model_id="IntMeGroup/FineVQ_score", score_range=list(score_range),
                focus_conditioned=False, motion_sample_count=max(32, len(rgb)),
                preprocessing="finevq_official_video_inference")
        return dict(self.last_assessment)

    def close(self):
        """Release a FineVQ worker and its GPU model explicitly."""
        if self.backend is not None and hasattr(self.backend, "close"):
            self.backend.close()
        self.backend = None

    def __call__(self, frames, **kwargs):
        return self.evaluate(frames, **kwargs)

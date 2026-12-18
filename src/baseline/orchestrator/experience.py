"""Experience retrieval for the router.

Two kinds of artifact can be retrieved, and they are not interchangeable:

* **Video experience** — ``baseline.experience`` libraries built from this
  project's own trial logs. Structured, provenance-tracked, and the only kind
  that says anything about video ordering.
* **Image history** — AgenticIR's distilled image-domain ordering statistics
  (``src/memory/schedule_experience.json``). Retained because earlier results
  were produced with it, but it is now an **explicit historical option**: a
  library of image operations is not video evidence, so loading it requires
  ``use_image_history=True`` and the store reports ``domain='image'`` so the run
  record cannot silently present it as video experience.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
from typing import Optional

from baseline.experience import load_library

DEFAULT_IMAGE_HISTORY = Path(__file__).resolve().parents[2] / "memory/schedule_experience.json"


class ExperienceStore:
    """Retrieval over a distilled guidance field.

    ``domain`` is ``video`` / ``image`` and is recorded for every run that used
    the store. ``provenance`` carries the artifact that was read plus its
    digest, so a report can name the rules it ran with.
    """

    def __init__(self, path: Optional[Path] = None, *, use_image_history: bool = False):
        self.path = Path(path) if path else DEFAULT_IMAGE_HISTORY
        self.experience_text: str = ""
        self.domain: str = "video"
        self.provenance: dict = {}
        if path is not None and not self.path.is_file():
            raise FileNotFoundError(f"Experience file missing: {self.path}")
        if self.path.exists():
            self._load(use_image_history=use_image_history)

    def _load(self, *, use_image_history):
        payload = json.loads(Path(self.path).read_text())
        schema = payload.get("schema_version")
        if schema is not None:
            # A versioned video experience library.
            library = load_library(self.path, allow_unfrozen=True)
            self.domain = "video"
            self.experience_text = _rules_from_library(library)
            self.provenance = {"kind": "video_library", "path": str(self.path),
                               "schema_version": library["schema_version"],
                               "content_sha256": library["content_sha256"],
                               "frozen_for": library.get("frozen_for")}
            return
        # Legacy shape: {"raw": ..., "distilled": ...} from the image pipeline.
        if not use_image_history:
            raise ValueError(
                f"{self.path} is image-domain history, not video experience. "
                f"Pass use_image_history=True to use it deliberately, or point "
                f"schedule_experience_path at a video experience library.")
        self.domain = "image"
        self.experience_text = payload.get("distilled", "")
        self.provenance = {"kind": "image_history", "path": str(self.path),
                           "note": "AgenticIR image-domain statistics; not video evidence"}

    def retrieve(self, degradations: list[str]) -> str:
        """Return the guidance text for the whole run."""
        return self.experience_text

    def __bool__(self):
        return bool(self.experience_text)


class PairedOrderExperience:
    """Exact state matches from a versioned, validation-only paired experiment."""

    @staticmethod
    def checksum(payload):
        content = {k: v for k, v in payload.items() if k != "content_sha256"}
        raw = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def __init__(self, path):
        import math
        import warnings

        self.path = Path(path)
        self.records = []
        self.digest = None
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            warnings.warn(f"Missing paired prior {path}, scheduling without it", RuntimeWarning)
            return
        payload = json.loads(raw)
        if (not isinstance(payload, dict) or payload.get("schema_version") != 2
                or payload.get("kind") != "paired_proxy_order_prior"
                or payload.get("source_split") != "val"
                or not isinstance(payload.get("records"), list)):
            raise ValueError("paired order prior must be schema v2 and val-derived")
        if payload.get("content_sha256") != self.checksum(payload):
            raise ValueError("paired order prior checksum mismatch")
        self.digest = hashlib.sha256(raw).hexdigest()
        seen = set()
        for record in payload["records"]:
            state = record.get("state", {})
            key = (record.get("source_key"), record.get("half"))
            if (record.get("split") != "val" or not record.get("source_id")
                    or not key[0] or key[1] not in ("first", "second") or key in seen
                    or set(state) != {"brightening", "denoising"}
                    or any(level not in ("low", "medium", "high") for level in state.values())):
                raise ValueError("invalid paired validation record")
            seen.add(key)
            for name in ("psnr_delta", "ssim_delta", "ab_seconds", "ba_seconds"):
                value = record.get(name)
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"invalid paired metric {name}")
            self.records.append(record)

    def retrieve(self, agenda, context):
        from statistics import fmean

        current = (context or {}).get("current_state")
        if set(agenda) != {"brightening", "denoising"}:
            return None
        matches = [r for r in self.records if r["state"] == current]
        if not matches:
            return None
        # Use all matches, including negative effects. Choosing the largest
        # absolute gains would inflate the apparent benefit of either order.
        return {"sha256": self.digest, "source_split": "val",
                "sources": len({r["source_id"] for r in matches}), "regions": len(matches),
                "tools": ["rung_exposure_gain", "rung_bilateral"], "calls_per_order": 2,
                "AB_minus_BA_psnr": fmean(r["psnr_delta"] for r in matches),
                "AB_minus_BA_ssim": fmean(r["ssim_delta"] for r in matches),
                "AB_seconds": fmean(r["ab_seconds"] for r in matches),
                "BA_seconds": fmean(r["ba_seconds"] for r in matches),
                "AB_losses": sum(r["psnr_delta"] < 0 for r in matches),
                "BA_losses": sum(r["psnr_delta"] > 0 for r in matches)}


def _rules_from_library(library):
    """Flatten a video library into the text the router's prompt receives."""
    chunks = []
    for record in library.get("records", []):
        if record.get("source_kind") == "image_history":
            continue
        if record.get("source_kind") == "video_order_exploration":
            for entry in record.get("orderings", []):
                chunks.append(_describe(record["source_key"], entry.get("order"),
                                        entry.get("attempts")))
        else:
            chunks.append(_describe(record["source_key"], record.get("planned_order"),
                                    record.get("attempts")))
    return "\n".join(chunk for chunk in chunks if chunk)


def _describe(source_key, order, attempts):
    parts = []
    for attempt in attempts or []:
        verdict = attempt.get("failure_kind") or "ok"
        parts.append(f"{attempt.get('task')}/{attempt.get('tool')}:{verdict}")
    if not parts:
        return ""
    return f"[{source_key}] order={order}: " + ", ".join(parts)


def build_experience(fail_rate_json: Path,
                     degradations: list[str],
                     llm_call,
                     out_path: Path) -> str:
    """Distill per-pair failure statistics into natural-language rules.

    This is the legacy image-domain path. Prefer ``baseline.experience_distill``
    for video records: it versions the request, records provenance and refuses
    to claim ordering preferences from single-path evidence.
    """
    with open(fail_rate_json) as f:
        fail_rates = json.load(f)

    # Build prompt: per-pair statistics
    lines = [
        f"You are an expert in image/video restoration. Here are empirical "
        f"failure rates for different degradation orderings (lower is better):\n"
    ]
    for pair, stats in fail_rates.items():
        if not isinstance(stats, dict):
            continue
        if degradations and not set(pair.split("+")).issubset(set(degradations)):
            continue
        rates = []
        for ordering, record in stats.items():
            rate = record["fail rate"]["total"] if isinstance(record, dict) else record
            if not isinstance(rate, (float, int)) or not 0 <= rate <= 1:
                raise ValueError(f"Invalid failure rate for {pair}: {ordering}")
            rates.append((ordering, rate))
        orderings = sorted(rates, key=lambda item: item[1])[:3]
        best = ", ".join(f"{ordering}={rate:.4f}" for ordering, rate in orderings)
        lines.append(f"- {pair}: best orderings = {best}")

    prompt = (
        "Summarize the following empirical ordering rules into 5-8 short "
        "natural-language guidelines a router LLM should follow. "
        "Be specific and concise.\n\n"
        + "\n".join(lines)
    )
    distilled = llm_call(prompt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"distilled": distilled, "source": str(fail_rate_json)}, f, indent=2)
    return distilled

"""Zero-shot local Qwen2.5-VL identification; models load on first inference."""
import json
import re
import math
from dataclasses import dataclass
from pathlib import Path

#: The production scale, aligned with the paper's ``(low, medium, high)``
#: severity plus an explicit ``none`` for absence. ``LEVELS[0]`` means absent.
LEVELS = ["none", "low", "medium", "high"]

#: Declared label vocabularies, by name. A checkpoint is only valid under the
#: schema it was trained on: the model emits its own scale from memory, so a
#: four-level adapter cannot be silently re-labelled as a five-level one. The
#: five-level vocabulary is kept only so the pre-existing ``e011`` checkpoint,
#: which was trained on it, can still be loaded by pointing a config at
#: ``severity_schema: five_level``; it is no longer the default.
LEVEL_SCHEMAS = {
    "four_level": LEVELS,
    "five_level": ["very low", "low", "medium", "high", "very high"],
}


def level_schema(name):
    """The ordered levels for a declared schema name."""
    if name not in LEVEL_SCHEMAS:
        raise ValueError(f"Unknown severity schema {name!r}; "
                         f"expected one of {sorted(LEVEL_SCHEMAS)}")
    return list(LEVEL_SCHEMAS[name])


def schema_for_levels(levels):
    """Name the schema an explicit level list matches, or raise.

    Configs historically listed ``severity_levels`` literally. Accepting such a
    list only when it matches a declared schema keeps those configs working
    while still refusing any vocabulary no checkpoint was trained on.
    """
    for name, declared in LEVEL_SCHEMAS.items():
        if list(levels) == declared:
            return name
    raise ValueError(f"severity_levels {levels!r} matches no declared schema "
                     f"{sorted(LEVEL_SCHEMAS)}")


def resolve_levels(cfg):
    """The ordered level list a config declares.

    The *orchestrator* only needs an order: it asks "is this level above that
    one" and nothing else. A custom ordered vocabulary is therefore accepted
    here, which keeps existing configs and tests working.

    The *Identifier* has a stricter requirement -- its list is the checkpoint's
    output contract -- and calls :func:`schema_for_levels` on top of this.
    """
    declared = cfg.get("severity_schema")
    if declared is not None:
        levels = level_schema(declared)
        if "severity_levels" in cfg and list(cfg["severity_levels"]) != levels:
            raise ValueError(f"severity_schema={declared!r} contradicts "
                             f"severity_levels={cfg['severity_levels']!r}")
        return levels
    levels = list(cfg.get("severity_levels", LEVELS))
    if len(levels) < 2 or len(set(levels)) != len(levels):
        raise ValueError(f"severity_levels must be at least two distinct names, got {levels!r}")
    return levels

DEGRADATIONS = ["noise", "motion blur", "defocus blur", "haze", "rain", "dark",
                "jpeg compression artifact", "low resolution"]
VIDEO_DEGRADATIONS = ["noise", "compression", "blur", "dark", "low resolution",
                      "low frame rate", "rain", "haze"]


@dataclass
class VideoEvidence:
    """Uniformly sampled RGB clip; source timing is separate from sampling rate."""
    frames: object
    source_fps: float
    sampled_fps: float
    frame_indices: list
    timestamps: list
    source_frame_count: int


def sample_video(frames, fps, sample_stride=8, max_frames=16):
    import numpy as np
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Video identification requires positive finite source FPS")
    if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 2:
        raise ValueError("max_video_frames must be an integer >= 2")
    step = max(min(sample_stride, max(1, len(frames) - 1)),
               math.ceil((len(frames) - 1) / (max_frames - 1)))
    indices = list(range(0, len(frames), step))
    rgb = np.stack([frames[i][:, :, ::-1].copy() for i in indices])
    return VideoEvidence(rgb, float(fps), float(fps) / step, indices,
                         [i / fps for i in indices], len(frames))


def _absence_phrase(levels):
    """Describe the two ends of the level list for the prompt.

    The absent label is ``none`` on the four-level scale and ``very low`` on the
    legacy five-level one, so the wording is derived rather than hardcoded.
    """
    lowest, highest = levels[0], levels[-1]
    if lowest == "none":
        return f"'{lowest}' means the degradation is absent; '{highest}' means severe."
    return (f"'{lowest}' means absent or negligible degradation; "
            f"'{highest}' means severe.")


def identification_prompt(degradations, levels=LEVELS, evidence=None, reference_fps=24.0):
    """Shared instruction for synthesis supervision and inference."""
    prompt = ("Inspect this " + ("video" if evidence is not None else "image")
              + " for restoration. Return ONLY one JSON object with these exact keys: "
              + json.dumps(degradations) + ". Each value must be one of " + json.dumps(levels)
              + ". " + _absence_phrase(levels) +
              " Rate each independently, including absent degradations. Do not output explanations.")
    if evidence is not None:
        if isinstance(reference_fps, bool) or not isinstance(reference_fps, (int, float)) or not math.isfinite(reference_fps) or reference_fps <= 0:
            raise ValueError("reference_fps must be positive and finite")
        prompt += (f" Source FPS={evidence.source_fps:g}; source frame count={evidence.source_frame_count}; "
                   f"source endpoint span={(evidence.source_frame_count-1)/evidence.source_fps:g} seconds; "
                   f"sampled FPS={evidence.sampled_fps:g}; "
                   f"sample timestamps in seconds={json.dumps(evidence.timestamps)}. "
                   f"Use {reference_fps:g} FPS as the configured restoration reference, and consider motion. "
                   "Do not mistake sparse observation sampling for a low source frame rate. "
                   "Compression means video coding artifacts (e.g. H.264); blur includes defocus and Gaussian blur.")
    return prompt


def visual_messages(image, prompt):
    visual = ({"type": "video", "video": image.frames} if isinstance(image, VideoEvidence)
              else {"type": "image", "image": image})
    return [{"role": "user", "content": [visual, {"type": "text", "text": prompt}]}]


def process_visual(processor, image, text):
    if isinstance(image, VideoEvidence):
        from transformers.video_utils import VideoMetadata
        metadata = VideoMetadata(total_num_frames=len(image.frames), fps=image.sampled_fps,
                                 frames_indices=list(range(len(image.frames))))
        return processor(text=[text], videos=[image.frames], video_metadata=[metadata],
                         do_sample_frames=False, input_data_format="channels_last",
                         padding=True, return_tensors="pt")
    return processor(text=[text], images=[image], padding=True, return_tensors="pt")


class Identifier:
    def __init__(self, cfg, *, predictor=None):
        self.cfg = cfg
        self.kind = cfg.get("type")
        if self.kind not in ("stub", "qwen_vl_local"):
            raise NotImplementedError(f"Unsupported identifier: {self.kind}")
        # The level list is the checkpoint's output contract, not a policy knob.
        # It may only be a declared schema, and it defaults to the one the
        # historical five-level checkpoints were trained on.
        self.levels = resolve_levels(cfg)
        self.severity_schema = schema_for_levels(self.levels)
        # Existing image callers retain their schema. Project configs select video8 explicitly.
        self.schema = cfg.get("schema", "legacy_image8")
        schemas = {"legacy_image8": DEGRADATIONS, "video8": VIDEO_DEGRADATIONS}
        if self.schema not in schemas:
            raise ValueError("Identifier schema must be video8 or legacy_image8")
        self.degradations = cfg.get("degradations", schemas[self.schema])
        if set(self.degradations) != set(schemas[self.schema]) or len(self.degradations) != 8:
            raise ValueError("Identifier requires all eight degradation categories")
        self.predictor = predictor
        self.model = self.processor = None
        self.stub = cfg.get("stub_degradations", [["noise", "medium"]])
        if self.kind == "stub":
            for degradation, severity in self.stub:
                if degradation not in self.degradations or severity not in self.levels:
                    raise ValueError("Invalid stub degradation or severity")

    def _load(self):
        path = Path(self.cfg.get("model_path", "")).expanduser()
        if not path.is_dir() or not (path / "config.json").is_file():
            raise FileNotFoundError(f"Local Qwen checkpoint missing: {path}; set identifier.model_path")
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        dtype = self.cfg.get("dtype", "bfloat16")
        if dtype not in ("float32", "float16", "bfloat16", "auto"):
            raise ValueError("Invalid Qwen dtype")
        kwargs = {"local_files_only": True, "torch_dtype": getattr(torch, dtype) if dtype != "auto" else "auto"}
        device = self.cfg.get("device", "cuda")
        if device == "auto":
            kwargs["device_map"] = "auto"
        self.processor = AutoProcessor.from_pretrained(
            str(self.cfg.get("processor_path") or path), local_files_only=True,
            min_pixels=self.cfg.get("min_pixels", 256 * 28 * 28),
            max_pixels=self.cfg.get("max_pixels", 1024 * 28 * 28),
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(path), **kwargs)
        if self.cfg.get("lora_path"):
            from peft import PeftModel
            adapter = Path(self.cfg["lora_path"]).expanduser()
            if not (adapter / "adapter_config.json").is_file():
                raise FileNotFoundError(f"Identifier LoRA adapter missing: {adapter}")
            self.model = PeftModel.from_pretrained(
                self.model, str(adapter), is_trainable=bool(self.cfg.get("lora_trainable", False)))
        if device != "auto":
            self.model.to(device)
        self.model.eval()

    def _predict(self, image, prompt):
        import torch
        if self.model is None:
            self._load()
        messages = visual_messages(image, prompt)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = process_visual(self.processor, image, text)
        inputs = inputs.to(self.model.device)
        options = {"max_new_tokens": self.cfg.get("max_new_tokens", 512)}
        if self.cfg.get("constrain_severity", False):
            from .video_decoding import generation_options
            options = generation_options(self, inputs["input_ids"].shape[1])
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, **options)
        generated = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]

    def parse(self, response):
        response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
        if response.startswith("```"):
            response = "\n".join(response.splitlines()[1:-1]).strip()
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate degradation key: {key}")
                result[key] = value
            return result
        result = json.loads(response, object_pairs_hook=unique_object)
        if not isinstance(result, dict) or set(result) != set(self.degradations):
            raise ValueError("Qwen must return every degradation exactly once")
        if any(level not in self.levels for level in result.values()):
            raise ValueError("Qwen returned an unknown severity")
        return [(name, result[name]) for name in self.degradations]

    def evaluate(self, frames, sample_stride=8, *, fps=None):
        from baseline.video_io import validate_frames
        from PIL import Image
        validate_frames(frames)
        if not isinstance(sample_stride, int) or sample_stride < 1:
            raise ValueError("Expected a positive integer sample stride")
        evidence = None
        if self.schema == "video8":
            limit = self.cfg.get("max_video_frames", 16)
            if self.cfg.get("dense_short_clips", False) and len(frames) <= limit:
                sample_stride = 1
            evidence = sample_video(frames, fps, sample_stride, limit)
        if self.kind == "stub":
            if evidence is not None:
                return [list(map(tuple, self.stub))]
            return [list(map(tuple, self.stub)) for _ in frames[::sample_stride]]
        attempts = self.cfg.get("max_parse_attempts", 2)
        if not isinstance(attempts, int) or attempts < 1:
            raise ValueError("max_parse_attempts must be positive")
        if evidence is not None and self.cfg.get("resample_on_failure", False):
            from .video_decoding import evaluate_video
            return evaluate_video(self, frames, evidence, attempts)
        prompt = identification_prompt(self.degradations, self.levels, evidence,
                                       self.cfg.get("reference_fps", 24.0))
        results = []
        predict = self.predictor or self._predict
        images = ([evidence] if evidence is not None else
                  [Image.fromarray(frame[:, :, ::-1].copy()) for frame in frames[::sample_stride]])
        for image in images:
            for attempt in range(attempts):
                response = predict(image, prompt)
                try:
                    results.append(self.parse(response))
                    break
                except (ValueError, TypeError) as error:
                    if attempt + 1 == attempts:
                        raise ValueError("Invalid local Qwen identification after retries") from error
        return results

    def __call__(self, frames, sample_stride=8, *, fps=None):
        return self.evaluate(frames, sample_stride, fps=fps)

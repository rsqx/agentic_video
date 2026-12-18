"""Paper-shaped MOS regression, independent of any particular unpublished checkpoint.

The spatial encoder exposes last_hidden_state; the local TorchScript SlowFast
feature extractor accepts [slow, fast] and returns [B, D] or [B, T, D].
No classifier logits or generated numbers are used as quality predictions.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .internlm_loader import require_assets, load_language_model


def quality_prompt(focus=None):
    """Identical pre-numeric prompt for MOS training and inference."""
    return ("Assess the perceptual quality of this restored video, including spatial detail, "
            "artifacts and temporal consistency. " + (f"Restoration task: {focus}. " if focus else "")
            + "Predict a mean opinion score from 0 (worst) to 100 (best). The quality score is")


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def motion_clips(frames, cfg):
    """Cover the whole video with consecutive clips; pad only the final clip.

    Frames are RGB uint8. Each result is a normalized pair of NCTHW tensors.
    Temporal sampling is independent of the sparse spatial frame sampling.
    """
    count = positive_int(cfg.get("motion_frames", 32), "motion_frames")
    alpha = positive_int(cfg.get("slowfast_alpha", 4), "slowfast_alpha")
    size = positive_int(cfg.get("motion_size", 224), "motion_size")
    if count < alpha or count % alpha:
        raise ValueError("motion_frames must be divisible by slowfast_alpha")
    mean = torch.tensor(cfg.get("motion_mean", [0.45] * 3)).view(3, 1, 1, 1)
    std = torch.tensor(cfg.get("motion_std", [0.225] * 3)).view(3, 1, 1, 1)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid SlowFast normalization")
    for start in range(0, len(frames), count):
        clip = frames[start:start + count]
        clip = clip + [clip[-1]] * (count - len(clip))
        pixels = torch.from_numpy(np.stack(clip)).permute(0, 3, 1, 2).float().div(255)
        # Resize short side, then center crop, as in standard SlowFast inference.
        height, width = pixels.shape[-2:]
        shape = (max(size, round(height * size / min(height, width))),
                 max(size, round(width * size / min(height, width))))
        pixels = F.interpolate(pixels, size=shape, mode="bilinear", align_corners=False)
        top, left = (shape[0] - size) // 2, (shape[1] - size) // 2
        fast = (pixels[:, :, top:top + size, left:left + size].permute(1, 0, 2, 3) - mean) / std
        indices = torch.linspace(0, count - 1, count // alpha).long()
        yield [fast[:, indices].unsqueeze(0), fast.unsqueeze(0)]


class InternLMQualityModel(nn.Module):
    """Spatial/motion tokens + causal InternLM + two-layer MOS regressor.

    Training callers supply a token sequence including the numeric target,
    labels masking the prompt with -100, and score_positions pointing to the
    token immediately BEFORE the numeric target (relative to text input_ids).
    In inference the text ends at that token and positions default to its end.
    """
    def __init__(self, language_model, spatial_encoder, motion_encoder, *, spatial_dim,
                 motion_dim, projector_hidden=None, regressor_hidden=None):
        super().__init__()
        self.language_model = language_model
        self.spatial_encoder = spatial_encoder
        self.motion_encoder = motion_encoder
        hidden = language_model.get_input_embeddings().weight.shape[1]
        def mlp(source, middle, target):
            return nn.Sequential(nn.Linear(source, middle), nn.GELU(), nn.Linear(middle, target))
        self.spatial_projector = mlp(spatial_dim, projector_hidden or hidden, hidden)
        self.motion_projector = mlp(motion_dim, projector_hidden or hidden, hidden)
        self.quality_head = mlp(hidden, regressor_hidden or hidden, 1)

    def encode_spatial(self, pixels):
        # pixels: [sampled frames, C, H, W], retaining spatial patch tokens.
        features = self.spatial_encoder(pixel_values=pixels, return_dict=True).last_hidden_state
        if features.ndim != 3 or features.shape[-1] != self.spatial_projector[0].in_features:
            raise ValueError("Unexpected spatial feature shape")
        return self.spatial_projector(features).flatten(0, 1).unsqueeze(0)

    def encode_motion(self, pathways):
        features = self.motion_encoder(pathways)
        if not isinstance(features, torch.Tensor) or features.ndim not in (2, 3):
            raise ValueError("SlowFast must return feature tensors [B,D] or [B,T,D]")
        if features.shape[-1] != self.motion_projector[0].in_features:
            raise ValueError("SlowFast feature dimension does not match motion_dim")
        if features.ndim == 2:
            features = features.unsqueeze(1)
        return self.motion_projector(features)

    def encode_motion_features(self, features):
        """Project already-extracted frozen SlowFast features.

        ``features`` is the encoder output of a cached sample: one feature
        vector per motion clip, shaped ``[n_clips, D]``. The uncached path
        concatenates the per-clip projections along the sequence axis, so the
        result here must be ``[1, n_clips, D]`` as well. Only the trainable
        projector runs.
        """
        if not isinstance(features, torch.Tensor) or features.ndim not in (2, 3):
            raise ValueError("Cached SlowFast features must be [n_clips,D] or [1,n_clips,D]")
        if features.shape[-1] != self.motion_projector[0].in_features:
            raise ValueError("SlowFast feature dimension does not match motion_dim")
        if features.ndim == 2:
            # One feature per clip: [n_clips, D] -> [1, n_clips, D].
            features = features.unsqueeze(0)
        elif features.shape[0] != 1:
            # [n_clips, 1, D] -> [1, n_clips, D].
            features = features.permute(1, 0, 2)
        return self.motion_projector(features)

    def forward(self, *, visual_tokens, motion_tokens, input_ids, attention_mask,
                labels=None, mos=None, score_positions=None):
        text = self.language_model.get_input_embeddings()(input_ids)
        prefix = torch.cat((visual_tokens, motion_tokens), dim=1).to(text)
        prefix_mask = attention_mask.new_ones(prefix.shape[:2])
        mask = torch.cat((prefix_mask, attention_mask), dim=1)
        embeddings = torch.cat((prefix, text), dim=1)
        limit = getattr(self.language_model.config, "max_position_embeddings", None)
        if limit and embeddings.shape[1] > limit:
            raise ValueError("Assessor tokens exceed InternLM context; reduce sample_frames/video length")
        if mos is not None and (labels is None or score_positions is None):
            raise ValueError("MOS training requires labels and explicit pre-numeric score_positions")
        full_labels = None if labels is None else torch.cat(
            (labels.new_full(prefix.shape[:2], -100), labels), dim=1)
        # Keep only the final layer. CE needs vocabulary logits at supervised
        # positions only, avoiding [all video tokens, 128K vocabulary] tensors.
        language_loss = None
        if callable(getattr(self.language_model, "get_decoder", None)):
            result = self.language_model.get_decoder()(
                inputs_embeds=embeddings, attention_mask=mask, output_hidden_states=False,
                return_dict=True, use_cache=False)
            final_states = result.last_hidden_state
            if full_labels is not None:
                targets = full_labels[:, 1:]
                supervised = targets != -100
                if not supervised.any():
                    raise ValueError("Language training requires supervised target tokens")
                logits = self.language_model.get_output_embeddings()(final_states[:, :-1][supervised])
                language_loss = F.cross_entropy(logits.float(), targets[supervised])
        else:
            result = self.language_model(inputs_embeds=embeddings, attention_mask=mask,
                                         labels=full_labels, output_hidden_states=True,
                                         return_dict=True, use_cache=False)
            final_states = result.hidden_states[-1]
            language_loss = result.loss if labels is not None else None
        if score_positions is None:
            positions = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
            score_positions = positions.masked_fill(attention_mask == 0, -1).max(dim=1).values
        if ((score_positions < 0) | (score_positions >= input_ids.shape[1])).any():
            raise ValueError("Invalid pre-numeric score_positions")
        batch = torch.arange(input_ids.shape[0], device=input_ids.device)
        if not attention_mask[batch, score_positions].bool().all():
            raise ValueError("score_positions must point to unmasked text tokens")
        states = final_states[batch, score_positions + prefix.shape[1]]
        scores = self.quality_head(states).squeeze(-1)
        quality_loss = None
        if mos is not None:
            targets = torch.as_tensor(mos, device=scores.device, dtype=torch.float32)
            if targets.shape != scores.shape or not torch.isfinite(targets).all() or ((targets < 0) | (targets > 100)).any():
                raise ValueError("MOS targets must match scores and be finite in [0,100]")
            quality_loss = F.l1_loss(scores.float(), targets)
        loss = language_loss
        if quality_loss is not None:
            loss = quality_loss if loss is None else loss + quality_loss
        return {"scores": scores, "loss": loss, "language_loss": language_loss,
                "quality_loss": quality_loss}

    def regression_state_dict(self):
        return {name: getattr(self, name).state_dict()
                for name in ("spatial_projector", "motion_projector", "quality_head")}

    def load_regression_state_dict(self, state):
        expected = {"spatial_projector", "motion_projector", "quality_head"}
        if not isinstance(state, dict) or set(state) != expected:
            raise ValueError(f"Regression checkpoint must contain exactly {sorted(expected)}")
        for name in expected:
            getattr(self, name).load_state_dict(state[name], strict=True)


class LocalInternLMBackend:
    """Lazy caller owns this backend; every asset is read locally, never downloaded."""
    def __init__(self, cfg, *, training=False):
        # Aggregate missing assets before importing Transformers or allocating models.
        paths = require_assets(cfg, training=training)
        from transformers import AutoTokenizer, AutoImageProcessor, CLIPVisionModel, AutoModel
        encoder = cfg.get("spatial_encoder", "clip")
        if encoder not in ("clip", "auto"):
            raise ValueError("spatial_encoder must be clip or auto")
        motion_dim = positive_int(cfg.get("motion_dim", 2304), "motion_dim")
        self.cfg = cfg
        self.device = torch.device(cfg.get("device", "cuda"))
        dtype = cfg.get("dtype", "bfloat16")
        if dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("InternLM dtype must be float32, float16 or bfloat16")
        self.dtype = getattr(torch, dtype)
        local = {"local_files_only": True, "trust_remote_code": cfg.get("trust_remote_code", True)}
        lm = load_language_model(cfg, paths["model_path"], self.dtype, local)
        self.tokenizer = AutoTokenizer.from_pretrained(paths["model_path"], **local)
        self.processor = AutoImageProcessor.from_pretrained(paths["spatial_model_path"], **local)
        spatial_class = CLIPVisionModel if encoder == "clip" else AutoModel
        spatial = spatial_class.from_pretrained(paths["spatial_model_path"], torch_dtype=self.dtype, **local)
        for key, model in (("lora_path", lm), ("spatial_lora_path", spatial)):
            if cfg.get(key):
                from peft import PeftModel
                adapted = PeftModel.from_pretrained(model, paths[key],
                                                    is_trainable=training, **local)
                if key == "lora_path":
                    lm = adapted
                else:
                    spatial = adapted
        motion = torch.jit.load(paths["motion_model_path"], map_location="cpu")
        spatial_dim = cfg.get("spatial_dim", getattr(getattr(spatial, "config", None), "hidden_size", None))
        if spatial_dim is None:
            raise ValueError("Set assessor.spatial_dim for this spatial encoder")
        self.model = InternLMQualityModel(lm, spatial, motion, spatial_dim=spatial_dim,
            motion_dim=motion_dim,
            projector_hidden=cfg.get("projector_hidden"), regressor_hidden=cfg.get("regressor_hidden"))
        if "regression_checkpoint" in paths:
            state = torch.load(paths["regression_checkpoint"], map_location="cpu", weights_only=True)
            self.model.load_regression_state_dict(state)
        self.model.to(device=self.device, dtype=self.dtype).eval()

    def predict(self, spatial_frames, all_frames, focus):
        pixels = self.processor(images=spatial_frames, return_tensors="pt")["pixel_values"].to(
            device=self.device, dtype=self.dtype)
        # The final prompt token precedes the numeric target, as described in III-D.
        prompt = quality_prompt(focus)
        text = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        with torch.inference_mode():
            spatial = self.model.encode_spatial(pixels)
            motion = torch.cat([self.model.encode_motion([p.to(device=self.device, dtype=self.dtype)
                for p in pathways]) for pathways in motion_clips(all_frames, self.cfg)], dim=1)
            result = self.model(visual_tokens=spatial, motion_tokens=motion,
                input_ids=text["input_ids"].to(self.device), attention_mask=text["attention_mask"].to(self.device))
        return float(result["scores"].float().item())

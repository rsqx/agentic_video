"""Explicit InternLM3 weight-compatible Llama runtime (no remote model code).

The supported InternLM3 architecture uses the same GQA, SwiGLU, RMSNorm and
RoPE equations and state-dict names as Llama. Config conversion and strict
checkpoint validation prevent silently using a partially initialized backbone.
The tokenizer remains the checkpoint's InternLM tokenizer.
"""
import inspect
import json
from pathlib import Path


ASSETS = {"model_path": True, "spatial_model_path": True,
          "motion_model_path": False, "regression_checkpoint": False}


def asset_report(cfg, *, training=False):
    """Inspect every configured asset without importing torch or allocating models."""
    assets = {**ASSETS, **{k: True for k in ("lora_path", "spatial_lora_path") if cfg.get(k)}}
    if training and not cfg.get("regression_checkpoint"):
        assets.pop("regression_checkpoint")
    if cfg.get("type") == "internlm_lora":
        assets["lora_path"] = True
    rows = []
    for key, directory in assets.items():
        value = cfg.get(key)
        path = Path(value).expanduser() if value else None
        exists = path is not None and (path.is_dir() if directory else path.is_file())
        rows.append({"asset": key, "path": str(path) if path else None,
                     "expected": "directory" if directory else "file",
                     "status": "available" if exists else "missing"})
    return rows


def require_assets(cfg, *, training=False):
    rows = asset_report(cfg, training=training)
    missing = [r for r in rows if r["status"] == "missing"]
    if missing:
        detail = "; ".join(f"{r['asset']}={r['path'] or '<unset>'}" for r in missing)
        raise FileNotFoundError(f"Missing local Assessor assets: {detail}")
    return {r["asset"]: r["path"] for r in rows}


def internlm3_config(raw):
    """Translate only the explicitly supported InternLM3 causal architecture."""
    from transformers import LlamaConfig
    if raw.get("model_type") != "internlm3" or raw.get("architectures") != ["InternLM3ForCausalLM"]:
        raise ValueError("internlm3_llama requires an InternLM3ForCausalLM checkpoint")
    if raw.get("qkv_bias", False) != raw.get("bias", False):
        raise ValueError("internlm3_llama requires matching qkv_bias and bias")
    keys = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "hidden_act",
            "max_position_embeddings", "initializer_range", "rms_norm_eps",
            "tie_word_embeddings", "attention_dropout", "head_dim",
            "bos_token_id", "eos_token_id", "pad_token_id")
    # Use InternLM3 defaults rather than Llama defaults (notably context/vocab).
    kwargs = dict(vocab_size=128512, hidden_size=4096, intermediate_size=11008,
                  num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=32,
                  hidden_act="silu", max_position_embeddings=32768, initializer_range=0.02,
                  rms_norm_eps=1e-6, tie_word_embeddings=False, attention_dropout=0.0)
    kwargs.update({k: raw[k] for k in keys if k in raw})
    kwargs.update(attention_bias=raw.get("bias", False), mlp_bias=raw.get("bias", False), use_cache=False)
    rope = dict(raw.get("rope_scaling") or {})
    rope["rope_type"] = rope.pop("type", rope.get("rope_type", "default"))
    theta = raw.get("rope_theta", 10000.0)
    if "rope_parameters" in inspect.signature(LlamaConfig).parameters:
        kwargs["rope_parameters"] = {**rope, "rope_theta": theta}
    else:  # Transformers 4.x
        kwargs.update(rope_theta=theta, rope_scaling=rope if rope["rope_type"] != "default" else None)
    return LlamaConfig(**kwargs)


def checkpoint_shapes(path):
    """Read safetensors shapes only; no tensor data or 8B allocation."""
    from safetensors import safe_open
    path = Path(path)
    index_path = path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())["weight_map"] if index_path.is_file() else None
    files = sorted(set(index.values())) if index else ["model.safetensors"]
    shapes = {}
    for name in files:
        file = (path / name).resolve()
        if not file.is_relative_to(path.resolve()):
            raise ValueError("Checkpoint shard must be inside model_path")
        with safe_open(str(file), framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if key in shapes or (index is not None and index.get(key) != name):
                    raise ValueError(f"Duplicate or incorrectly indexed tensor: {key}")
                shapes[key] = tuple(shard.get_slice(key).get_shape())
    if index is not None and set(index) != set(shapes):
        raise ValueError("Safetensors index does not match shard contents")
    return shapes


def validate_checkpoint(path, config):
    import torch
    from transformers import LlamaForCausalLM
    with torch.device("meta"):
        expected = {k: tuple(v.shape) for k, v in LlamaForCausalLM(config).state_dict().items()}
    actual = checkpoint_shapes(path)
    missing, extra = sorted(expected.keys() - actual.keys()), sorted(actual.keys() - expected.keys())
    mismatch = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
    if missing or extra or mismatch:
        raise ValueError(f"InternLM3 checkpoint mismatch: missing={missing}, unexpected={extra}, shapes={mismatch}")
    return len(actual)


def load_language_model(cfg, path, dtype, local):
    backend = cfg.get("language_backend", "auto")
    if backend == "auto":
        from transformers import AutoModelForCausalLM
        try:
            return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **local)
        except ImportError as exc:
            raise RuntimeError("InternLM remote code is incompatible with this Transformers version. "
                               "For the supported InternLM3 checkpoint, set assessor.language_backend=internlm3_llama.") from exc
    if backend != "internlm3_llama":
        raise ValueError("language_backend must be auto or internlm3_llama")
    from transformers import LlamaForCausalLM
    config = internlm3_config(json.loads((Path(path) / "config.json").read_text()))
    validate_checkpoint(path, config)
    model, info = LlamaForCausalLM.from_pretrained(
        path, config=config, torch_dtype=dtype, local_files_only=True,
        attn_implementation="sdpa", output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"InternLM3 strict loading failed: {info}")
    return model


def probe_language(cfg):
    """Verify local weights' schema, tokenizer and tiny actual decoder on CPU.

    This is a compatibility probe, never a pretrained quality prediction.
    """
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM
    path = Path(cfg["model_path"]).expanduser()
    if cfg.get("language_backend") != "internlm3_llama":
        raise ValueError("Language probe currently requires language_backend=internlm3_llama")
    raw = json.loads((path / "config.json").read_text())
    count = validate_checkpoint(path, internlm3_config(raw))
    tiny = {**raw, "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "max_position_embeddings": 32}
    # Keep caller RNG intact; no production weights are instantiated.
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        model = LlamaForCausalLM(internlm3_config(tiny)).eval()
        result = model.model(input_ids=torch.tensor([[1, 3, 4]]), use_cache=False, return_dict=True)
        if not torch.isfinite(result.last_hidden_state).all():
            raise ValueError("Tiny InternLM3-compatible decoder returned nonfinite states")
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                             trust_remote_code=cfg.get("trust_remote_code", True))
    tokens = tokenizer("The quality score is", return_tensors="pt")
    return {"status": "compatible", "backend": "internlm3_llama", "checkpoint_tensors": count,
            "tokenizer": type(tokenizer).__name__, "prompt_tokens": tokens["input_ids"].shape[1],
            "tiny_hidden_shape": list(result.last_hidden_state.shape),
            "pretrained_weights_loaded": False, "quality_validated": False}

"""Native InternLM3 compatibility, strict local loading and decoder-only MOS."""
import json
import math
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from transformers import LlamaForCausalLM
from baseline.agents.internlm_loader import (
    asset_report, require_assets, internlm3_config, validate_checkpoint, load_language_model)
from baseline.agents.internlm_quality import InternLMQualityModel


def raw_config():
    return dict(model_type="internlm3", architectures=["InternLM3ForCausalLM"],
                hidden_size=32, intermediate_size=48, vocab_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                max_position_embeddings=32, rms_norm_eps=1e-5, hidden_act="silu",
                attention_dropout=0.0, bias=False, qkv_bias=False, tie_word_embeddings=False,
                rope_theta=50000000, rope_scaling={"rope_type": "dynamic", "factor": 6.0},
                bos_token_id=1, eos_token_id=2, pad_token_id=2)


def test_missing_assets_reported_together_before_imports(tmp_path):
    cfg = dict(type="internlm_lora", model_path=str(tmp_path))
    rows = asset_report(cfg)
    assert rows[0]["status"] == "available"
    assert {r["asset"] for r in rows if r["status"] == "missing"} == {
        "spatial_model_path", "motion_model_path", "regression_checkpoint", "lora_path"}
    with pytest.raises(FileNotFoundError) as error:
        require_assets(cfg)
    assert all(key in str(error.value) for key in ("spatial_model_path", "motion_model_path", "regression_checkpoint", "lora_path"))


@pytest.mark.parametrize("patch", [{"model_type": "llama"}, {"qkv_bias": True},
                                   {"architectures": ["InternLM3Model"]}])
def test_native_runtime_rejects_unsupported_architecture(patch):
    with pytest.raises(ValueError):
        internlm3_config({**raw_config(), **patch})


def test_real_native_checkpoint_load_and_strict_schema(tmp_path):
    torch.manual_seed(17)
    cfg = raw_config()
    model = LlamaForCausalLM(internlm3_config(cfg)).eval()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(state, tmp_path / "model.safetensors")
    loaded = load_language_model({"language_backend": "internlm3_llama"}, str(tmp_path), torch.float32, {})
    ids = torch.tensor([[1, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(model(ids, use_cache=False).logits, loaded(ids, use_cache=False).logits)
    state["model.layers.0.self_attn.q_proj.weight"] = torch.ones(3, 3)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="shapes=.*q_proj"):
        validate_checkpoint(tmp_path, internlm3_config(cfg))
    state.pop("model.layers.0.self_attn.q_proj.weight")
    state["untrained.weight"] = torch.ones(1)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing=.*q_proj.*unexpected=.*untrained"):
        validate_checkpoint(tmp_path, internlm3_config(cfg))


def reference_internlm3(model, ids, mask, cfg):
    """No-cache equations from the checkpoint's InternLM3 eager decoder.

    Independent of Transformers attention/masking/RoPE helpers; checks the
    architecture conversion, including GQA and dynamic NTK scale/reset.
    """
    state = model.state_dict()
    hidden = F.embedding(ids, state["model.embed_tokens.weight"])
    length, heads, kvheads, dim = ids.shape[1], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    base = cfg["rope_theta"]
    if length > cfg["max_position_embeddings"]:
        factor = cfg["rope_scaling"]["factor"]
        base *= (factor * length / cfg["max_position_embeddings"] - (factor - 1)) ** (dim / (dim - 2))
    freq = torch.outer(torch.arange(length).float(), 1 / (base ** (torch.arange(0, dim, 2).float() / dim)))
    emb = torch.cat([freq, freq], -1)
    cos, sin = emb.cos()[None, None], emb.sin()[None, None]
    def norm(x, weight):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg["rms_norm_eps"]) * weight
    def rotate(x):
        return x * cos + torch.cat([-x[..., dim // 2:], x[..., :dim // 2]], -1) * sin
    allowed = torch.ones(length, length, dtype=torch.bool).tril()[None, None] & mask[:, None, None, :].bool()
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        x = norm(hidden, state[prefix + "input_layernorm.weight"])
        q, k, v = [F.linear(x, state[prefix + f"self_attn.{name}_proj.weight"]).view(
            ids.shape[0], length, n, dim).transpose(1, 2) for name, n in (("q", heads), ("k", kvheads), ("v", kvheads))]
        q, k = rotate(q), rotate(k)
        k, v = k.repeat_interleave(heads // kvheads, 1), v.repeat_interleave(heads // kvheads, 1)
        weights = (q @ k.transpose(-1, -2) / math.sqrt(dim)).masked_fill(~allowed, torch.finfo(q.dtype).min).softmax(-1)
        attention = (weights @ v).transpose(1, 2).reshape_as(hidden)
        hidden = hidden + F.linear(attention, state[prefix + "self_attn.o_proj.weight"])
        x = norm(hidden, state[prefix + "post_attention_layernorm.weight"])
        gated = F.silu(F.linear(x, state[prefix + "mlp.gate_proj.weight"])) * F.linear(x, state[prefix + "mlp.up_proj.weight"])
        hidden = hidden + F.linear(gated, state[prefix + "mlp.down_proj.weight"])
    return norm(hidden, state["model.norm.weight"])


def test_native_hidden_states_match_internlm3_equations_and_rope_reset():
    torch.manual_seed(42)
    raw = raw_config()
    model = LlamaForCausalLM(internlm3_config(raw)).eval()
    with torch.inference_mode():
        for length in (5, 40, 5):
            ids = torch.randint(3, 64, (2, length))
            mask = torch.ones_like(ids)
            mask[1, -2:] = 0
            expected = reference_internlm3(model, ids, mask, raw)
            result = model.get_decoder()(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
            torch.testing.assert_close(result.last_hidden_state, expected, atol=2e-6, rtol=2e-5)


def test_decoder_only_mos_matches_training_state_and_keeps_lora(monkeypatch):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(23)
    lm = get_peft_model(LlamaForCausalLM(internlm3_config(raw_config())),
                       LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    # Nonzero LoRA: inference through get_decoder must retain the adapter effect.
    for name, parameter in lm.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(parameter, std=0.1)
    model = InternLMQualityModel(lm, nn.Identity(), nn.Identity(), spatial_dim=3,
                                motion_dim=3, projector_hidden=4, regressor_hidden=4).eval()
    ids = torch.tensor([[1, 3, 4], [1, 5, 2]])
    kwargs = dict(visual_tokens=torch.randn(2, 2, 32), motion_tokens=torch.randn(2, 1, 32),
                  input_ids=ids, attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]))
    full = model(**kwargs, labels=torch.tensor([[-100, 3, 4], [-100, 5, -100]]))
    full["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in lm.named_parameters() if "lora_" in n)
    def no_causal_forward(*args, **kwargs):
        pytest.fail("Inference should skip causal LM head and all-layer hidden states")
    monkeypatch.setattr(lm, "forward", no_causal_forward)
    with torch.inference_mode():
        decoded = model(**kwargs)["scores"]
        torch.testing.assert_close(decoded, full["scores"])
        with lm.disable_adapter():
            unadapted = model(**kwargs)["scores"]
        assert not torch.allclose(decoded, unadapted, atol=1e-7, rtol=1e-7)


def test_conversion_preserves_internlm_defaults_not_llama_defaults():
    cfg = internlm3_config(dict(model_type="internlm3", architectures=["InternLM3ForCausalLM"]))
    assert cfg.vocab_size == 128512 and cfg.max_position_embeddings == 32768
    assert cfg.num_hidden_layers == 32 and cfg.num_key_value_heads == 32

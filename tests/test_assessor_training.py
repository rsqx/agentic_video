"""Actual tiny optimizer steps and exported inference checkpoints, offline."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
import yaml

from baseline.training import assessor as training
from baseline.agents.internlm_loader import require_assets
from baseline.agents.internlm_quality import motion_clips
from baseline.media import write_frames
from test_internlm_assessor import tiny_model


class Tokenizer:
    eos_token_id = 5

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1, 2] if add_special_tokens else [3, 4]}

    def save_pretrained(self, path):
        path.mkdir()
        (path / "tokenizer.json").write_text("{}")


class Processor:
    def __call__(self, images, **kwargs):
        return {"pixel_values": torch.tensor(np.stack(images)).permute(0, 3, 1, 2).float() / 255}


def manifest(tmp_path, name="train", mos=55):
    frames = tmp_path / name
    write_frames(frames, [np.full((4, 6, 3), [1, 2, 99], np.uint8)] * 3, 24)
    path = tmp_path / f"{name}.jsonl"
    path.write_text(json.dumps({"video": name, "mos": mos, "focus": "denoising"}) + "\n")
    return path


def test_manifest_rgb_and_pre_numeric_supervision(tmp_path):
    data = training.MOSDataset(manifest(tmp_path))
    sample = data[0]
    assert sample["frames"][0][0, 0].tolist() == [99, 2, 1]
    text = training.supervised_text(Tokenizer(), sample["mos"], sample["focus"])
    assert text["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    assert text["labels"].tolist() == [[-100, -100, 3, 4, 5]]
    assert text["score_positions"].item() == 1


@pytest.mark.parametrize("mos", [True, -1, 101, float("nan"), "55"])
def test_manifest_rejects_ambiguous_mos(tmp_path, mos):
    with pytest.raises(ValueError, match="MOS"):
        training.MOSDataset(manifest(tmp_path, mos=mos))


def test_cosine_schedule_shape():
    """Warmup ramps from a small fraction, then the scale decays to zero."""
    horizon = 1000
    warmup = round(horizon * 0.03)
    assert training.lr_scale(0, horizon, schedule="cosine") == pytest.approx(1 / warmup)
    assert training.lr_scale(warmup, horizon, schedule="cosine") == pytest.approx(1.0, abs=1e-6)
    assert training.lr_scale(horizon // 2, horizon, schedule="cosine") < 0.6
    assert training.lr_scale(horizon - 1, horizon, schedule="cosine") < 0.01
    assert training.lr_scale(5, horizon, schedule="constant") == 1.0
    assert training.lr_scale(5, 0, schedule="cosine") == 1.0


def test_accumulation_averages_last_partial_group():
    model = nn.Linear(1, 1, bias=False)
    model.weight.data.zero_()
    # Required named backbones for mode management; all have no parameters.
    model.language_model = nn.Identity()
    model.spatial_encoder = nn.Identity()
    model.motion_encoder = nn.Identity()
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    def forward(target):
        loss = ((model.weight.sum() - target) ** 2) / 2
        return dict(loss=loss, language_loss=loss, quality_loss=loss)
    metrics = training.train_epoch(model, [2., 10., 14.], optimizer, forward,
                                   accumulation=2, max_grad_norm=1e6)
    assert metrics["updates"] == 2
    # First update moves 0 -> mean(2,10)=6; partial batch must move 6 -> 14.
    assert model.weight.item() == pytest.approx(14)
    def invalid(_):
        nan = model.weight.sum() * float("nan")
        return dict(loss=nan, language_loss=nan, quality_loss=nan)
    with pytest.raises(FloatingPointError):
        training.train_epoch(model, [0], optimizer, invalid)
    assert model.weight.item() == pytest.approx(14)


def test_quality_metrics_rank_ties_and_constant_predictions():
    metrics = training.quality_metrics([10, 10, 30, 40], [20, 20, 60, 80])
    assert metrics["plcc"] == pytest.approx(1)
    assert metrics["srcc"] == pytest.approx(1)
    assert metrics["mos_mae"] == pytest.approx(22.5)
    assert training.quality_metrics([3, 2, 1], [1, 2, 3])["srcc"] == pytest.approx(-1)
    assert training.quality_metrics([1, 1], [2, 3])["plcc"] is None
    # A constant prediction has no defined correlation, but MAE/RMSE still hold
    # and must not be reported as zero.
    constant = training.quality_metrics([5] * 5, [1, 2, 3, 4, 5])
    assert constant["plcc"] is None and constant["srcc"] is None and constant["krcc"] is None
    assert constant["status"] == "constant_input"
    assert constant["mos_mae"] > 0


def test_krcc_and_rmse_are_reported_alongside_mae():
    metrics = training.quality_metrics([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert metrics["mos_rmse"] == pytest.approx(0)
    assert metrics["krcc"] == pytest.approx(1)
    reversed_ = training.quality_metrics([5, 4, 3, 2, 1], [1, 2, 3, 4, 5])
    assert reversed_["krcc"] == pytest.approx(-1)
    # Ties are corrected rather than counted as a full inversion.
    tied = training.quality_metrics([1, 1, 1, 2, 2], [1, 2, 3, 4, 5])
    assert tied["krcc"] is not None and 0 < tied["krcc"] < 1


def test_configure_freezes_real_torchscript_motion():
    model = tiny_model()
    model.motion_encoder = torch.jit.trace(nn.Linear(3, 3), torch.ones(1, 3))
    training.configure_trainable(model, dict(language_lora=False, spatial_lora=False, gradient_checkpointing=False))
    assert all(not p.requires_grad for p in model.motion_encoder.parameters())
    assert all(p.requires_grad for p in model.quality_head.parameters())


def test_target_only_ce_matches_full_causal_loss_and_gradients():
    from copy import deepcopy
    from transformers import LlamaConfig, LlamaForCausalLM
    from baseline.agents.internlm_quality import InternLMQualityModel
    from test_internlm_assessor import TinySpatial, TinyMotion
    torch.manual_seed(5)
    language = LlamaForCausalLM(LlamaConfig(vocab_size=12, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, use_cache=False))
    reference = deepcopy(language)
    model = InternLMQualityModel(language, TinySpatial(), TinyMotion(), spatial_dim=3, motion_dim=3)
    visual, motion = torch.randn(1, 2, 16), torch.randn(1, 1, 16)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    labels = torch.tensor([[-100, -100, 3, 4, 5]])
    actual = model(visual_tokens=visual, motion_tokens=motion, input_ids=ids,
                   attention_mask=torch.ones_like(ids), labels=labels)["language_loss"]
    embeds = torch.cat((visual, motion, reference.get_input_embeddings()(ids)), dim=1)
    full_labels = torch.cat((torch.full((1, 3), -100), labels), dim=1)
    expected = reference(inputs_embeds=embeds, labels=full_labels, use_cache=False).loss
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for (_, a), (_, b) in zip(language.named_parameters(), reference.named_parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-6)


def test_training_updates_heads_and_checkpoint_roundtrip(tmp_path):
    model = tiny_model()
    model.language_model.requires_grad_(False)
    cfg = dict(sample_frames=2, motion_frames=4, slowfast_alpha=2, motion_size=4)
    dataset = training.MOSDataset(manifest(tmp_path))
    before = model.quality_head[0].weight.detach().clone()
    forward = lambda sample: training.sample_forward(model, Tokenizer(), Processor(), sample, cfg)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    metrics = training.train_epoch(model, dataset, optimizer, forward, accumulation=4)
    assert metrics["updates"] == 1
    assert not torch.equal(before, model.quality_head[0].weight)
    assert model.language_model.embedding.weight.grad is None
    assert model.language_model.seen_labels.tolist() == [[-100] * 5 + [3, 4, 5]]
    result = training.validate(model, dataset, forward)
    assert result["samples"] == 1 and result["mos_mae"] >= 0
    assert model.training and not model.language_model.training
    destination = training.save_checkpoint(model, Tokenizer(), tmp_path / "checkpoint", cfg, metrics)
    restored = tiny_model()
    restored.load_regression_state_dict(torch.load(destination / "assessor_regression.pt", weights_only=True))
    model.eval()
    restored.eval()
    assert torch.equal(forward(dataset[0])["scores"],
        training.sample_forward(restored, Tokenizer(), Processor(), dataset[0], cfg)["scores"])
    overlay = yaml.safe_load((destination / "assessor.yaml").read_text())["assessor"]
    assert overlay["regression_checkpoint"] == str(destination / "assessor_regression.pt")
    assert overlay["lora_path"] is None


def test_training_assets_optional_head_but_inference_strict(tmp_path):
    (tmp_path / "lm").mkdir()
    (tmp_path / "vision").mkdir()
    (tmp_path / "motion.ts").touch()
    cfg = dict(model_path=str(tmp_path / "lm"), spatial_model_path=str(tmp_path / "vision"),
               motion_model_path=str(tmp_path / "motion.ts"), regression_checkpoint=None)
    assert "regression_checkpoint" not in require_assets(cfg, training=True)
    with pytest.raises(FileNotFoundError, match="regression_checkpoint"):
        require_assets(cfg)


def test_training_entry_two_epochs_exports_history(tmp_path, monkeypatch):
    train = manifest(tmp_path, "train")
    val = manifest(tmp_path, "val")
    model = tiny_model()
    class Backend:
        def __init__(self, cfg, training):
            self.model, self.tokenizer, self.processor = model, Tokenizer(), Processor()
    monkeypatch.setattr(training, "LocalInternLMBackend", Backend)
    monkeypatch.setattr(training, "configure_trainable", lambda model, _: model.language_model.requires_grad_(False))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(dict(project_root=str(tmp_path),
        assessor=dict(dtype="float32", motion_frames=4, motion_size=4, slowfast_alpha=2, sample_frames=1),
        training=dict(train_manifest=str(train), val_manifest=str(val), output_dir="output", epochs=2))))
    output = training.run_training(config)
    assert len(json.loads((output / "history.json").read_text())) == 2
    assert (output / "epoch-002/assessor.yaml").is_file()
    assert (output / "best_checkpoint.txt").is_file()
    with pytest.raises(FileExistsError):
        training.run_training(config)


def test_schedule_epochs_pins_the_cosine_horizon_across_extensions(tmp_path, monkeypatch, capsys):
    """``schedule_epochs`` keeps total_steps fixed when ``epochs`` is raised.

    Without it, the watcher's "extend by three epochs" would recompute the
    horizon and hand the model a fresh cosine tail at a high learning rate.
    """
    train = manifest(tmp_path, "train")
    val = manifest(tmp_path, "val")
    model = tiny_model()

    class Backend:
        def __init__(self, cfg, training):
            self.model, self.tokenizer, self.processor = model, Tokenizer(), Processor()

    monkeypatch.setattr(training, "LocalInternLMBackend", Backend)
    monkeypatch.setattr(training, "configure_trainable",
                        lambda model, _: model.language_model.requires_grad_(False))

    def horizon(tmp_path, name, **overrides):
        config = tmp_path / name / "config.yaml"
        config.parent.mkdir()
        config.write_text(yaml.safe_dump(dict(project_root=str(tmp_path),
            assessor=dict(dtype="float32", motion_frames=4, motion_size=4,
                          slowfast_alpha=2, sample_frames=1),
            training=dict(train_manifest=str(train), val_manifest=str(val),
                          output_dir=str(tmp_path / name / "out"),
                          lr_schedule="cosine", **overrides))))
        capsys.readouterr()
        training.run_training(config)
        for line in capsys.readouterr().out.splitlines():
            if '"phase": "ready"' in line:
                return json.loads(line)["total_optimizer_steps"]
        raise AssertionError("no ready event")

    short = horizon(tmp_path, "short", epochs=1, schedule_epochs=4)
    extended = horizon(tmp_path, "extended", epochs=2, schedule_epochs=4)
    assert short == extended == 4, "raising epochs must not stretch a pinned horizon"
    # Without the pin the horizon is epochs * updates_per_epoch, and the
    # manifest holds one sample, so two epochs give two steps.
    assert horizon(tmp_path, "unpinned", epochs=2) == 2
    # Past the pinned horizon the cosine scale is clamped to zero, so the
    # extra epochs would train nothing; that must fail rather than pass quietly.
    config = tmp_path / "over" / "config.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(dict(project_root=str(tmp_path),
        assessor=dict(dtype="float32", motion_frames=4, motion_size=4,
                      slowfast_alpha=2, sample_frames=1),
        training=dict(train_manifest=str(train), val_manifest=str(val),
                      output_dir=str(tmp_path / "over" / "out"), lr_schedule="cosine",
                      epochs=5, schedule_epochs=4))))
    with pytest.raises(ValueError, match="exceeds schedule_epochs"):
        training.run_training(config)


def test_training_entry_resumes_from_epoch_checkpoint(tmp_path, monkeypatch):
    train = manifest(tmp_path, "train")
    val = manifest(tmp_path, "val")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(dict(project_root=str(tmp_path),
        assessor=dict(dtype="float32", motion_frames=4, motion_size=4, slowfast_alpha=2, sample_frames=1),
        training=dict(train_manifest=str(train), val_manifest=str(val), output_dir="output", epochs=1,
                      gradient_accumulation=1, learning_rate=.01))))

    class Backend:
        def __init__(self, cfg, training):
            self.model, self.tokenizer, self.processor = tiny_model(), Tokenizer(), Processor()

    monkeypatch.setattr(training, "LocalInternLMBackend", Backend)
    monkeypatch.setattr(training, "configure_trainable", lambda model, _: model.language_model.requires_grad_(False))
    output = training.run_training(config)
    resume_state = torch.load(output / "epoch-001/training_state.pt", map_location="cpu", weights_only=False)
    assert resume_state["epoch"] == 1 and resume_state["optimizer"]

    training.run_training(config, overrides={"resume": str(output / "epoch-001"), "epochs": 2})
    history = json.loads((output / "history.json").read_text())
    assert [row["epoch"] for row in history] == [1, 2]
    assert (output / "epoch-002/training_state.pt").is_file()

    with pytest.raises(ValueError, match="greater than completed epoch"):
        training.run_training(config, overrides={"resume": str(output / "epoch-002"), "epochs": 2})


def test_real_language_and_vision_lora_train_export_reload(tmp_path):
    from copy import deepcopy
    from peft import PeftModel
    from transformers import LlamaConfig, LlamaForCausalLM, CLIPVisionConfig, CLIPVisionModel
    from baseline.agents.internlm_quality import InternLMQualityModel
    from test_internlm_assessor import TinyMotion
    language = LlamaForCausalLM(LlamaConfig(vocab_size=12, hidden_size=16, intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=64, use_cache=False))
    vision = CLIPVisionModel(CLIPVisionConfig(hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, image_size=4, patch_size=2))
    base_lm, base_vision = deepcopy(language), deepcopy(vision)
    model = InternLMQualityModel(language, vision, TinyMotion(), spatial_dim=8, motion_dim=3,
                                projector_hidden=8, regressor_hidden=8)
    training.configure_trainable(model, dict(lora_dropout=0, gradient_checkpointing=True))
    assert model.language_model.peft_config["default"].r == 16
    assert model.spatial_encoder.peft_config["default"].r == 16
    cfg = dict(sample_frames=1, motion_frames=4, motion_size=4, slowfast_alpha=2)
    sample = dict(frames=[np.full((4, 4, 3), 128, np.uint8)] * 3, mos=55)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    original = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_B" in n}
    forward = lambda s: training.sample_forward(model, Tokenizer(), Processor(), s, cfg)
    training.train_epoch(model, [sample], optimizer, forward)
    changed = {n.split(".")[0] for n, p in model.named_parameters()
               if n in original and not torch.equal(p, original[n])}
    assert changed == {"language_model", "spatial_encoder"}
    destination = training.save_checkpoint(model, Tokenizer(), tmp_path / "checkpoint", cfg, {})
    restored = InternLMQualityModel(
        PeftModel.from_pretrained(base_lm, destination / "language_adapter", local_files_only=True),
        PeftModel.from_pretrained(base_vision, destination / "spatial_adapter", local_files_only=True),
        TinyMotion(), spatial_dim=8, motion_dim=3, projector_hidden=8, regressor_hidden=8)
    restored.load_regression_state_dict(torch.load(destination / "assessor_regression.pt", weights_only=True))
    model.eval()
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(forward(sample)["scores"],
            training.sample_forward(restored, Tokenizer(), Processor(), sample, cfg)["scores"])


def test_cached_inputs_reproduce_uncached_forward(tmp_path):
    """A cached sample must drive exactly the same model output as the
    uncached path that decodes the video and computes the SlowFast features.

    The cache stores the processor's pixel_values and the frozen motion
    encoder's output. Serving a sample from the cache must therefore be
    numerically identical to recomputing them.
    """
    model = tiny_model()
    model.language_model.requires_grad_(False)
    cfg = dict(sample_frames=2, motion_frames=4, slowfast_alpha=2, motion_size=4)
    # Nine frames with motion_frames=4 produce three motion clips, so the
    # cached path is exercised with a multi-clip sequence.
    frames_dir = tmp_path / "train"
    write_frames(frames_dir, [np.full((4, 6, 3), [1, 2, 99], np.uint8)] * 9, 24)
    manifest_path = tmp_path / "train.jsonl"
    manifest_path.write_text(json.dumps(
        {"video": "train", "mos": 55, "focus": "denoising"}) + "\n")
    dataset = training.MOSDataset(manifest_path)
    live = dataset[0]

    # Build the cache the way the precompute script does: the processor output
    # and the frozen motion encoder's output, stored verbatim.
    pixels = Processor()(images=[live["frames"][i]
                                 for i in np.linspace(0, len(live["frames"]) - 1, 2).round().astype(int)],
                         return_tensors="pt")["pixel_values"].float()
    with torch.inference_mode():
        per_clip = []
        for clip in motion_clips(live["frames"], cfg):
            out = model.motion_encoder([p.float() for p in clip])
            if out.ndim == 2:
                out = out.unsqueeze(1)
            per_clip.append(out.reshape(out.shape[0], -1))
    # The cache stores one feature vector per motion clip, exactly as the
    # precompute script writes them.
    features = torch.cat(per_clip, dim=0)
    assert features.shape[0] > 1, "the test must cover a multi-clip video"

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    torch.save({"spatial": pixels, "motion": features, "meta": {}},
               cache_dir / f"{Path(dataset.rows[0]['video']).stem}.pt")

    # A second manifest pointing at the same video, so the cached dataset
    # resolves the same sample without recreating the video directory.
    cached_manifest = tmp_path / "cached.jsonl"
    cached_manifest.write_text(manifest_path.read_text())
    cached_dataset = training.MOSDataset(cached_manifest, cache_dir=cache_dir)
    cached = cached_dataset[0]
    assert cached["frames"] is None
    assert torch.equal(cached["spatial"], pixels)
    assert torch.equal(cached["motion"], features)

    forward = lambda sample: training.sample_forward(model, Tokenizer(), Processor(), sample, cfg)
    assert torch.equal(forward(live)["scores"], forward(cached)["scores"])


def test_cache_dir_requires_every_entry(tmp_path):
    """A missing cache entry must fail loudly instead of silently decoding."""
    dataset = training.MOSDataset(manifest(tmp_path), cache_dir=tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="Missing cache entry"):
        dataset[0]


def test_cache_opt_out_row_decodes_while_others_require_the_cache(tmp_path):
    """A row may opt out of the cache so a corpus without one can share a manifest.

    A mixed validation set pairs FineVD (precomputed, 23 GB) with LSVQ (no
    cache). Without a per-row switch the LSVQ rows would abort the whole
    validation pass with FileNotFoundError.
    """
    for name in ("cached", "live"):
        write_frames(tmp_path / name,
                     [np.full((4, 6, 3), [1, 2, 99], np.uint8)] * 3, 24)
    path = tmp_path / "mixed.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in (
        {"video": "cached", "mos": 55, "focus": "denoising"},
        {"video": "live", "mos": 60, "focus": "denoising",
         "dataset": "LSVQ", "cache": False},
    )))
    dataset = training.MOSDataset(path, cache_dir=tmp_path / "empty")
    assert dataset.rows[1]["cache"] is False
    assert dataset._cache_path(dataset.rows[1]) is None
    assert dataset[1]["frames"] is not None, "opted-out row must decode on the fly"
    with pytest.raises(FileNotFoundError, match="Missing cache entry"):
        dataset[0]


def test_row_cache_dir_overrides_the_dataset_root(tmp_path):
    """Two corpora can share one manifest without sharing a stem-keyed cache.

    LSVQ reuses 220 file stems across its batch directories, so its entries
    must live in their own root; otherwise a FineVD entry with the same stem
    would be served in its place.
    """
    for name in ("own", "wrong"):
        write_frames(tmp_path / name,
                     [np.full((4, 6, 3), [1, 2, 99], np.uint8)] * 3, 24)
    own = tmp_path / "own-cache"
    own.mkdir()
    torch.save({"spatial": torch.zeros(1, 3, 4, 4), "motion": torch.zeros(1, 4)},
               own / "own.pt")
    path = tmp_path / "mixed.jsonl"
    path.write_text(json.dumps({"video": "own", "mos": 55, "focus": "denoising",
                                "cache_dir": str(own)}) + "\n")
    dataset = training.MOSDataset(path, cache_dir=tmp_path / "wrong-cache")
    assert dataset.rows[0]["cache_dir"] == str(own.resolve())
    assert dataset._cache_path(dataset.rows[0]) == own / "own.pt"
    assert dataset[0]["spatial"].shape == (1, 3, 4, 4)


def test_relative_row_cache_dir_resolves_against_the_manifest(tmp_path):
    write_frames(tmp_path / "clips", [np.full((4, 6, 3), [1, 2, 99], np.uint8)] * 3, 24)
    local = tmp_path / "local-cache"
    local.mkdir()
    torch.save({"spatial": torch.zeros(1, 3, 4, 4), "motion": torch.zeros(1, 4)},
               local / "clips.pt")
    path = tmp_path / "rel.jsonl"
    path.write_text(json.dumps({"video": "clips", "mos": 55, "focus": "denoising",
                                "cache_dir": "local-cache"}) + "\n")
    dataset = training.MOSDataset(path)
    assert dataset[0]["spatial"].shape == (1, 3, 4, 4)


def test_manifest_rejects_non_string_cache_dir(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"video": "train", "mos": 55, "focus": "denoising",
                                "cache_dir": 7}) + "\n")
    with pytest.raises(ValueError, match="cache_dir must be a path string"):
        training.MOSDataset(path)


def test_manifest_rejects_non_boolean_cache_flag(tmp_path):
    """``cache`` is a switch, so a truthy string must not be read as True."""
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"video": "train", "mos": 55, "focus": "denoising",
                                "cache": "no"}) + "\n")
    with pytest.raises(ValueError, match="cache must be a boolean"):
        training.MOSDataset(path)


def test_validation_criterion_selects_the_named_corpus():
    """Checkpoint selection can follow one corpus while all are still reported."""
    validation = {"mos_mae": 12.0,
                  "by_dataset": {"FineVD": {"mos_mae": 11.0},
                                 "LSVQ": {"mos_mae": 9.0}}}
    assert training.validation_criterion(validation) == 12.0
    assert training.validation_criterion(validation, "FineVD") == 11.0
    assert training.validation_criterion(validation, "LSVQ") == 9.0
    with pytest.raises(ValueError, match="not present"):
        training.validation_criterion(validation, "KoNViD")
    with pytest.raises(ValueError, match="not present"):
        training.validation_criterion({"mos_mae": 12.0}, "FineVD")


def test_encode_motion_features_keeps_the_clip_sequence_axis():
    """Cached motion features must keep the clip count on the sequence axis.

    The uncached path projects each motion clip separately and concatenates
    the results along the sequence axis, so the result is [1, n_clips, D].
    A cached entry stores one feature vector per clip as [n_clips, D]; a
    wrong unsqueeze here puts the clip count on the batch axis and breaks
    the concatenation with the spatial tokens.
    """
    model = tiny_model()
    clips = 5
    features = torch.randn(clips, model.motion_projector[0].in_features)
    cached = model.encode_motion_features(features)
    assert cached.shape[:2] == (1, clips), "clip count must stay on the sequence axis"

    with torch.inference_mode():
        live = torch.cat([model.encode_motion([torch.randn(1, 3, 4, 4, 4),
                                                torch.randn(1, 3, 4, 4, 4)])
                          for _ in range(clips)], dim=1)
    assert live.shape == cached.shape

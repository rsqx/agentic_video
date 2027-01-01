"""Real codec, Qwen processor/model, LoRA gradients, export and leak checks."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from baseline.agents.identifier import Identifier, LEVELS, VIDEO_DEGRADATIONS, sample_video
from baseline.training.identifier import (configure_lora, evaluate_identifier,
    FidelityHead, identification_metrics, paired_fidelity_target, run_training,
    save_checkpoint, supervised_inputs, train_epoch)
from baseline.config import load_config
from baseline.data.identifier import (IdentifierDataset, assert_disjoint, discover_sources,
    group_sources, prepare_identifier_data)
from baseline.media import write_frames

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sources(tmp_path):
    rows = []
    for i in range(3):
        rng = np.random.default_rng(i)
        frames = [rng.integers(0, 256, (32, 48, 3), dtype=np.uint8) for _ in range(17)]
        path = tmp_path/f"source-{i}"
        write_frames(path, frames, 24)
        rows.append({"source_id": f"source-{i}", "video": str(path)})
    return rows


@pytest.fixture
def prepared(sources, tmp_path):
    output = tmp_path/"instructions"
    protocol = prepare_identifier_data(sources, output, severities=["medium"], clip_frames=17)
    return output, protocol


def test_data_synthesis_and_source_isolation(prepared):
    output, protocol = prepared
    assert protocol["counts"] == {"train": 12, "val": 12, "test": 12}
    assert protocol["paper_exact_recipe"] is False
    datasets = [IdentifierDataset(output/f"{s}.jsonl") for s in ("train", "val", "test")]
    assert_disjoint(*datasets)
    for dataset in datasets:
        clean = dataset[0]
        assert set(clean["labels"].values()) == {"none"}
        row = next(r for r in dataset.rows if r["operations"] == ["low frame rate"])
        sample = dataset[dataset.rows.index(row)]
        assert sample["fps"] == 6 and len(sample["frames"]) == 5
        assert "Source FPS=6" in sample["messages"][0]["content"][1]["text"]
        assert sample["labels"]["low frame rate"] == "medium"
        compression = next(r for r in dataset.rows if r["operations"] == ["compression"])
        assert compression["timing"]["operations"][0]["codec"] == "libx264"
    with pytest.raises(FileExistsError):
        prepare_identifier_data([], output)


def test_aliases_and_multiclip_parent_group(sources, tmp_path):
    rows = sources + [{**sources[0], "source_id": "alias"},
                      {**sources[1], "source_id": sources[0]["source_id"]}]
    # Parent ID and exact contents transitively unify groups, leaving only two.
    with pytest.raises(ValueError, match="three independent"):
        group_sources(rows, base_dir=tmp_path)
    grouped = group_sources(sources + [{**sources[0], "source_id": "alias"}], base_dir=tmp_path)
    assert grouped[0]["source_group"] == grouped[-1]["source_group"]
    assert grouped[0]["split"] == grouped[-1]["split"]
    assert grouped == group_sources(sources + [{**sources[0], "source_id": "alias"}], base_dir=tmp_path)
    assert len(discover_sources(tmp_path)) == 3


def test_bad_labels_and_leakage(prepared, tmp_path):
    output, _ = prepared
    train, val = IdentifierDataset(output/"train.jsonl"), IdentifierDataset(output/"val.jsonl")
    val.rows[0]["source_sha256"] = train.rows[0]["source_sha256"]
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint(train, val)
    rows = copy.deepcopy(train.rows)
    rows[0]["labels"].pop("rain")
    path = tmp_path/"bad.json"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="video8"):
        IdentifierDataset(path)
    train.rows[0]["fps"] = 12
    with pytest.raises(ValueError, match="FPS disagree"):
        train[0]


def tiny_runtime(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import (PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen2_5_VLProcessor,
                              Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration)
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
    specials = ["[UNK]", "[PAD]", "<|im_start|>", "<|im_end|>", "<|vision_start|>",
                "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator([json.dumps(dict.fromkeys(VIDEO_DEGRADATIONS, "medium")),
                             "user assistant Inspect video for restoration."],
                            trainers.WordLevelTrainer(special_tokens=specials))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
        eos_token="<|im_end|>", additional_special_tokens=specials[2:])
    template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
        "{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for c in m['content'] %}"
        "{% if c['type'] == 'video' %}<|vision_start|><|video_pad|><|vision_end|>"
        "{% else %}{{ c['text'] }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    processor = Qwen2_5_VLProcessor(tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(min_pixels=28*28, max_pixels=56*56),
        video_processor=Qwen2VLVideoProcessor(size={"shortest_edge": 28*28, "longest_edge": 56*56}),
        chat_template=template)
    config = Qwen2_5_VLConfig(text_config={"hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
        "vocab_size": len(tokenizer), "rope_parameters": {"rope_type": "default", "mrope_section": [1, 1, 2]},
        "bos_token_id": None, "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id},
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
        "out_hidden_size": 32, "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2,
        "window_size": 56, "fullatt_block_indexes": [0]},
        image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        vision_end_token_id=tokenizer.convert_tokens_to_ids("<|vision_end|>"))
    model = Qwen2_5_VLForConditionalGeneration(config)
    base = tmp_path/"tiny-qwen"
    model.save_pretrained(base)
    processor.save_pretrained(base)
    return model, processor, base


def test_real_qwen_lora_training_export_reload(prepared, tmp_path):
    output, _ = prepared
    data = IdentifierDataset(output/"train.jsonl")
    model, processor, base = tiny_runtime(tmp_path)
    cfg = dict(type="qwen_vl_local", schema="video8", model_path=str(base), dtype="float32", device="cpu",
               min_pixels=28*28, max_pixels=56*56, max_video_frames=4, sample_stride=4)
    sample = data[0]
    inputs = supervised_inputs(processor, sample, cfg)
    labels = inputs["labels"]
    count = int((labels[0] == -100).sum())
    assert count > 0 and torch.equal(labels[:, count:], inputs["input_ids"][:, count:])
    assert processor.tokenizer.eos_token_id in labels[0, count:]
    assert labels[0, inputs["input_ids"][0] == model.config.video_token_id].eq(-100).all()
    # max_video_frames=4 increases stride from 4 to ceil(16/3)=6, so sampled FPS=4.
    assert inputs["second_per_grid_ts"] == pytest.approx([2/4])
    with pytest.raises(ValueError, match="max_length"):
        supervised_inputs(processor, sample, cfg, max_length=10)
    model = configure_lora(model, {"lora_rank": 2, "lora_alpha": 4, "lora_dropout": 0.})
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert all("lora_" in name for name, p in parameters)
    assert any("visual" in name for name, p in parameters)
    before = {name: p.detach().clone() for name, p in parameters}
    optimizer = torch.optim.AdamW([p for _, p in parameters], lr=.01)
    metrics = train_epoch(model, data, processor, cfg, optimizer, order=[0, 1, 2], accumulation=2)
    assert metrics["updates"] == 2 and np.isfinite(metrics["loss"])
    assert any(not torch.equal(before[name], p) for name, p in parameters if "visual" in name)
    assert any(not torch.equal(before[name], p) for name, p in parameters if "language_model" in name)
    head = FidelityHead(32)
    aux_optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] +
                                      list(head.parameters()), lr=.001)
    aux_metrics = train_epoch(model, data, processor, cfg, aux_optimizer, order=[0],
                              fidelity_head=head, fidelity_weight=.1)
    assert aux_metrics["fidelity_loss"] > 0 and np.isfinite(aux_metrics["loss"])
    destination = save_checkpoint(model, processor, tmp_path/"export", cfg,
                                  {"smoke_run": True}, fidelity_head=head)
    assert (destination/"fidelity_head.pt").is_file()
    overlay = yaml.safe_load((destination/"identifier.yaml").read_text())
    runtime = Identifier(overlay["identifier"])
    runtime._load()  # exercise actual production PEFT adapter loading
    model.eval()
    with torch.inference_mode():
        expected = model(**inputs).logits
        actual = runtime.model(**inputs).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    pipeline = load_config(ROOT/"configs/baseline_p0.yaml", identifier_path=destination/"identifier.yaml")
    assert pipeline["agents"]["identifier"]["lora_path"] == str(destination/"adapter")


def test_paired_fidelity_target_and_head(prepared):
    output, _ = prepared
    data = IdentifierDataset(output/"train.jsonl")
    clean_row = next(i for i, row in enumerate(data.rows) if row["operations"] == [])
    blur_row = next(i for i, row in enumerate(data.rows) if row["operations"] == ["blur"])
    cfg = {"sample_stride": 8, "max_video_frames": 8}
    clean = data[clean_row]
    blur = data[blur_row]
    clean_evidence = sample_video(clean["frames"], clean["fps"], 8, 8)
    blur_evidence = sample_video(blur["frames"], blur["fps"], 8, 8)
    clean_score = paired_fidelity_target(clean, clean_evidence)
    blur_score = paired_fidelity_target(blur, blur_evidence)
    assert 0 <= blur_score < clean_score <= 1
    # Low-resolution clips have a different frame shape; the target must resize
    # the degraded frame to the clean reference instead of raising.
    lowres_row = next(i for i, row in enumerate(data.rows) if row["operations"] == ["low resolution"])
    lowres = data[lowres_row]
    lowres_evidence = sample_video(lowres["frames"], lowres["fps"], 8, 8)
    lowres_score = paired_fidelity_target(lowres, lowres_evidence)
    assert 0 <= lowres_score < clean_score <= 1
    head = FidelityHead(16)
    prediction = head(torch.zeros(2, 16))
    assert prediction.shape == (2,) and torch.all((prediction >= 0) & (prediction <= 1))


def test_metrics_parse_failures_and_active_classes():
    target = dict.fromkeys(VIDEO_DEGRADATIONS, "none")
    target["noise"] = "high"
    wrong = {**target, "noise": "medium"}
    metrics = identification_metrics([target]*3, [target, wrong, None])
    assert metrics["parse_failures"] == 1
    assert metrics["exact_match"] == pytest.approx(1/3)
    assert metrics["per_category"]["noise"]["active_severity_accuracy"] == pytest.approx(1/3)
    assert metrics["per_category"]["noise"]["ordinal_mae_valid_only"] == .5
    invalid = metrics["confusion_columns"].index("invalid")
    assert metrics["per_category"]["noise"]["confusion"][LEVELS.index("high")][invalid] == 1


def test_generation_evaluation_uses_real_predictions(prepared):
    output, _ = prepared
    dataset = IdentifierDataset(output/"test.jsonl")
    dataset.rows = dataset.rows[:2]
    responses = iter([json.dumps(dataset.rows[0]["labels"]), "not json"])
    identifier = Identifier(dict(type="qwen_vl_local", schema="video8", max_parse_attempts=1),
                            predictor=lambda *_: next(responses))
    metrics, records = evaluate_identifier(identifier, dataset)
    assert metrics["exact_match"] == .5 and metrics["parse_failures"] == 1
    assert records[1]["prediction"] is None
    def broken_backend(*_):
        raise ValueError("Video processor failed")
    identifier.predictor = broken_backend
    with pytest.raises(ValueError, match="processor failed"):
        evaluate_identifier(identifier, dataset)


def test_train_rejects_protocol_drift_before_loading(prepared, tmp_path):
    output, _ = prepared
    config = {"identifier": dict(type="qwen_vl_local", schema="video8", device="cpu", dtype="float32", sample_stride=2),
              "training": {"train_manifest": str(output/"train.jsonl"), "val_manifest": str(output/"val.jsonl"),
                           "output_dir": str(tmp_path/"run")}}
    path = tmp_path/"train.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="protocol"):
        run_training(path)


def test_full_training_entry_and_evaluation_cli(prepared, tmp_path):
    import subprocess
    import sys
    output, _ = prepared
    _, _, base = tiny_runtime(tmp_path)
    cfg = dict(type="qwen_vl_local", schema="video8", model_path=str(base), dtype="float32", device="cpu",
               min_pixels=28*28, max_pixels=56*56, max_new_tokens=8, max_parse_attempts=1)
    config = {"identifier": cfg, "training": {
        "train_manifest": str(output/"train.jsonl"), "val_manifest": str(output/"val.jsonl"),
        "test_manifest": str(output/"test.jsonl"), "output_dir": str(tmp_path/"run"), "epochs": 1,
        "max_train_samples": 2, "max_val_samples": 1, "gradient_accumulation": 4,
        "lora_rank": 2, "lora_alpha": 4}}
    path = tmp_path/"config.yaml"
    path.write_text(yaml.safe_dump(config))
    run = run_training(path)
    history = json.loads((run/"history.json").read_text())
    assert history[0]["train"]["updates"] == 1 and np.isfinite(history[0]["val_loss"])
    state = torch.load(run / "epoch-001/training_state.pt", map_location="cpu", weights_only=False)
    assert state["epoch"] == 1 and state["optimizer"] and len(state["history"]) == 1
    checkpoint = Path((run/"best_checkpoint.txt").read_text().strip())
    result = subprocess.run([sys.executable, "-B", str(ROOT/"scripts/eval/evaluate_identifier.py"),
        "--config", str(checkpoint/"identifier.yaml"), "--manifest", str(output/"test.jsonl"),
        "--output", str(tmp_path/"report")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path/"report/metrics.json").read_text())
    assert report["samples"] == len(IdentifierDataset(output/"test.jsonl")) and report["source_isolation_checked"]
    assert report["smoke_run"] and report["training_smoke_run"] and not report["evaluation_subset"]


def test_actual_local_qwen_tokenizer_masking(prepared):
    from transformers import AutoProcessor
    base = Path('/data0/rrj/models/Qwen2.5-VL-7B-Instruct')
    if not (base/"tokenizer.json").exists():
        pytest.skip("Local full Qwen tokenizer not available")
    processor = AutoProcessor.from_pretrained(base, local_files_only=True, min_pixels=784, max_pixels=3136)
    output, _ = prepared
    sample = IdentifierDataset(output/"train.jsonl")[0]
    inputs = supervised_inputs(processor, sample, {})
    target_ids = inputs["labels"][0][inputs["labels"][0] != -100]
    text = processor.tokenizer.decode(target_ids, skip_special_tokens=True).strip()
    assert json.loads(text) == sample["labels"]
    assert processor.tokenizer.convert_tokens_to_ids("<|im_end|>") in target_ids


def test_parser_rejects_duplicate_categories():
    identifier = Identifier(dict(type="qwen_vl_local", schema="video8"))
    valid = json.dumps(dict.fromkeys(VIDEO_DEGRADATIONS, "none"))
    duplicated = valid[:-1]+', "noise": "high"}'
    with pytest.raises(ValueError, match="Duplicate"):
        identifier.parse(duplicated)

"""Training-budget audit: what the configs actually say, against what the paper says.

This module reads YAML and recorded run histories and produces a comparison. It
**does not change any configuration** and it does not interpret the paper's
hyperparameters as targets to hit. The reason is narrow and specific: the paper
reports "AdamW ... learning rate 1e-3 ... LoRA rank 16" for the Identifier but
does not say which parameter group that rate applies to. With LoRA on a 7B
backbone, 1e-3 and 2e-5 differ by fifty times, so "the paper used 1e-3" is only
actionable once we know whether it meant the adapter weights, the base weights,
or a fused set. Copying the number without that answer would be a guess dressed
as a reproduction.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

# Verbatim from the paper's implementation paragraph, kept separate from any
# interpretation so a reader can check the transcription.
PAPER = {
    "identifier": {
        "backbone": "Qwen2.5-VL-7B",
        "optimizer": "AdamW",
        "epochs": 5,
        "learning_rate": 1e-3,
        "batch_size": 4,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lr_scope": "not stated",
        "source": "Sec. Implementation: 'fine-tuned for 5 epochs using the AdamW "
                  "optimizer with a learning rate of 1x10^-3, a batch size of 4, "
                  "a LoRA rank of 16, and a LoRA alpha of 32'",
    },
    "assessor": {
        "backbone": "InternLM-8B",
        "optimizer": "AdamW",
        "epochs": 10,
        "learning_rate": None,
        "batch_size": 8,
        "lora_rank": 16,
        "lora_alpha": None,
        "lr_scope": "not stated",
        "source": "Sec. Implementation: 'trained with AdamW for 10 epochs using a "
                  "batch size of 8 and a LoRA rank of 16' (learning rate not reported)",
    },
}


def _load_yaml(path):
    with Path(path).open() as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a mapping")
    return data


def _history_epochs(path):
    path = Path(path)
    if not path.is_file():
        return None
    history = json.loads(path.read_text())
    return len(history) if isinstance(history, list) else None


def _trainable_modules(training, kind):
    """Which parameters the configured optimizer actually updates.

    Derived from the config flags the training code reads — not from the paper —
    because the point is to state what *this* run trains.
    """
    if kind == "assessor":
        modules = []
        if training.get("language_lora", True):
            modules.append(f"language LoRA r{training.get('lora_rank', 16)} "
                           f"{training.get('language_target_modules', ['q_proj', 'v_proj'])}")
        if training.get("spatial_lora", True):
            modules.append(f"spatial LoRA r{training.get('lora_rank', 16)} "
                           f"{training.get('spatial_target_modules', ['q_proj', 'v_proj'])}")
        modules += ["spatial_projector", "motion_projector", "quality_head"]
        frozen = ["language backbone", "spatial backbone", "motion encoder (SlowFast)"]
        return modules, frozen
    modules = [f"language LoRA r{training.get('lora_rank', 16)} alpha{training.get('lora_alpha', 32)} "
               f"{training.get('language_target_modules', ['q_proj', 'v_proj'])}"]
    if training.get("vision_lora", True):
        modules.append(f"vision LoRA r{training.get('lora_rank', 16)} "
                       f"{training.get('vision_target_modules', ['qkv', 'proj'])}")
    return modules, ["Qwen language backbone", "Qwen vision backbone"]


def describe_run(config_path, *, history=None, kind=None):
    """One run's actual budget, with the effective batch made explicit."""
    data = _load_yaml(config_path)
    training = data.get("training")
    if not isinstance(training, dict):
        raise ValueError(f"{config_path} has no training block")
    kind = kind or ("assessor" if "assessor" in data else "identifier")
    accumulation = training.get("gradient_accumulation", 1)
    epochs_configured = training.get("epochs")
    epochs_recorded = _history_epochs(history) if history else None
    modules, frozen = _trainable_modules(training, kind)
    schedule = training.get("lr_schedule", "constant")
    return {
        "config": str(config_path),
        "kind": kind,
        "optimizer": "AdamW",
        "learning_rate": training.get("learning_rate"),
        "learning_rate_scope": (
            "single AdamW param group over every trainable parameter: language/vision "
            "LoRA adapters only (both backbones frozen)"
            if kind == "identifier" else
            "single AdamW param group over every trainable parameter: language/spatial "
            "LoRA adapters, both projectors and the quality head together"),
        "lr_schedule": schedule,
        "warmup_fraction": training.get("warmup_fraction") if schedule == "cosine" else None,
        "epochs_configured": epochs_configured,
        "epochs_recorded": epochs_recorded,
        "gradient_accumulation": accumulation,
        "batch_size_per_step": 1,
        "effective_batch": accumulation,
        "weight_decay": training.get("weight_decay"),
        "max_grad_norm": training.get("max_grad_norm"),
        "trainable_modules": modules,
        "frozen_modules": frozen,
        "trainable_parameters": _trainable_parameters(history),
        "seed": training.get("seed"),
    }


def _trainable_parameters(history):
    """Trainable parameter count recorded next to the checkpoint, if any.

    Read from the highest-numbered ``epoch-*/training.json`` beside the history
    file — an extended run's later epoch is the authoritative record.
    """
    if not history:
        return None
    epochs = sorted(Path(history).parent.glob("epoch-*/training.json"),
                    key=lambda path: int(path.parent.name.split("-")[-1])
                    if path.parent.name.split("-")[-1].isdigit() else -1)
    for path in reversed(epochs):
        value = json.loads(path.read_text()).get("trainable_parameters")
        if value is not None:
            return value
    return None


def compare(run, paper=PAPER):
    """Field-by-field comparison that names disagreements instead of scoring them."""
    reference = paper[run["kind"]]
    rows = []
    for field, ours, theirs in (
        ("optimizer", run["optimizer"], reference["optimizer"]),
        ("epochs", run["epochs_recorded"] or run["epochs_configured"], reference["epochs"]),
        ("learning_rate", run["learning_rate"], reference["learning_rate"]),
        ("batch_size", run["effective_batch"], reference["batch_size"]),
        ("lora_rank", _lora_rank(run), reference["lora_rank"]),
        ("lora_alpha", _lora_alpha(run), reference["lora_alpha"]),
    ):
        rows.append({"field": field, "ours": ours, "paper": theirs,
                     "status": _status(ours, theirs)})
    return {"kind": run["kind"], "rows": rows, "paper_source": reference["source"],
            "paper_lr_scope": reference["lr_scope"]}


def _status(ours, theirs):
    if theirs is None:
        return "paper_does_not_report"
    if ours is None:
        return "ours_does_not_report"
    if isinstance(theirs, (int, float)) and isinstance(ours, (int, float)) \
            and not isinstance(theirs, bool) and not isinstance(ours, bool):
        if math.isclose(float(ours), float(theirs)):
            return "match"
        return f"differs_by_x{float(ours) / float(theirs):.3g}"
    return "match" if ours == theirs else "differs"


def _lora_rank(run):
    for module in run["trainable_modules"]:
        if "LoRA r" in module:
            return int(module.split("LoRA r")[1].split()[0])
    return None


def _lora_alpha(run):
    for module in run["trainable_modules"]:
        if "alpha" in module:
            return int(module.split("alpha")[1].split()[0])
    return None


def audit(configs):
    """Audit a mapping of label -> ``(config, history)`` pairs."""
    runs, comparisons = {}, {}
    for label, (config, history) in configs.items():
        run = describe_run(config, history=history)
        runs[label] = run
        comparisons[label] = compare(run)
    blockers = []
    for label, result in comparisons.items():
        if "learning_rate" in {row["field"] for row in result["rows"]}:
            lr_row = next(row for row in result["rows"] if row["field"] == "learning_rate")
            if lr_row["paper"] is not None and lr_row["status"] != "match":
                blockers.append(
                    f"{label}: learning rate {lr_row['ours']!r} vs paper {lr_row['paper']!r}. "
                    f"The paper does not state which parameter group its rate applies to. "
                    f"Do not change it to the paper number until that is known.")
    return {"runs": runs, "comparisons": comparisons, "blockers": blockers,
            "changed_any_configuration": False}

"""Offline Qwen2.5-VL video8 LoRA SFT and generation-based evaluation."""
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import yaml

from baseline.agents.identifier import (Identifier, LEVELS, VIDEO_DEGRADATIONS,
    identification_prompt, process_visual, sample_video, visual_messages)
from baseline.data.identifier import IdentifierDataset, assert_disjoint, check_protocol


def _rng_state(rng):
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state(), "local": rng.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        cuda_states = state["cuda"]
        if isinstance(cuda_states, list):
            # One state per visible CUDA device (modern format).
            n = min(torch.cuda.device_count(), len(cuda_states))
            for i in range(n):
                torch.cuda.set_rng_state(cuda_states[i], i)
        else:
            # Legacy single-state format kept for backward compatibility.
            torch.cuda.set_rng_state_all(cuda_states)


def _load_training_state(path):
    path = Path(path)
    state_path = path / "training_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint missing training_state.pt: {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    required = {"epoch", "optimizer", "history", "best", "rng"}
    if not required.issubset(state):
        raise ValueError(f"Resume state missing keys: {sorted(required - set(state))}")
    return state


def supervised_inputs(processor, sample, cfg, *, max_length=4096):
    evidence = sample_video(sample["frames"], sample["fps"], cfg.get("sample_stride", 8), cfg.get("max_video_frames", 16))
    prompt = identification_prompt(VIDEO_DEGRADATIONS, evidence=evidence, reference_fps=cfg.get("reference_fps", 24.))
    messages = visual_messages(evidence, prompt)
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    target = json.dumps({d: sample["labels"][d] for d in VIDEO_DEGRADATIONS})
    full = processor.apply_chat_template(messages + [{"role": "assistant", "content": target}],
                                         tokenize=False, add_generation_prompt=False)
    inputs = process_visual(processor, evidence, full)
    prefix_ids = process_visual(processor, evidence, prefix)["input_ids"]
    count = prefix_ids.shape[1]
    if inputs["input_ids"].shape[1] <= count or not torch.equal(inputs["input_ids"][:, :count], prefix_ids):
        raise ValueError("Chat template/tokenizer does not preserve the assistant prefix; refusing incorrect label masking")
    if inputs["input_ids"].shape[1] > max_length:
        raise ValueError("Sequence exceeds max_length; lower video pixels/frames instead of truncating visual tokens or targets")
    labels = inputs["input_ids"].clone()
    labels[:, :count] = -100
    inputs["labels"] = labels
    return inputs


def configure_lora(model, options):
    from peft import LoraConfig, TaskType, get_peft_model
    # Explicit module paths prevent language suffixes from accidentally selecting vision blocks.
    language = options.get("language_target_modules", ["q_proj", "v_proj"])
    vision = options.get("vision_target_modules", ["qkv", "proj"])
    if hasattr(model, "peft_config"):
        # A resumed adapter is loaded as trainable by Identifier._load().
        # Reapply runtime settings because PEFT does not enable checkpointing.
        if options.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        return model
    targets = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear) and
               (("language_model." in name and name.rsplit(".", 1)[-1] in language) or
                (options.get("vision_lora", True) and ".visual." in "."+name and name.rsplit(".", 1)[-1] in vision))]
    if not targets or not any("language_model." in name for name in targets):
        raise ValueError("No matching Qwen language LoRA modules")
    if options.get("vision_lora", True) and not any(".visual." in "."+name for name in targets):
        raise ValueError("No matching Qwen vision LoRA modules")
    if options.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM,
        r=positive_int(options.get("lora_rank", 16), "lora_rank"),
        lora_alpha=positive_int(options.get("lora_alpha", 32), "lora_alpha"),
        lora_dropout=options.get("lora_dropout", .05), target_modules=targets, bias="none"))
    return model


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def train_epoch(model, dataset, processor, cfg, optimizer, *, order, accumulation=1, max_length=4096,
                max_grad_norm=1., progress=None):
    accumulation = positive_int(accumulation, "gradient_accumulation")
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    total, updates = 0., 0
    for start in range(0, len(order), accumulation):
        group = order[start:start+accumulation]
        optimizer.zero_grad(set_to_none=True)
        for index in group:
            inputs = supervised_inputs(processor, dataset[index], cfg, max_length=max_length).to(model.device)
            loss = model(**inputs).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite Identifier training loss")
            total += float(loss.detach())
            (loss / len(group)).backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        updates += 1
        if progress:
            progress({"phase": "train", "samples": start+len(group), "total_samples": len(order),
                      "updates": updates, "loss": total/(start+len(group))})
    return {"loss": total/len(order), "updates": updates}


def validation_loss(model, dataset, processor, cfg, max_length):
    model.eval()
    total = 0.
    with torch.inference_mode():
        for index in range(len(dataset)):
            inputs = supervised_inputs(processor, dataset[index], cfg, max_length=max_length).to(model.device)
            loss = float(model(**inputs).loss)
            if not math.isfinite(loss):
                raise FloatingPointError("Nonfinite validation loss")
            total += loss
    return total/len(dataset)


def save_checkpoint(model, processor, destination, cfg, metadata):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(destination / "adapter")
    processor.save_pretrained(destination / "processor")
    exported = {**cfg, "type": "qwen_vl_local", "schema": "video8", "lora_path": str(destination / "adapter"),
                "processor_path": str(destination / "processor")}
    (destination / "identifier.yaml").write_text(yaml.safe_dump({"identifier": exported}, sort_keys=False))
    (destination / "training.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    return destination


def run_training(config_path, *, overrides=None):
    config_path = Path(config_path).expanduser().resolve()
    config = yaml.safe_load(config_path.read_text())
    cfg, opts = dict(config["identifier"]), {**config["training"], **(overrides or {})}
    resume = opts.pop("resume", None)
    resume_state = _load_training_state(resume) if resume else None
    if resume:
        resume_path = Path(resume).expanduser().resolve()
        if not resume_path.is_dir() or resume_path.name != f"epoch-{int(resume_state['epoch']):03d}":
            raise ValueError("Resume must point to a completed epoch checkpoint directory")
        cfg["lora_path"] = str((resume_path / "adapter").resolve())
        cfg["lora_trainable"] = True
    else:
        resume_path = None
    root = Path(config.get("project_root", config_path.parent.parent)).expanduser().resolve()
    def local_path(value):
        path = Path(value).expanduser()
        return (root/path).resolve()
    for key in ("model_path", "lora_path", "processor_path"):
        if cfg.get(key):
            cfg[key] = str(local_path(cfg[key]))
    if cfg.get("type") != "qwen_vl_local" or cfg.get("schema") != "video8":
        raise ValueError("Training requires qwen_vl_local with schema=video8")
    if cfg.get("dtype", "bfloat16") not in ("float32", "bfloat16") or cfg.get("device") == "auto":
        raise ValueError("Training requires float32/bfloat16 and a single explicit device")
    if cfg.get("lora_path") and not resume:
        raise ValueError("This trainer starts fresh; choose the base model without lora_path")
    train = IdentifierDataset(local_path(opts["train_manifest"]))
    val = IdentifierDataset(local_path(opts["val_manifest"])) if opts.get("val_manifest") else None
    test = IdentifierDataset(local_path(opts["test_manifest"])) if opts.get("test_manifest") else None
    assert_disjoint(train, val, test)
    for name, dataset in (("train", train), ("val", val)):
        if opts.get(f"max_{name}_samples") is not None and dataset is not None:
            dataset.rows = dataset.rows[:positive_int(opts[f"max_{name}_samples"], f"max_{name}_samples")]
    for dataset in (train, val, test):
        if dataset is None:
            continue
        check_protocol(dataset, cfg)
    epochs = positive_int(opts.get("epochs", 3), "epochs")
    accumulation = positive_int(opts.get("gradient_accumulation", 4), "gradient_accumulation")
    max_length = positive_int(opts.get("max_length", 4096), "max_length")
    for key, default in (("learning_rate", 2e-5), ("max_grad_norm", 1.)):
        if not math.isfinite(opts.get(key, default)) or opts.get(key, default) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    output = local_path(opts["output_dir"])
    if output.exists() and not resume:
        raise FileExistsError(f"Choose a fresh output_dir: {output}")
    if resume and output != resume_path.parent:
        raise ValueError("Resume checkpoint must belong to the configured output_dir")
    if resume:
        if not output.is_dir():
            raise FileNotFoundError(f"Resume output directory missing: {output}")
        completed_epoch = int(resume_state["epoch"])
        if epochs <= completed_epoch:
            raise ValueError(f"--epochs must be greater than completed epoch {completed_epoch}")
    seed = opts.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    runtime = Identifier(cfg)
    print(json.dumps({"phase": "loading", "train_samples": len(train), "val_samples": len(val) if val else 0}), flush=True)
    runtime._load()
    runtime.model = configure_lora(runtime.model, opts)
    parameters = [p for p in runtime.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=opts.get("learning_rate", 2e-5), weight_decay=opts.get("weight_decay", .01))
    output.mkdir(parents=True, exist_ok=bool(resume))
    (output / "config.yaml").write_text(yaml.safe_dump({"project_root": str(root), "identifier": cfg, "training": opts}))
    signature_cfg = {k: v for k, v in cfg.items() if k not in ("lora_path", "lora_trainable")}
    signature_opts = {k: v for k, v in opts.items() if k not in ("output_dir", "epochs")}
    signature = json.dumps({"identifier": signature_cfg, "training": signature_opts}, sort_keys=True, default=str)
    if resume_state and resume_state.get("signature") != signature:
        raise ValueError("Resume config differs from the checkpoint (only epochs/output_dir may change)")
    history = resume_state["history"] if resume_state else []
    best = resume_state["best"] if resume_state else float("inf")
    rng = random.Random(seed)
    start_epoch = int(resume_state["epoch"]) + 1 if resume_state else 1
    if resume_state:
        if not isinstance(resume_state["history"], list) or len(resume_state["history"]) != int(resume_state["epoch"]):
            raise ValueError("Resume state history does not match its completed epoch")
        optimizer.load_state_dict(resume_state["optimizer"])
        _restore_rng_state(resume_state["rng"])
        rng.setstate(resume_state["rng"]["local"])
    print(json.dumps({"phase": "ready", "trainable_parameters": sum(p.numel() for p in parameters)}), flush=True)
    for epoch in range(start_epoch, epochs+1):
        started = time.monotonic()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        order = list(range(len(train)))
        rng.shuffle(order)
        def progress(event):
            if torch.cuda.is_available():
                event = {**event, "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated()/2**30}
            line = json.dumps({"epoch": epoch, **event, "elapsed_seconds": time.monotonic()-started})
            with (output/"progress.jsonl").open("a") as stream:
                stream.write(line+"\n")
            print(line, flush=True)
        metrics = {"epoch": epoch, "train": train_epoch(runtime.model, train, runtime.processor, cfg, optimizer,
            order=order, accumulation=accumulation, max_length=max_length,
            max_grad_norm=opts.get("max_grad_norm", 1.), progress=progress)}
        if val:
            metrics["val_loss"] = validation_loss(runtime.model, val, runtime.processor, cfg, max_length)
        metrics["elapsed_seconds"] = time.monotonic()-started
        if torch.cuda.is_available():
            metrics["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated()/2**30
        history.append(metrics)
        destination = save_checkpoint(runtime.model, runtime.processor, output/f"epoch-{epoch:03d}", cfg,
            {"metrics": metrics, "seed": seed, "objective": "assistant-only causal CE", "paper_checkpoint": False,
             "train_manifest": str(train.manifest), "val_manifest": str(val.manifest) if val else None,
             "test_manifest": str(test.manifest) if test else None, "test_used_for_selection": False,
             "trainable_parameters": sum(p.numel() for p in parameters),
             "smoke_run": any(opts.get(k) is not None for k in ("max_train_samples", "max_val_samples"))})
        criterion = metrics.get("val_loss", metrics["train"]["loss"])
        if criterion < best:
            best = criterion
            (output/"best_checkpoint.txt").write_text(str(destination)+"\n")
        (output/"history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        state = {"epoch": epoch, "optimizer": optimizer.state_dict(), "history": history,
                 "best": best, "rng": _rng_state(rng), "signature": signature}
        temporary = destination / "training_state.pt.tmp"
        torch.save(state, temporary)
        temporary.replace(destination / "training_state.pt")
        print(json.dumps(metrics), flush=True)
    return output


def identification_metrics(targets, predictions):
    """Failed parsing counts as wrong, never silently drops hard examples.

    The confusion matrix is sized from ``LEVELS`` at call time, not hardcoded:
    the label vocabulary is a checkpoint contract and already changed once
    (five levels -> four). A fixed 5x6 grid against a four-level vocabulary
    produced a matrix whose shape disagreed with ``confusion_columns`` -- the
    accuracy numbers stayed right but the exported matrix was misaligned.
    """
    if not targets or len(targets) != len(predictions):
        raise ValueError("Need equal nonempty target/prediction lists")
    levels = len(LEVELS)
    invalid = levels                      # one extra column for unparseable answers
    categories = {}
    for degradation in VIDEO_DEGRADATIONS:
        confusion = np.zeros((levels, invalid + 1), dtype=int)
        for target, prediction in zip(targets, predictions):
            actual = LEVELS.index(target[degradation])
            predicted = (LEVELS.index(prediction[degradation])
                         if prediction is not None else invalid)
            confusion[actual, predicted] += 1
        correct = sum(confusion[i, i] for i in range(levels))
        active_total = int(confusion[1:].sum())
        valid_total = int(confusion[:, :levels].sum())
        ordinal = sum(abs(i - j) * confusion[i, j]
                      for i in range(levels) for j in range(levels))
        recalls = [float(confusion[i, i] / confusion[i].sum())
                   for i in range(levels) if confusion[i].sum()]
        categories[degradation] = {"accuracy": float(correct/len(targets)),
            "balanced_accuracy": sum(recalls)/len(recalls) if recalls else None,
            "active_severity_accuracy": float(sum(confusion[i, i] for i in range(1, levels))/active_total) if active_total else None,
            "ordinal_mae_valid_only": float(ordinal/valid_total) if valid_total else None,
            "confusion": confusion.tolist()}
    return {"samples": len(targets), "parse_failures": sum(p is None for p in predictions),
            "exact_match": sum(t == p for t, p in zip(targets, predictions))/len(targets),
            "severity_accuracy": sum(r["accuracy"] for r in categories.values())/len(categories),
            "confusion_columns": LEVELS+["invalid"], "per_category": categories}


def evaluate_identifier(identifier, dataset, *, progress=None):
    targets, predictions, records = [], [], []
    for index in range(len(dataset)):
        sample = dataset[index]
        error = None
        try:
            result = identifier.evaluate(sample["frames"], identifier.cfg.get("sample_stride", 8), fps=sample["fps"])
            prediction = dict(result[0])
        except ValueError as exc:
            # Only generation schema failures are metrics; IO/model/oom errors must abort.
            if not str(exc).startswith("Invalid local Qwen identification after retries"):
                raise
            prediction, error = None, str(exc)
        targets.append(sample["labels"])
        predictions.append(prediction)
        records.append({"id": sample["id"], "target": sample["labels"], "prediction": prediction, "error": error})
        if progress:
            progress({"phase": "evaluate", "samples": index+1, "total_samples": len(dataset)})
    return identification_metrics(targets, predictions), records

"""Local InternLM MOS training on an explicitly normalized JSON/JSONL manifest.

This supplies a reproducible training entry, not unpublished Res-VQ annotations
or paper weights. Samples are processed one video at a time; accumulation defines
the effective batch size without padding video prefixes or dropping long clips.
"""
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
import yaml

from baseline.media import read_media
from baseline.agents.internlm_quality import LocalInternLMBackend, motion_clips, positive_int, quality_prompt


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
        torch.cuda.set_rng_state_all(state["cuda"])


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


class MOSDataset:
    """Rows: {video: path, mos: finite number in [0,100], focus?: str}.

    When ``cache_dir`` is given, each sample is served from a precomputed
    entry that already contains the processor's spatial pixels and the frozen
    SlowFast features. The video is then never decoded, which removes the
    dominant per-sample IO cost on high-resolution datasets. The cached
    tensors are exactly what the uncached path would have produced, so the
    training objective is unchanged.
    """
    def __init__(self, manifest, cache_dir=None):
        self.manifest = Path(manifest).expanduser().resolve()
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else None
        source = self.manifest.read_text(encoding="utf-8")
        rows = ([json.loads(line) for line in source.splitlines() if line.strip()]
                if self.manifest.suffix.lower() == ".jsonl" else json.loads(source))
        if not isinstance(rows, list) or not rows:
            raise ValueError("MOS manifest must contain a nonempty list of samples")
        self.rows = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("video"), str) or not row["video"].strip():
                raise ValueError(f"Sample {index}: video must be a nonempty path string")
            score = row.get("mos")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError(f"Sample {index}: MOS must be finite in [0,100]; normalize your dataset explicitly")
            focus = row.get("focus")
            if focus is not None and not isinstance(focus, str):
                raise ValueError(f"Sample {index}: focus must be a string")
            # ``dataset`` tags the source corpus so validation can report each
            # corpus separately: MOS scales are not comparable across datasets,
            # and a pooled MAE hides a model that merely learned the tag.
            dataset = row.get("dataset")
            if dataset is not None and not isinstance(dataset, str):
                raise ValueError(f"Sample {index}: dataset must be a string")
            # ``cache`` opts a single row out of the precomputed cache. A run
            # whose validation manifest mixes a cached corpus with one that has
            # no cache built yet must still work: those rows decode on the fly
            # instead of failing the whole validation pass.
            cache = row.get("cache", True)
            if not isinstance(cache, bool):
                raise ValueError(f"Sample {index}: cache must be a boolean")
            # ``cache_dir`` lets a row name its own cache root. Necessary when
            # two corpora are pooled: the entry name is the video's file stem,
            # and stems are only unique *within* a corpus (LSVQ reuses 220 of
            # them across its batch directories), so one shared directory could
            # serve another video's features.
            row_cache_dir = row.get("cache_dir")
            if row_cache_dir is not None and not isinstance(row_cache_dir, str):
                raise ValueError(f"Sample {index}: cache_dir must be a path string or null")
            video = Path(row["video"]).expanduser()
            video = (self.manifest.parent / video).resolve() if not video.is_absolute() else video.resolve()
            if not video.exists():
                raise FileNotFoundError(f"Sample {index}: {video}")
            root = (Path(row_cache_dir).expanduser() if row_cache_dir is not None
                    else self.cache_dir)
            if root is not None and not root.is_absolute():
                root = self.manifest.parent / root
            self.rows.append(dict(video=str(video), mos=float(score), focus=focus,
                                  dataset=dataset or "unspecified", cache=cache,
                                  cache_dir=str(root.resolve()) if root else None))

    def __len__(self):
        return len(self.rows)

    def _cache_path(self, row):
        if not row.get("cache", True):
            return None
        root = row.get("cache_dir") or self.cache_dir
        if root is None:
            return None
        return Path(root) / f"{Path(row['video']).stem}.pt"

    def __getitem__(self, index):
        row = self.rows[index]
        cached = self._cache_path(row)
        if cached is not None:
            if not cached.is_file():
                raise FileNotFoundError(f"Missing cache entry for sample {index}: {cached}")
            entry = torch.load(cached, map_location="cpu", weights_only=False)
            return {**row, "frames": None,
                    "spatial": entry["spatial"], "motion": entry["motion"]}
        frames, _ = read_media(row["video"])
        return {**row, "frames": [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]}


def supervised_text(tokenizer, mos, focus=None):
    """Keep prompt tokens unchanged and regress BEFORE the first target token.

    Encode the numeric suffix separately so BPE boundary merging cannot move the
    regression position into the target or change the inference prompt tokens.
    """
    prompt = tokenizer(quality_prompt(focus), add_special_tokens=True)["input_ids"]
    target = tokenizer(f" {mos:.4f}", add_special_tokens=False)["input_ids"]
    if not prompt or not target:
        raise ValueError("Tokenizer returned an empty prompt or MOS target")
    if tokenizer.eos_token_id is not None:
        target = [*target, tokenizer.eos_token_id]
    ids = torch.tensor([prompt + target], dtype=torch.long)
    labels = ids.clone()
    labels[:, :len(prompt)] = -100
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                score_positions=torch.tensor([len(prompt) - 1]), mos=torch.tensor([mos], dtype=torch.float32))


def sample_forward(model, tokenizer, processor, sample, cfg):
    device = next(model.quality_head.parameters()).device
    dtype = next(model.spatial_projector.parameters()).dtype
    if sample.get("spatial") is not None:
        # Cached path: the processor output and the frozen SlowFast features are
        # already computed, so only the trainable parts run here.
        pixels = sample["spatial"].to(device=device, dtype=dtype)
        visual = model.encode_spatial(pixels)
        motion = model.encode_motion_features(sample["motion"].to(device=device, dtype=dtype))
    else:
        frames = sample["frames"]
        count = positive_int(cfg.get("sample_frames", 8), "sample_frames")
        indices = np.linspace(0, len(frames) - 1, min(count, len(frames))).round().astype(int)
        pixels = processor(images=[frames[i] for i in indices], return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
        visual = model.encode_spatial(pixels)
        motion = torch.cat([model.encode_motion([p.to(device=device, dtype=dtype) for p in clip])
                            for clip in motion_clips(frames, cfg)], dim=1)
    text = {k: v.to(device) for k, v in supervised_text(tokenizer, sample["mos"], sample.get("focus")).items()}
    return model(visual_tokens=visual, motion_tokens=motion, **text)


def configure_trainable(model, options):
    """Freeze backbones; train rank-16 adapters (default), projectors and MOS head."""
    from peft import LoraConfig, get_peft_model
    for name, attr, task, default_targets in (
        ("language", "language_model", "CAUSAL_LM", ["q_proj", "v_proj"]),
        ("spatial", "spatial_encoder", None, ["q_proj", "v_proj"]),
    ):
        backbone = getattr(model, attr)
        if hasattr(backbone, "peft_config"):
            # Training loader has already enabled the existing adapter weights.
            if options.get(f"{name}_lora", True) is False:
                backbone.requires_grad_(False)
            continue
        backbone.requires_grad_(False)
        if options.get(f"{name}_lora", True):
            rank = positive_int(options.get("lora_rank", 16), "lora_rank")
            adapter = LoraConfig(r=rank, lora_alpha=options.get("lora_alpha", 32),
                lora_dropout=options.get("lora_dropout", 0.05), bias="none", task_type=task,
                target_modules=options.get(f"{name}_target_modules", default_targets))
            setattr(model, attr, get_peft_model(backbone, adapter))
    # ScriptModule does not implement Module.requires_grad_; parameters do.
    for parameter in model.motion_encoder.parameters():
        parameter.requires_grad_(False)
    for name in ("spatial_projector", "motion_projector", "quality_head"):
        getattr(model, name).requires_grad_(True)
    if options.get("gradient_checkpointing", True):
        lm = model.language_model
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def set_training_mode(model, training):
    model.train(training)
    # Frozen backbones must not change dropout/statistics across training samples.
    for name in ("language_model", "spatial_encoder", "motion_encoder"):
        backbone = getattr(model, name)
        if not any(p.requires_grad for p in backbone.parameters()):
            backbone.eval()


def _sample_loader(dataset, order, workers, prefetch):
    """Yield samples in the given order, optionally prefetched by worker processes.

    The order is fixed by the caller (the training shuffle is applied before),
    so prefetching does not change which samples are seen or their sequence.
    """
    if not workers:
        for index in order:
            yield dataset[index]
        return
    from torch.utils.data import DataLoader, Subset
    # Subset keeps the caller's order; batch_size=1 keeps the per-sample
    # accumulation semantics of the training loop.
    loader = DataLoader(Subset(dataset, list(order)), batch_size=None,
                        shuffle=False, num_workers=workers,
                        prefetch_factor=prefetch if prefetch else None,
                        collate_fn=lambda item: item)
    for sample in loader:
        yield sample


def lr_scale(step, total_steps, *, schedule="constant", warmup_fraction=0.03):
    """Multiplier applied to the base learning rate at optimizer ``step``.

    ``constant`` reproduces the previous behaviour exactly. ``cosine`` warms up
    over the first ``warmup_fraction`` of training and then decays to zero,
    which removes the constant-LR jitter that kept the validation MAE
    oscillating instead of settling.
    """
    if schedule == "constant" or total_steps <= 0:
        return 1.0
    warmup = int(round(total_steps * warmup_fraction))
    if step < warmup:
        # Linear warmup from a small fraction so the very first update cannot
        # destabilise the freshly attached LoRA adapters.
        return max(1e-3, (step + 1) / max(warmup, 1))
    progress = (step - warmup) / max(total_steps - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train_epoch(model, dataset, optimizer, forward, *, accumulation=1, max_grad_norm=1.0,
                order=None, progress=None, workers=0, prefetch=2,
                schedule="constant", warmup_fraction=0.03, step_offset=0,
                total_steps=0, base_lr=None):
    accumulation = positive_int(accumulation, "gradient_accumulation")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive")
    set_training_mode(model, True)
    order = list(range(len(dataset))) if order is None else list(order)
    if not order:
        raise ValueError("Cannot train on an empty dataset")
    parameters = [p for p in model.parameters() if p.requires_grad]
    totals = dict(loss=0.0, language_loss=0.0, quality_loss=0.0)
    optimizer.zero_grad(set_to_none=True)
    updates = 0
    samples = _sample_loader(dataset, order, workers, prefetch)
    for start in range(0, len(order), accumulation):
        group = order[start:start + accumulation]
        # Divide by the actual group size, including the final partial batch.
        for index in group:
            result = forward(next(samples))
            if not all(torch.isfinite(result[key]).all() for key in totals):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(f"Nonfinite Assessor loss at sample {index}")
            (result["loss"] / len(group)).backward()
            for key in totals:
                totals[key] += float(result[key].detach())
        if base_lr is not None:
            scale = lr_scale(step_offset + updates, total_steps,
                             schedule=schedule, warmup_fraction=warmup_fraction)
            for param_group in optimizer.param_groups:
                param_group["lr"] = base_lr * scale
        torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        updates += 1
        if progress is not None:
            event = {"phase": "train", "samples": min(start + len(group), len(order)),
                     "total_samples": len(order), "updates": updates,
                     **{k: v / min(start + len(group), len(order)) for k, v in totals.items()}}
            if base_lr is not None:
                event["lr"] = optimizer.param_groups[0]["lr"]
            progress(event)
    return {**{k: v / len(order) for k, v in totals.items()}, "updates": updates}


def quality_metrics(predictions, targets):
    """Agreement metrics from the shared implementation.

    Delegated to ``baseline.iqa_metrics`` so a run's recorded history and a
    separate evaluation script cannot diverge. Checkpoint selection reads
    ``mos_mae`` only (see ``validation_criterion``), so adding metrics here does
    not change which epoch is chosen.
    """
    from baseline.iqa_metrics import quality_metrics as shared
    return shared(predictions, targets)


def validate(model, dataset, forward, *, progress=None, workers=0, prefetch=2):
    was_training = model.training
    set_training_mode(model, False)
    predictions, targets, groups = [], [], []
    try:
        with torch.inference_mode():
            samples = _sample_loader(dataset, range(len(dataset)), workers, prefetch)
            for index, sample in enumerate(samples):
                result = forward(sample)
                prediction = float(result["scores"].float().item())
                if not math.isfinite(prediction):
                    raise FloatingPointError("Nonfinite validation score")
                # Read annotations without decoding the same video a second time.
                row = dataset.rows[index]
                predictions.append(prediction)
                targets.append(row["mos"])
                groups.append(row.get("dataset") or "unspecified")
                if progress is not None:
                    progress({"phase": "validation", "samples": index + 1, "total_samples": len(dataset)})
    finally:
        set_training_mode(model, was_training)
    metrics = quality_metrics(predictions, targets)
    # Per-corpus metrics: MOS scales differ between datasets, so a single pooled
    # MAE can reward learning the dataset tag instead of image quality.
    if len(set(groups)) > 1:
        order = sorted(set(groups))
        predictions, targets = np.asarray(predictions, float), np.asarray(targets, float)
        groups = np.asarray(groups)
        metrics["by_dataset"] = {
            name: quality_metrics(predictions[groups == name], targets[groups == name])
            for name in order}
    return metrics


def validation_criterion(validation, dataset=None):
    """The MAE that decides the best checkpoint, optionally per corpus.

    A validation manifest that pools two corpora reports a pooled MAE weighted
    by each corpus' size, which is not the number the run is judged on. Naming a
    dataset here makes model selection use that corpus' own MAE, while the full
    per-corpus breakdown is still recorded for reporting.
    """
    if dataset is None:
        return validation["mos_mae"]
    groups = validation.get("by_dataset")
    if not groups or dataset not in groups:
        raise ValueError(f"validation dataset {dataset!r} not present; "
                         f"available: {sorted(groups) if groups else 'pooled only'}")
    return groups[dataset]["mos_mae"]


def save_checkpoint(model, tokenizer, destination, assessor_cfg, metadata):
    """Export the exact inference schema, optional adapters and reusable overlay."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    cfg = {**assessor_cfg, "type": "internlm_local", "lora_path": None, "spatial_lora_path": None}
    for attr, key, directory in (("language_model", "lora_path", "language_adapter"),
                                  ("spatial_encoder", "spatial_lora_path", "spatial_adapter")):
        model_part = getattr(model, attr)
        if hasattr(model_part, "peft_config"):
            path = destination / directory
            model_part.save_pretrained(path)
            cfg[key] = str(path)
    tokenizer.save_pretrained(destination / "tokenizer")
    checkpoint = destination / "assessor_regression.pt"
    torch.save({key: {name: tensor.detach().cpu() for name, tensor in value.items()}
                for key, value in model.regression_state_dict().items()}, checkpoint)
    cfg["regression_checkpoint"] = str(checkpoint)
    (destination / "assessor.yaml").write_text(yaml.safe_dump({"assessor": cfg}, sort_keys=False))
    (destination / "training.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    return destination


def run_training(config_path, *, overrides=None):
    config_path = Path(config_path).expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text())
    if not isinstance(cfg, dict) or not isinstance(cfg.get("assessor"), dict) or not isinstance(cfg.get("training"), dict):
        raise ValueError("Training config requires assessor and training mappings")
    root = Path(cfg.get("project_root", config_path.parent.parent)).expanduser()
    if not root.is_absolute():
        root = config_path.parent / root
    root = root.resolve()
    assessor, options = dict(cfg["assessor"]), dict(cfg["training"])
    options.update(overrides or {})
    resume = options.pop("resume", None)
    resume_path = Path(resume).expanduser().resolve() if resume else None
    resume_state = _load_training_state(resume_path) if resume_path else None
    if resume_path:
        if not resume_path.is_dir() or resume_path.name != f"epoch-{int(resume_state['epoch']):03d}":
            raise ValueError("Resume must point to a completed epoch checkpoint directory")
        for key, child in (("lora_path", "language_adapter"),
                           ("spatial_lora_path", "spatial_adapter")):
            adapter = resume_path / child
            if adapter.is_dir():
                assessor[key] = str(adapter)
        assessor["regression_checkpoint"] = str(resume_path / "assessor_regression.pt")
    for key in ("model_path", "spatial_model_path", "motion_model_path", "regression_checkpoint", "lora_path", "spatial_lora_path"):
        if assessor.get(key):
            path = Path(assessor[key]).expanduser()
            assessor[key] = str(path.resolve() if path.is_absolute() else (root / path).resolve())
    if assessor.get("type", "internlm_local") not in ("internlm_local", "internlm_lora"):
        raise ValueError("This training entry supports only InternLM Assessor")
    if assessor.get("dtype", "bfloat16") not in ("float32", "bfloat16"):
        raise ValueError("Training supports float32 or bfloat16; float16 requires a separate scaling policy")
    def path_option(key):
        path = Path(options[key]).expanduser()
        return path if path.is_absolute() else root / path
    cache_dir = options.get("cache_dir")
    if cache_dir:
        cache_dir = str(Path(cache_dir).expanduser().resolve()
                        if Path(cache_dir).expanduser().is_absolute()
                        else (root / cache_dir).resolve())
    train_data = MOSDataset(path_option("train_manifest"), cache_dir=cache_dir)
    val_data = MOSDataset(path_option("val_manifest"), cache_dir=cache_dir) if options.get("val_manifest") else None
    if val_data and {r["video"] for r in train_data.rows} & {r["video"] for r in val_data.rows}:
        raise ValueError("Training and validation manifests share videos")
    for name, dataset in (("train", train_data), ("val", val_data)):
        if options.get(f"max_{name}_samples") is not None:
            limit = positive_int(options[f"max_{name}_samples"], f"max_{name}_samples")
            if dataset is not None:
                dataset.rows = dataset.rows[:limit]
    epochs = positive_int(options.get("epochs", 1), "epochs")
    accumulation = positive_int(options.get("gradient_accumulation", 1), "gradient_accumulation")
    learning_rate = options.get("learning_rate", 2e-5)
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    lr_schedule = options.get("lr_schedule", "constant")
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError("lr_schedule must be 'constant' or 'cosine'")
    warmup_fraction = options.get("warmup_fraction", 0.03)
    if lr_schedule == "cosine" and not (0 <= warmup_fraction < 1):
        raise ValueError("warmup_fraction must be in [0, 1)")
    # A cosine schedule is only meaningful against a fixed horizon. The
    # watcher extends runs a few epochs at a time, and recomputing the horizon
    # from the new epoch count would stretch the curve every time (the model
    # would still be near peak LR when the previous curve said it should be
    # finished). Pin the horizon so a resumed run replays the same curve.
    schedule_epochs = options.get("schedule_epochs")
    if schedule_epochs is not None:
        schedule_epochs = positive_int(schedule_epochs, "schedule_epochs")
    # Checkpoint selection corpus. ``None`` keeps the pooled MAE, which is what
    # single-corpus runs have always used.
    selection_dataset = options.get("selection_dataset")
    if selection_dataset is not None and not isinstance(selection_dataset, str):
        raise ValueError("selection_dataset must be a string or null")
    output = path_option("output_dir").resolve()
    if resume_path:
        if output != resume_path.parent:
            raise ValueError("Resume checkpoint must belong to the configured output_dir")
        if not output.is_dir():
            raise FileNotFoundError(f"Resume output directory missing: {output}")
        completed_epoch = int(resume_state["epoch"])
        if epochs <= completed_epoch:
            raise ValueError(f"--epochs must be greater than completed epoch {completed_epoch}")
    elif output.exists():
        raise FileExistsError(f"Choose a fresh training output_dir: {output}")
    log_every = positive_int(options.get("log_every_updates", 10), "log_every_updates")
    workers = int(options.get("dataloader_workers", 0))
    if workers < 0:
        raise ValueError("dataloader_workers must be nonnegative")
    prefetch = positive_int(options.get("dataloader_prefetch", 2), "dataloader_prefetch")
    seed = options.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(json.dumps({"phase": "loading", "train_samples": len(train_data),
                      "val_samples": len(val_data) if val_data else 0, "output_dir": str(output)}), flush=True)
    runtime = LocalInternLMBackend(assessor, training=True)
    model = runtime.model
    configure_trainable(model, options)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=options.get("weight_decay", 0.01))
    forward = lambda sample: sample_forward(model, runtime.tokenizer, runtime.processor, sample, assessor)
    history = list(resume_state["history"]) if resume_state else []
    best = float(resume_state["best"]) if resume_state else float("inf")
    rng = random.Random(seed)
    start_epoch = int(resume_state["epoch"]) + 1 if resume_state else 1
    if resume_state and (not isinstance(resume_state["history"], list)
                         or len(resume_state["history"]) != int(resume_state["epoch"])):
        raise ValueError("Resume state history does not match its completed epoch")
    signature_assessor = {key: value for key, value in assessor.items()
                          if key not in ("lora_path", "spatial_lora_path", "regression_checkpoint")}
    signature_options = {key: value for key, value in options.items()
                         if key not in ("output_dir", "epochs")}
    signature = json.dumps({"assessor": signature_assessor, "training": signature_options},
                           sort_keys=True, default=str)
    if resume_state and resume_state.get("signature") != signature:
        raise ValueError("Resume config differs from the checkpoint (only epochs/output_dir may change)")
    if resume_state:
        optimizer.load_state_dict(resume_state["optimizer"])
        _restore_rng_state(resume_state["rng"])
        rng.setstate(resume_state["rng"]["local"])
    output.mkdir(parents=True, exist_ok=bool(resume_path))
    if not (output / "config.yaml").exists():
        (output / "config.yaml").write_text(yaml.safe_dump({"project_root": str(root), "assessor": assessor, "training": options}))
    # The schedule spans the whole requested run, so a resumed job replays the
    # same curve rather than restarting the warmup at the resumed epoch.
    # ``schedule_epochs`` pins that horizon independently of how many epochs
    # this particular invocation was asked to run.
    updates_per_epoch = max(1, math.ceil(len(train_data) / accumulation))
    if schedule_epochs is not None and epochs > schedule_epochs:
        # Beyond the pinned horizon ``lr_scale`` clamps progress at 1 and
        # returns zero, so the extra epochs would train nothing at all while
        # still writing checkpoints. Refuse instead of failing quietly.
        raise ValueError(f"epochs ({epochs}) exceeds schedule_epochs "
                         f"({schedule_epochs}); the learning rate would be zero "
                         f"for the extra epochs. Raise schedule_epochs too.")
    total_steps = updates_per_epoch * (schedule_epochs or epochs)
    print(json.dumps({"phase": "ready", "trainable_parameters": sum(p.numel() for p in parameters),
                      "effective_batch": accumulation, "device": str(runtime.model.quality_head[0].weight.device),
                      "cache_dir": cache_dir, "dataloader_workers": workers,
                      "lr_schedule": lr_schedule, "total_optimizer_steps": total_steps,
                      "schedule_epochs": schedule_epochs or epochs,
                      "selection_dataset": selection_dataset}), flush=True)
    if selection_dataset is not None:
        if val_data is None:
            raise ValueError("selection_dataset requires a val_manifest")
        present = {row["dataset"] for row in val_data.rows}
        if selection_dataset not in present:
            raise ValueError(f"selection_dataset {selection_dataset!r} is absent from the "
                             f"validation manifest (has {sorted(present)})")
    for epoch in range(start_epoch, epochs + 1):
        started = time.monotonic()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        def progress(event):
            count = event.get("updates", event["samples"])
            if count != 1 and count % log_every and event["samples"] != event["total_samples"]:
                return
            event = {"epoch": epoch, **event, "elapsed_seconds": round(time.monotonic() - started, 2)}
            if torch.cuda.is_available():
                event["peak_cuda_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            line = json.dumps(event, allow_nan=False)
            with (output / "progress.jsonl").open("a") as stream:
                stream.write(line + "\n")
            print(line, flush=True)
        order = list(range(len(train_data)))
        rng.shuffle(order)
        metrics = {"epoch": epoch, "train": train_epoch(model, train_data, optimizer, forward,
            accumulation=accumulation, max_grad_norm=options.get("max_grad_norm", 1.0), order=order,
            progress=progress, workers=workers, prefetch=prefetch,
            schedule=lr_schedule, warmup_fraction=warmup_fraction,
            step_offset=(epoch - 1) * updates_per_epoch, total_steps=total_steps,
            base_lr=learning_rate if lr_schedule != "constant" else None)}
        if val_data is not None:
            metrics["validation"] = validate(model, val_data, forward, progress=progress,
                workers=workers, prefetch=prefetch)
        metrics["elapsed_seconds"] = round(time.monotonic() - started, 2)
        if torch.cuda.is_available():
            metrics["peak_cuda_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        history.append(metrics)
        destination = save_checkpoint(model, runtime.tokenizer, output / f"epoch-{epoch:03d}", assessor,
            {"metrics": metrics, "train_manifest": str(train_data.manifest),
             "val_manifest": str(val_data.manifest) if val_data else None,
             "seed": seed, "trainable_parameters": sum(p.numel() for p in parameters),
             "train_samples": len(train_data), "val_samples": len(val_data) if val_data else 0,
             "smoke_run": any(options.get(k) is not None for k in ("max_train_samples", "max_val_samples")),
             "objective": "causal CE + MOS L1", "paper_checkpoint": False})
        criterion = (validation_criterion(metrics["validation"], selection_dataset)
                     if val_data else metrics["train"]["loss"])
        if criterion < best:
            best = criterion
            (output / "best_checkpoint.txt").write_text(str(destination) + "\n")
        (output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        state = {"epoch": epoch, "optimizer": optimizer.state_dict(), "history": history,
                 "best": best, "rng": _rng_state(rng), "signature": signature}
        temporary = destination / "training_state.pt.tmp"
        torch.save(state, temporary)
        temporary.replace(destination / "training_state.pt")
        print(json.dumps(metrics, allow_nan=False), flush=True)
    return output

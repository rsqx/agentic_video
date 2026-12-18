"""Reconstruct training_state.pt for a completed epoch.

The current run_training (which supports --resume) writes
``epoch-NNN/training_state.pt`` after every epoch, holding the optimizer
state, RNG state, history, best val_loss, and a config signature so a
fresh process can resume mid-run with ``--resume``.

An older version of run_training only saved ``adapter/``, ``processor/``,
``identifier.yaml`` and ``training.json`` per epoch. The optimizer
momentum and RNG state were lost. This tool rebuilds a minimal but
loadable ``training_state.pt`` from the artifacts that are on disk so
the current run_training can resume from that epoch. Trade-offs:

* The optimizer state is empty (no momentum, no Adam estimates). The
  first resumed updates behave like a fresh optimizer; the resumed
  LoRA weights themselves are preserved.
* The RNG state is fresh, seeded with ``training.seed`` from the
  config. Data shuffling for the first resumed epoch is therefore
  reproducible, but it does not continue the in-flight shuffle.

The new run_training validates the signature against the current
config; only ``output_dir`` and ``epochs`` may change on resume.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def _epoch_dir(run_dir, epoch_number, override):
    if override is not None:
        return Path(override).expanduser().resolve()
    return Path(run_dir).expanduser().resolve() / f"epoch-{epoch_number:03d}"


def reconstruct(run_dir, epoch_number, config_path, *, epoch_dir=None):
    run_dir = Path(run_dir).expanduser().resolve()
    config_path = Path(config_path).expanduser().resolve()
    edir = _epoch_dir(run_dir, epoch_number, epoch_dir)

    adapter_dir = edir / "adapter"
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adapter not found in {edir}")

    history_path = run_dir / "history.json"
    if not history_path.is_file():
        raise FileNotFoundError(f"history.json missing in {run_dir}")
    history = json.loads(history_path.read_text())
    if not isinstance(history, list) or len(history) < epoch_number:
        raise ValueError(
            f"history.json has {len(history)} entries but epoch {epoch_number} requested"
        )
    completed = history[:epoch_number]

    best = float("inf")
    for entry in completed:
        val = entry.get("val_loss", entry["train"]["loss"])
        if val < best:
            best = val

    training_meta = json.loads((edir / "training.json").read_text())
    # Number of LoRA parameter tensors (NOT total elements). AdamW
    # state_dict stores `param_groups[i]['params']` as integer indices
    # into the trainable-parameter list, so the index range is [0, N)
    # where N is the number of `nn.Parameter` objects, not their elements.
    adapter_dir = edir / "adapter"
    safetensors_file = adapter_dir / "adapter_model.safetensors"
    if safetensors_file.exists():
        from safetensors.torch import load_file as load_safetensors
        adapter_sd = load_safetensors(str(safetensors_file))
    elif (adapter_dir / "adapter_model.bin").exists():
        adapter_sd = torch.load(str(adapter_dir / "adapter_model.bin"),
                                 map_location="cpu", weights_only=False)
    else:
        raise FileNotFoundError(f"No adapter weights found in {adapter_dir}")
    num_tensors = sum(1 for k in adapter_sd if "lora_A" in k or "lora_B" in k)
    if num_tensors == 0:
        raise ValueError(f"No LoRA weights found in {adapter_dir}; cannot size optimizer state")

    config = yaml.safe_load(config_path.read_text())
    training_cfg = config.get("training", {})
    seed = int(training_cfg.get("seed", 0))
    lr = float(training_cfg.get("learning_rate", 2e-5))
    wd = float(training_cfg.get("weight_decay", 0.01))

    # RNG state mirroring `rng = random.Random(seed)` plus the standard
    # global seeds in run_training (random/numpy/torch/cuda). Only save
    # the visible CUDA devices so resume on a different card with a
    # narrower CUDA_VISIBLE_DEVICES does not trip `set_rng_state_all`.
    py_rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    rng_state = {
        "python": random.getstate(),
        "numpy": np_rng.get_state(),
        "torch": torch.get_rng_state(),
        "local": py_rng.getstate(),
    }
    if torch.cuda.is_available():
        # Wrap in list so _restore_rng_state handles one or many devices.
        rng_state["cuda"] = [torch.cuda.get_rng_state(device)
                             for device in range(torch.cuda.device_count())]

    # Empty AdamW state_dict. The original optimizer adds every trainable
    # parameter to a single param_group with indices list(range(N_tensors))
    # where N_tensors is the number of `nn.Parameter` objects (not elements).
    optimizer_state = {
        "state": {},
        "param_groups": [
            {
                "params": list(range(num_tensors)),
                "lr": lr,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "weight_decay": wd,
                "amsgrad": False,
                "maximize": False,
                "foreach": None,
                "capturable": False,
                "differentiable": False,
                "fused": False,
            }
        ],
    }

    # Signature must match what run_training computes (excluding lora_path,
    # lora_trainable, output_dir, and epochs).
    identifier_cfg = config.get("identifier", {})
    signature_cfg = {
        k: v for k, v in identifier_cfg.items() if k not in ("lora_path", "lora_trainable")
    }
    signature_opts = {
        k: v for k, v in training_cfg.items() if k not in ("output_dir", "epochs")
    }
    signature = json.dumps(
        {"identifier": signature_cfg, "training": signature_opts},
        sort_keys=True, default=str,
    )

    state = {
        "epoch": epoch_number,
        "optimizer": optimizer_state,
        "history": completed,
        "best": float(best),
        "rng": rng_state,
        "signature": signature,
        "trainable_tensors": num_tensors,
    }

    out_path = edir / "training_state.pt"
    tmp_path = edir / "training_state.pt.tmp"
    torch.save(state, tmp_path)
    tmp_path.replace(out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path,
                        help="Training run output directory (contains history.json)")
    parser.add_argument("--epoch", required=True, type=int,
                        help="Completed epoch number to reconstruct (1-based)")
    parser.add_argument("--config", required=True, type=Path,
                        help="Training config used by the original run")
    parser.add_argument("--epoch-dir", type=Path, default=None,
                        help="Override epoch directory (default: <run-dir>/epoch-NNN)")
    args = parser.parse_args()
    out = reconstruct(args.run_dir, args.epoch, args.config, epoch_dir=args.epoch_dir)
    print(out)


if __name__ == "__main__":
    main()

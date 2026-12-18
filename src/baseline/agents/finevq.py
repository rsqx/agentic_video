"""Local FineVQ assets and a persistent, isolated inference worker (no torch import)."""
import atexit
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import threading

import numpy as np

WORKER = Path(__file__).with_name("finevq_worker.py")
_COMPONENTS = ("vision_model.", "language_model.", "slowfast_model.", "mlp1.", "motion_mlp.", "mlpscore.")


def frame_indices(length, count=8):
    """FineVQ inference.py get_index: interval midpoints, including repeats."""
    if length < 1 or isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Expected positive frame count and sample_frames")
    segment = (length - 1) / count
    return [int(segment / 2 + np.round(segment * i)) for i in range(count)]


def asset_report(cfg):
    """Read metadata only; validate complete local snapshot before allocating models."""
    rows = []
    def row(name, path, error=None):
        rows.append(dict(asset=name, path=str(path), status="unavailable" if error else "available",
                         **({"error": error} if error else {})))
    source = Path(cfg.get("repo_path") or "__missing_finevq_repo__")
    required = ("internvl/model/internvl_chat_infer/modeling_internvl_chat.py",
                "internvl/model/internvl_chat_infer/configuration_internvl_chat.py",
                "internvl/train/dataset.py", "internvl/train/constants.py")
    missing = [p for p in required if not (source / p).is_file()]
    row("repo_path", source, "Missing FineVQ source: " + ", ".join(missing) if missing else None)
    python = cfg.get("python") or sys.executable
    executable = shutil.which(str(python))
    row("python", python, None if executable else "Python executable not found")
    model = Path(cfg.get("model_path") or "__missing_finevq_model__")
    try:
        config = json.loads((model / "config.json").read_text())
        if not isinstance(config, dict) or not isinstance(config.get("llm_config"), dict):
            raise ValueError("Invalid FineVQ config metadata")
        if (config.get("architectures") != ["InternVLChatModel"]
                or config.get("llm_config", {}).get("architectures") != ["InternLM2ForCausalLM"]
                or config.get("force_image_size", config.get("vision_config", {}).get("image_size")) != 448):
            raise ValueError("Expected FineVQ_score InternVL2/InternLM2 checkpoint with image size 448")
        index = json.loads((model / "model.safetensors.index.json").read_text())
        if not isinstance(index, dict):
            raise ValueError("Invalid safetensors index")
        weights = index["weight_map"]
        if (not isinstance(weights, dict) or not weights
                or any(not isinstance(k, str) or not isinstance(v, str) for k, v in weights.items())):
            raise ValueError("Empty safetensors weight_map")
        absent = [prefix for prefix in _COMPONENTS if not any(k.startswith(prefix) for k in weights)]
        # All five trained linear layers are mandatory; never use a randomly initialized MOS head.
        absent += [f"mlpscore.fc{i}.{part}" for i in range(1, 6) for part in ("weight", "bias")
                   if f"mlpscore.fc{i}.{part}" not in weights]
        if absent:
            raise ValueError("Missing checkpoint components: " + ", ".join(absent))
        for filename in set(weights.values()):
            shard = (model / filename).resolve()
            if not shard.is_relative_to(model.resolve()) or not shard.is_file() or shard.stat().st_size == 0:
                raise ValueError(f"Missing or invalid local safetensors shard: {filename}")
        if not (model / "tokenizer_config.json").is_file() or not (model / "tokenizer.model").is_file():
            raise ValueError("Missing local tokenizer_config.json or tokenizer.model")
        row("model_path", model)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        row("model_path", model, str(exc))
    return rows


def require_assets(cfg):
    missing = [r for r in asset_report(cfg) if r["status"] != "available"]
    if missing:
        raise FileNotFoundError("FineVQ assets unavailable: " + "; ".join(
            f"{r['asset']}: {r['error']} ({r['path']})" for r in missing))


class LocalFineVQBackend:
    """Keep upstream dependencies and model in a configurable Python process.

    One worker/model is reused for all candidates. Calls are serialized because
    upstream inference is single-video and the transfer file is shared.
    """
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        require_assets(self.cfg)
        self.timeout = float(cfg.get("timeout", 600))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("FineVQ timeout must be positive and finite")
        self._lock = threading.Lock()
        self._temp = None
        self._process = None
        self._log = None
        atexit.register(self.close)

    def _start(self):
        self._temp = tempfile.TemporaryDirectory(prefix="agentic-video-finevq-")
        root = Path(self._temp.name)
        config_path = root / "config.json"
        config_path.write_text(json.dumps(self.cfg))
        self._log = (root / "worker.log").open("w+")
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "HF_DATASETS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            self._process = subprocess.Popen(
                [str(self.cfg.get("python") or sys.executable), "-B", "-u", str(WORKER), "--config", str(config_path)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                text=True, bufsize=1, env=env)
        except Exception:
            self._stop()
            raise

    def _diagnostic(self):
        if self._log is None:
            return ""
        self._log.flush()
        self._log.seek(0)
        return self._log.read()[-5000:]

    def predict(self, spatial_frames, all_frames, focus):
        # Upstream uses its own midpoint sampling and global quality prompt.
        with self._lock:
            if self._process is None:
                self._start()
            try:
                path = Path(self._temp.name) / "frames.npy"
                np.save(path, np.stack(all_frames), allow_pickle=False)
                self._process.stdin.write(json.dumps({"frames": str(path)}) + "\n")
                self._process.stdin.flush()
                ready, _, _ = select.select([self._process.stdout], [], [], self.timeout)
                if not ready:
                    raise TimeoutError(f"FineVQ worker exceeded {self.timeout:g}s")
                line = self._process.stdout.readline()
                if not line:
                    raise RuntimeError("FineVQ worker exited: " + self._diagnostic())
                result = json.loads(line)
                if "error" in result:
                    raise RuntimeError("FineVQ inference failed: " + result["error"] + "\n" + self._diagnostic())
                score = result["score"]
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                    raise ValueError("FineVQ MOS must be a finite scalar")
                return float(score)
            except Exception:
                self._stop()
                raise

    def _stop(self):
        process, self._process = self._process, None
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()
        if self._log is not None:
            self._log.close()
            self._log = None
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    def close(self):
        with self._lock:
            self._stop()
        atexit.unregister(self.close)

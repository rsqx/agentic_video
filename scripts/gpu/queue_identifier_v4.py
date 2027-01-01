"""Single-GPU queue for the offline V4 train14 Identifier run."""
import os
import time
import sys
import fcntl
import json
import subprocess
import hashlib
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root/"src"))
# A parent started before the migration spawns workers without a config argument.
if "--worker" in sys.argv:
    cfg = Path(sys.argv[4] if len(sys.argv) > 4 else "configs/train_identifier_reds_v4.yaml")
else:
    cfg = Path(os.environ.get("IDENTIFIER_TRAIN_CONFIG", "configs/train_identifier_reds_v4_train14.yaml"))
options = yaml.safe_load(cfg.read_text())["training"]
out = Path(options["output_dir"])
log = out.with_suffix(".log")
status = out.with_suffix(".status.json")
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2",
                  MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")


def record(stage, **data):
    info = dict(stage=stage, time=time.strftime("%F %T"), pid=os.getpid(), **data)
    tmp = status.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(status)
    print(json.dumps(info), flush=True)


def idle():
    def query(fields):
        return subprocess.check_output(["nvidia-smi", "--query-"+fields,
            "--format=csv,noheader,nounits"], text=True, timeout=12).splitlines()
    try:
        gpu = query("gpu=index,uuid,memory.used,memory.total")
        busy = {x.strip() for x in query("compute-apps=gpu_uuid")}
        available = {}
        for row in gpu:
            index, uuid, used, total = map(str.strip, row.split(","))
            target = os.environ.get("IDENTIFIER_GPU_INDEX")
            if target is not None and index != target:
                continue
            if uuid not in busy and int(used)<512 and int(total)>47000:
                available[uuid] = index
        return available
    except (ValueError, subprocess.SubprocessError, OSError) as e:
        print("GPU query failed", e, flush=True)
        return {}


def worker(mode, resume):
    import torch
    import cv2
    from baseline.training import identifier as train
    cv2.setNumThreads(1)
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    if uuid not in idle():
        return 75
    original = train.train_epoch
    configure = train.configure_lora

    def setup(model, opts):
        tuned = configure(model, opts)
        if mode=="partial":
            # Retain activations for the upper half of the language layers.
            blocks = [m for m in tuned.modules() if "DecoderLayer" in type(m).__name__
                      and hasattr(m,"gradient_checkpointing")]
            if not blocks:
                raise RuntimeError("No checkpointable language layers")
            for block in blocks[len(blocks)//2:]:
                block.gradient_checkpointing = False
        return tuned

    def epoch(*args, **kwargs):
        progress = kwargs["progress"]
        def observe(event):
            progress(event)
            if event["updates"] in (1, 3):
                reserved = torch.cuda.memory_reserved()/2**30
                print(json.dumps(dict(reserved_gib=reserved, mode=mode)), flush=True)
                if event["updates"]==3 and reserved<=24:
                    raise SystemExit(76)
        kwargs["progress"] = observe
        return original(*args, **kwargs)

    train.train_epoch = epoch
    train.configure_lora = setup
    overrides = dict(gradient_checkpointing=mode!="native")
    if resume:
        overrides["resume"] = resume
    try:
        train.run_training(cfg, overrides=overrides)
    except torch.cuda.OutOfMemoryError as exc:
        print("CUDA out of memory", exc, flush=True)
        return 77
    return 0


def verify_manifests():
    for split in ("train","val","test"):
        p = Path(options[split+"_manifest"])
        audit = json.loads((p.parent/"audit.json").read_text())[split]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=audit["sha256"]:
            raise ValueError("Changed V4 manifest "+split)


def main():
    verify_manifests()
    if "--check" in sys.argv:
        print(cfg, options["train_manifest"], out)
        return 0
    lock = out.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    mode = "checkpointed" if options.get("gradient_checkpointing") else "native"
    record("waiting", mode=mode, verified_manifests=True)
    while True:
        resume = ""
        if out.exists():
            completed = sorted(p for p in out.glob("epoch-*") if (p/"training_state.pt").is_file()
                               and (p/"training.json").is_file())
            if not completed:
                # A directory without any completed epoch is a crashed fresh
                # start, not a resumable run. Stop as terminal so the watchdog
                # and supervisor exit instead of restarting into the same state.
                record("failed", reason="existing output directory has no completed epoch",
                       output=str(out))
                return 1
            resume = str(completed[-1])
            if completed[-1].name == f"epoch-{options['epochs']:03d}":
                record("complete", checkpoint=resume)
                return 0
            mode = (out/"queue-mode.txt").read_text().strip()
        last = 0
        while True:
            free = idle()
            if free:
                time.sleep(1)
                common = sorted(set(free) & set(idle()))
                if common:
                    uuid = common[0]
                    break
            if time.monotonic()-last>=60:
                record("waiting", mode=mode, resume=resume)
                last = time.monotonic()
            time.sleep(5)
        with log.open("a") as stream:
            proc = subprocess.Popen([sys.executable, "-Bu", __file__, "--worker", mode, resume, str(cfg)],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid), stdout=stream,
                stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            record("launch", gpu=free[uuid], child=proc.pid, mode=mode, resume=resume)
            while proc.poll() is None:
                if out.is_dir() and not (out/"queue-mode.txt").exists():
                    (out/"queue-mode.txt").write_text(mode)
                time.sleep(3)
            rc = proc.returncode
        if rc==0:
            record("complete", best=(out/"best_checkpoint.txt").read_text().strip())
            return 0
        record("worker_exit", rc=rc, mode=mode)
        if rc==75:
            continue
        if rc==77 and mode=="native" and not resume:
            mode="checkpointed"
        elif rc==76 and mode=="checkpointed" and not resume:
            mode="partial"
        elif rc not in (-9,-15):
            return rc
        if out.exists() and not any(out.glob("epoch-*/training_state.pt")):
            out.rename(out.with_name(out.name+f".incomplete-{time.time_ns()}"))
        time.sleep(5)


if __name__=="__main__":
    if "--worker" in sys.argv:
        sys.exit(worker(*sys.argv[2:4]))
    sys.exit(main())

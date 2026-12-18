"""Hold GPU memory from process start so a co-tenant cannot take the card mid-load.

Why this exists
---------------
The carrier gate can only prove a card was idle at the instant it looked. Loading
Qwen2.5-VL-7B takes minutes (the bf16 weights are ~15.5 GiB and are paged in from
disk), and during that window the process has allocated only a few GiB. Other
users on this host run standby watchers that react to *low utilisation*, so they
see a nearly-empty card and allocate into it -- and our load then dies with
`torch.OutOfMemoryError`. Measured on 2026-12-16/17: three consecutive attempts on
cards that had >=30 GiB free at gate time all died this way, with another job
holding 24 GiB by the time the traceback was printed.

What it does
------------
Allocating a tensor and then releasing it leaves the blocks in PyTorch's caching
allocator, so the memory stays reserved for this process without being in use.
The subsequent model load reuses those blocks instead of asking the driver for
fresh pages, and no other process can claim them in the meantime.

Two deliberate properties:

* It is opt-in (`EVAL_RESERVE_GIB`), because seeding the allocator changes the
  memory profile of every caller, and this module is imported by scripts that
  also run on CPU.
* It raises when the reservation cannot be satisfied. Returning quietly would
  hide the contest until the model load fails minutes later, after the disk cost
  has already been paid.
"""
import os


def reserve_from_env(role="eval"):
    """Reserve `EVAL_RESERVE_GIB` GiB on the current device, or do nothing.

    Returns the number of GiB reserved (0 when disabled).
    """
    raw = os.environ.get("EVAL_RESERVE_GIB", "").strip()
    if not raw:
        return 0
    gib = float(raw)
    if gib <= 0:
        return 0
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"{role}: EVAL_RESERVE_GIB={gib} but CUDA is not available")
    index = torch.cuda.current_device()
    free_before, total = torch.cuda.mem_get_info(index)
    if free_before < gib * 2**30:
        raise RuntimeError(
            f"{role}: cannot reserve {gib:.1f} GiB, only {free_before / 2**30:.1f} GiB free "
            f"of {total / 2**30:.1f} GiB on device {index}")
    # A fresh tensor of exactly this size, then release it: the blocks stay in the
    # caching allocator and are handed back to the model load a moment later.
    held = torch.empty(int(gib * 2**30 // 4), dtype=torch.float32, device=index)
    del held
    torch.cuda.synchronize(index)
    reserved = torch.cuda.memory_reserved(index)
    print(f"[{role}] reserved {reserved / 2**30:.1f} GiB on device {index} "
          f"({free_before / 2**30:.1f} GiB was free)", flush=True)
    return reserved / 2**30
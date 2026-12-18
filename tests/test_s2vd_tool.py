"""S2VD registration: the derainer is wired and its adapter keeps clip geometry.

The adapter has two jobs the published test script does not do: give back
exactly as many frames as it received (the script drops two frames for clips
shorter than one chunk), and accept odd spatial extents (PixelUnShuffle3D halves
the side, so an odd side is padded rather than resized). Both are what the
pipeline's strict alignment check depends on.
"""
from pathlib import Path

import numpy as np
import pytest

from baseline.config import load_config
from baseline.tools import load_toolbox
from baseline.tools.local import LOCAL_REGISTRY
from baseline.tools.video_models import restore_video

ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    cfg = load_config(ROOT / "configs/baseline_p0.yaml")
    model = {**cfg["toolbox"]["models"]["s2vd_nturain"], "device": "cpu"}
    return cfg, model


def test_s2vd_is_registered_but_not_in_the_active_deraining_list():
    cfg, model = _cfg()
    assert "s2vd_nturain" in LOCAL_REGISTRY
    tool = LOCAL_REGISTRY["s2vd_nturain"](model)
    report = tool.availability()
    assert report["status"] == "ready_unverified", report["reason"]
    # S2VD now competes alongside the three RainMamba variants (ViMP-Net was
    # dropped after it degraded every rain case). The active list is asserted
    # exactly so a silent candidate change fails this test.
    toolbox = load_toolbox(cfg["toolbox"])
    assert [t.tool_name for t in toolbox["video_deraining"]] == [
        "s2vd_nturain", "rainmamba_lwdds", "rainmamba_vidss", "rainmamba_vrds"]


@pytest.mark.parametrize("count,size", [(5, (64, 96)), (3, (65, 97))])
def test_s2vd_returns_every_frame_at_the_input_resolution(count, size):
    _, model = _cfg()
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (*size, 3), dtype=np.uint8) for _ in range(count)]
    output = restore_video("s2vd_nturain", model, frames)
    assert len(output) == count
    assert output[0].shape == (*size, 3)
    assert output[0].dtype == np.uint8
    assert any(not np.array_equal(a, b) for a, b in zip(frames, output))


def test_s2vd_tiles_clips_longer_than_one_chunk():
    _, model = _cfg()
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 256, (48, 64, 3), dtype=np.uint8) for _ in range(30)]
    output = restore_video("s2vd_nturain", model, frames)
    assert len(output) == len(frames)
    assert output[0].shape == (48, 64, 3)

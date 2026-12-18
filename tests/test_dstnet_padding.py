"""DSTNet padding contract: legal pad to the model's stride, then crop back.

Measured on the real architecture, not assumed: a 72-pixel side fails at
`kpn_pixel.py:235` while 80 works, so the required multiple is 16 -- the value
this adapter must target. These tests exercise `restore_video`'s DSTNet branch
directly with the published model swapped for an identity stub, so the padding,
the crop and the frame/FPS semantics are all covered without loading weights.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baseline.tools import video_models as video
from baseline.tools.video_models import DSTNET_SIZE_MULTIPLE, dstnet_pad_extent


def test_multiple_is_sixteen_not_four():
    """The old adapter padded to 4 and still crashed; the real constraint is 16."""
    assert DSTNET_SIZE_MULTIPLE == 16
    assert 72 % 4 == 0 and 72 % 16 != 0


@pytest.mark.parametrize("height,width,expected", [
    (72, 128, (80, 128, 8, 0)),      # the real failing case from the run
    (128, 72, (128, 80, 0, 8)),      # transposed: neither axis is special
    (288, 512, (288, 512, 0, 0)),    # already aligned: padding is a no-op
    (80, 96, (80, 96, 0, 0)),
    (96, 112, (96, 112, 0, 0)),
    (36, 64, (48, 64, 12, 0)),       # non-multiple on the height only
    (17, 17, (32, 32, 15, 15)),      # odd extents round up, never down
    (1, 1, (16, 16, 15, 15)),        # single-pixel input still reaches the floor
])
def test_pad_extent_rounds_up_to_the_stride(height, width, expected):
    assert dstnet_pad_extent(height, width) == expected


@pytest.mark.parametrize("height,width", [(72, 128), (128, 72), (36, 64), (1, 1), (500, 333)])
def test_padded_extents_are_always_usable_and_never_shrink(height, width):
    padded_h, padded_w, ph, pw = dstnet_pad_extent(height, width)
    assert padded_h % DSTNET_SIZE_MULTIPLE == 0 and padded_w % DSTNET_SIZE_MULTIPLE == 0
    assert padded_h >= height and padded_w >= width
    assert padded_h - height == ph and padded_w - width == pw


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, None])
def test_invalid_extents_are_rejected_not_silently_coerced(bad):
    with pytest.raises(ValueError):
        dstnet_pad_extent(bad, 64)


class IdentityModel:
    """Stand-in for the published network: records the extent it was given."""

    def __init__(self, seen):
        self.seen = seen

    def to(self, device):
        return self  # the real model moves to CUDA; the stub has no parameters

    def eval(self):
        return self

    def __call__(self, tensor):
        self.seen["in"] = tuple(tensor.shape[-2:])
        self.seen["batch"] = tensor.shape[0]
        self.seen["frames"] = tensor.shape[1]
        return tensor


def _install_basicsr(monkeypatch, build):
    """Register a fake `basicsr.archs` package so the real import statement works."""
    import sys
    from types import ModuleType

    archs = ModuleType("basicsr.archs")
    archs.build_network = build
    package = ModuleType("basicsr")
    package.__path__ = []  # marks it as a package so submodule import succeeds
    package.archs = archs
    monkeypatch.setitem(sys.modules, "basicsr", package)
    monkeypatch.setitem(sys.modules, "basicsr.archs", archs)


@pytest.fixture
def dstnet_stub(monkeypatch):
    """Route restore_video's DSTNet branch to an identity model, no weights."""
    import contextlib
    import sys
    from types import ModuleType

    seen = {}
    options = {"network_g": {}}  # the real YAML loader yields a subscriptable dict

    yaml_module = ModuleType("yaml")
    yaml_module.safe_load = lambda text: options
    monkeypatch.setitem(sys.modules, "yaml", yaml_module)

    class FakeRepo:
        def __truediv__(self, other):
            return self

        def read_text(self):
            return ""

    _install_basicsr(monkeypatch, lambda cfg: IdentityModel(seen))
    monkeypatch.setattr(video, "repository_context", lambda path: contextlib.nullcontext())
    monkeypatch.setattr(video, "resolve_path", lambda value: FakeRepo())
    monkeypatch.setattr(video, "strict_weights", lambda *a, **k: None)
    return seen


def _frames(height, width, count=3, value=128):
    return [np.full((height, width, 3), value, np.uint8) for _ in range(count)]


@pytest.mark.parametrize("height,width", [(72, 128), (128, 72), (36, 64)])
def test_low_resolution_is_padded_for_inference_then_cropped_to_input(dstnet_stub, monkeypatch,
                                                                     height, width):
    """The failure mode: the model must never see a non-multiple of 16."""
    monkeypatch.setattr(video, "video_tensor", lambda f, d: torch.from_numpy(
        np.stack(f)).permute(0, 3, 1, 2).float().unsqueeze(0) / 255)
    frames = _frames(height, width)
    output = video.restore_video("dstnet_gopro", dict(repo=".", checkpoint="."), frames)

    padded_h, padded_w, _, _ = dstnet_pad_extent(height, width)
    assert dstnet_stub["in"] == (padded_h, padded_w)
    assert dstnet_stub["in"][0] % DSTNET_SIZE_MULTIPLE == 0
    assert dstnet_stub["in"][1] % DSTNET_SIZE_MULTIPLE == 0
    # Frame count and spatial extent are preserved exactly.
    assert len(output) == len(frames)
    assert output[0].shape == frames[0].shape == (height, width, 3)


def test_aligned_input_is_passed_through_unpadded(dstnet_stub, monkeypatch):
    """512x288 is the common case; the model sees it unchanged."""
    monkeypatch.setattr(video, "video_tensor", lambda f, d: torch.from_numpy(
        np.stack(f)).permute(0, 3, 1, 2).float().unsqueeze(0) / 255)
    frames = _frames(288, 512)
    video.restore_video("dstnet_gopro", dict(repo=".", checkpoint="."), frames)
    assert dstnet_stub["in"] == (288, 512)


def test_single_frame_input_is_supported(dstnet_stub, monkeypatch):
    """DSTNet is per-frame here; one frame must not be special-cased away."""
    monkeypatch.setattr(video, "video_tensor", lambda f, d: torch.from_numpy(
        np.stack(f)).permute(0, 3, 1, 2).float().unsqueeze(0) / 255)
    frames = _frames(72, 128, count=1)
    output = video.restore_video("dstnet_gopro", dict(repo=".", checkpoint="."), frames)
    assert dstnet_stub["frames"] == 1
    assert len(output) == 1 and output[0].shape == (72, 128, 3)


def test_crop_mismatch_is_an_error_not_a_silent_resize(dstnet_stub, monkeypatch):
    """If the model changes extent, fail loudly instead of resampling."""
    class Shrinking(IdentityModel):
        def __call__(self, tensor):
            super().__call__(tensor)
            # Shrink below the original extent so the crop cannot recover it.
            return tensor[..., :40, :]

    _install_basicsr(monkeypatch, lambda cfg: Shrinking({}))
    monkeypatch.setattr(video, "video_tensor", lambda f, d: torch.from_numpy(
        np.stack(f)).permute(0, 3, 1, 2).float().unsqueeze(0) / 255)
    with pytest.raises(ValueError, match="crop produced|spatial resolution"):
        video.restore_video("dstnet_gopro", dict(repo=".", checkpoint="."), _frames(72, 128))

"""Validate real inference/probe transport contracts without pretrained weights."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from baseline.media import read_media, write_frames
from baseline.orchestrator.loop import ThreeAgentLoop
from baseline.tools.local import LocalTool
from baseline.tools import video_models as video


def test_probe_runs_inference_and_rejects_missing_frames():
    calls = []
    def runner(name, cfg, source, output):
        frames, fps = read_media(source)
        calls.append(name)
        write_frames(output, frames, fps)
    result = video.probe_video_model("mapnet", dict(probe_size=8, probe_frames=3), runner)
    assert calls == ["mapnet"] and result["frames"] == 3
    def broken(name, cfg, source, output):
        frames, fps = read_media(source)
        write_frames(output, frames[:-1], fps)
    with pytest.raises(ValueError, match="frame count"):
        video.probe_video_model("dstnet_gopro", dict(probe_size=8, probe_frames=3), broken)
    def dependency_error(*args):
        raise ImportError("missing CUDA extension")
    with pytest.raises(ImportError, match="CUDA"):
        video.probe_video_model("rainmamba_lwdds", {}, dependency_error)


@pytest.mark.parametrize("name", ["gimmvfi_r_arb", "gimmvfi_f_arb"])
def test_gimm_lossless_order_endpoints_and_interpolated_pixels(tmp_path, monkeypatch, name):
    # Tiny official-shaped API checks time order/color layout/count. The real
    # checkpoint and CUDA model are deliberately outside this offline test.
    class Model(torch.nn.Module):
        def sample_coord_input(self, batch, shape, times, **kwargs):
            return times[0]
        def forward(self, xs, coords, t, **kwargs):
            return {"imgt_pred": [(1 - times.item()) * xs[:, :, 0] + times.item() * xs[:, :, 1] for times in t]}
    class Padder:
        def __init__(self, *args): pass
        def pad(self, *args): return args
        def unpad(self, value): return value
    def create_model(cfg):
        if name == "gimmvfi_f_arb":
            flow_config = sys.modules["models.generalizable_INR.flowformer"].get_cfg()
            assert flow_config.model == str(tmp_path / "flow.pth")
            assert flow_config.latentcostformer.pretrain is False
        return Model(), None
    monkeypatch.setitem(sys.modules, "models", SimpleNamespace(create_model=create_model))
    monkeypatch.setitem(sys.modules, "utils.config", SimpleNamespace(
        load_config=lambda path: SimpleNamespace(arch={}), augment_arch_defaults=lambda cfg: cfg))
    monkeypatch.setitem(sys.modules, "utils.utils", SimpleNamespace(InputPadder=Padder))
    flow_module = SimpleNamespace(initialize_RAFT=lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, "models.generalizable_INR.gimmvfi_r", flow_module)
    original = flow_module.initialize_RAFT
    flowformer = SimpleNamespace(get_cfg=lambda: SimpleNamespace(
        model="upstream", latentcostformer=SimpleNamespace(pretrain=True)))
    original_get_cfg = flowformer.get_cfg
    monkeypatch.setitem(sys.modules, "models.generalizable_INR.flowformer", flowformer)
    monkeypatch.setattr(video, "strict_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(video, "load_gimm_configs", lambda repo: None)
    monkeypatch.setattr(video, "install_cupy_compat", lambda: None)
    (tmp_path / "flow.pth").touch()
    frames = [np.full((8, 8, 3), [0, 20, 40], np.uint8),
              np.full((8, 8, 3), [100, 120, 140], np.uint8),
              np.full((8, 8, 3), [200, 220, 240], np.uint8)]
    cfg = dict(repo=str(tmp_path), checkpoint="unused", raft_weights=str(tmp_path / "flow.pth"),
               config="unused.yaml", device="cpu", n_interp=4)
    output = video.restore_video(name, cfg, frames)
    assert len(output) == 9
    assert all(np.array_equal(output[i * 4], frame) for i, frame in enumerate(frames))
    assert output[1][0, 0].tolist() == [25, 45, 65]
    assert flow_module.initialize_RAFT is original
    assert flowformer.get_cfg is original_get_cfg
    source, destination = tmp_path / "input", tmp_path / "output"
    write_frames(source, frames, 30)
    video.run_video_worker(name, cfg, source, destination)
    decoded, fps = read_media(destination)
    assert len(decoded) == 9 and fps == 120


def test_interpolation_contract_preserves_strict_other_tools():
    gimm = LocalTool("gimmvfi_r_arb", dict(n_interp=4))
    assert gimm.expected_frame_count(3) == 9
    frames = [np.zeros((4, 4, 3), np.uint8)] * 9
    ThreeAgentLoop._validate_tool_output(gimm, frames, 3)
    with pytest.raises(ValueError, match="frame count"):
        ThreeAgentLoop._validate_tool_output(LocalTool("mapnet", {}), frames, 3)
    with pytest.raises(ValueError, match="at least two"):
        gimm.expected_frame_count(1)
    with pytest.raises(ValueError, match="n_interp"):
        LocalTool("gimmvfi_r_arb", dict(n_interp=True)).expected_frame_count(3)


def test_strict_video_checkpoint_rejects_partial_state(tmp_path):
    model = torch.nn.Linear(2, 3)
    path = tmp_path / "weights.pth"
    torch.save({"params": {"weight": model.weight.detach()}}, path)
    with pytest.raises(RuntimeError, match="bias"):
        video.strict_weights(model, path, key="params")
    torch.save({"params": {"module." + k: v for k, v in model.state_dict().items()}}, path)
    video.strict_weights(model, path, key="params")


def test_gimm_python311_config_instances_are_independent(monkeypatch, tmp_path):
    repo = tmp_path
    root = repo / "src/models/generalizable_INR"
    (root / "modules").mkdir(parents=True)
    (root / "modules/module_config.py").write_text(
        'from dataclasses import dataclass\n'
        '@dataclass\nclass HypoNetActivationConfig:\n    type: str = "relu"\n'
        '@dataclass\nclass HypoNetInitConfig:\n    type: str = "zero"\n'
        '@dataclass\nclass HypoNetConfig:\n'
        '    activation: HypoNetActivationConfig = HypoNetActivationConfig()\n'
        '    initialization: HypoNetInitConfig = HypoNetInitConfig()\n')
    (root / "configs.py").write_text(
        'from dataclasses import dataclass\n'
        'from .modules.module_config import HypoNetConfig\n'
        '@dataclass\nclass GIMMVFIConfig:\n    hyponet: HypoNetConfig = HypoNetConfig()\n')
    names = ["models.generalizable_INR.modules.module_config", "models.generalizable_INR.configs"]
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        video.load_gimm_configs(repo)
        cls = sys.modules[names[1]].GIMMVFIConfig
        first, second = cls(), cls()
        first.hyponet.activation.type = "modified"
        assert second.hyponet.activation.type == "relu"
        assert first.hyponet.initialization is not second.hyponet.initialization
    finally:
        for name in names:
            sys.modules.pop(name, None)


def test_dstnet_large_selects_official_architecture_and_crops_padding(tmp_path, monkeypatch):
    import yaml
    config = tmp_path / "options/test/Deblur/test_Deblur_GOPROL.yml"
    config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump({"network_g": dict(type="Deblur_L", num_feat=96)}))
    seen = []
    class Network(torch.nn.Module):
        def forward(self, inputs):
            # DSTNet's pixel kernels need a multiple of 16 per side (measured on
            # the real network: 72 fails at kpn_pixel.py:235, 80 works), so a
            # 7x9 input must reach it as 16x16, not the old 8x12.
            assert inputs.shape == (1, 3, 3, 16, 16)
            return inputs
    def build(options):
        seen.append(options)
        return Network()
    monkeypatch.setitem(sys.modules, "basicsr.archs", SimpleNamespace(build_network=build))
    monkeypatch.setattr(video, "strict_weights", lambda *args, **kwargs: None)
    frames = [np.full((7, 9, 3), [10, 90, 180], np.uint8)] * 3
    result = video.restore_video("dstnet_gopro_large",
        dict(repo=str(tmp_path), checkpoint="unused", device="cpu", network_options={"num_feat": 64}), frames)
    assert seen == [dict(type="Deblur_L", num_feat=64)]
    assert all(np.array_equal(a, b) for a, b in zip(result, frames))


def test_tool_timeout_kills_entire_worker_group(monkeypatch):
    import subprocess
    from baseline.tools import local
    calls = []
    class Process:
        pid = 12345
        def communicate(self, **kwargs):
            calls.append(kwargs)
            if kwargs:
                raise subprocess.TimeoutExpired("worker", kwargs["timeout"])
            return "", ""
    monkeypatch.setattr(local.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(local.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    # Teardown now also reaps the group and confirms GPU release; neither may
    # touch the real machine from a unit test.
    monkeypatch.setattr(local, "reap_process_group", lambda pgid, **kw: [])
    monkeypatch.setattr(local, "wait_for_gpu_release",
                        lambda pid, **kw: {"confirmed": True, "reason": "released", "pids": []})
    tool = LocalTool("mapnet", dict(python=sys.executable, timeout=.01))
    with pytest.raises(subprocess.TimeoutExpired):
        tool._subprocess(probe=True)
    assert calls == [dict(timeout=.01), (12345, local.signal.SIGKILL), {}]
    assert tool.last_cleanup["gpu_release_confirmed"] is True


def test_rainmamba_disables_redundant_downloads_and_restores_factories(tmp_path, monkeypatch):
    config_path = tmp_path / "code/LWDDS/configs/derainers/RainMamba"
    config_path.mkdir(parents=True)
    (config_path / "model.py").touch()
    class Generator:
        def init_weights(self):
            raise AssertionError("Must not download backbone initialization")
    original_init = Generator.init_weights
    calls = []
    def vgg16(**kwargs):
        assert kwargs == {"weights": None}
        calls.append("vgg")
    derainer = SimpleNamespace(vgg16=vgg16, vgg19=vgg16)
    monkeypatch.setitem(sys.modules, "mmedit.models.derainers.derainer", derainer)
    generator_options = SimpleNamespace(type="RainMamba", feat_pretrained="remote-url")
    options = SimpleNamespace(model=SimpleNamespace(generator=generator_options))
    monkeypatch.setitem(sys.modules, "mmcv", SimpleNamespace(Config=SimpleNamespace(fromfile=lambda p: options)))
    monkeypatch.setitem(sys.modules, "mmedit.models.registry", SimpleNamespace(BACKBONES={"RainMamba": Generator}))
    def build_model(*args, **kwargs):
        assert generator_options.feat_pretrained is None
        Generator().init_weights()
        derainer.vgg16(pretrained=True)
        derainer.vgg19(pretrained=True)
        raise RuntimeError("construction failed")
    monkeypatch.setitem(sys.modules, "mmedit.models", SimpleNamespace(build_model=build_model))
    with pytest.raises(RuntimeError, match="construction failed"):
        video.restore_video("rainmamba_lwdds", dict(repo=str(tmp_path), checkpoint="unused", device="cpu"), [])
    assert calls == ["vgg", "vgg"]
    assert derainer.vgg16 is vgg16 and derainer.vgg19 is vgg16 and Generator.init_weights is original_init


@pytest.mark.parametrize("variant,relative,source", [
    ("RainSynAll100", "mmedit/models/backbones/derain_backbones/RainMamba.py",
     "def build(**kwargs): pass\nbuild(gap_before_final_norm=False,s\n    init_cfg={})\n"),
    ("RainVIDSS", "mmedit/models/derainers/DrainNet.py",
     'class DrainNet:\n        """Basic model for video deraining.\n    """\n\n    def run(self): pass\n'),
])
def test_rainmamba_syntax_repair_preserves_source_and_cleans_up(tmp_path, variant, relative, source):
    repo = tmp_path / variant
    target = repo / relative
    target.parent.mkdir(parents=True)
    target.write_text(source)
    (repo / "Hilbert").mkdir()
    (repo / "Hilbert/asset.pt").write_bytes(b"curve")
    old_cwd, old_path = Path.cwd(), list(sys.path)
    with pytest.raises(RuntimeError, match="forward failed"):
        with video.rainmamba_repository_context(repo):
            copied = Path.cwd()
            assert copied != repo
            compile((copied / relative).read_text(), str(copied / relative), "exec")
            assert (copied / "Hilbert/asset.pt").read_bytes() == b"curve"
            raise RuntimeError("forward failed")
    assert Path.cwd() == old_cwd and sys.path == old_path
    assert target.read_text() == source
    assert not copied.exists()


@pytest.mark.parametrize("name,temporal,spatial", [
    ("rainmamba_lwdds", 5, 256), ("rainmamba_vrds", 5, 256),
    ("rainmamba_synall100", 5, 128), ("rainmamba_vidss", 7, 128),
])
def test_rainmamba_short_input_matches_hilbert_tile_and_restores_extent(name, temporal, spatial):
    inputs = torch.rand(1, 3, 3, 9, 11)
    class Model:
        def forward_test(self, padded, save_image):
            assert not save_image
            assert padded.shape == (1, temporal, 3, spatial, spatial)
            assert torch.equal(padded[:, -1, :, :9, :11], inputs[:, -1])
            return {"output": padded}
    assert torch.equal(video.infer_rainmamba(Model(), inputs, name), inputs)


def test_vimpnet_takes_the_composited_output_from_the_generator_tuple():
    """Upstream returns a 4-tuple; the bundled forward_test cannot run it.

    ``ViMPNet.forward`` returns ``(stage1, dropmask, streakmask, output)`` and
    the published ``test_clip`` calls ``model(in_patch).detach()``, which raises
    ``AttributeError`` on a tuple. The adapter must therefore call the generator
    and keep the last element, or every ViMP-Net invocation fails.
    """
    inputs = torch.rand(1, 5, 3, 256, 256)

    class Generator:
        def __call__(self, clip):
            assert clip.shape == (1, 5, 3, 256, 256)
            ones = torch.ones(1, 5, 3, 256, 256)
            mask = torch.zeros(1, 5, 1, 256, 256)
            return (ones, mask, mask, torch.full_like(ones, 0.5))

    class Model:
        generator = Generator()

    output = video.infer_vimpnet(Model(), inputs, {})
    assert output.shape == (1, 5, 3, 256, 256)
    assert torch.allclose(output, torch.full_like(output, 0.5))


def test_vimpnet_pads_small_inputs_and_restores_the_exact_extent():
    """The generator asserts >= 64 after a 4x downsample, so a side needs 256.

    Padding must be replicate (never resize) and the prediction must be cropped
    back to the input extent, or the harness's strict alignment check fails.
    """
    inputs = torch.rand(1, 3, 3, 100, 140)
    seen = {}

    class Generator:
        def __call__(self, clip):
            seen["shape"] = tuple(clip.shape)
            return torch.zeros(clip.shape)

    class Model:
        generator = Generator()

    output = video.infer_vimpnet(Model(), inputs, {})
    assert seen["shape"] == (1, 5, 3, 256, 256)   # padded spatially, extended temporally
    assert output.shape == (1, 3, 3, 100, 140)


def test_vimpnet_rejects_nonfinite_output():
    inputs = torch.rand(1, 5, 3, 256, 256)

    class Generator:
        def __call__(self, clip):
            return tuple(torch.full_like(clip, float("nan")) for _ in range(4))

    class Model:
        generator = Generator()

    with pytest.raises(ValueError, match="nonfinite"):
        video.infer_vimpnet(Model(), inputs, {})

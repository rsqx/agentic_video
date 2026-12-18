"""Official video model APIs with strict local weights and lossless outputs.

Each worker owns its imports/cwd: incompatible upstream mmedit/basicsr modules
never enter the orchestrator process. Probes use this same inference path.
"""
from contextlib import contextmanager
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

from baseline.media import read_media, write_frames
from baseline.video_io import validate_frames
from .local import resolve_path


def supports_video_api(name):
    return name in {"mapnet", "avernet", "basicvsrpp", "realbasicvsr", "fastllve",
                    "vimpnet"} or name.startswith(("dstnet_", "rainmamba_", "gimmvfi_",
                                                   "s2vd_"))


@contextmanager
def repository_context(path):
    old_cwd, old_path = Path.cwd(), list(sys.path)
    try:
        sys.path.insert(0, str(path))
        os.chdir(path)
        yield
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path


@contextmanager
def rainmamba_repository_context(path):
    """Repair two published syntax typos in a private copy of the variant."""
    patches = {
        "RainSynAll100": ("mmedit/models/backbones/derain_backbones/RainMamba.py",
                          "gap_before_final_norm=False,s", "gap_before_final_norm=False,"),
        "RainVIDSS": ("mmedit/models/derainers/DrainNet.py",
                      '        """Basic model for video deraining.',
                      '    """Basic model for video deraining.'),
    }
    patch = patches.get(path.name)
    if patch is None or patch[1] not in (path / patch[0]).read_text():
        with repository_context(path):
            yield
        return
    relative, old, new = patch
    with TemporaryDirectory(prefix="rainmamba-source-") as temporary:
        copied = Path(temporary) / path.name
        shutil.copytree(path, copied, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        target = copied / relative
        source = target.read_text()
        if source.count(old) != 1:
            raise ValueError(f"Ambiguous upstream syntax repair: {target}")
        source = source.replace(old, new, 1)
        compile(source, str(target), "exec")
        target.write_text(source)
        with repository_context(copied):
            yield


def strict_weights(model, path, *, key=None):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    if key:
        if key not in state:
            raise ValueError(f"Checkpoint is missing {key}: {path}")
        state = state[key]
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Expected a nonempty state_dict: {path}")
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def video_tensor(frames, device):
    import torch
    rgb = np.stack(frames)[..., ::-1].copy()
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float().unsqueeze(0).to(device) / 255


# DSTNet runs two Haar wavelet levels, then reconstructs the pixel kernels with
# AvgPool(4) -> MaxPool(2) -> interpolate(x8). The interpolate target is fixed at
# 8x the pooled extent, so the two pools must divide exactly: a scale-1 side of
# `u` needs (u//8)*8 == u, i.e. the network input side must be a multiple of 16
# (u = side/2). A multiple of 4 -- what this adapter used to pad to -- passes the
# wavelet levels but still trips `kpn_pixel.py:235`, which is exactly the 128x72
# failure observed in the real run. Measured directly: 288x512 and 96x112 work,
# 72x128 fails with x=(1,64,36,64) vs weight=(1,64,3,3,32,64).
DSTNET_SIZE_MULTIPLE = 16
DSTNET_MIN_SIZE = 16


def dstnet_pad_extent(height, width):
    """Padded (height, width) satisfying DSTNet's pooling strides.

    Returns the padding too, so the caller can crop the prediction back to the
    original extent without ever resizing the input.
    """
    for value in (height, width):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"DSTNet requires positive integer extents, got {value!r}")
    ph = max(0, DSTNET_MIN_SIZE - height)
    pw = max(0, DSTNET_MIN_SIZE - width)
    ph += (-(height + ph)) % DSTNET_SIZE_MULTIPLE
    pw += (-(width + pw)) % DSTNET_SIZE_MULTIPLE
    return height + ph, width + pw, ph, pw


def tensor_frames(prediction):
    import torch
    if not isinstance(prediction, torch.Tensor) or prediction.ndim != 5 or prediction.shape[0] != 1 or prediction.shape[2] != 3:
        raise ValueError("Expected video prediction [1,T,3,H,W]")
    if not torch.isfinite(prediction).all():
        raise ValueError("Video model returned nonfinite pixels")
    rgb = prediction[0].detach().float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    return [np.ascontiguousarray((frame[..., ::-1] * 255).round().astype(np.uint8)) for frame in rgb]


def rainmamba_tile(name):
    """Match the published variant's temporal tile and Hilbert spatial grid."""
    return (7, 128) if name == "rainmamba_vidss" else (5, 128) if name == "rainmamba_synall100" else (5, 256)


def infer_rainmamba(model, inputs, name):
    import torch
    import torch.nn.functional as F
    count, height, width = inputs.shape[1], inputs.shape[-2], inputs.shape[-1]
    tile_frames, tile_size = rainmamba_tile(name)
    # The bundled Hilbert permutations require a complete tile. Extend short
    # clips/small images at the border, then restore the exact input extent.
    flat = F.pad(inputs.flatten(0, 1), (0, max(0, tile_size - width), 0, max(0, tile_size - height)), mode="replicate")
    padded = flat.unsqueeze(0)
    if count < tile_frames:
        padded = torch.cat([padded, padded[:, -1:].expand(-1, tile_frames - count, -1, -1, -1)], dim=1)
    return model.forward_test(padded, save_image=False)["output"][:, :count, :, :height, :width]


def vimpnet_min_side():
    """ViMP downsamples by 4 before SPyNet, and SPyNet needs >= 64 afterwards."""
    return 256


def infer_vimpnet(model, inputs, cfg):
    """Run ViMP-Net on a clip and return its final restored video.

    Two upstream facts shape this adapter:

    * ``ViMPNet.forward`` returns ``(stage1, dropmask, streakmask, output)``,
      not a tensor. The published ``DrainNet.forward_test``/``test_clip`` call
      ``model(in_patch).detach()``, which raises ``AttributeError: 'tuple'
      object has no attribute 'detach'`` -- the bundled test path cannot run
      this checkpoint at all. The last element is the composited result, and it
      is the only one with three channels.
    * The generator asserts its 1/4-resolution input is at least 64 pixels, so
      the full-resolution side must be at least 256. Short clips and small
      frames are padded at the border and cropped back; nothing is resized.

    Temporal tiling follows the published ``test_video`` defaults (5-frame
    tiles, 4-frame overlap) so the reported numbers stay comparable, but the
    spatial tiling is left to the caller through ``cfg``.
    """
    import torch
    import torch.nn.functional as F
    count, height, width = inputs.shape[1], inputs.shape[-2], inputs.shape[-1]
    tile_frames = int(cfg.get("tile_frames", 5))
    min_side = vimpnet_min_side()
    multiple = int(cfg.get("size_multiple", 8))
    # Two independent constraints on the spatial extent:
    #   * the generator asserts >= 64 *after* its 4x downsample (so >= 256);
    #   * a side that is not a multiple of 4 halves into a fractional extent and
    #     the forward pass fails with "Expected size 214 but got size 213".
    # The published test_clip tiles to 256x256 patches and never hits this, and
    # its own assertion requires a multiple of the 8-pixel window size.
    target_h = max(min_side, height + (-height) % multiple)
    target_w = max(min_side, width + (-width) % multiple)
    pad_h, pad_w = target_h - height, target_w - width
    if pad_h or pad_w:
        flat = F.pad(inputs.flatten(0, 1), (0, pad_w, 0, pad_h), mode="replicate")
        inputs = flat.unsqueeze(0)
    if count < tile_frames:
        inputs = torch.cat([inputs, inputs[:, -1:].expand(-1, tile_frames - count, -1, -1, -1)], dim=1)
    with torch.inference_mode():
        result = model.generator(inputs)
    output = result[-1] if isinstance(result, (tuple, list)) else result
    if not torch.isfinite(output).all():
        raise ValueError("ViMP-Net returned nonfinite pixels")
    return output[:, :count, :, :height, :width]


def infer_s2vd(model, inputs, cfg):
    """Temporal tiling for the S2VD derainer; every input frame is returned.

    The network convolves over time and extends the temporal border by
    replicating the edge frame, so a chunk boundary is a fake edge. The
    published test script feeds each chunk two extra frames on each side and
    discards them; the same is done here, with the clip's own frames standing
    in at the true ends.

    The crop is by index rather than by a fixed offset: the published script
    drops two frames when a clip is shorter than one chunk, which would break
    the pipeline's frame-count invariant (output must equal input).
    """
    import torch
    import torch.nn.functional as F

    count, height, width = inputs.shape[2], inputs.shape[-2], inputs.shape[-1]
    tile = int(cfg.get("truncate", 24))
    context = int(cfg.get("context_frames", 2))
    multiple = int(cfg.get("size_multiple", 2))
    if isinstance(tile, bool) or tile < 1:
        raise ValueError("truncate must be a positive integer")
    if context < 0:
        raise ValueError("context_frames must be non-negative")
    if multiple < 1:
        raise ValueError("size_multiple must be a positive integer")
    # PixelUnShuffle3D halves the extent, so an odd side is not restored by the
    # residual add; pad by replication and crop the prediction back.
    target_h = height + (-height) % multiple
    target_w = width + (-width) % multiple
    if (target_h, target_w) != (height, width):
        # 5D non-constant padding addresses the last three dims (depth, height,
        # width); the depth pair must be present even though it stays zero.
        inputs = F.pad(inputs, (0, target_w - width, 0, target_h - height, 0, 0),
                       mode="replicate")
    pieces = []
    with torch.inference_mode():
        for start in range(0, count, tile):
            end = min(start + tile, count)
            low, high = max(0, start - context), min(count, end + context)
            piece = model(inputs[:, :, low:high])
            if not torch.isfinite(piece).all():
                raise ValueError("S2VD returned nonfinite pixels")
            pieces.append(piece[:, :, start - low:start - low + (end - start),
                             :height, :width])
    return torch.cat(pieces, dim=2)


def restore_video(name, cfg, frames):
    import torch
    repo = resolve_path(cfg["repo"])
    checkpoint = resolve_path(cfg["checkpoint"])
    device = cfg.get("device", "cuda")
    if name.startswith("gimmvfi_"):
        return interpolate_video(name, cfg, frames)
    if name == "fastllve":
        return restore_fastllve(cfg, frames)
    if name in {"avernet", "basicvsrpp", "realbasicvsr"}:
        import torch.nn.functional as F
        from .local import load_model
        scale = cfg.get("scale", 1)
        height, width = frames[0].shape[:2]
        multiple = cfg.get("pad_multiple", 8)
        if isinstance(multiple, bool) or not isinstance(multiple, int) or multiple < 1:
            raise ValueError("pad_multiple must be a positive integer")
        # The BasicVSR family asserts h,w >= 64 before any alignment padding
        # (basicvsr_net.py:118, basicvsr_pp.py:328), so a small clip must be
        # extended to that floor as well as to the stride multiple. Padding is
        # a no-op for inputs that already satisfy both, and the prediction is
        # cropped back to the exact scale*input extent.
        ph = max(0, 64 - height)
        pw = max(0, 64 - width)
        ph += (-(height + ph)) % multiple
        pw += (-(width + pw)) % multiple
        with repository_context(repo):
            model = load_model(name, cfg)
            with torch.inference_mode():
                inputs = video_tensor(frames, device)
                if ph or pw:
                    # Non-constant padding on a 5D tensor with a 4-element pad
                    # is unsupported; pad the flattened frames instead.
                    count, channels = inputs.shape[0], inputs.shape[2]
                    padded = F.pad(inputs.flatten(0, 1), (0, pw, 0, ph),
                                   mode="reflect" if ph < height and pw < width else "replicate")
                    inputs = padded.view(count, -1, channels, height + ph, width + pw)
                prediction = model(inputs)
                # Check finiteness on the full prediction: the crop below would
                # otherwise hide nonfinite values produced in the padded border.
                if not torch.isfinite(prediction).all():
                    raise ValueError("Video model returned nonfinite pixels")
                # The prediction is [1,T,3,H,W]: the spatial crop must address the
                # last two dims, not dims 2-3 as in the 4D single-image path.
                prediction = prediction[..., :height*scale, :width*scale]
            output = tensor_frames(prediction)
        validate_frames(output, expected_count=len(frames))
        if output[0].shape[:2] != (height*scale, width*scale):
            raise ValueError(f"Video model output scale mismatch: got {output[0].shape[:2]}, "
                             f"expected {(height*scale, width*scale)} for input {(height, width)}")
        return output
    if name.startswith("s2vd_"):
        height, width = frames[0].shape[:2]
        with repository_context(repo):
            module = importlib.import_module("networks.derain_net")
            model = getattr(module, cfg.get("class_name", "DerainNet"))(
                **cfg.get("model_kwargs", {}))
            strict_weights(model, checkpoint, key=cfg.get("state_key"))
            model.to(device).eval()
            # The repository consumes [B, C, N, H, W]; the shared helper returns
            # [B, N, C, H, W], so swap the two middle axes in and out.
            inputs = video_tensor(frames, device).permute(0, 2, 1, 3, 4)
            prediction = infer_s2vd(model, inputs, cfg).permute(0, 2, 1, 3, 4)
            output = tensor_frames(prediction)
        validate_frames(output, expected_count=len(frames))
        if output[0].shape[:2] != (height, width):
            raise ValueError(f"S2VD output {output[0].shape[:2]} != {(height, width)}")
        return output
    if name.startswith("rainmamba_"):
        variants = dict(lwdds="LWDDS", synall100="RainSynAll100", vidss="RainVIDSS", vrds="VRDS")
        repo = repo / "code" / variants[name.removeprefix("rainmamba_")]
    context = rainmamba_repository_context if name.startswith("rainmamba_") else repository_context
    with context(repo):
        if name.startswith("dstnet_"):
            from basicsr.archs import build_network
            import yaml
            variant = name.removeprefix("dstnet_").upper().replace("GOPRO_LARGE", "GOPROL")
            options = yaml.safe_load((repo / f"options/test/Deblur/test_Deblur_{variant}.yml").read_text())
            # The published GOPRO_Large checkpoint has 64 extraction channels
            # and 96 recurrent channels (Deblur_L expands by 1.5); its YAML
            # incorrectly sets the extraction width to 96. Keep the correction
            # explicit in our config and retain strict checkpoint loading.
            options["network_g"].update(cfg.get("network_options", {}))
            model = build_network(options["network_g"])
            strict_weights(model, checkpoint, key=cfg.get("state_key", "params"))
        else:
            from mmcv import Config
            from mmedit.models import build_model
            if name == "mapnet":
                options = Config.fromfile(str(repo / "configs/dehazers/mapnet/mapnet_hazeworld.py"))
                # The complete restoration checkpoint contains the backbone; do
                # not fetch the ImageNet initialization URL during construction.
                options.model.generator.backbone.init_cfg = None
            elif name == "vimpnet":
                options = Config.fromfile(str(repo / "configs/derainers/ViMPNet/ViMPNet.py"))
                # The checkpoint carries all 62 SPyNet tensors. Leaving the URL
                # in place would make construction fetch the same weights from
                # the network, which an offline run must never require.
                options.model.generator.spynet_pretrained = None
            else:
                candidates = sorted((repo / "configs/derainers/RainMamba").glob("*.py"))
                if len(candidates) != 1:
                    raise ValueError(f"Expected one RainMamba config, found {len(candidates)}")
                options = Config.fromfile(str(candidates[0]))
                options.model.generator.feat_pretrained = None
            if name.startswith("rainmamba_"):
                # Upstream always builds a Pretrained init_cfg, even when its
                # checkpoint is None. Skip that redundant initialization: the
                # complete local restoration state is strictly loaded below.
                from mmedit.models.registry import BACKBONES
                generator = BACKBONES.get(options.model.generator.type)
                original_init = generator.init_weights
                derainer = importlib.import_module("mmedit.models.derainers.derainer")
                original_vgg16 = derainer.vgg16
                original_vgg19 = derainer.vgg19
                try:
                    generator.init_weights = lambda self, *args, **kwargs: None
                    # The full local state includes PerceptualLoss.vgg_layers;
                    # avoid downloading the same frozen training-only weights.
                    derainer.vgg16 = lambda *args, **kwargs: original_vgg16(weights=None)
                    derainer.vgg19 = lambda *args, **kwargs: original_vgg19(weights=None)
                    model = build_model(options.model, test_cfg=None)
                finally:
                    generator.init_weights = original_init
                    derainer.vgg16 = original_vgg16
                    derainer.vgg19 = original_vgg19
            else:
                model = build_model(options.model, test_cfg=None)
            strict_weights(model, checkpoint, key=cfg.get("state_key", "state_dict"))
        model.to(device).eval()
        inputs = video_tensor(frames, device)
        with torch.inference_mode():
            if name == "mapnet":
                mean = inputs.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
                std = inputs.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
                prediction = model.generator((inputs - mean) / std)
                prediction = model._get_output_from_dict(prediction)
            elif name.startswith("rainmamba_"):
                # Official forward_test loads the variant's Hilbert assets and
                # runs its temporal/spatial tiling, retaining every input frame.
                prediction = infer_rainmamba(model, inputs, name)
            elif name == "vimpnet":
                # The bundled forward_test cannot run this checkpoint (it calls
                # .detach() on a 4-tuple), so the adapter calls the generator
                # and keeps the composited output itself.
                prediction = infer_vimpnet(model, inputs, cfg)
            else:
                # DSTNet's pixel-kernel reconstruction needs sides that are a
                # multiple of 16 (see DSTNET_SIZE_MULTIPLE); pad on the border and
                # crop back, never resize, so the frame count/FPS/semantics hold.
                import torch.nn.functional as F
                height, width = inputs.shape[-2:]
                padded_h, padded_w, ph, pw = dstnet_pad_extent(height, width)
                flat = inputs.flatten(0, 1)
                if ph or pw:
                    flat = F.pad(flat, (0, pw, 0, ph), mode="replicate")
                prediction = model(flat.unsqueeze(0))[..., :height, :width]
                if prediction.shape[-2:] != (height, width):
                    raise ValueError(f"DSTNet crop produced {tuple(prediction.shape[-2:])}, "
                                     f"expected {(height, width)} from padded {(padded_h, padded_w)}")
        output = tensor_frames(prediction)
    validate_frames(output, expected_count=len(frames))
    if output[0].shape != frames[0].shape:
        raise ValueError("Restoration model changed spatial resolution")
    return output


def restore_fastllve(cfg, frames):
    """Official B,C,T,H,W inference, using the final denoised prediction."""
    import torch
    import torch.nn.functional as F
    from .local import load_model
    repo = resolve_path(cfg["repo"])
    with TemporaryDirectory(prefix="fastllve-source-") as temporary:
        work = Path(temporary)
        shutil.copytree(repo / "models", work / "models",
                        ignore=shutil.ignore_patterns("IALUT_transform", "__pycache__", "*.pyc"))
        source = work / "models/IALUT/IALUT_model.py"
        text = source.read_text()
        old = "if self.backbone_name not in ['res18']:"
        if text.count(old) != 1:
            raise ValueError("Unsupported FastLLVE initialization source; expected known backbone_name typo")
        source.write_text(text.replace(old, "if True:  # published backbone is LightBackbone3D"))
        height, width = frames[0].shape[:2]
        # The encoder/decoder strides require multiples of 32.
        ph, pw = max(0, 64-height), max(0, 64-width)
        ph += (-(height+ph)) % 32
        pw += (-(width+pw)) % 32
        settings = {**cfg, "repo": str(work), "model_kwargs": {**cfg.get("model_kwargs", {}),
                    "input_resolution": [width+pw, height+ph], "train_resolution": [width+pw, height+ph]}}
        with repository_context(work):
            model = load_model("fastllve", settings)
            inputs = video_tensor(frames, cfg.get("device", "cuda")).transpose(1, 2)
            original_count = inputs.shape[2]
            if original_count < 2:
                inputs = inputs.expand(-1, -1, 2, -1, -1).contiguous()
            if ph or pw:
                # Non-constant padding on a 5D tensor with a 4-element pad is
                # unsupported; pad the flattened frames instead.
                inputs = F.pad(inputs.flatten(0, 1), (0, pw, 0, ph), mode="replicate").view(
                    inputs.shape[0], inputs.shape[1], inputs.shape[2], height + ph, width + pw)
            with torch.inference_mode():
                prediction = model(inputs, if_train=False)[1]
            output = tensor_frames(prediction[:, :, :original_count, :height, :width].transpose(1, 2))
    validate_frames(output, expected_count=len(frames))
    if output[0].shape != frames[0].shape:
        raise ValueError("FastLLVE output extent mismatch")
    return output


def interpolation_factor(cfg, fps=None):
    factor = cfg.get("n_interp", 8)
    if cfg.get("target_fps") is not None:
        import math
        target = cfg["target_fps"]
        if (isinstance(target, bool) or not isinstance(target, (int, float))
                or not math.isfinite(target) or target <= 0):
            raise ValueError("target_fps must be finite and positive")
        if fps is None:
            raise ValueError("target_fps requires the actual input FPS")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Input FPS must be finite and positive")
        ratio = target / fps
        factor = round(ratio)
        if not math.isclose(ratio, factor, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("target_fps / input FPS must be an integer >= 2")
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 2:
        raise ValueError("n_interp must be an integer >= 2")
    return factor


def install_cupy_compat():
    """Restore the old softsplat compiler interface using CuPy's public API."""
    import cupy
    if not hasattr(cupy.cuda, "compile_with_cache"):
        def compile_with_cache(source, options=()):
            return cupy.RawModule(code=source, options=tuple(options), backend="nvrtc")
        cupy.cuda.compile_with_cache = compile_with_cache


def load_gimm_configs(repo):
    """Fix upstream dataclass defaults in memory for Python 3.11+.

    Only the two known configuration modules are transformed. Model source and
    repository files remain untouched; every config instance gets fresh values.
    """
    import ast
    modules = (
        ("models.generalizable_INR.modules.module_config", "modules/module_config.py",
         {"activation": "HypoNetActivationConfig", "initialization": "HypoNetInitConfig"}),
        ("models.generalizable_INR.configs", "configs.py", {"hyponet": "HypoNetConfig"}),
    )
    for name, relative, fields in modules:
        if name in sys.modules:
            continue
        path = repo / "src/models/generalizable_INR" / relative
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                    and node.target.id in fields and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == fields[node.target.id]
                    and not node.value.args and not node.value.keywords):
                node.value = ast.Call(func=ast.Name(id="_baseline_field", ctx=ast.Load()), args=[],
                    keywords=[ast.keyword(arg="default_factory", value=node.value.func)])
        tree.body.insert(0, ast.ImportFrom(module="dataclasses", level=0,
                                        names=[ast.alias(name="field", asname="_baseline_field")]))
        ast.fix_missing_locations(tree)
        module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
        sys.modules[name] = module
        try:
            exec(compile(tree, str(path), "exec"), module.__dict__)
        except BaseException:
            sys.modules.pop(name, None)
            raise


def interpolate_video(name, cfg, frames):
    """Official GIMM forward, without lossy preview/video/flow rendering."""
    import torch
    factor = interpolation_factor(cfg)
    if len(frames) < 2:
        raise ValueError("GIMM interpolation requires at least two frames")
    repo = resolve_path(cfg["repo"])
    checkpoint = resolve_path(cfg["checkpoint"])
    flow_weights = resolve_path(cfg["raft_weights"])
    if not flow_weights.is_file():
        raise FileNotFoundError(f"Missing local flow checkpoint: {flow_weights}")
    config_path = repo / cfg["config"]
    device = cfg.get("device", "cuda")
    with repository_context(repo):
        sys.path.insert(0, str(repo / "src"))
        load_gimm_configs(repo)
        install_cupy_compat()
        from models import create_model
        from utils.config import load_config, augment_arch_defaults
        from utils.utils import InputPadder
        # Replace only the factory's local flow-checkpoint path. All model
        # equations and state loading remain the official implementation.
        if name == "gimmvfi_r_arb":
            module = importlib.import_module("models.generalizable_INR.gimmvfi_r")
            original = module.initialize_RAFT
            module.initialize_RAFT = lambda: original(model_path=str(flow_weights), device=device)
            restore = lambda: setattr(module, "initialize_RAFT", original)
        else:
            module = importlib.import_module("models.generalizable_INR.flowformer")
            original = module.get_cfg
            def local_flow_config():
                config = original()
                config.model = str(flow_weights)
                # The complete local flow checkpoint supplies the backbone too.
                config.latentcostformer.pretrain = False
                return config
            module.get_cfg = local_flow_config
            restore = lambda: setattr(module, "get_cfg", original)
        try:
            architecture = augment_arch_defaults(load_config(str(config_path)).arch)
            model, _ = create_model(architecture)
        finally:
            restore()
        strict_weights(model, checkpoint, key="state_dict")
        model.to(device).eval()
        outputs = [frames[0].copy()]
        ds_factor = float(cfg.get("ds_factor", 1.0))
        if not np.isfinite(ds_factor) or ds_factor <= 0:
            raise ValueError("ds_factor must be finite and positive")
        with torch.inference_mode():
            for left, right in zip(frames, frames[1:]):
                pair = video_tensor([left, right], device)
                padder = InputPadder(pair[:, 0].shape, 32)
                first, last = padder.pad(pair[:, 0], pair[:, 1])
                xs = torch.stack((first, last), dim=2)
                coords = [(model.sample_coord_input(1, xs.shape[-2:], [step / factor],
                    device=xs.device, upsample_ratio=ds_factor), None) for step in range(1, factor)]
                times = [torch.full((1,), step / factor, device=device) for step in range(1, factor)]
                result = model(xs, coords, t=times, ds_factor=ds_factor)
                predictions = result["imgt_pred"]
                if len(predictions) != factor - 1:
                    raise ValueError("GIMM returned an unexpected interpolation count")
                sequence = torch.stack([padder.unpad(frame) for frame in predictions], dim=1)
                outputs.extend(tensor_frames(sequence))
                outputs.append(right.copy())
    validate_frames(outputs, expected_count=(len(frames) - 1) * factor + 1)
    if outputs[0].shape != frames[0].shape:
        raise ValueError("GIMM changed spatial resolution")
    return outputs


def run_video_worker(name, cfg, input_dir, output_dir):
    frames, fps = read_media(input_dir)
    if name.startswith("gimmvfi_") and cfg.get("target_fps") is not None:
        cfg = {**cfg, "n_interp": interpolation_factor(cfg, fps)}
        cfg.pop("target_fps")
    outputs = restore_video(name, cfg, frames)
    if name.startswith("gimmvfi_"):
        fps *= interpolation_factor(cfg)
    write_frames(output_dir, outputs, fps)


def probe_video_model(name, cfg, runner=run_video_worker):
    """Real weight loading + forward + decode/count/size checks, no fake success."""
    from tempfile import TemporaryDirectory
    default_count = rainmamba_tile(name)[0] if name.startswith("rainmamba_") else 2 if name.startswith("gimmvfi_") else 5
    if name.startswith("gimmvfi_") and cfg.get("target_fps") is not None:
        probe_fps = cfg.get("probe_fps", cfg["target_fps"] / 4)
    else:
        probe_fps = cfg.get("probe_fps", 24)
    count = cfg.get("probe_frames", default_count)
    # Four-level flow correlation needs >1 pixels at the coarsest level.
    # A 64px input collapses to 1px there and produces NaN in grid sampling.
    default_size = rainmamba_tile(name)[1] if name.startswith("rainmamba_") else 128 if name.startswith("gimmvfi_") else 64
    size = cfg.get("probe_size", default_size)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 2 for v in (count, size)):
        raise ValueError("probe_frames and probe_size must be integers >= 2")
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (size, size, 3), dtype=np.uint8) for _ in range(count)]
    with TemporaryDirectory(prefix="baseline-video-probe-") as temp:
        source, output = Path(temp) / "input", Path(temp) / "output"
        write_frames(source, frames, probe_fps)
        runner(name, cfg, source, output)
        decoded, fps = read_media(output)
        factor = interpolation_factor(cfg, probe_fps) if name.startswith("gimmvfi_") else 1
        validate_frames(decoded, expected_count=(count - 1) * factor + 1)
        scale = cfg.get("scale", 1)
        expected_shape = (size * scale, size * scale, 3)
        if decoded[0].shape != expected_shape or abs(fps - probe_fps * factor) > 0.001:
            raise ValueError("Video probe output resolution/FPS mismatch")
        return dict(frames=len(decoded), shape=list(decoded[0].shape), fps=fps)

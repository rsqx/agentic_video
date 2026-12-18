"""FineVQ official score inference adapter; imported only in its worker environment."""
from contextlib import ExitStack
import importlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def install_torchvision_compat():
    """PyTorchVideo 0.1.5 imports a module renamed in torchvision 0.17.

    Keep the alias inside the isolated worker. Reuse torchvision's actual
    tensor operations rather than approximating video preprocessing.
    """
    name = "torchvision.transforms.functional_tensor"
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = importlib.import_module("torchvision.transforms._functional_tensor")


def load_components(cfg):
    """Load the upstream *infer* class, never the generic chat/training class."""
    source = Path(cfg["repo_path"]).resolve()
    sys.path.insert(0, str(source))
    import torch
    from transformers import AutoTokenizer
    install_torchvision_compat()
    module = importlib.import_module("internvl.model.internvl_chat_infer.modeling_internvl_chat")
    dataset = importlib.import_module("internvl.train.dataset")
    constants = importlib.import_module("internvl.train.constants")
    if not Path(module.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Imported internvl does not belong to configured FineVQ repository")
    dtype_name = cfg.get("dtype", "bfloat16")
    if dtype_name not in ("float32", "float16", "bfloat16"):
        raise ValueError("FineVQ dtype must be float32, float16 or bfloat16")
    dtype = getattr(torch, dtype_name)
    device = torch.device(cfg.get("device", "cuda"))
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("FineVQ CPU inference requires dtype=float32")
    model_path = str(Path(cfg["model_path"]).resolve())
    # FineVQ's custom config loader opens ``config.json`` relative to cwd.
    # Keep that upstream behavior isolated while allowing callers to run from
    # any project directory.
    previous_cwd = os.getcwd()
    try:
        os.chdir(model_path)
        config = module.InternVLChatConfig.from_pretrained(model_path, local_files_only=True)
    finally:
        os.chdir(previous_cwd)
    config.force_image_size = 448
    config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True,
                                              trust_remote_code=True, use_fast=False, add_eos_token=False)
    tokenizer.model_max_length = int(cfg.get("max_seq_length", 4096))
    if tokenizer.model_max_length < 1:
        raise ValueError("max_seq_length must be positive")
    # The complete checkpoint already contains SlowFast weights. Do not fetch
    # another checkpoint from torch.hub during upstream model construction.
    original_slowfast = module.slowfast_r50
    def offline_slowfast(*args, **kwargs):
        kwargs["pretrained"] = False
        return original_slowfast(*args, **kwargs)
    def reject_download(*args, **kwargs):
        raise RuntimeError("FineVQ runtime is offline; unexpected torch.hub download")
    with ExitStack() as stack:
        stack.enter_context(patch.object(module, "slowfast_r50", offline_slowfast))
        stack.enter_context(patch.object(torch.hub, "download_url_to_file", reject_download))
        model, info = module.InternVLChatModel.from_pretrained(
            model_path, config=config, torch_dtype=dtype, local_files_only=True,
            use_safetensors=True, output_loading_info=True, low_cpu_mem_usage=True,
            use_flash_attn=bool(cfg.get("use_flash_attn", False)))
    errors = {key: info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
              if info.get(key)}
    if errors:
        raise RuntimeError(f"FineVQ checkpoint must load completely; refusing untrained components: {errors}")
    context_id = tokenizer.convert_tokens_to_ids(constants.IMG_CONTEXT_TOKEN)
    if context_id is None or context_id == tokenizer.unk_token_id:
        raise ValueError("Checkpoint tokenizer lacks IMG_CONTEXT_TOKEN")
    model.img_context_token_id = context_id
    model = model.to(device=device, dtype=dtype).eval()
    return model, tokenizer, dataset, constants, device, dtype


def indices(length, count):
    # Same formula as FineVQ inference.py::get_index, including np.round ties.
    segment = (length - 1) / count
    return [int(segment / 2 + np.round(segment * i)) for i in range(count)]


def prepare_inputs(frames, model, tokenizer, dataset, constants, cfg):
    """Match upstream inference.py video_get_item without encoding a temp MP4.

    Official video inference uses one 448x448 tile per frame (max_num=1),
    ImageNet normalization for BOTH branches, eight spatial samples and at
    least 32 temporal samples. The fixed assistant answer matters: the official
    score model reads hidden_states[-1][:, -4, :].
    """
    import torch
    from PIL import Image
    count = cfg.get("sample_frames", 8)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("sample_frames must be a positive integer")
    if (not isinstance(frames, (list, tuple, np.ndarray)) or len(frames) < 1
            or any(f.dtype != np.uint8 or f.ndim != 3 or f.shape[2] != 3 for f in frames)):
        raise ValueError("FineVQ expects RGB uint8 frames")
    transform = dataset.build_transform(is_train=False, input_size=448, pad2square=False,
                                        normalize_type="imagenet")
    def image(index):
        return dataset.dynamic_preprocess(Image.fromarray(frames[index]).convert("RGB"),
            image_size=448, use_thumbnail=True, max_num=1)[0]
    spatial_indices = indices(len(frames), count)
    temporal_indices = indices(len(frames), max(32, len(frames)))
    pixel_values = torch.stack([transform(image(i)) for i in spatial_indices])
    pixel_values2 = torch.stack([transform(image(i)) for i in temporal_indices])
    prefix = "\n".join(f"Frame{i + 1}: <image>" for i in range(count))
    prompt = prefix + "\nMotion Feature: <image>How would you rate the overall quality of this video?"
    # Preserve the exact upstream replacement (no inserted newline after motion image).
    conversation = [{"from": "human", "value": prompt},
                    {"from": "ai", "value": "The overall quality of the video is excellent."}]
    text = dataset.preprocess_internlm(
        "internlm2-chat", [conversation], tokenizer,
        [model.num_image_token] * count + [1], group_by_length=True,
        ds_name="finevq_local", num_image=count + 1)
    ids, mask = text["input_ids"], text["attention_mask"]
    expected = count * model.num_image_token + 1
    if int((ids == model.img_context_token_id).sum()) != expected:
        raise ValueError("FineVQ image token mismatch or truncated prompt; increase max_seq_length")
    if ids.shape[-1] >= tokenizer.model_max_length or not bool(mask.all()) or ids.shape[-1] < 4:
        raise ValueError("FineVQ requires unpadded, untruncated input for its -4 score position")
    if not bool((text["labels"] != -100).any()):
        raise ValueError("FineVQ answer masking failed; check tokenizer/source compatibility")
    return dict(pixel_values=pixel_values, pixel_values2=pixel_values2,
                input_ids=ids, attention_mask=mask, labels=text["labels"],
                image_flags=torch.ones(count, dtype=torch.long))


class FineVQRuntime:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model, self.tokenizer, self.dataset, self.constants, self.device, self.dtype = load_components(cfg)

    def predict(self, frames):
        import torch
        inputs = prepare_inputs(frames, self.model, self.tokenizer, self.dataset, self.constants, self.cfg)
        inputs = {key: value.to(device=self.device, dtype=self.dtype if key.startswith("pixel_values") else value.dtype)
                  for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model(**inputs, use_cache=False, return_dict=True)
        score = output["score1"]
        if not isinstance(score, torch.Tensor) or score.numel() != 1 or not bool(torch.isfinite(score).all()):
            raise ValueError("FineVQ score1 must be a finite scalar tensor")
        return float(score.float().item())

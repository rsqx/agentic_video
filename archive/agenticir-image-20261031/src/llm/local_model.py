"""
Local model backend for AgenticIR.

Three backends supported (configurable via `BACKEND` field):
1. **ollama** — Ollama HTTP API at http://localhost:11434/v1/chat/completions
   - Install: `curl -fsSL https://ollama.com/install.sh | sh`
   - Pull model: `ollama pull llama3.2-vision` (or qwen2-vl, llava, etc.)
   - Vision models: llama3.2-vision, llava:13b, qwen2-vl, minicpm-v
2. **vllm** — vLLM OpenAI-compatible server at http://localhost:8000/v1/chat/completions
   - Install: `pip install vllm`
   - Run: `vllm serve meta-llama/Llama-3.2-11B-Vision-Instruct --port 8000`
3. **hf** — HuggingFace transformers in-process loading
   - Most flexible but requires loading model into memory (~10-30GB VRAM)
   - Supports any HF model with `image-text-to-text` or `vision-language` pipeline

Configuration (in config.yml):
    LOCAL:
      BACKEND: ollama   # ollama | vllm | hf
      BASE_URL: "http://localhost:11434/v1"   # for ollama/vllm
      MODEL: "llama3.2-vision"
      MAX_TOKENS: 3000
      TEMPERATURE: 0.0
      TIMEOUT: 120
      # For 'hf' backend:
      HF_MODEL_PATH: "/path/to/model"  # local path or HF hub id
      HF_DEVICE: "cuda"  # or "cpu"
"""
from pathlib import Path
import requests
import logging
from typing import Callable, Optional
from time import sleep
import random
import base64

from .base_llm import BaseLLM
from utils.misc import encode_img


class LocalModel(BaseLLM):
    """Unified local model client: Ollama / vLLM / HuggingFace transformers."""

    SUPPORTED_BACKENDS = ("ollama", "vllm", "hf")

    def __init__(self,
                 config_path: Path = Path("config.yml"),
                 log_path: Optional[Path | str] = None,
                 logger: Optional[logging.Logger] = None,
                 silent: bool = False,
                 system_message: Optional[str] = None,
                 model: Optional[str] = None,
                 backend: Optional[str] = None,
                 base_url: Optional[str] = None,
                 ):
        super().__init__(
            config_path=config_path,
            log_path=log_path,
            logger=logger,
            silent=silent
        )

        block = self.cfg.get("LOCAL", {})
        self.backend = (backend or block.get("BACKEND", "ollama")).lower()
        if self.backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported LOCAL.BACKEND={self.backend!r}. "
                f"Choose from {self.SUPPORTED_BACKENDS}.")

        if model is None:
            self.model = block.get("MODEL", "llama3.2-vision")
        else:
            self.model = model
        self.max_tokens = block.get("MAX_TOKENS", 3000)
        self.temperature = block.get("TEMPERATURE", 0.0)
        self.timeout = block.get("TIMEOUT", 120)

        if self.backend in ("ollama", "vllm"):
            default_url = "http://localhost:11434/v1" if self.backend == "ollama" else "http://localhost:8000/v1"
            self.base_url = (base_url or block.get("BASE_URL", default_url)).rstrip("/")
            self.endpoint = f"{self.base_url}/chat/completions"
            self._hf_model = None
            self._hf_processor = None
            self.hf_model_path = None
            self.hf_device = None
        else:  # hf — lazy load: don't load until first query
            self.hf_model_path = block.get("HF_MODEL_PATH", self.model)
            self.hf_device = block.get("HF_DEVICE", "cuda")
            self._hf_model = None
            self._hf_processor = None
            # Defer HF model load to first query() call to avoid
            # blocking class construction (e.g., during smoke tests).

        self.prompt_tokens = 0
        self.completion_tokens = 0

        self.system_message = system_message
        if self.system_message is not None:
            self._log(
                "_Note: These user-assistant interactions are independent "
                "and the system message is always attached in each turn._")
            self._log("**System message**")
            self._log(self.system_message)

    def _load_hf_model(self):
        """Lazy-load HF model and processor."""
        if self._hf_model is not None:
            return
        try:
            from transformers import AutoProcessor, AutoModelForVision2Seq
        except ImportError as e:
            raise ImportError(
                "HuggingFace transformers not available for 'hf' backend. "
                "Install with `pip install transformers accelerate`") from e

        self._log(f"Loading HF model: {self.hf_model_path} on {self.hf_device}...")
        self._hf_processor = AutoProcessor.from_pretrained(self.hf_model_path)
        dtype = "auto"
        try:
            self._hf_model = AutoModelForVision2Seq.from_pretrained(
                self.hf_model_path,
                torch_dtype="auto",
                device_map=self.hf_device,
            )
        except Exception:
            # Fallback: AutoModelForCausalLM for text-only models
            from transformers import AutoModelForCausalLM
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                self.hf_model_path,
                torch_dtype="auto",
                device_map=self.hf_device,
            )
        self._hf_model.eval()

    def query(self,
              img_path_lst: Optional[list[Path]] = None,
              prompt: str = "",
              format_check: Optional[Callable[[object], None]] = None,
              ) -> tuple[str, str]:
        if self.backend in ("ollama", "vllm"):
            return self._query_http(img_path_lst, prompt, format_check)
        else:
            return self._query_hf(img_path_lst, prompt, format_check)

    def _query_http(self, img_path_lst, prompt, format_check):
        headers, payload = self._prepare_http_payload(prompt, img_path_lst)
        while True:
            response = self._send_http_request(headers, payload)
            try:
                usage = response.json().get("usage", {})
                self.prompt_tokens += usage.get("prompt_tokens", 0)
                self.completion_tokens += usage.get("completion_tokens", 0)
            except Exception:
                pass
            try:
                rsp_text = response.json()['choices'][0]['message']['content']
            except (KeyError, IndexError) as e:
                raise RuntimeError(
                    f"Bad response from {self.endpoint}: {response.text[:500]}") from e

            if format_check is not None:
                valid, rsp_text = self._check_syntax(rsp_text, format_check)
                if not valid:
                    continue
            return prompt, rsp_text

    def _query_hf(self, img_path_lst, prompt, format_check):
        """Direct HuggingFace inference (image-text-to-text)."""
        import torch
        if self._hf_model is None:
            self._load_hf_model()

        if img_path_lst:
            from PIL import Image
            images = [Image.open(p).convert("RGB") for p in img_path_lst]
            if len(images) == 1:
                content = [{"type": "image"}, {"type": "text", "text": prompt}]
            else:
                content = []
                for img in images:
                    content.append({"type": "image"})
                content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            if self.system_message is not None:
                messages.insert(0, {"role": "system", "content": self.system_message})
            inputs = self._hf_processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            ).to(self._hf_model.device)
        else:
            text = (self.system_message + "\n\n" + prompt) if self.system_message else prompt
            inputs = self._hf_processor(text=text, return_tensors="pt").to(self._hf_model.device)

        with torch.no_grad():
            gen = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=max(self.temperature, 0.01),
                do_sample=self.temperature > 0,
            )
        gen_tokens = gen[0, inputs["input_ids"].shape[1]:]
        rsp_text = self._hf_processor.decode(gen_tokens, skip_special_tokens=True)

        if format_check is not None:
            valid, rsp_text = self._check_syntax(rsp_text, format_check)
            if not valid:
                return self._query_hf(img_path_lst, prompt, format_check)
        return prompt, rsp_text

    def _prepare_http_payload(self, prompt, img_path_lst):
        if img_path_lst:
            content = [{"type": "text", "text": prompt}]
            for img_path in img_path_lst:
                img_b64 = encode_img(img_path)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": img_b64, "detail": "auto"},
                })
            user_msg = {"role": "user", "content": content}
        else:
            user_msg = {"role": "user", "content": prompt}

        messages = []
        if self.system_message is not None:
            messages.append({"role": "system", "content": self.system_message})
        messages.append(user_msg)

        headers = {
            "Content-Type": "application/json",
        }
        # Ollama doesn't require auth; vLLM may also not. Set if provided.
        # We don't add Authorization here unless user supplies it.
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        return headers, payload

    def _send_http_request(self, headers, payload,
                           max_retries=5, initial_delay=3,
                           exp_base=2, jitter=True):
        n_retries = 0
        backoff_delay = initial_delay
        while True:
            try:
                response = requests.post(
                    self.endpoint, headers=headers,
                    json=payload, timeout=self.timeout,
                )
                if response.status_code == 200:
                    return response
                self._log(f"HTTP {response.status_code}: {response.text[:200]}",
                          level='warning')
            except requests.exceptions.Timeout as e:
                self._log(f"Timeout: {e}", level='warning')
            except Exception as e:
                self._log(f"Request error: {type(e).__name__}: {e}",
                          level='warning')

            n_retries += 1
            if n_retries > max_retries:
                raise RuntimeError(
                    f"Too many errors querying {self.endpoint}")
            backoff_delay *= exp_base * (1 + jitter * random.random())
            self._log(f"Retrying in {backoff_delay:.2f}s...", level='warning')
            sleep(backoff_delay)

    def _check_syntax(self, rsp_text, format_check):
        try:
            format_check(rsp_text)
            return True, rsp_text
        except Exception as e:
            self._log(f"Format check failed: {e}", level='warning')
            return False, rsp_text

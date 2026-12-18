"""
Custom OpenAI-compatible API client (中转站 / 国内 / 其他模型).

Works with any service exposing OpenAI-style /v1/chat/completions:
- OpenAI 官方 (https://api.openai.com/v1)
- 国内中转站（one-api, new-api, etc.）
- DeepSeek (https://api.deepseek.com/v1)
- 智谱 GLM (https://open.bigmodel.cn/api/paas/v4)
- 通义千问 Qwen (DashScope OpenAI 兼容模式)
- 字节豆包 Doubao (OpenAI 兼容模式)
- OpenRouter (https://openrouter.ai/api/v1)
- Azure OpenAI (替换 base_url)
- 任何本地 OpenAI 兼容代理

Configuration (in config.yml):
    CUSTOM:
      API_KEY: "sk-xxxx"
      BASE_URL: "https://api.openai.com/v1"
      MODEL: "gpt-4-turbo"
      MAX_TOKENS: 3000
      TEMPERATURE: 0.0
      TIMEOUT: 120   # seconds
"""
import os
from pathlib import Path
import requests
import logging
from typing import Callable, Optional
from time import sleep
import random

from .base_llm import BaseLLM
from utils.misc import encode_img


class FatalAPIError(RuntimeError):
    """A response that no retry can fix (bad endpoint or credentials)."""


class CustomAPI(BaseLLM):
    """Generic OpenAI-compatible chat completion client.

    Parameters when called: img_path_lst, prompt, format_check.
    Returns: (prompt, response_text)
    """

    SUPPORTED_ROLES = {"system", "user", "assistant"}

    def __init__(self,
                 config_path: Path = Path("config.yml"),
                 log_path: Optional[Path | str] = None,
                 logger: Optional[logging.Logger] = None,
                 silent: bool = False,
                 system_message: Optional[str] = None,
                 model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 ):
        super().__init__(
            config_path=config_path,
            log_path=log_path,
            logger=logger,
            silent=silent
        )

        # Read from CUSTOM block (with OPENAI fallback for compat)
        if "CUSTOM" in self.cfg:
            block = self.cfg["CUSTOM"]
        else:
            block = self.cfg

        self.api_key = os.path.expandvars(api_key or block.get("API_KEY", ""))
        self.base_url = (base_url or block.get("BASE_URL", "")).rstrip("/")
        if model is None:
            self.model = block.get("MODEL", "gpt-4-turbo")
        else:
            self.model = model
        self.max_tokens = block.get("MAX_TOKENS", 3000)
        self.temperature = block.get("TEMPERATURE", 0.0)
        self.timeout = block.get("TIMEOUT", 120)

        if not self.api_key or "${" in self.api_key:
            raise ValueError(
                f"CUSTOM.API_KEY not set in {config_path}. "
                "Export the API key environment variable referenced by CUSTOM.API_KEY.")
        if not self.base_url:
            raise ValueError(
                f"CUSTOM.BASE_URL not set in {config_path}. "
                "Example: https://api.openai.com/v1 or https://open.bigmodel.cn/api/paas/v4")

        self.endpoint = f"{self.base_url}/chat/completions"

        self.prompt_tokens = 0
        self.completion_tokens = 0
        # Cost accounting, in four layers that a report must not merge:
        #   calls        query() invocations that reached the send loop
        #   turns        model rounds (a format-retry re-enters the loop)
        #   http_attempts   actual HTTP POSTs, including retries after
        #                   timeouts and non-fatal errors
        #   usage_responses  responses that carried a usage block; tokens are
        #                    summed over these only, so a missing usage block
        #                    is coverage, not zero usage.
        self.stats = {"calls": 0, "turns": 0, "http_attempts": 0,
                      "usage_responses": 0, "prompt_tokens": 0,
                      "completion_tokens": 0}

        self.system_message = system_message
        if self.system_message is not None:
            self._log(
                "_Note: These user-assistant interactions are independent "
                "and the system message is always attached in each turn._")
            self._log("**System message**")
            self._log(self.system_message)

    def query(self,
              img_path_lst: Optional[list[Path]] = None,
              prompt: str = "",
              format_check: Optional[Callable[[object], None]] = None,
              ) -> tuple[str, str]:
        self._bump("calls")
        headers, payload = self._prepare_for_request(prompt, img_path_lst)
        while True:
            self._bump("turns")
            response = self._send_request(headers, payload)

            try:
                usage = response.json().get("usage", {})
            except Exception:
                usage = {}
            if usage.get("prompt_tokens") is not None \
                    or usage.get("completion_tokens") is not None:
                self.stats["usage_responses"] += 1
                self.stats["prompt_tokens"] += usage.get("prompt_tokens") or 0
                self.stats["completion_tokens"] += usage.get("completion_tokens") or 0
                self.prompt_tokens += usage.get("prompt_tokens") or 0
                self.completion_tokens += usage.get("completion_tokens") or 0

            try:
                rsp_text = response.json()['choices'][0]['message']['content']
            except (KeyError, IndexError) as e:
                raise RuntimeError(
                    f"Bad response from {self.base_url}: {response.text[:500]}") from e

            if format_check is not None:
                valid, rsp_text = self._check_syntax(rsp_text, format_check)
                if not valid:
                    continue
            return prompt, rsp_text

    def _prepare_for_request(self, prompt: str,
                             img_path_lst: Optional[list[Path]] = None
                             ) -> tuple[dict, dict]:
        """Build OpenAI-compatible messages payload with optional base64 images."""
        if img_path_lst is not None:
            content = [{"type": "text", "text": prompt}]
            for img_path in img_path_lst:
                img_b64 = encode_img(img_path)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": img_b64,
                        "detail": "auto"
                    }
                })
            user_message = {"role": "user", "content": content}
        else:
            user_message = {"role": "user", "content": prompt}

        messages = []
        if self.system_message is not None:
            messages.append({"role": "system", "content": self.system_message})
        messages.append(user_message)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        return headers, payload

    def _bump(self, key, amount=1):
        """Advance one counter, creating the stats dict if it is missing.

        Cost accounting must never be able to break a request: an instance
        built without ``__init__`` (tests, copies) would otherwise raise inside
        the retry loop, where the broad ``except`` turns a programming error
        into five retries of a fatal status.
        """
        stats = getattr(self, "stats", None)
        if not isinstance(stats, dict):
            stats = self.stats = {"calls": 0, "turns": 0, "http_attempts": 0,
                                  "usage_responses": 0, "prompt_tokens": 0,
                                  "completion_tokens": 0}
        stats[key] = stats.get(key, 0) + amount
        return stats

    #: Status codes that mean "this request will never succeed as configured".
    #: Retrying them turns a config error into a two-minute silence, which is
    #: exactly how a wrong base_url or key was mistaken for a hanging server.
    #: 404 belongs here for the same reason: a model name the endpoint does not
    #: serve (``{"error": {"code": "model_not_found"}}``) answers identically on
    #: every attempt, and the 3s..5min backoff that follows looks like a hung
    #: server. 400 joins them because a malformed payload is not made valid by
    #: sending it again -- this client has no recovery path that changes it.
    FATAL_STATUS = (400, 401, 403, 404)

    def _send_request(self, headers: dict, payload: dict,
                      max_retries: int = 5,
                      initial_delay: int = 3,
                      exp_base: int = 2,
                      jitter: bool = True) -> requests.Response:
        n_retries = 0
        backoff_delay = initial_delay
        while True:
            try:
                response = requests.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                self._bump("http_attempts")
                if response.status_code in self.FATAL_STATUS:
                    raise FatalAPIError(
                        f"HTTP {response.status_code} from {self.endpoint}: "
                        f"{response.text[:300]} -- the endpoint or API key is "
                        "wrong; retrying cannot help")
                is_valid, recommended_delay = self._check_response(response)
                if is_valid:
                    return response
            except FatalAPIError:
                # Not transient: fall through to the caller immediately.
                raise
            except requests.exceptions.Timeout as e:
                self._log(f"Timeout when sending request to {self.endpoint}: {e}",
                          level='warning')
                recommended_delay = None
            except Exception as e:
                self._log(
                    f"An error occurred when sending a request: "
                    f"{type(e).__name__}: {e}", level='warning')
                recommended_delay = None

            n_retries += 1
            if n_retries > max_retries:
                raise RuntimeError("Too many errors occurred when querying LLM.")
            if recommended_delay is not None:
                delay = recommended_delay
            else:
                backoff_delay *= exp_base * (1 + jitter * random.random())
                delay = backoff_delay
            self._log(f"Retrying in {delay:.3f} seconds...", level='warning')
            sleep(delay)

    def _check_response(self, response: requests.Response) -> tuple[bool, Optional[float]]:
        if response.status_code != 200:
            self._log(
                f"HTTP {response.status_code} from {self.endpoint}: "
                f"{response.text[:300]}", level='warning')
            return False, None
        try:
            data = response.json()
        except Exception:
            return False, None
        if "error" in data:
            err_msg = data['error'].get('message', str(data['error']))
            self._log(f"API error: {err_msg}", level='warning')
            # If rate-limited, return retry-after
            recommended = None
            if "rate" in err_msg.lower():
                recommended = 30.0
            return False, recommended
        return True, None

    def _check_syntax(self, rsp_text: str,
                      format_check: Callable[[object], None]
                      ) -> tuple[bool, str]:
        try:
            parsed = format_check(rsp_text)
            return True, rsp_text
        except Exception as e:
            self._log(f"Format check failed: {e}", level='warning')
            return False, rsp_text

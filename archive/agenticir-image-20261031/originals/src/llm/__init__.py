from .gpt4 import GPT4
from .depictqa import DepictQA
from .custom_api import CustomAPI
from .local_model import LocalModel

# Llama requires llamaapi package (not always installed). Lazy-import.
try:
    from .llama import Llama
    _has_llama = True
except ImportError:
    Llama = None
    _has_llama = False


__all__ = ["GPT4", "DepictQA", "Llama", "CustomAPI", "LocalModel"]


def available_backends():
    """List of LLM backends whose code is importable."""
    backends = ["gpt4", "custom", "local"]
    if _has_llama:
        backends.append("llama")
    return backends

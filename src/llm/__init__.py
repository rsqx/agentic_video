"""LLM client used by the video enhancement Router."""
from .custom_api import CustomAPI

__all__ = ["CustomAPI"]


def available_backends():
    """Return the active video Router API backend."""
    return ["custom"]

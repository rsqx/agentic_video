"""Compatibility alias; implementation lives in baseline.data.degradations."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("baseline.data.degradations")

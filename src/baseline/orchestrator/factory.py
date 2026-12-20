"""Select the configured inference orchestrator.

``orchestrator.type`` defaults to ``baseline``. Every other orchestrator is
imported only when it is the one selected: the baseline path must not load a
package that exists purely to be chosen elsewhere, and a new module must not be
able to change the default by being importable.

Settings are checked before construction. A misspelled key is refused instead of
ignored -- otherwise a run would silently use a different window size, halo or
acceptance scope than the one written in its configuration.
"""
import importlib

# name -> (module, attribute). Resolved lazily; see ``build_loop``.
_ORCHESTRATORS = {
    "baseline": ("baseline.orchestrator.loop", "ThreeAgentLoop"),
    "local_restoration": ("baseline.orchestrator.local_restoration",
                          "LocalRestorationOrchestrator"),
}
_BASELINE_KEYS = {"type", "reflection_policy"}


def build_loop(config, **components):
    """Construct the configured loop, with baseline as the default."""
    settings = config.get("orchestrator", {})
    if not isinstance(settings, dict):
        raise ValueError("orchestrator must be a mapping")
    kind = settings.get("type", "baseline")
    if not isinstance(kind, str) or kind not in _ORCHESTRATORS:
        available = ", ".join(sorted(_ORCHESTRATORS))
        raise ValueError(f"Unknown orchestrator type {kind!r}; available: {available}")
    if kind == "baseline":
        extra = sorted(set(settings) - _BASELINE_KEYS)
        if extra:
            raise ValueError(
                f"Unknown baseline orchestrator settings: {extra}; windowing settings "
                "belong to type: local_restoration")
    module_name, attribute = _ORCHESTRATORS[kind]
    module = importlib.import_module(module_name)
    return getattr(module, attribute)(config, **components)

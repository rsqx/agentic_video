"""The LLM backend registry: every entry resolves to one complete endpoint.

The registry is how a Router backend is chosen without code changes, so an entry
that is missing a field, or that load_config cannot translate into the CUSTOM
block, would fail only at the first real plan call. These tests check the
translation against whatever the registry currently declares, not against one
provider's model name -- the operator owns that choice.
"""
from pathlib import Path

import pytest

from baseline.benchmark.protocol import _llm_key_available
from baseline.config import _load_backend_registry, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_every_registry_entry_has_the_fields_the_client_needs():
    registry = _load_backend_registry()
    assert registry, "the registry must not be empty"
    for name, entry in registry.items():
        assert entry["model"], name
        assert entry["base_url"].startswith("http"), name
        assert entry["api_key_env"], name


def test_selecting_a_backend_copies_its_entry_verbatim():
    registry = _load_backend_registry()
    name = sorted(registry)[-1]                      # any entry, whatever it is
    entry = registry[name]
    cfg = load_config(ROOT / "configs" / "baseline_p0.yaml", backend=name)
    assert cfg["selected_llm_backend"] == name
    custom = cfg["llm_cfg"]["CUSTOM"]
    assert custom["MODEL"] == entry["model"]
    assert custom["BASE_URL"] == entry["base_url"]
    assert custom["API_KEY"] == "${" + entry["api_key_env"] + "}"


def test_the_default_pipeline_backend_is_unchanged_by_a_temporary_choice():
    default = load_config(ROOT / "configs" / "baseline_p0.yaml")
    chosen = default["selected_llm_backend"]
    registry = _load_backend_registry()
    assert chosen in registry
    other = next(name for name in sorted(registry) if name != chosen)
    load_config(ROOT / "configs" / "baseline_p0.yaml", backend=other)
    again = load_config(ROOT / "configs" / "baseline_p0.yaml")
    assert again["selected_llm_backend"] == chosen


def test_each_backend_reads_only_its_own_key_variable(monkeypatch):
    registry = _load_backend_registry()
    names = sorted(registry)
    if len({registry[name]["api_key_env"] for name in names}) < 2:
        pytest.skip("registry has a single key variable; nothing to isolate")
    # Pick two entries whose env names differ.
    first = names[0]
    second = next(name for name in names
                  if registry[name]["api_key_env"] != registry[first]["api_key_env"])
    for name in names:
        monkeypatch.delenv(registry[name]["api_key_env"], raising=False)
    monkeypatch.setenv(registry[first]["api_key_env"], "key")
    assert _llm_key_available(first) is True
    assert _llm_key_available(second) is False
    monkeypatch.setenv(registry[second]["api_key_env"], "key")
    assert _llm_key_available(second) is True

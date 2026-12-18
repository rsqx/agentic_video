"""Load project configuration with paths independent of the working directory."""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_REGISTRY_PATH = PROJECT_ROOT / "configs/llm_backends.yaml"


def default_project_root(path):
    """Resolve defaults for both top-level and nested project configs."""
    path = Path(path).resolve()
    if path.is_relative_to(PROJECT_ROOT / "configs"):
        return PROJECT_ROOT
    return path.parent.parent


def _load_backend_registry(path=BACKEND_REGISTRY_PATH):
    """Load the LLM backend registry from YAML and validate its schema.

    Each backend entry must provide `model`, `base_url`, and `api_key_env`.
    Returns a dict keyed by backend alias.
    """
    path = Path(path)
    with path.open() as stream:
        registry = yaml.safe_load(stream) or {}
    backends = registry.get("backends")
    if not isinstance(backends, dict):
        raise ValueError(f"Backend registry {path} must define a 'backends' mapping")
    required = ("model", "base_url", "api_key_env")
    for name, cfg in backends.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"Backend '{name}' must be a mapping, got {type(cfg).__name__}")
        missing = [k for k in required if k not in cfg]
        if missing:
            raise ValueError(f"Backend '{name}' is missing required fields: {missing}")
    return backends


def load_config(path=None, backend=None, assessor_path=None, identifier_path=None):
    path = Path(path) if path else PROJECT_ROOT / "configs/moa_vr.yaml"
    path = path.resolve()
    with path.open() as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError("Pipeline configuration must be a mapping")
    if identifier_path is not None:
        with Path(identifier_path).expanduser().open() as stream:
            overlay = yaml.safe_load(stream)
        if not isinstance(overlay, dict) or not isinstance(overlay.get("identifier"), dict):
            raise ValueError("Identifier overlay must contain an 'identifier' mapping")
        cfg["agents"]["identifier"] = overlay["identifier"]
    if assessor_path is not None:
        # An explicit assessor overlay replaces the whole block, avoiding stale
        # InternLM asset paths and LoRA options in a FineVQ configuration.
        with Path(assessor_path).expanduser().open() as stream:
            overlay = yaml.safe_load(stream)
        if not isinstance(overlay, dict) or not isinstance(overlay.get("assessor"), dict):
            raise ValueError("Assessor overlay must contain an 'assessor' mapping")
        cfg["agents"]["assessor"] = overlay["assessor"]
    root = Path(cfg.get("project_root", default_project_root(path))).resolve()
    cfg["project_root"] = str(root)
    if cfg.get("toolbox_config"):
        toolbox_path = Path(cfg["toolbox_config"])
        if not toolbox_path.is_absolute():
            toolbox_path = root / toolbox_path
        with toolbox_path.open() as stream:
            toolbox_source = yaml.safe_load(stream)
        if not isinstance(toolbox_source, dict) or not isinstance(toolbox_source.get("toolbox"), dict):
            raise ValueError("toolbox_config must point to a YAML with a toolbox mapping")
        cfg["toolbox"] = toolbox_source["toolbox"]
    llm_path = Path(cfg["llm"]["config"])
    if not llm_path.is_absolute():
        llm_path = root / llm_path
    cfg["llm"]["config"] = str(llm_path)
    with llm_path.open() as stream:
        cfg["llm_cfg"] = yaml.safe_load(stream)
    registry_path = Path(cfg.get("llm_backend_registry", BACKEND_REGISTRY_PATH))
    if not registry_path.is_absolute():
        registry_path = root / registry_path
    backends = _load_backend_registry(registry_path)
    backend = backend if backend is not None else cfg.get("selected_llm_backend")
    if backend is not None:
        cfg["selected_llm_backend"] = backend
        if backend not in backends:
            available = ", ".join(sorted(backends))
            raise ValueError(f"Unsupported backend: {backend}. Available: {available}")
        bcfg = backends[backend]
        cfg["llm"]["backend"] = "custom"
        cfg["llm_cfg"]["CUSTOM"].update(
            MODEL=bcfg["model"],
            BASE_URL=bcfg["base_url"],
            API_KEY="${" + bcfg["api_key_env"] + "}",
        )
    experience = cfg["agents"]["router"].get("schedule_experience_path")
    if experience:
        experience = Path(experience)
        if not experience.is_absolute():
            experience = root / experience
        cfg["agents"]["router"]["schedule_experience_path"] = str(experience)
    import os
    for agent_name in ("identifier", "assessor"):
        agent = cfg["agents"][agent_name]
        for key in ("model_path", "spatial_model_path", "motion_model_path",
                    "regression_checkpoint", "lora_path", "spatial_lora_path", "repo_path", "processor_path"):
            if agent.get(key):
                asset = Path(os.path.expandvars(agent[key])).expanduser()
                agent[key] = str(asset if asset.is_absolute() else root / asset)
    assessor = cfg["agents"]["assessor"]
    if assessor.get("type") == "finevq_local" and assessor.get("python"):
        executable = os.path.expandvars(assessor["python"])
        if "/" in executable:
            executable = Path(executable).expanduser()
            assessor["python"] = str(executable if executable.is_absolute() else root / executable)
    return cfg

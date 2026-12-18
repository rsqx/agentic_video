"""Adapt configured AgenticIR image tools to ordered BGR video frames."""
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
from baseline.video_io import validate_frames

TASK_ALIASES = {
    "super_resolution": "super-resolution",
    "jpeg_artifact_removal": "jpeg compression artifact removal",
    "jpeg_compression_artifact_removal": "jpeg compression artifact removal",
    "motion_deblurring": "motion deblurring",
    "defocus_deblurring": "defocus deblurring",
    # NOTE: low_light_enhancement was previously aliased to "brightening", but that
    # silently dropped all ML low-light tools (mirnet/fastllve/rqllie) because the
    # brightening task only contains constant_shift and overwrote them. Keep them
    # as a separate task so each list shows up in the toolbox report.
}


def canonical_task(name):
    return TASK_ALIASES.get(name, name)


class ImageToolAdapter:
    """Lossless PNG transport for tools implementing (input_dir, output_dir)."""

    def __init__(self, tool):
        self.tool = tool
        self.tool_name = tool.tool_name

    def run(self, frames):
        validate_frames(frames)
        script = getattr(self.tool, "script_path", None)
        if script is not None and not Path(script).is_file():
            raise FileNotFoundError(f"Tool {self.tool_name} script missing: {script}")
        outputs = []
        with TemporaryDirectory(prefix="video-tool-") as tmp:
            root = Path(tmp)
            for index, frame in enumerate(frames):
                input_dir = root / str(index) / "input"
                output_dir = root / str(index) / "output"
                input_dir.mkdir(parents=True)
                output_dir.mkdir()
                if not cv2.imwrite(str(input_dir / "input.png"), frame):
                    raise RuntimeError("Failed to write tool input")
                self.tool(input_dir, output_dir, silent=True)
                result = cv2.imread(str(output_dir / "output.png"))
                if result is None:
                    raise RuntimeError(f"Tool {self.tool_name} did not produce output.png")
                outputs.append(result)
        validate_frames(outputs, expected_count=len(frames))
        return outputs


def load_toolbox(cfg):
    if any(cfg.get("video_tools", {}).values()):
        raise NotImplementedError("Video tool adapters are not implemented; use video_tools: {}")
    if cfg.get("adapter") == "local":
        from baseline.tools.local import LOCAL_REGISTRY
        toolbox = {}
        definitions = cfg.get("models", {})
        for task, names in cfg.get("image_tools", {}).items():
            if any(name not in LOCAL_REGISTRY for name in names):
                raise ValueError(f"Unknown local tools: {names}")
            toolbox[canonical_task(task)] = [LOCAL_REGISTRY[name](definitions.get(name, {})) for name in names]
        return toolbox
    from executor import executor
    toolbox = {}
    for task, names in cfg.get("image_tools", {}).items():
        task = canonical_task(task)
        available = {tool.tool_name: tool for tool in executor.toolbox_router.get(task, [])}
        missing = [name for name in names if name not in available]
        if missing:
            raise ValueError(f"Unknown tools for {task}: {missing}; available: {list(available)}")
        toolbox[task] = [ImageToolAdapter(available[name]) for name in names]
    return toolbox

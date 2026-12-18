"""Lossless frame directories and videos share the same ordered BGR interface."""
import json
from pathlib import Path
import cv2
from baseline.video_io import read_video, validate_frames


def read_media(path, fps=24.0):
    path = Path(path)
    if not path.is_dir():
        return read_video(path)
    paths = sorted(p for p in path.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    frames = [cv2.imread(str(p)) for p in paths]
    validate_frames(frames)
    metadata = path / "metadata.json"
    if metadata.is_file():
        fps = json.loads(metadata.read_text())["fps"]
    if not isinstance(fps, (int, float)) or not 0 < fps < float("inf"):
        raise ValueError("Invalid FPS")
    return frames, float(fps)


def write_frames(path, frames, fps):
    validate_frames(frames)
    path = Path(path)
    # Refuse stale or mixed frame sequences on re-runs.
    path.mkdir(parents=True, exist_ok=False)
    for i, frame in enumerate(frames):
        if not cv2.imwrite(str(path / f"{i:06d}.png"), frame):
            raise RuntimeError("Cannot write lossless frame")
    (path / "metadata.json").write_text(json.dumps({"fps": fps, "frame_count": len(frames),
                                                  "shape": list(frames[0].shape)}))

"""OpenCV video IO. Frames are ordered HWC uint8 BGR arrays."""
from pathlib import Path
import cv2
import numpy as np


def validate_frames(frames, expected_count=None):
    if not isinstance(frames, (list, tuple)) or not frames:
        raise ValueError("Expected a nonempty sequence of frames")
    if expected_count is not None and len(frames) != expected_count:
        raise ValueError("Tool changed the frame count")
    if not isinstance(frames[0], np.ndarray):
        raise ValueError("Frames must be NumPy arrays")
    shape = frames[0].shape
    for frame in frames:
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3
                or frame.shape[2] != 3 or frame.dtype != np.uint8
                or frame.shape != shape or min(frame.shape[:2]) < 1):
            raise ValueError("Frames must have consistent HWC uint8 BGR shapes")


def read_video(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    # Inspect decoded frame metadata: OpenCV can return uninitialized nonzero
    # pixels as well as black frames on interlaced input, so pixel tests alone
    # cannot establish whether its color conversion succeeded.
    import av
    with av.open(str(path), metadata_errors='ignore') as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        iterator = container.decode(stream)
        first = next(iterator, None)
        if first is not None and first.interlaced_frame:
            frames = [first.to_ndarray(format='bgr24')]
            frames.extend(item.to_ndarray(format='bgr24') for item in iterator)
            fps = float(stream.average_rate) if stream.average_rate else 0
            validate_frames(frames)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f'Invalid video FPS: {path}')
            return frames, fps
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video FPS: {path}")
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not frames and not np.any(frame):
                # Some OpenCV/FFmpeg builds silently return black BGR frames for
                # interlaced input. Decode independently before accepting it.
                import av
                with av.open(str(path), metadata_errors='ignore') as container:
                    stream = container.streams.video[0]
                    stream.thread_count = 1
                    decoded = [item.to_ndarray(format='bgr24') for item in container.decode(stream)]
                    actual_fps = float(stream.average_rate) if stream.average_rate else fps
                validate_frames(decoded)
                if not np.isfinite(actual_fps) or actual_fps <= 0:
                    raise ValueError(f'Invalid video FPS: {path}')
                return decoded, actual_fps
            frames.append(frame)
    finally:
        cap.release()
    validate_frames(frames)
    return frames, fps


def write_video(path, frames, fps):
    validate_frames(frames)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive and finite")
    h, w = frames[0].shape[:2]
    if h % 2 or w % 2:
        raise ValueError("mp4v requires even frame width and height")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create video writer: {path}")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    decoded, actual_fps = read_video(path)
    if len(decoded) != len(frames) or decoded[0].shape != frames[0].shape:
        raise RuntimeError("Encoded video has an unexpected frame count or shape")
    if abs(actual_fps - fps) > 0.1:
        raise RuntimeError("Encoded video has an unexpected FPS")

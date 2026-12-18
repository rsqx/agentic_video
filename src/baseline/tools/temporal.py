"""Temporal consistency post-processor for video frames.

This addresses the B5 limitation that image-based restoration tools process
each frame independently, causing temporal flicker. By blending each frame
with weighted neighbors, the output video is more temporally stable.

Lightweight: pure NumPy convolution, runs on CPU, no model weights needed.
"""
from __future__ import annotations
import numpy as np
from baseline.video_io import validate_frames


# Gaussian kernel: emphasizes current frame, falls off toward neighbors
def _temporal_kernel(window: int, strength: float) -> np.ndarray:
    """Return a 1D kernel of length `window` for temporal blending.

    Args:
        window: odd kernel length (3, 5, or 7). Even values are bumped up.
        strength: 0.0 = no smoothing (identity), 1.0 = full temporal blur.
    """
    if window < 3:
        window = 3
    if window % 2 == 0:
        window += 1
    strength = float(np.clip(strength, 0.0, 1.0))
    # Gaussian sigma scaled by kernel size
    sigma = max(0.5, (window - 1) / 6.0)
    x = np.arange(window) - (window - 1) / 2.0
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    # Blend between identity and Gaussian: strength=0 → all mass at center
    identity = np.zeros(window)
    center = (window - 1) // 2
    identity[center] = 1.0
    return (1.0 - strength) * identity + strength * g


def smooth_frames(frames: list[np.ndarray], *, window: int = 3, strength: float = 0.3) -> list[np.ndarray]:
    """Apply temporal Gaussian smoothing to a list of frames.

    Each output frame is a weighted blend of itself and its temporal neighbors.
    Edges are handled by reflection (so the first/last frame is blended with
    its closest neighbor).
    """
    validate_frames(frames)
    n = len(frames)
    if n == 0:
        return frames
    if strength <= 0.0 or n == 1:
        return frames
    kernel = _temporal_kernel(window, strength)
    half = (len(kernel) - 1) // 2
    out = []
    for i in range(n):
        accum = np.zeros_like(frames[i], dtype=np.float32)
        wsum = 0.0
        for k, w in enumerate(kernel):
            j = i + k - half
            j = max(0, min(n - 1, j))  # reflect at boundaries
            accum += w * frames[j].astype(np.float32)
            wsum += w
        if wsum > 0:
            accum /= wsum
        out.append(np.ascontiguousarray(accum.clip(0, 255).astype(np.uint8)))
    return out


# Optical-flow-based warp smoothing (heavier, optional)
def warp_smooth_frames(frames: list[np.ndarray], *, strength: float = 0.5) -> list[np.ndarray]:
    """Smoother alternative: warp neighbors via optical flow before blending.

    Requires cv2 with DIS optical flow (CPU only). Use this when Gaussian
    smoothing isn't enough to remove flicker.
    """
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError("warp_smooth_frames requires opencv-python") from e
    validate_frames(frames)
    n = len(frames)
    if n <= 1 or strength <= 0.0:
        return frames
    # Convert to gray for flow estimation
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    out = list(frames)
    for i in range(1, n):
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(
            grays[i - 1], grays[i], None)
        h, w = flow.shape[:2]
        coords_x, coords_y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (coords_x + flow[..., 0] * strength).astype(np.float32)
        map_y = (coords_y + flow[..., 1] * strength).astype(np.float32)
        warped = cv2.remap(frames[i - 1], map_x, map_y, cv2.INTER_LINEAR)
        out[i] = ((1 - strength) * frames[i] + strength * warped).astype(np.uint8)
    return out

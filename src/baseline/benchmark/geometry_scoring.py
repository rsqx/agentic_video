"""Score SR/VFI outputs without hiding the alignment difference.

The output must match GT exactly; only then is strict PSNR meaningful. The
input baseline cannot be compared as-is (SR changes size, VFI removes frames),
so each is aligned in exactly one way and that choice is recorded next to the
number. A baseline that silently resized, or silently dropped frames, would
make the operation look free.
"""
from pathlib import Path

import cv2


def align_input(kind, frames, gt_frames, retained_indices=None, *, baseline="interpolated"):
    """Put a degraded input on the GT axis so a delta means something.

    SR: bicubic-upscale to GT size. This is the standard baseline and is
    labelled as such; it is not the pipeline's own upscaler.

    VFI: the input has fewer frames than GT, so it cannot be compared as-is.
    The default densifies it deterministically -- linear interpolation between
    retained neighbours -- so the baseline and the pipeline output are scored
    on the *same* timeline. ``baseline="retained"`` scores only the timestamps
    the input actually has and records the coverage; that number is not a
    comparison against a dense output and must not be reported as one.
    """
    if kind == "sr":
        target_h, target_w = gt_frames[0].shape[:2]
        aligned = [cv2.resize(frame, (target_w, target_h),
                              interpolation=cv2.INTER_CUBIC) for frame in frames]
        alignment = {"mode": "bicubic_upscale",
                     "target_shape": list(gt_frames[0].shape),
                     "scale": {"width": target_w / frames[0].shape[1],
                               "height": target_h / frames[0].shape[0]}}
        return aligned, alignment, gt_frames
    if kind == "vfi":
        if not retained_indices:
            raise ValueError("VFI input alignment needs retained_indices")
        if len(retained_indices) != len(frames):
            raise ValueError("retained_indices and input frames disagree")
        if retained_indices[0] != 0 or retained_indices[-1] != len(gt_frames) - 1:
            raise ValueError("VFI retained indices do not span the GT timeline")
        if baseline == "retained":
            reference = [gt_frames[index] for index in retained_indices]
            alignment = {"mode": "retained_frames_only",
                         "frames_scored": len(frames),
                         "frames_total": len(gt_frames),
                         "coverage": len(frames) / len(gt_frames),
                         "retained_indices": list(retained_indices)}
            return list(frames), alignment, reference
        if baseline != "interpolated":
            raise ValueError(f"unknown VFI baseline {baseline!r}")
        dense = [None] * len(gt_frames)
        for position, index in enumerate(retained_indices):
            dense[index] = frames[position].copy()
        interpolated = 0
        for left_pos in range(len(retained_indices) - 1):
            left, right = retained_indices[left_pos], retained_indices[left_pos + 1]
            for index in range(left + 1, right):
                weight = (index - left) / (right - left)
                dense[index] = cv2.addWeighted(frames[left_pos], 1.0 - weight,
                                               frames[left_pos + 1], weight, 0.0)
                interpolated += 1
        alignment = {"mode": "linear_interpolation",
                     "retained_frames": len(frames),
                     "frames_total": len(gt_frames),
                     "interpolated_frames": interpolated,
                     "coverage": 1.0,
                     "retained_indices": list(retained_indices),
                     "note": "deterministic densification; the input has no motion model"}
        return dense, alignment, gt_frames
    raise ValueError(f"unknown geometry kind {kind!r}")


def _verify_output(output_frames, output_fps, gt_frames, gt_fps):
    problems = []
    if len(output_frames) != len(gt_frames):
        problems.append(f"frame_count {len(output_frames)} != {len(gt_frames)}")
    if output_frames[0].shape != gt_frames[0].shape:
        problems.append(f"shape {list(output_frames[0].shape)} != "
                        f"{list(gt_frames[0].shape)}")
    if abs(output_fps - gt_fps) > 1e-5 * max(1.0, abs(gt_fps)):
        problems.append(f"fps {output_fps} != {gt_fps}")
    return problems


def _evaluate(frames, reference, *, device):
    """One metric implementation, shared with the rest of the project."""
    from baseline.evaluation import evaluate_frames
    return evaluate_frames(frames, reference, device=device,
                           alignment="strict", sample_stride=1)


def score_geometry_pair(input_path, output_path, gt_path, *, geometry, device, seed,
                        baseline=None):
    """Strict output score plus an explicitly aligned input baseline.

    ``geometry`` is the dataset row's ``{"kind", "retained_indices"}``. A tool
    that returns a resized or retimed output is a protocol violation, not a low
    score: refusing here is what keeps the comparison honest.
    """
    from baseline.media import read_media
    input_frames, _ = read_media(input_path)
    gt_frames, gt_fps = read_media(gt_path)
    output_frames, output_fps = read_media(output_path)
    problems = _verify_output(output_frames, output_fps, gt_frames, gt_fps)
    if problems:
        raise ValueError(f"output is not back at the target geometry: {problems}")
    kind = geometry["kind"]
    if kind == "vfi":
        aligned, alignment, reference = align_input(
            kind, input_frames, gt_frames, geometry.get("retained_indices"),
            baseline=baseline or "interpolated")
    else:
        aligned, alignment, reference = align_input(kind, input_frames, gt_frames)
    return {"input_metrics": _evaluate(aligned, reference, device=device),
            "output_metrics": _evaluate(output_frames, gt_frames, device=device),
            "input_alignment": alignment,
            "output_alignment": {"mode": "strict",
                                 "frame_count": len(output_frames),
                                 "shape": list(output_frames[0].shape),
                                 "fps": output_fps}}

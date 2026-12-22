"""Opt-in decoding and retry policy for the four-level video Identifier."""
import json
import logging

from .identifier import LEVELS, identification_prompt, sample_video

logger = logging.getLogger(__name__)


def constrained_tokens(tokenizer, keys):
    """Compile the exact SFT JSON layout. Each severity must occupy one token."""
    rows = [tokenizer.encode(json.dumps(dict.fromkeys(keys, level)), add_special_tokens=False)
            for level in LEVELS]
    slots = [sorted(set(column)) for column in zip(*rows, strict=True)]
    positions = [i for i, slot in enumerate(slots) if len(slot) > 1]
    choices = [slots[i] for i in positions]
    if len(choices) != len(keys) or any(len(slot) != len(LEVELS) for slot in choices):
        raise ValueError("Expected one distinct token per severity in the video8 JSON template")
    for index, key in enumerate(keys):
        expected = dict.fromkeys(keys, LEVELS[0])
        position = positions[index]
        for level, row in zip(LEVELS, rows):
            ids = rows[0].copy()
            ids[position] = row[position]
            expected[key] = level
            if tokenizer.decode(ids, skip_special_tokens=True) != json.dumps(expected):
                raise ValueError("Tokenizer does not preserve the four-level JSON layout")
    return slots


def generation_options(identifier, prefix_length):
    if identifier.schema != "video8" or identifier.levels != LEVELS:
        raise ValueError("constrain_severity requires video8 with four-level labels")
    tokenizer = identifier.processor.tokenizer
    if getattr(identifier, "_severity_tokenizer", None) is not tokenizer:
        identifier._severity_slots = constrained_tokens(tokenizer, identifier.degradations)
        identifier._severity_tokenizer = tokenizer
    slots = identifier._severity_slots
    if identifier.cfg.get("max_new_tokens", 512) < len(slots):
        raise ValueError("max_new_tokens is too small for a complete video8 response")

    def allowed(batch_id, input_ids):
        return slots[input_ids.shape[-1] - prefix_length]

    return {"prefix_allowed_tokens_fn": allowed, "max_new_tokens": len(slots)}


def retry_evidence(frames, fps, limit, previous):
    """Use a dense central clip, shrinking only if already fully sampled."""
    count = min(limit, len(frames))
    if len(previous.frame_indices) == previous.source_frame_count:
        count = min(count, previous.source_frame_count - 1)
    if count < 2:
        return None
    start = (len(frames) - count) // 2
    return sample_video(frames[start:start + count], fps, 1, limit)


def evaluate_video(identifier, frames, evidence, attempts):
    predict = identifier.predictor or identifier._predict
    cfg = identifier.cfg
    for attempt in range(1, attempts + 1):
        prompt = identification_prompt(identifier.degradations, identifier.levels, evidence,
                                       cfg.get("reference_fps", 24.0))
        raw = predict(evidence, prompt)
        try:
            return [identifier.parse(raw)]
        except (ValueError, TypeError) as error:
            replacement = None
            if attempt < attempts:
                replacement = retry_evidence(frames, evidence.source_fps,
                                             cfg.get("max_video_frames", 16), evidence)
            offset = (len(frames) - evidence.source_frame_count) // 2
            logger.warning("Identifier parse failure attempt=%d clip_frames=%d indices=%s "
                           "fps=%g sampled_fps=%g retry=%s reason=%s raw=%r",
                           attempt, len(frames), [offset + i for i in evidence.frame_indices],
                           evidence.source_fps, evidence.sampled_fps, replacement is not None,
                           error, raw)
            if replacement is None:
                raise ValueError("Invalid local Qwen identification after retries") from error
            evidence = replacement

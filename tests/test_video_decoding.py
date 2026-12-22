"""Exercise the actual video8 prediction path, including malformed model output."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from baseline.agents.identifier import Identifier, LEVELS, VIDEO_DEGRADATIONS
from baseline.agents.video_decoding import generation_options


VALID = json.dumps(dict.fromkeys(VIDEO_DEGRADATIONS, "none"))
INVALID = json.dumps({**json.loads(VALID), "low frame rate": "sampled at 2x"})


def predict_clip(count, outputs, seen, **settings):
    def predict(evidence, prompt):
        seen.append((evidence.frame_indices, evidence.sampled_fps))
        return next(outputs)

    cfg = dict(type="qwen_vl_local", schema="video8", max_video_frames=8,
               max_parse_attempts=2, **settings)
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)] * count
    return Identifier(cfg, predictor=predict).evaluate(frames, sample_stride=8, fps=24)


@pytest.mark.parametrize("count", [2, 3, 4, 8])
def test_dense_short_clips(count):
    seen = []
    predict_clip(count, iter([VALID]), seen, dense_short_clips=True)
    assert seen == [(list(range(count)), 24)]


def test_default_and_long_clip_sampling():
    seen = []
    predict_clip(4, iter([VALID]), seen)
    predict_clip(100, iter([VALID]), seen, dense_short_clips=True)
    assert seen == [([0, 3], 8), (list(range(0, 100, 15)), 1.6)]


@pytest.mark.parametrize("dense, expected", [
    (False, [([0, 3], 8), ([0, 1, 2, 3], 24)]),
    (True, [([0, 1, 2, 3], 24), ([0, 1, 2], 24)]),
])
def test_retry_invalid_severity(caplog, dense, expected):
    seen = []
    result = predict_clip(4, iter([INVALID, VALID]), seen,
                          resample_on_failure=True, dense_short_clips=dense)
    assert dict(result[0]) == json.loads(VALID)
    assert seen == expected
    assert "sampled at 2x" in caplog.text and "indices=" in caplog.text


def test_exhaustion_does_not_fabricate_labels():
    seen = []
    with pytest.raises(ValueError, match="after retries") as exc:
        predict_clip(4, iter([INVALID, INVALID]), seen, resample_on_failure=True)
    assert len(seen) == 2
    assert "unknown severity" in str(exc.value.__cause__)


def test_constrained_tokens_follow_training_layout():
    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            ids = [99]
            for index, value in enumerate(json.loads(text).values()):
                ids.extend([100 + index, LEVELS.index(value)])
            return ids

        def decode(self, ids, skip_special_tokens=True):
            return json.dumps({VIDEO_DEGRADATIONS[ids[i] - 100]: LEVELS[ids[i+1]]
                               for i in range(1, len(ids), 2)})

    model = Identifier(dict(type="qwen_vl_local", schema="video8", constrain_severity=True))
    model.processor = SimpleNamespace(tokenizer=Tokenizer())
    options = generation_options(model, 10)
    ids = []
    for pos in range(options["max_new_tokens"]):
        allowed = options["prefix_allowed_tokens_fn"](0, SimpleNamespace(shape=(10 + pos,)))
        ids.append(allowed[(pos // 2) % len(allowed)])
    assert [v for k, v in model.parse(model.processor.tokenizer.decode(ids))] == [
        "low", "medium", "high", "none"] * 2
    model.cfg["max_new_tokens"] = 1
    with pytest.raises(ValueError, match="max_new_tokens"):
        generation_options(model, 10)

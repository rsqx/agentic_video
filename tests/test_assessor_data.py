"""Guard against label mistakes, train/val leakage and incomplete videos."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from baseline.data.assessor import parse_labels, split_rows, decode_video, valid_video, sha256


def test_subjective_mos_normalization_uses_scale_endpoints():
    rows = parse_labels("v/10.mp4,8,25,1\nv/20.mp4,8,25,3\nv/30.mp4,8,25,5\n")
    assert [r["mos"] for r in rows] == [0, 50, 100]
    # Never stretch the observed sample range to 0..100.
    assert parse_labels("v/10.mp4,8,25,2\n")[0]["mos"] == 25


@pytest.mark.parametrize("text", ["", "v/10.mp4,8,25,nan", "v/10.mp4,8,25,0",
    "v/10.mp4,8,0,3", "v/10.mp4,8,25,6", "v/10.mp4,8,25,3\nv/10.mp4,8,25,4"])
def test_reject_ambiguous_annotations(text):
    with pytest.raises(ValueError):
        parse_labels(text)


def test_split_keeps_duplicate_content_together_and_is_order_independent():
    rows = [dict(source_id=str(i), sha256=str(i // 2)) for i in range(20)]
    train, val = split_rows(rows, seed=42)
    assert (train, val) == split_rows(list(reversed(rows)), seed=42)
    assert len(train) == 16 and len(val) == 4
    assert not {r["sha256"] for r in train} & {r["sha256"] for r in val}
    assert not {r["source_id"] for r in train} & {r["source_id"] for r in val}


def test_hash_and_complete_decode(tmp_path):
    path = tmp_path / "1.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (32, 24))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((24, 32, 3), np.uint8))
    writer.release()
    info = dict(size=path.stat().st_size, lfs=dict(sha256=sha256(path)))
    assert valid_video(path, info)
    assert decode_video(path, dict(fps=25, duration=.2))["frame_count"] == 5
    with pytest.raises(ValueError, match="FPS"):
        decode_video(path, dict(fps=30, duration=.2))
    with pytest.raises(ValueError, match="Incomplete"):
        decode_video(path, dict(fps=25, duration=8))
    path.write_bytes(b"broken")
    assert not valid_video(path, info)

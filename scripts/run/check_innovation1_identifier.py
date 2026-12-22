"""Check the actual F segmentation and short-window Identifier on V4 temporal cases."""
import json
from pathlib import Path

import compare_identifier_baselines as b
from baseline.orchestrator.local_restoration.shot_detection import detect_shot_boundaries
from baseline.orchestrator.local_restoration.windows import plan_shots


def main():
    import torch
    if torch.cuda.mem_get_info()[0] < 26 * 2**30:
        raise RuntimeError("Not enough free GPU memory for the Identifier probe")
    b.cv2.setNumThreads(1)
    root = Path(__file__).resolve().parents[2]
    manifest = root / "data/benchmark/identifier-reds-v4/test_temporal_same_geometry.jsonl"
    rows = {row["id"]: row for row, _ in b.temporal_pairs(manifest)}
    cfg = b.load_config(root / "configs/ablations/innovation1/F.yaml")
    loop = b.build_loop(cfg)
    identifier = loop.loop.identifier
    calls = []

    def record(evidence, prompt):
        raw = identifier._predict(evidence, prompt)
        assert evidence.frame_indices == list(range(evidence.source_frame_count))
        calls.append(dict(frames=len(evidence.frame_indices), result=dict(identifier.parse(raw))))
        return raw

    identifier.predictor = record
    try:
        for case, start in [("043-v4-test-00-temporal", 48),
                            ("057-v4-test-00-temporal", 0),
                            ("066-v4-test-01-temporal", 32)]:
            calls.clear()
            row = rows[case]
            frames, fps = b.read_media(Path(row["video"]))
            report = dict(case=case, start=start, calls=calls)
            if case.startswith("043-"):
                options = loop.settings["shot_detection"]
                cuts = detect_shot_boundaries(frames, threshold=options["threshold"],
                                              min_shot_frames=options["min_shot_frames"])
                shots = plan_shots(len(frames), [cut["frame"] for cut in cuts])
                result = loop._segment_clip(frames, fps, shots, loop.settings["adaptive_segmentation"])
                report["predicted"] = [s["start"] for s in result["segments"][1:]]
                report["expected"] = row["expected_degradation_boundaries"]
                report["segmentation_calls"] = len(calls)
            for size in (4, 8):
                identifier.evaluate(frames[start:start+size], fps=fps,
                                    sample_stride=identifier.cfg["sample_stride"])
            print(json.dumps(report), flush=True)
    finally:
        loop.close()


if __name__ == "__main__":
    main()

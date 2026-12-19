import numpy as np
from baseline.data.degradations import synthesize_video


def test_temporal_rain_interval():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/data"))
    import prepare_moavd_reds_dataset as base
    import prepare_moavd_reds_temporal_dataset as temporal
    sys.path.pop(0)
    frames = list(np.random.default_rng(4).integers(0, 256, (100, 48, 72, 3), dtype=np.uint8))
    for recipe in ("legacy", "white-v2", "scene-v2"):
        case = dict(recipe=recipe, operations=["rain"], severities={"rain": "medium"},
                    operation_seeds={"rain": 123})
        rainy, fps, ix, params = base.generate_clip(frames, case)
        case.update(fps=fps, retained_indices=ix, operation_parameters=params,
                    input_shape=list(frames[0].shape), segments=[
                        dict(source_start=0, source_end=37, operations=[]),
                        dict(source_start=37, source_end=100, operations=["rain"])])
        out = temporal.render(frames, case)
        assert np.array_equal(out[:37], frames[:37])
        assert np.array_equal(out[37:], rainy[37:])
        assert not np.array_equal(out[37:], frames[37:])


def test_antialias_suppresses_checkerboard():
    pixels = np.indices((96, 144)).sum(axis=0) % 2
    frame = np.repeat((pixels * 255).astype(np.uint8)[..., None], 3, axis=2)
    for level, factor in zip(("low", "medium", "high"), (2, 4, 6)):
        frames, fps, timing = synthesize_video([frame]*4, 24, ["low resolution"],
                                               level, recipe="white-v2")
        assert frames[0].shape == (96//factor, 144//factor, 3)
        assert np.max(np.abs(frames[0][2:-2, 2:-2].astype(float) - 127.5)) <= 1
        assert fps == 24 and timing["retained_indices"] == list(range(4))

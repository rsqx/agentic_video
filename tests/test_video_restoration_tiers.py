"""CPU-only tests for the two-tier GPU memory scheduling of the video benchmark."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location(
    "video_restoration_benchmark",
    ROOT / "scripts/run/test_all_video_restoration_models.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def test_every_known_model_is_in_exactly_one_tier():
    all_names = MOD.MEMORY_TIERS["light"] | MOD.MEMORY_TIERS["heavy"]
    assert not (MOD.MEMORY_TIERS["light"] & MOD.MEMORY_TIERS["heavy"])
    for name in ("vrt_denoise", "vrt_deblur", "vrt_sr", "rvrt_sr_bi_reds",
                 "fastllve", "gimmvfi_r_arb", "basicvsrpp", "realbasicvsr",
                 "vimpnet", "mirnet", "mapnet", "avernet", "rainmamba_vidss"):
        assert name in all_names


def test_split_tiers_preserves_task_and_model_order():
    tasks = {
        "video_denoising": ["vrt_denoise", "rvrt_denoise_davis"],
        "video_dehazing": ["mapnet", "dehazeformer"],
        "low_light_enhancement": ["mirnet", "fastllve", "rqllie_lolv1"],
    }
    tiers = MOD.split_tiers(tasks)
    assert list(tiers) == ["light", "heavy"]
    assert tiers["light"] == {"video_dehazing": ["mapnet", "dehazeformer"],
                              "low_light_enhancement": ["mirnet", "rqllie_lolv1"]}
    assert tiers["heavy"] == {"video_denoising": ["vrt_denoise", "rvrt_denoise_davis"],
                              "low_light_enhancement": ["fastllve"]}


def test_tier_filter_restricts_output():
    tasks = {"video_denoising": ["vrt_denoise"], "video_dehazing": ["mapnet"]}
    assert list(MOD.split_tiers(tasks, "light")) == ["light"]
    assert list(MOD.split_tiers(tasks, "heavy")) == ["heavy"]
    assert MOD.split_tiers(tasks, "light")["light"] == {"video_dehazing": ["mapnet"]}


def test_tier_thresholds_and_override():
    assert MOD.tier_min_free_mib("light") == MOD.DEFAULT_LIGHT_MIN_FREE_MIB == 12288
    assert MOD.tier_min_free_mib("heavy") == MOD.DEFAULT_HEAVY_MIN_FREE_MIB == 24576
    assert MOD.tier_min_free_mib("light", 9999) == 9999
    assert MOD.tier_min_free_mib("heavy", 9999) == 9999

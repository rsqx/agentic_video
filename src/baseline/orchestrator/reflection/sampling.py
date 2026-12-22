"""Deterministic REDS V4 sampling on the degraded input timeline."""
import random
from collections import Counter, defaultdict


def _segments(row):
    if not row.get("segments"):
        return [{"input_start": 0, "input_end": row["frame_count"], "operations": row["operations"],
                 "severities": row.get("severities") or row["labels"]}]
    end = 0
    for seg in row["segments"]:
        if seg["input_start"] != end or seg["input_end"] <= end:
            raise ValueError(f"non-contiguous input segments: {row['id']}")
        end = seg["input_end"]
    if end != row["frame_count"]:
        raise ValueError(f"incomplete input segments: {row['id']}")
    return row["segments"]


def _window(row, segments, start, length):
    end = start + length
    if start < 0 or length < 2 or end > row["frame_count"]:
        raise ValueError(f"invalid window for {row['id']}")
    hits = [s for s in segments if s["input_start"] < end and s["input_end"] > start]
    operations = sorted({op for s in hits for op in s["operations"]})
    levels = {s["severities"][op] for s in hits for op in s["operations"]}
    severity = max(levels, key=("none", "low", "medium", "high").index, default="none")
    return {"window": [start, end], "operations": operations, "severity": severity,
            "interval": "transition" if len(hits) > 1 else "stable",
            "composition": "compound" if any(len(s["operations"]) > 1 for s in hits)
                           else "single" if operations else "clean"}


def sample_windows(rows, *, start=0, length=None, stratified=False, limit=None, seed=0):
    """Fixed mode preserves manifest order. Stratified mode visits sources in rounds."""
    if stratified and (start or not length or length < 2):
        raise ValueError("stratified sampling requires --length >= 2 and no --start")
    if not stratified:
        return [(r, _window(r, _segments(r), start,
                            r["frame_count"] - start if length is None else length))
                for r in rows[:limit]]
    pools = defaultdict(list)
    for row in rows:
        segments = _segments(row)
        starts = set()
        for seg in segments:
            lo, hi = seg["input_start"], seg["input_end"]
            if hi - lo >= length:
                starts.add((lo + hi - length) // 2)
            if lo and length <= row["frame_count"]:
                starts.add(max(0, min(lo - length // 2, row["frame_count"] - length)))
        for offset in sorted(starts):
            info = _window(row, segments, offset, length)
            if info["operations"]:
                pools[str(row.get("source_group") or row["source_id"])].append((row, info))
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    counts = Counter()
    selected = []

    def stratum(item):
        info = item[1]
        return info["interval"], info["composition"], info["severity"]

    while pools:
        sources = sorted(pools)
        rng.shuffle(sources)
        for source in sources:
            pool = pools[source]
            index = min(range(len(pool)), key=lambda i: counts[stratum(pool[i])])
            item = pool.pop(index)
            counts[stratum(item)] += 1
            selected.append(item)
            if len(selected) == limit:
                return selected
            if not pool:
                del pools[source]
    return selected


def distribution(samples):
    return {"windows": len(samples),
            "sources": dict(Counter(str(r.get("source_group") or r["source_id"]) for r, _ in samples)),
            "operations": dict(Counter("+".join(s["operations"]) for _, s in samples)),
            **{key: dict(Counter(s[key] for _, s in samples))
               for key in ("interval", "composition", "severity")}}

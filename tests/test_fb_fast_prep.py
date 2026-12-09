"""scripts/football/fb_fast_prep.py: stage graph, source cache read/write, plate parity with build_football_task (CPU)."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts" / "football", ROOT / "scripts", ROOT):
    sys.path.insert(0, str(p))
import fb_fast_prep as fp  # noqa: E402


def _tmpdir():
    base = os.environ.get("TMPDIR", "/data/backups/rganapa/Sebastian/.tmp")
    Path(base).mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(dir=base)


def test_graph_is_a_dag_and_topo_order_respects_deps():
    order = fp.topo_order()
    assert sorted(order) == sorted(fp.GRAPH)
    pos = {n: i for i, n in enumerate(order)}
    for n, (deps, *_rest) in fp.GRAPH.items():
        for d in deps:
            assert pos[d] < pos[n], (d, n)


def test_cycle_is_rejected():
    g = {"a": (("b",), "cpu", False, False), "b": (("a",), "cpu", False, False)}
    try:
        fp.topo_order(g)
    except ValueError:
        return
    raise AssertionError("cycle not detected")


def test_schedule_change_reruns_only_bundle_onwards():
    assert fp.downstream(["schedule"]) == ["bundle", "plate_fill", "render", "post"]


def test_species_swap_reruns_footprint_keys_but_never_cached_or_models():
    d = fp.downstream(["species"])
    assert d == ["footprint", "keys", "assets", "bundle", "plate_fill", "render", "post"]
    assert not set(d) & (set(fp.CACHED) | set(fp.MODELS))


def test_plate_concurrent_with_keys():
    """keys must not wait for the full plate (only the key frames) - that is the parallelism the prep exploits."""
    def ancestors(n):
        out, todo = set(), list(fp.GRAPH[n][0])
        while todo:
            x = todo.pop()
            if x not in out:
                out.add(x)
                todo += list(fp.GRAPH[x][0])
        return out
    assert "plate_rest" not in ancestors("keys")
    assert "keys" not in ancestors("plate_rest")
    assert "qwen_load" not in ancestors("sam2_track") and "sam2_load" not in ancestors("qwen_load")


def test_source_cache_roundtrip_and_key_checks():
    d = Path(_tmpdir())
    arrays = {"source": np.random.default_rng(0).integers(0, 255, (3, 8, 10, 3), dtype=np.uint8),
              "runner": np.zeros((3, 8, 10), bool), "base_r3": np.ones((3, 8, 10), bool)}
    path = fp.save_source_cache(d / "source_cache.npz", arrays, {"key": "abc", "shot": "x"})
    got, meta = fp.load_source_cache(path, expect_key="abc")
    assert meta["key"] == "abc" and meta["version"] == fp.CACHE_VERSION
    for k, v in arrays.items():
        assert got[k].dtype == v.dtype and np.array_equal(got[k], v)
    try:
        fp.load_source_cache(path, expect_key="other")
    except ValueError:
        pass
    else:
        raise AssertionError("key mismatch not detected")
    assert not list(d.glob(".source_cache*"))  # atomic write left no temp file


def test_cache_key_depends_on_inputs():
    d = Path(_tmpdir())
    v, p = d / "v.bin", d / "p.json"
    v.write_bytes(b"video")
    p.write_text("[]")
    k1 = fp.cache_key(v, p, {"radius": 12})
    assert k1 == fp.cache_key(v, p, {"radius": 12})
    assert k1 != fp.cache_key(v, p, {"radius": 11})
    p.write_text("[1]")
    assert k1 != fp.cache_key(v, p, {"radius": 12})


def test_shift_slots():
    assert fp._shift_slots([1, 2, 3, 4], 1) == [1, 1, 2, 3]
    assert fp._shift_slots([1, 2, 3], 0) == [1, 2, 3]


def _synthetic_pan(n=6, h=96, w=128):
    rng = np.random.default_rng(1)
    world = (rng.random((h, w + 4 * n, 3)) * 255).astype(np.uint8)
    import cv2
    world = cv2.GaussianBlur(world, (0, 0), 1.2)
    frames = np.stack([world[:, 3 * t:3 * t + w] for t in range(n)])
    runner = np.zeros((n, h, w), bool)
    for t in range(n):
        runner[t, 30:60, 40 + 4 * t:60 + 4 * t] = True
    return frames, runner, np.zeros_like(runner)


def test_plate_parallel_matches_build_football_task():
    try:
        import cv2  # noqa: F401
        import build_football_task as bft
    except ImportError:
        return
    frames, runner, other = _synthetic_pan()
    ref, ref_holes, _ = bft.local_plates(frames, runner | other, 10, radius=3, min_inliers=10)
    ref_clean = bft.carrier_only_plate(frames, ref, runner)
    excl, fe = fp._feat_excl(runner | other, 10)
    fp._G.update(frames=frames, excl=excl, feat_excl=fe, runner=runner)
    fp._G["feats"] = [fp._sift_one(t)[1:] for t in range(len(frames))]
    try:
        for t in range(len(frames)):
            _, plate, hole, clean, _ = fp._plate_one(t, radius=3, min_inliers=10)
            assert np.abs(plate.astype(int) - ref[t].astype(int)).max() <= 1
            assert np.array_equal(hole, ref_holes[t])
            assert np.abs(clean.astype(int) - ref_clean[t].astype(int)).max() <= 1
    finally:
        fp._G.clear()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

#!/usr/bin/env python3
"""Phase 4: fast football upstream prep + interactive re-morph (does not change fb_pipeline / fb_render defaults).

The sequential recipe (fb_assets -> fb_keyframes genset/select -> fb_render bundle -> fb_plate_fill -> fb_render worker
-> fb_post) runs every stage as its own process, one after another. This file reproduces the SAME artifacts with a
stage graph (GRAPH) that runs independent stages concurrently:

  GPU a : SAM 2 load + track ........................ then the persistent Wan2.1-VACE lx2v4 engine (load + compile)
  GPU b : Qwen-Image-Edit + Lightning load (from t=0) -> the 5 keyframe edits as soon as their 5 plate frames exist
  CPU   : per-frame SIFT once (not once per frame PAIR), plate median per frame on a process pool (key frames first),
          footprint / regions, bundle (morph_envelope) + plate fill, fb_post

and caches every species- and schedule-independent array in ``source_cache.npz`` (source frames, SAM 2 runner/other
masks, per-frame plates + holes, carrier-only clean plate, base regions r1/r2/r3, plate stats). A re-morph starts from
that cache with warm models: a schedule change re-runs bundle -> plate fill -> render -> post; a species swap also
re-runs footprint -> 5 Qwen Lightning keys (see ``downstream``).

  source scripts/env_gpu.sh 1
  # timed sequential reference (original scripts, one process per stage, timing hooks only):
  $RT football/fb_fast_prep.py stage --renders R --register cal_p4:cal_hl1_81w -- football/fb_assets.py ...
  # fast cold start (+ first render) and interactive session:
  $RT football/fb_fast_prep.py prep --renders R --shot cal_p4 --base cal_hl1_81w --gpus 1,2 [--render]
  $RT football/fb_fast_prep.py remorph --renders R --shot cal_p4 --gpus 1,2 --requests early,late,lion
  $RT football/fb_fast_prep.py compare --a R/cal_seq --b R/cal_p4
"""
import argparse
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (HERE, SCRIPTS, SCRIPTS.parent, SCRIPTS / "speed"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CAND = Path("/data/backups/rganapa/Sebastian/morph_runs/football/candidates")
HF_QWEN = "/data/backups/rganapa/Sebastian/.cache/hf_new"
CACHE_VERSION = 1

# ------------------------------------------------------------------------------------------------------------------
# stage graph: name -> (dependencies, resource, depends-on-species, depends-on-schedule)
GRAPH = {
    "frames": ((), "cpu", False, False),
    "sam2_load": ((), "gpu_a", False, False),
    "sam2_track": (("frames", "sam2_load"), "gpu_a", False, False),
    "sift": (("sam2_track",), "cpu_pool", False, False),
    "plate_keys": (("sift",), "cpu_pool", False, False),
    "plate_rest": (("sift",), "cpu_pool", False, False),
    "base_regions": (("sam2_track",), "cpu", False, False),
    "source_cache": (("plate_keys", "plate_rest", "base_regions"), "cpu", False, False),
    "qwen_load": ((), "gpu_b", False, False),
    "footprint": (("base_regions",), "cpu", True, False),
    "keys": (("qwen_load", "plate_keys", "footprint"), "gpu_b", True, False),
    "assets": (("source_cache", "footprint"), "cpu", True, False),
    "bundle": (("assets", "keys"), "cpu", True, True),
    "plate_fill": (("bundle",), "cpu", True, True),
    "wan_load": ((), "gpu_a", False, False),
    "render": (("plate_fill", "wan_load"), "gpu_a", True, True),
    "post": (("render",), "cpu", True, True),
}
CACHED = ("frames", "sam2_track", "sift", "plate_keys", "plate_rest", "base_regions")  # -> source_cache.npz
MODELS = ("sam2_load", "qwen_load", "wan_load")  # resident in persistent workers


def topo_order(graph=GRAPH):
    order, seen = [], set()

    def visit(n, stack=()):
        if n in stack:
            raise ValueError(f"cycle at {n}")
        if n in seen:
            return
        for d in graph[n][0]:
            visit(d, stack + (n,))
        seen.add(n)
        order.append(n)
    for n in graph:
        visit(n)
    return order


def downstream(changed, graph=GRAPH):
    """Stages to re-run for a re-morph: 'species' / 'schedule' (or stage names) and everything depending on them,
    never a cached stage or a resident model."""
    flag = {"species": 2, "schedule": 3}
    dirty = {n for n, v in graph.items() for c in changed if (c in flag and v[flag[c]]) or c == n}
    changed_any = True
    while changed_any:
        changed_any = False
        for n, v in graph.items():
            if n not in dirty and any(d in dirty for d in v[0]):
                dirty.add(n)
                changed_any = True
    dirty -= set(CACHED) | set(MODELS)
    return [n for n in topo_order(graph) if n in dirty]


# ------------------------------------------------------------------------------------------------------------------
# source cache
def file_sha(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(n):
            h.update(chunk)
    return h.hexdigest()[:16]


def cache_key(video, prompts, params):
    return hashlib.sha256(json.dumps({"v": CACHE_VERSION, "video": file_sha(video), "prompts": file_sha(prompts),
                                      "params": params}, sort_keys=True).encode()).hexdigest()[:16]


def save_source_cache(path, arrays, meta):
    """Uncompressed npz (fast to reload) + a JSON meta entry (cache key, version, timings)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez(f, __meta__=np.array(json.dumps({**meta, "version": CACHE_VERSION})), **arrays)
    os.replace(tmp, path)
    return path


def load_source_cache(path, expect_key=None):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["__meta__"].item())
        if meta.get("version") != CACHE_VERSION:
            raise ValueError(f"source cache version {meta.get('version')} != {CACHE_VERSION}")
        if expect_key is not None and meta.get("key") != expect_key:
            raise ValueError("source cache key mismatch (video / prompts / params changed)")
        arrays = {k: z[k] for k in z.files if k != "__meta__"}
    return arrays, meta


# ------------------------------------------------------------------------------------------------------------------
# sandbox: point every fb_* module at a private renders dir and register shot aliases (nothing under football/renders)
EXTRA_ANIMALS = {  # runtime-only additions (fb_assets.ANIMALS box, fb_shots.ANIMAL_TEXT); not written to those files
    "grey wolf": ((0.62, 1.30, 0.0), ("a photorealistic grey wolf with a thick grey and tan coat, pointed ears and a "
                                       "bushy tail", "wolf", "grey")),
}


def sandbox(renders, registers=()):
    """registers: 'name:base[:animal]'. Patches RENDERS in fb_shots and in every already-imported fb_* module."""
    import fb_shots
    import fb_assets
    for animal, (box, text) in EXTRA_ANIMALS.items():
        fb_assets.ANIMALS.setdefault(animal, box)
        fb_shots.ANIMAL_TEXT.setdefault(animal, text)
    renders = Path(renders)
    fb_shots.RENDERS = renders
    for name, mod in list(sys.modules.items()):
        if name.startswith("fb_") and hasattr(mod, "RENDERS"):
            mod.RENDERS = renders
    for r in registers:
        name, base, *animal = r.split(":")
        fb_shots.SHOTS[name] = dict(fb_shots.SHOTS[base], **({"animal": animal[0]} if animal else {}))
    return renders


# ------------------------------------------------------------------------------------------------------------------
# timing hooks for the sequential reference
_TIMES = None


def _emit(rec):
    if _TIMES:
        with open(_TIMES, "a") as f:
            f.write(json.dumps(rec) + "\n")


def timed(label, fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        t0 = time.monotonic()
        try:
            return fn(*a, **k)
        finally:
            _emit({"label": label, "sec": round(time.monotonic() - t0, 3), "pid": os.getpid()})
    return wrap


def hook(obj, attr, label):
    setattr(obj, attr, timed(label, getattr(obj, attr)))


def install_hooks(script):
    np.savez_compressed = timed("npz_write", np.savez_compressed)
    if script == "fb_assets":
        import build_football_task as bft
        from morph.stage1 import segmentation as seg
        hook(seg.SAM2VideoSegmenter, "__init__", "sam2_load")
        hook(seg.SAM2VideoSegmenter, "segment", "sam2_track")
        hook(bft, "read_frames", "frames")
        hook(bft, "local_plates", "plate_median")
        hook(bft, "carrier_only_plate", "carrier_plate")
        import subprocess
        hook(subprocess, "run", "ffmpeg_preview")
        import fb_assets
        hook(fb_assets, "footprint", "footprint")
    elif script == "fb_keyframes":
        import fb_keyframes as fk
        hook(fk, "lightning_pipeline", "qwen_load")
        hook(fk, "run_edit_fast", "qwen_edit")
        hook(fk, "load", "keys_load_assets")
    elif script == "fb_render":
        import morph_envelope
        hook(morph_envelope, "build_bundle", "envelope_compute")
        import fb_render
        hook(fb_render, "reversed_inputs", "reversed_inputs")
        hook(fb_render, "flip_bundle", "flip_bundle")
        try:
            import engine
            import anchored
            hook(engine.Engine, "__init__", "wan_load")
            hook(anchored.AnchoredRenderer, "render", "wan_render")
        except ImportError:
            pass
    elif script == "fb_plate_fill":
        import fb_plate_fill
        hook(fb_plate_fill, "fill", "plate_fill_compute")
    elif script == "fb_post":
        import fb_post
        hook(fb_post, "write", "post_write_mp4")


def cmd_stage(a, rest):
    """Run one original football script (its main()) in this process with timing hooks, inside the sandbox."""
    global _TIMES
    _TIMES = a.times
    t0 = time.monotonic()
    script = Path(rest[0]).stem
    import importlib
    mod = importlib.import_module(script)
    _emit({"label": "import", "sec": round(time.monotonic() - t0, 3), "script": script})
    sandbox(a.renders, a.register)
    install_hooks(script)
    sys.argv = [rest[0], *rest[1:]]
    try:
        rc = mod.main()
    finally:
        _emit({"label": "stage_total_in_process", "sec": round(time.monotonic() - t0, 3), "script": script})
    return rc or 0


# ------------------------------------------------------------------------------------------------------------------
# timeline
class Timeline:
    def __init__(self):
        self.t0 = time.monotonic()
        self.events = []

    def add(self, stage, start, end, where="cpu", **kw):
        self.events.append(dict(stage=stage, start=round(start - self.t0, 3), end=round(end - self.t0, 3),
                                sec=round(end - start, 3), where=where, **kw))

    def span(self, stage, where="cpu", **kw):
        tl = self

        class _S:
            def __enter__(s):
                s.a = time.monotonic()
                return s

            def __exit__(s, *exc):
                tl.add(stage, s.a, time.monotonic(), where, **kw)
        return _S()

    def now(self):
        return round(time.monotonic() - self.t0, 3)


# ------------------------------------------------------------------------------------------------------------------
# clean plate: build_football_task.local_plates, identical per-frame math, but SIFT runs ONCE per frame (the original
# re-detects both frames for every one of the ~1900 neighbour pairs) and frames run on a fork process pool.
_G = {}


def _feat_excl(players, bug_rows, dilate_px=12):
    import cv2
    h = players.shape[1]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
    excl = np.stack([cv2.dilate(m.astype(np.uint8), k).astype(bool) for m in players])
    fe = excl.copy()
    if bug_rows:
        fe[:, h - bug_rows:] = True
    return excl, fe


def _sift_one(t):
    import cv2
    cv2.setNumThreads(1)
    kp, des = cv2.SIFT_create(4000).detectAndCompute(cv2.cvtColor(_G["frames"][t], cv2.COLOR_RGB2GRAY),
                                                     (~_G["feat_excl"][t]).astype(np.uint8) * 255)
    pts = np.float32([k.pt for k in kp]).reshape(-1, 2)
    return t, pts, des


def _pair_h(fa, fb):
    import cv2
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None, 0
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        return None, len(good)
    a = ka[[m.queryIdx for m in good]]
    b = kb[[m.trainIdx for m in good]]
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    return H, int(inl.sum()) if inl is not None else 0


def _plate_one(t, radius=12, min_inliers=40):
    """One frame of build_football_task.local_plates + carrier_only_plate (same code path per frame)."""
    import cv2
    cv2.setNumThreads(1)
    frames, excl, feats = _G["frames"], _G["excl"], _G["feats"]
    n, h, w, _ = frames.shape
    stack, valid, used = [], [], 0
    for d in range(1, radius + 1):
        for s in (t - d, t + d):
            if not 0 <= s < n:
                continue
            H, inl = _pair_h(feats[s], feats[t])
            if H is None or inl < min_inliers:
                continue
            stack.append(cv2.warpPerspective(frames[s], H, (w, h), flags=cv2.INTER_LINEAR))
            valid.append(cv2.warpPerspective((~excl[s]).astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST,
                                             borderValue=0).astype(bool))
            used += 1
    need = excl[t]
    plate = frames[t].copy()
    if stack:
        S = np.stack(stack).astype(np.float32)
        V = np.stack(valid)
        S[~V] = np.nan
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(S[:, need], axis=0)
        got = ~np.isnan(med).any(-1)
        fill = np.zeros((h, w), bool)
        fill[need] = got
        plate[fill] = np.clip(np.rint(med[got]), 0, 255).astype(np.uint8)
        hole = need & ~fill
    else:
        hole = need
    if hole.any():
        plate = cv2.inpaint(plate, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    import build_football_task as bft
    clean = bft.carrier_only_plate(frames[t:t + 1], plate[None], _G["runner"][t:t + 1])[0]
    return t, plate, hole, clean, {"t": t, "neighbours": used, "hole_px": int(hole.sum())}


def _pool_child(fn, tasks, conn):
    try:
        for t in tasks:
            conn.send(fn(t))
        conn.send(("__done__",))
    except Exception:
        import traceback
        conn.send(("__error__", traceback.format_exc()[-1500:]))
    finally:
        conn.close()


def fork_map(fn, tasks, workers):
    """Unordered map over a fork pool built from Process + Pipe only (no SemLock: /dev/shm may be full).
    Task i goes to worker i % workers in list order, so tasks listed first finish first."""
    import multiprocessing as mp
    from multiprocessing.connection import wait
    ctx = mp.get_context("fork")
    workers = max(1, min(workers, len(tasks)))
    procs, conns = [], []
    for w in range(workers):
        r, c = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_pool_child, args=(fn, tasks[w::workers], c), daemon=True)
        p.start()
        c.close()
        procs.append(p)
        conns.append(r)
    live = list(conns)
    try:
        while live:
            for r in wait(live):
                try:
                    msg = r.recv()
                except EOFError:
                    live.remove(r)
                    continue
                if isinstance(msg, tuple) and msg and msg[0] == "__done__":
                    live.remove(r)
                elif isinstance(msg, tuple) and msg and msg[0] == "__error__":
                    raise RuntimeError(msg[1])
                else:
                    yield msg
    finally:
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def plates_parallel(frames, runner, other, bug_rows=40, workers=48, first=(), on_first=None, tl=None):
    """-> plates, holes, clean, stats. ``first`` frames are finished first and handed to on_first(dict t->clean)."""
    players = runner | other
    excl, fe = _feat_excl(players, bug_rows)
    _G.update(frames=frames, excl=excl, feat_excl=fe, runner=runner)
    n = len(frames)
    a = time.monotonic()
    feats = [None] * n
    for t, pts, des in fork_map(_sift_one, list(range(n)), workers):
        feats[t] = (pts, des)
    if tl:
        tl.add("sift", a, time.monotonic(), "cpu_pool", workers=workers)
    _G["feats"] = feats
    plates, holes, clean = np.zeros_like(frames), np.zeros(runner.shape, bool), np.zeros_like(frames)
    stats = [None] * n
    first = [f for f in first if 0 <= f < n]
    order = first + [t for t in range(n) if t not in first]
    a = time.monotonic()
    pending = set(first)
    for t, p, hl, c, st in fork_map(_plate_one, order, workers):
        plates[t], holes[t], clean[t], stats[t] = p, hl, c, st
        if t in pending:
            pending.discard(t)
            if not pending and first:
                if tl:
                    tl.add("plate_keys", a, time.monotonic(), "cpu_pool", frames=first)
                if on_first:
                    on_first({f: clean[f] for f in first})
    if tl:
        tl.add("plate_all", a, time.monotonic(), "cpu_pool", workers=workers)
    _G.clear()
    return plates, holes, clean, stats


def base_regions(runner, other, bug_rows=40, r2_dilate=40):
    """build_football_task.main's regions (species-independent)."""
    import cv2
    import build_football_task as bft
    n, h, w = runner.shape
    r3 = np.zeros((n, h, w), bool)
    if bug_rows:
        r3[:, h - bug_rows:] = True
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2_dilate + 1,) * 2)
    r2 = np.stack([bft.snap_blocks(cv2.dilate(m.astype(np.uint8), k).astype(bool)) for m in runner]) & ~r3 & ~other
    return {"r1": runner, "r2": r2, "wide": r2.copy(), "shadow": np.zeros_like(runner), "r3": r3}


def species_regions(base, other, animal, pad=24):
    """fb_assets step 2 (no --shadow): mascot footprint + r2/wide widened over it."""
    import cv2
    import fb_assets
    from build_football_task import snap_blocks
    runner, r3 = base["r1"].astype(bool), base["r3"].astype(bool)
    fp = fb_assets.footprint(runner, animal)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
    grow = np.stack([cv2.dilate(m.astype(np.uint8), k).astype(bool) for m in fp])
    r2 = np.stack([snap_blocks(m) for m in (base["r2"].astype(bool) | grow)]) & ~r3 & ~other
    return {**base, "r2": r2, "wide": r2.copy(), "animal_alpha": fp.astype(np.float32)}


# ------------------------------------------------------------------------------------------------------------------
# keyframes: fb_keyframes.cmd_gen split into CPU prep (here) and the Qwen edit (GPU worker)
def key_requests(shot, src, plate_at, r1, r2, fp, seed):
    import cv2
    import build_keyframes_qwen as bkq
    import fb_keyframes as fk
    from fb_shots import KEEP, SHOTS, key_prompt
    s = SHOTS[shot]
    reqs = []
    for k, base_name, st in fk.RECIPE:
        f = fk.frame_of(s, k, len(src))
        mix, pad = (fk.MIX_RT, fk.TOP_PAD_RT) if s.get("twoway") else (fk.MIX, fk.TOP_PAD)
        m = bkq.subject_mask(1, r1[f], fp[f], r2[f], mix[k], pad[k])
        text = key_prompt(shot, k) + KEEP
        mirror = k in s["mirror"]
        if mirror:
            text = text.replace("to the left", "to the right").replace("head on the left", "head on the right")
        base = src[f] if base_name == "source" else plate_at[f]
        mk = np.where(m, 255, 0).astype(np.uint8)
        if mirror:
            base, mk = np.ascontiguousarray(base[:, ::-1]), np.ascontiguousarray(mk[:, ::-1])
        tag = f"{base_name}_p_s{seed}" + ("" if st == 1.0 else f"_st{st}")
        reqs.append(dict(k=k, f=f, tag=tag, base=base, mask=mk, text=text, seed=seed, strength=st, mirror=mirror,
                         soft=cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[..., None]))
    return reqs


def finish_keys(shot_dir, reqs, raws, src, plate_at, r2):
    import build_keyframes_qwen as bkq
    import fb_keyframes as fk
    from fb_shots import SHOTS
    from PIL import Image
    out = Path(shot_dir) / "keyframes"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(src[fk.frame_of(SHOTS[Path(shot_dir).name], 5, len(src))]).save(out / "k5.png")  # select's k5
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    for q in reqs:
        raw = raws[q["k"]][:, ::-1] if q["mirror"] else raws[q["k"]]
        f = q["f"]
        blend = np.rint(raw * q["soft"] + plate_at[f] * (1 - q["soft"])).astype(np.uint8)
        comp = bkq.composite(blend, src[f], r2[f])
        Image.fromarray(comp).save(out / "candidates" / f"k{q['k']}_{q['tag']}.png")
        Image.fromarray(comp).save(out / f"k{q['k']}.png")  # = select --pick of this seed


# ------------------------------------------------------------------------------------------------------------------
# persistent GPU workers (spawned; CUDA_VISIBLE_DEVICES set before torch is imported)
def gpu_env(gpu):
    root = Path(os.environ.get("WORK_ROOT", "/data/backups/rganapa/Sebastian")) / ".cache" / f"gpu_{gpu}"
    env = {"CUDA_VISIBLE_DEVICES": str(gpu), "GPU_ID": str(gpu), "TMPDIR": str(root / "tmp"),
           "CUDA_CACHE_PATH": str(root / "cuda"), "TRITON_CACHE_DIR": str(root / "triton"),
           "TORCHINDUCTOR_COMPILE_THREADS": "1"}
    for v in ("TMPDIR", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR"):
        Path(env[v]).mkdir(parents=True, exist_ok=True)
    return env


def _worker(kind, gpu, cfg, conn):
    os.environ.update(gpu_env(gpu))
    sys.stdout = sys.stderr = open(cfg["log"], "a", buffering=1)
    t0 = time.monotonic()
    try:
        state = _LOADERS[kind](cfg)
        conn.send(("ready", kind, {"load_sec": round(time.monotonic() - t0, 2), "t_ready": time.time()}))
        while True:
            op, payload = conn.recv()
            if op == "stop":
                break
            a = time.monotonic()
            res = _RUNNERS[kind](state, op, payload)
            conn.send(("done", kind, {"op": op, "sec": round(time.monotonic() - a, 2), "result": res}))
    except Exception:
        import traceback
        traceback.print_exc()
        conn.send(("error", kind, traceback.format_exc()[-1500:]))


def _load_sam2(cfg):
    from morph.stage1 import SAM2VideoSegmenter
    return SAM2VideoSegmenter("facebook/sam2.1-hiera-large")


def _run_sam2(seg, op, payload):
    from morph.stage1 import load_prompts
    m = seg.segment(payload["frames"], load_prompts(payload["prompts"]), exclusive_parts=False)
    others = [v for k, v in m.items() if k != "runner"]
    return {"runner": m["runner"], "other": np.any(others, 0) if others else np.zeros_like(m["runner"])}


def _load_qwen(cfg):
    os.environ["HF_HOME"] = HF_QWEN
    import fb_keyframes as fk
    pipe, snap = fk.lightning_pipeline()
    return pipe


def _run_qwen(pipe, op, payload):
    from PIL import Image
    import fb_keyframes as fk
    out, secs = {}, {}
    for q in payload:
        a = time.monotonic()
        out[q["k"]] = fk.run_edit_fast(pipe, Image.fromarray(q["base"]), Image.fromarray(q["mask"]), q["text"],
                                      q["seed"], 8, q["strength"])
        secs[q["k"]] = round(time.monotonic() - a, 2)
    return {"raws": out, "per_key_sec": secs}


def _load_wan(cfg):
    sandbox(cfg["renders"], cfg.get("register", ()))
    import anchored
    import engine as eng
    e = eng.Engine(cfg["engine_cache"], compile=True, lora=anchored.LORA)
    return {"r": anchored.AnchoredRenderer(e), "e": e}


def prewarm_prompts(e, texts):
    """Encode every uncached prompt with ONE T5 trip to the GPU (AnchoredRenderer.prompt moves T5 GPU<->CPU per
    uncached prompt); the renderer then hits the in-memory cache. Same embeddings (same encode_prompt call)."""
    import engine as eng
    t0 = time.monotonic()
    todo = [t for t in dict.fromkeys(texts) if eng.prompt_key(t, e.model, e.revision) not in e._prompts
            and not e._disk("prompt", eng.prompt_key(t, e.model, e.revision)).exists()]
    if todo:
        with e.torch.no_grad():
            e.pipe.text_encoder.to(e.device)
            try:
                for t in todo:
                    e.prompt_embeds(t)
            finally:
                e.pipe.text_encoder.to("cpu")
                e.torch.cuda.empty_cache()
    return round(time.monotonic() - t0, 2)


def _run_wan(state, op, job):
    from dataclasses import replace
    import anchored
    import engine as eng
    import fb_render
    from fb_shots import SHOTS
    if op == "prewarm":  # encode the shot's (new species) prompts while Qwen makes the keys
        from fb_shots import video_prompts
        return {"t5_sec": prewarm_prompts(state["e"], list(video_prompts(job["shot"])))}
    if op == "register":
        sandbox(job["renders"], job["register"])
        return {"shots": sorted(k for k in SHOTS if k.startswith(job["register"][0].split(":")[0][:6]))}
    knobs, _ = anchored.PRESETS[job["preset"]]
    opts = replace(eng.RenderOptions(), **knobs)
    args = anchored.parse_anchored(fb_render.shot_argv(job["shot"], job["bundle"], job["seed"], opts.steps,
                                                       job.get("cs", 0.85), job.get("weights"),
                                                       tuple(job.get("size", (832, 480)))))
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    c0 = dict(state["e"].counters)
    t0 = time.monotonic()
    t5 = prewarm_prompts(state["e"], [args.prompt_h, args.prompt_m, args.prompt_a, args.negative_prompt or ""])
    _, st = state["r"].render(args, opts, None, out / "out.mp4")
    st["t5_prewarm_sec"] = t5
    st.update(job=job, wall=round(time.monotonic() - t0, 1),
              cache_delta={k: state["e"].counters[k] - c0.get(k, 0) for k in state["e"].counters})
    (out / "log.json").write_text(json.dumps(st, indent=1, default=str))
    return {k: st.get(k) for k in ("render_sec", "prep_sec", "denoise_sec", "decode_sec", "wall", "cache_delta",
                                   "t5_prewarm_sec")}


_LOADERS = {"sam2": _load_sam2, "qwen": _load_qwen, "wan": _load_wan}
_RUNNERS = {"sam2": _run_sam2, "qwen": _run_qwen, "wan": _run_wan}


class Workers:
    """Spawned persistent GPU workers, one duplex Pipe each (no multiprocessing.Queue: /dev/shm may be full)."""
    def __init__(self, logdir):
        import multiprocessing as mp
        self.ctx = mp.get_context("spawn")
        self.w = {}
        self.logdir = Path(logdir)

    def start(self, kind, gpu, **cfg):
        here, there = self.ctx.Pipe()
        cfg["log"] = str(self.logdir / f"worker_{kind}_g{gpu}.log")
        p = self.ctx.Process(target=_worker, args=(kind, gpu, cfg, there), daemon=True)
        p.start()
        there.close()
        self.w[kind] = (p, here, time.monotonic())

    def send(self, kind, op, payload=None):
        self.w[kind][1].send((op, payload))

    def wait(self, kind):
        """Next message from ``kind`` ('ready' after the model load, then one 'done' per request)."""
        try:
            m = self.w[kind][1].recv()
        except EOFError:
            raise RuntimeError(f"worker {kind} died (see its log)")
        if m[0] == "error":
            raise RuntimeError(f"worker {m[1]} failed:\n{m[2]}")
        return m

    def stop(self, kind):
        p, conn, _ = self.w.pop(kind)
        try:
            conn.send(("stop", None))
        except (BrokenPipeError, OSError):
            pass
        p.join(timeout=120)
        if p.is_alive():
            p.terminate()


# ------------------------------------------------------------------------------------------------------------------
# schedules (role time = one-way animal -> human order; cal is a reverse shot, fb_render flips it back)
def _shift_slots(w, k):
    return ([w[0]] * k + w[:-k]) if k > 0 else w


def schedules():
    from fb_shots import J3_PRESETS
    return {  # forward-time label: when the bear finishes forming in the clip
        "c4": dict(timing="28,66", pf=(28, 62), j3=J3_PRESETS["late"]),            # locked recipe (bear by ~f52)
        "early": dict(timing="34,70", pf=(34, 66), j3=_shift_slots(J3_PRESETS["late"], 1)),  # morph ~6 f earlier
        "late": dict(timing="18,60", pf=(18, 52), j3=J3_PRESETS["slow"]),           # bear forms ~10 f later
    }


def build_bundle(shot, name, sched, tl=None):
    """fb_render bundle -> fb_plate_fill (same functions), npz writes uncompressed (np.savez) for speed."""
    import fb_render
    import fb_plate_fill
    from fb_shots import RENDERS, SHOTS
    orig = np.savez_compressed
    np.savez_compressed = np.savez
    try:
        a = time.monotonic()
        fb_render.cmd_bundle(argparse.Namespace(shot=shot, name=f"{name}pre", timing=sched["timing"], key_frames=None,
                                                key_erode="7,7,0,0", footprint_only=False, key_top=None))
        b = time.monotonic()
        argv = sys.argv
        sys.argv = ["fb_plate_fill.py", "--shot", shot, "--src", f"{name}pre", "--dst", name,
                    "--t0", str(sched["pf"][0]), "--t1", str(sched["pf"][1])]
        try:
            fb_plate_fill.main()
        finally:
            sys.argv = argv
        w = sched["j3"]
        (RENDERS / shot / "bundles" / name / "j3_oneway.json").write_text(
            json.dumps({"weights": w[::-1] if SHOTS[shot].get("reverse") else w}))
        c = time.monotonic()
    finally:
        np.savez_compressed = orig
    if tl:
        tl.add("bundle", a, b, "cpu", name=name)
        tl.add("plate_fill", b, c, "cpu", name=name)
    return RENDERS / shot / "bundles" / name


def build_bundle_mem(shot, name, sched, task=None, regions=None, tl=None):
    """In-memory equivalent of fb_render bundle (reverse one-way 81 f) -> fb_plate_fill -> j3: the same
    morph_envelope.build_bundle / fb_plate_fill.fill calls on the same arrays, minus the disk round trips
    (rev_task / rev_regions / pre-bundle / flip / copytree). Writes only <name>/bundle.npz + regions.npz (+ json)."""
    import cv2
    import morph_envelope as me
    import fb_plate_fill
    from build_beach_bundle import PROMPTS
    from fb_shots import RENDERS, SHOTS
    a = time.monotonic()
    s = SHOTS[shot]
    if not (s.get("oneway81") and s.get("reverse")):
        raise ValueError("build_bundle_mem covers reverse one-way 81 f shots; use build_bundle")
    d = RENDERS / shot
    if task is None:
        with np.load(d / "assets/task.npz") as t:
            task = {k: t[k] for k in ("source", "clean_plate", "runner")}
    if regions is None:
        with np.load(d / "assets/regions.npz") as r:
            regions = {k: r[k] for k in r.files}
    n = len(task["source"])
    rev = lambda v: v[::-1].copy() if v.ndim >= 3 and len(v) == n else v  # noqa: E731 (fb_render.reversed_inputs)
    rtask = {k: rev(task[k]) for k in ("source", "clean_plate")}
    rreg = {k: rev(v) for k, v in regions.items()}
    kpx = 15  # fb_render.lion_env_mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kpx + 1,) * 2)
    lion = (rreg["animal_alpha"] > 0.5) | np.stack([cv2.dilate(x.astype(np.uint8), k).astype(bool)
                                                    for x in rreg["r1"].astype(bool)])
    progress = me.one_way_progress(n, *[int(v) for v in sched["timing"].split(",")])
    keys = [me._read_rgb(d / "keyframes" / f"k{i}.png", rtask["source"].shape[1:]) for i in range(6)]
    erode = [7, 7, 0, 0]
    if s.get("k1_erode_px"):
        erode[0] = s["k1_erode_px"]
    key_top = s.get("key_top", "1,0.85,0.85,0.6")
    video, mask, env, report = me.build_bundle(rtask, rreg, progress, keys, s["key_frames"], lion, s["facing"], 20,
                                               0.25, erode, key_top=[float(v) for v in key_top.split(",")],
                                               one_way=True)
    b = time.monotonic()
    # fb_plate_fill in role time (its reverse branch flips the forward bundle back to exactly these arrays)
    stats = fb_plate_fill.fill(video, mask, task["clean_plate"][::-1], regions["animal_alpha"][::-1],
                               sched["pf"][0], sched["pf"][1], 14)
    out = d / "bundles" / name
    out.mkdir(parents=True, exist_ok=True)
    direction = (lambda x: x.replace("to the right", f"to the {s['facing']}"))
    meta = json.dumps({"task": "wave3_5-envelope", "fps": 16, "prompt": direction(PROMPTS["roundtrip_single"])})
    with open(out / "bundle.npz", "wb") as f:
        np.savez(f, video=video[::-1].copy(), mask=mask[::-1].copy(), metadata=meta)
    with open(out / "regions.npz", "wb") as f:
        np.savez(f, **{**regions, "corridor": env[::-1].copy()})
    w = sched["j3"]
    (out / "j3_oneway.json").write_text(json.dumps({"weights": w[::-1]}))
    (out / "plate_fill.json").write_text(json.dumps({"mode": "memory", "sched": {k: v for k, v in sched.items()
                                                                                  if k != "j3"},
                                                     "plate_filled_pct": stats}))
    c = time.monotonic()
    if tl:
        tl.add("bundle", a, b, "cpu", name=name, mode="memory")
        tl.add("plate_fill", b, c, "cpu", name=name, mode="memory")
    return out


def write_assets(shot_dir, cache, regions, link_task=None):
    d = Path(shot_dir) / "assets"
    d.mkdir(parents=True, exist_ok=True)
    if link_task:
        (d / "task.npz").unlink(missing_ok=True)
        os.link(link_task, d / "task.npz")
    else:
        with open(d / "task.npz", "wb") as f:
            np.savez(f, source=cache["source"], clean_plate=cache["clean_plate"], plate_all=cache["plate_all"],
                     plate_holes=cache["plate_holes"], runner=cache["runner"], other=cache["other"])
    with open(d / "regions.npz", "wb") as f:
        np.savez(f, **regions)


def post(renders, shot, bundle, run, register, log):
    import subprocess
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cmd = [sys.executable, str(HERE / "fb_fast_prep.py"), "stage", "--renders", str(renders),
           "--times", str(Path(log).with_suffix(".jsonl"))]
    for r in register:
        cmd += ["--register", r]
    cmd += ["--", "football/fb_post.py", "--shot", shot, "--bundle", str(bundle), "--run", str(run)]
    with open(log, "a") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=SCRIPTS)
    if rc:
        raise RuntimeError(f"fb_post failed rc={rc} (see {log})")
    make_strip(Path(run) / "final.mp4", Path(run) / "strip.jpg")


def make_strip(mp4, out, frames=(0, 12, 20, 28, 36, 44, 52, 60, 68, 80), tw=320):
    import cv2
    cap = cv2.VideoCapture(str(mp4))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    tiles = []
    for i in frames:
        if i < len(fr):
            t = cv2.resize(fr[i], (tw, int(tw * fr[i].shape[0] / fr[i].shape[1])), interpolation=cv2.INTER_AREA)
            cv2.putText(t, f"f{i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(t)
    cv2.imwrite(str(out), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ------------------------------------------------------------------------------------------------------------------
def cmd_prep(a):
    """Cold start: source cache + bear keys + c4 bundle (+ first render/post with --render), concurrently."""
    import cv2
    cv2.setNumThreads(1)  # no OpenCV thread pool in the parent: forked plate workers would inherit locked mutexes
    renders = sandbox(a.renders, [f"{a.shot}:{a.base}:{a.animal}"])
    from fb_shots import SHOTS
    import fb_keyframes as fk
    import build_football_task as bft
    gpus = [int(g) for g in a.gpus.split(",")]
    ga, gb = gpus[0], gpus[-1]
    shot_dir = renders / a.shot
    logdir = shot_dir / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    tl = Timeline()
    W = Workers(logdir)
    t_launch = time.monotonic()
    W.start("sam2", ga)
    W.start("qwen", gb)
    wan_early = a.render and ga != gb and not a.wan_after
    if wan_early:
        W.start("wan", ga, renders=str(renders), register=[f"{a.shot}:{a.base}:{a.animal}"],
                engine_cache=a.engine_cache)
    with tl.span("frames"):
        video = CAND / f"{a.base}.mp4"
        frames = bft.read_frames(video)
    prompts = Path(a.prompts or (shot_dir / "assets/prompts.json"))
    m = W.wait("sam2")
    tl.add("sam2_load", t_launch, time.monotonic(), f"gpu{ga}", load_sec=m[2]["load_sec"])
    a0 = time.monotonic()
    W.send("sam2", "track", {"frames": frames, "prompts": str(prompts)})
    res = W.wait("sam2")[2]
    tl.add("sam2_track", a0, time.monotonic(), f"gpu{ga}", worker_sec=res["sec"])
    W.stop("sam2")
    runner, other = res["result"]["runner"], res["result"]["other"]
    with tl.span("base_regions"):
        base = base_regions(runner, other)
    with tl.span("footprint", animal=a.animal):
        reg = species_regions(base, other, a.animal)
    s = SHOTS[a.shot]
    key_f = [fk.frame_of(s, k, len(frames)) for k, _, _ in fk.RECIPE]
    sent = {}

    def on_first(clean_at):
        reqs = key_requests(a.shot, frames, clean_at, reg["r1"].astype(bool), reg["r2"].astype(bool),
                            reg["animal_alpha"] > 0.5, a.keyseed)
        sent.update(reqs=reqs, clean_at=clean_at, t=time.monotonic())
        W.send("qwen", "keys", [{k: q[k] for k in ("k", "base", "mask", "text", "seed", "strength")} for q in reqs])

    plates, holes, clean, stats = plates_parallel(frames, runner, other, workers=a.workers, first=key_f,
                                                  on_first=on_first, tl=tl)
    cache = dict(source=frames, runner=runner, other=other, plate_all=plates, plate_holes=holes, clean_plate=clean,
                 **{f"base_{k}": v for k, v in base.items()})
    key = cache_key(video, prompts, {"bug_rows": 40, "radius": 12, "r2_dilate": 40})
    with tl.span("source_cache_write"):
        save_source_cache(shot_dir / "source_cache.npz", cache, {"key": key, "shot": a.base, "plate_stats": stats})
    with tl.span("assets_write"):
        write_assets(shot_dir, cache, reg)
    # keys
    qr = W.wait("qwen")  # ready (if not consumed yet)
    if qr[0] == "ready":
        tl.add("qwen_load", t_launch, t_launch + qr[2]["load_sec"], f"gpu{gb}", load_sec=qr[2]["load_sec"])
        qr = W.wait("qwen")
    tl.add("keys", sent["t"], time.monotonic(), f"gpu{gb}", per_key_sec=qr[2]["result"]["per_key_sec"])
    with tl.span("keys_write"):
        finish_keys(shot_dir, sent["reqs"], qr[2]["result"]["raws"], frames, sent["clean_at"], reg["r2"].astype(bool))
    W.stop("qwen")
    if a.disk_bundle:
        bundle = build_bundle(a.shot, a.bundle, schedules()[a.schedule], tl)
    else:
        bundle = build_bundle_mem(a.shot, a.bundle, schedules()[a.schedule],
                                  {k: cache[k] for k in ("source", "clean_plate", "runner")}, reg, tl)
    tl.add("prep_total", tl.t0, time.monotonic(), "all")
    if a.render:
        if not wan_early:
            W.start("wan", ga, renders=str(renders), register=[f"{a.shot}:{a.base}:{a.animal}"],
                    engine_cache=a.engine_cache)
        m = W.wait("wan")
        if m[0] == "ready":
            tl.add("wan_load", W.w["wan"][2], W.w["wan"][2] + m[2]["load_sec"], f"gpu{ga}",
                   load_sec=m[2]["load_sec"])
        a0 = time.monotonic()
        run = shot_dir / "runs" / f"fast_lx2v4_{a.bundle}_s{a.seed}"
        W.send("wan", "render", {"shot": a.shot, "bundle": str(bundle), "seed": a.seed, "preset": "lx2v4",
                                 "cs": 0.85, "out_dir": str(run)})
        r = W.wait("wan")[2]
        tl.add("render_first", a0, time.monotonic(), f"gpu{ga}", **r["result"])
        with tl.span("post"):
            post(renders, a.shot, bundle, run, [f"{a.shot}:{a.base}:{a.animal}"], logdir / "post.log")
        W.stop("wan")
    tl.add("total", tl.t0, time.monotonic(), "all")
    out = shot_dir / f"timeline_{a.tag}.json"
    out.write_text(json.dumps({"gpus": gpus, "workers": a.workers, "events": tl.events}, indent=1))
    print(json.dumps({"timeline": str(out), "prep_total": next(e["sec"] for e in tl.events if e["stage"] == "prep_total"),
                      "total": tl.events[-1]["sec"]}), flush=True)


def cmd_remorph(a):
    """Interactive session: warm Wan (gpu a) + warm Qwen (gpu b); each request starts from source_cache.npz."""
    import cv2
    cv2.setNumThreads(1)
    renders = sandbox(a.renders, [f"{a.shot}:{a.base}:golden bear"])
    from fb_shots import SHOTS
    gpus = [int(g) for g in a.gpus.split(",")]
    ga, gb = gpus[0], gpus[-1]
    base_dir = renders / a.shot
    logdir = base_dir / "logs"
    W = Workers(logdir)
    t0 = time.monotonic()
    animals = {"bear": "golden bear", "lion": "mountain lion", "wolf": "grey wolf"}
    regs = [f"{a.shot}_{k}:{a.base}:{v}" for k, v in animals.items()] + [f"{a.shot}:{a.base}:golden bear"]
    sandbox(renders, regs)
    W.start("wan", ga, renders=str(renders), register=regs, engine_cache=a.engine_cache)
    if ga != gb:
        W.start("qwen", gb)
    m = W.wait("wan")
    load = {"wan_load_sec": m[2]["load_sec"], "wan_ready_wall": round(time.monotonic() - t0, 1)}
    if ga != gb:
        q = W.wait("qwen")
        load.update(qwen_load_sec=q[2]["load_sec"], qwen_ready_wall=round(time.monotonic() - t0, 1))
    results = {"gpus": gpus, "models": load, "requests": []}
    for req in a.requests.split(","):
        kind, _, val = req.partition(":")  # warm:<sched> | sched:<early|late|c4> | species:<lion|wolf|bear>
        tl = Timeline()
        with tl.span("cache_load"):
            cache, meta = load_source_cache(base_dir / "source_cache.npz")
        base = {k[5:]: v for k, v in cache.items() if k.startswith("base_")}
        if kind == "species":
            shot = f"{a.shot}_{val}"
            sd = renders / shot
            with tl.span("footprint", animal=animals[val]):
                reg = species_regions(base, cache["other"], animals[val])
            reqs = key_requests(shot, cache["source"], cache["clean_plate"], reg["r1"].astype(bool),
                                reg["r2"].astype(bool), reg["animal_alpha"] > 0.5, a.keyseed)
            k0 = time.monotonic()
            if ga == gb:  # single GPU: Qwen must be loaded next to nothing -> swap (honest cold-model cost)
                W.stop("wan")
                W.start("qwen", gb)
                lq = W.wait("qwen")[2]["load_sec"]
                tl.add("qwen_load_swap", k0, time.monotonic(), f"gpu{gb}", load_sec=lq)
            a1 = time.monotonic()
            W.send("qwen", "keys", [{k: q[k] for k in ("k", "base", "mask", "text", "seed", "strength")}
                                    for q in reqs])
            if ga != gb:
                W.send("wan", "prewarm", {"shot": shot})
                pw = W.wait("wan")[2]
                tl.add("t5_prompts", a1, a1 + pw["sec"], f"gpu{ga}", **pw["result"])
            r = W.wait("qwen")[2]
            tl.add("keys", a1, time.monotonic(), f"gpu{gb}", per_key_sec=r["result"]["per_key_sec"])
            with tl.span("keys_write"):
                finish_keys(sd, reqs, r["result"]["raws"], cache["source"], cache["clean_plate"],
                            reg["r2"].astype(bool))
            with tl.span("assets_write"):
                write_assets(sd, cache, reg, link_task=base_dir / "assets/task.npz")
            if ga == gb:
                W.stop("qwen")
                k1 = time.monotonic()
                W.start("wan", ga, renders=str(renders), register=regs, engine_cache=a.engine_cache)
                lw = W.wait("wan")[2]["load_sec"]
                tl.add("wan_load_swap", k1, time.monotonic(), f"gpu{ga}", load_sec=lw)
            sched_name = "c4"
        else:
            shot, sd, sched_name = a.shot, base_dir, val
            with tl.span("regions_load"):
                with np.load(base_dir / "assets/regions.npz") as z:
                    reg = {k: z[k] for k in z.files}
        task = {k: cache[k] for k in ("source", "clean_plate", "runner")}
        if a.disk_bundle:
            bundle = build_bundle(shot, f"{kind}_{val}", schedules()[sched_name], tl)
        else:
            bundle = build_bundle_mem(shot, f"{kind}_{val}_m", schedules()[sched_name], task, reg, tl)
        run = sd / "runs" / f"{a.tag}_{kind}_{val}_s{a.seed}"
        a2 = time.monotonic()
        W.send("wan", "render", {"shot": shot, "bundle": str(bundle), "seed": a.seed, "preset": "lx2v4", "cs": 0.85,
                                 "out_dir": str(run)})
        r = W.wait("wan")[2]
        tl.add("render", a2, time.monotonic(), f"gpu{ga}", **r["result"])
        t_render_done = tl.now()
        with tl.span("post"):
            post(renders, shot, bundle, run, regs, logdir / f"post_{a.tag}.log")
        rec = {"request": req, "run": str(run), "to_out_mp4_sec": t_render_done, "to_final_mp4_sec": tl.now(),
               "events": tl.events}
        results["requests"].append(rec)
        print(json.dumps({k: rec[k] for k in ("request", "to_out_mp4_sec", "to_final_mp4_sec")}), flush=True)
        (base_dir / f"remorph_{a.tag}.json").write_text(json.dumps(results, indent=1, default=str))
    for k in list(W.w):
        W.stop(k)


def _diff(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape:
        return {"shape": [list(x.shape), list(y.shape)]}
    if x.dtype == bool or y.dtype == bool:
        d = x.astype(bool) ^ y.astype(bool)
        u = (x.astype(bool) | y.astype(bool)).sum()
        return {"max_abs": int(d.any()), "diff_px": int(d.sum()), "diff_pct": round(100 * float(d.mean()), 5),
                "iou": round(float((x.astype(bool) & y.astype(bool)).sum() / max(u, 1)), 6)}
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    return {"max_abs": float(d.max()), "mean_abs": round(float(d.mean()), 5), "diff_pct": round(100 * float((d > 0).mean()), 5)}


def cmd_compare(a):
    """Fidelity of the fast artifacts (b) against the sequential pipeline's (a)."""
    from PIL import Image
    A, B = Path(a.a), Path(a.b)
    rep = {}
    for f, keys in (("assets/task.npz", ("source", "runner", "other", "plate_all", "plate_holes", "clean_plate")),
                    ("assets/regions.npz", ("r1", "r2", "wide", "r3", "animal_alpha")),
                    (f"bundles/{a.bundle}/bundle.npz", ("video", "mask")),
                    (f"bundles/{a.bundle}/regions.npz", ("r2", "corridor"))):
        with np.load(A / f) as za, np.load(B / f) as zb:
            for k in keys:
                rep[f"{f}:{k}"] = _diff(za[k], zb[k])
    for k in range(6):
        rep[f"keyframes/k{k}.png"] = _diff(np.asarray(Image.open(A / f"keyframes/k{k}.png").convert("RGB")),
                                           np.asarray(Image.open(B / f"keyframes/k{k}.png").convert("RGB")))
    for f in ("j3_oneway.json",):
        rep[f"bundles/{a.bundle}/{f}"] = (json.loads((A / f"bundles/{a.bundle}/{f}").read_text())
                                          == json.loads((B / f"bundles/{a.bundle}/{f}").read_text()))
    if a.run_a and a.run_b:
        import fb_post
        rep["final.mp4"] = _diff(fb_post.read(Path(a.run_a) / "final.mp4"), fb_post.read(Path(a.run_b) / "final.mp4"))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        print(k, v)


def cmd_fidelity(a):
    """Stage-by-stage parity with IDENTICAL inputs (isolates the fast code from SAM 2 / Qwen GPU run-to-run noise):
    sam2 x2 in the worker (repeatability), plate from the sequential masks, keys from the sequential assets (fast
    worker vs genset), bundle + plate fill from the sequential assets + keys."""
    import cv2
    import shutil
    cv2.setNumThreads(1)
    renders = sandbox(a.renders, [f"{a.shot}:{a.base}:golden bear", f"{a.ref}:{a.base}:golden bear"])
    import fb_keyframes as fk
    from fb_shots import SHOTS
    from PIL import Image
    ref = renders / a.ref
    out = renders / a.shot
    rep = {}
    with np.load(ref / "assets/task.npz") as t:
        T = {k: t[k] for k in t.files}
    with np.load(ref / "assets/regions.npz") as r:
        R = {k: r[k] for k in r.files}
    # 1) plate from the sequential masks
    t0 = time.monotonic()
    plates, holes, clean, _ = plates_parallel(T["source"], T["runner"], T["other"], workers=a.workers)
    rep["plate_sec"] = round(time.monotonic() - t0, 2)
    rep["plate_all"] = _diff(T["plate_all"], plates)
    rep["plate_holes"] = _diff(T["plate_holes"], holes)
    rep["clean_plate"] = _diff(T["clean_plate"], clean)
    base = base_regions(T["runner"], T["other"])
    reg = species_regions(base, T["other"], "golden bear")
    for k in ("r1", "r2", "wide", "r3", "animal_alpha"):
        rep[f"regions:{k}"] = _diff(R[k], reg[k])
    print(json.dumps(rep), flush=True)
    W = Workers(Path(a.renders) / a.shot / "logs")
    gpus = [int(g) for g in a.gpus.split(",")]
    # 2) SAM 2 repeatability (twice in the worker) vs the sequential masks
    W.start("sam2", gpus[0])
    W.wait("sam2")
    prompts = str(ref / "assets/prompts.json")
    m = []
    for _ in range(2):
        W.send("sam2", "track", {"frames": T["source"], "prompts": prompts})
        m.append(W.wait("sam2")[2]["result"])
    W.stop("sam2")
    for k in ("runner", "other"):
        rep[f"sam2_rerun_vs_rerun:{k}"] = _diff(m[0][k], m[1][k])
        rep[f"sam2_rerun_vs_seq:{k}"] = _diff(m[0][k], T[k])
    print(json.dumps(rep), flush=True)
    # 3) keys from the sequential assets: the fast worker vs the sequential genset candidates
    W.start("qwen", gpus[-1])
    W.wait("qwen")
    s = SHOTS[a.ref]
    key_f = [fk.frame_of(s, k, len(T["source"])) for k, _, _ in fk.RECIPE]
    reqs = key_requests(a.ref, T["source"], {f: T["clean_plate"][f] for f in key_f}, R["r1"].astype(bool),
                        R["r2"].astype(bool), R["animal_alpha"] > 0.5, a.keyseed)
    raws = []
    for _ in range(2):
        W.send("qwen", "keys", [{k: q[k] for k in ("k", "base", "mask", "text", "seed", "strength")} for q in reqs])
        raws.append(W.wait("qwen")[2]["result"]["raws"])
    W.stop("qwen")
    kd = out / "fidelity_keys"
    shutil.rmtree(kd, ignore_errors=True)
    for i, rw in enumerate(raws):
        d = kd / f"run{i}"
        SHOTS[d.name] = SHOTS[a.ref]
        finish_keys(d, reqs, rw, T["source"], {f: T["clean_plate"][f] for f in key_f}, R["r2"].astype(bool))
    for k in range(5):
        A = np.asarray(Image.open(ref / f"keyframes/k{k}.png").convert("RGB"))
        B0 = np.asarray(Image.open(kd / f"run0/keyframes/k{k}.png").convert("RGB"))
        B1 = np.asarray(Image.open(kd / f"run1/keyframes/k{k}.png").convert("RGB"))
        rep[f"key_k{k}_fast_vs_seq"] = _diff(A, B0)
        rep[f"key_k{k}_fast_vs_fast"] = _diff(B0, B1)
    print(json.dumps(rep), flush=True)
    # 4) bundle + plate fill from the sequential assets + keyframes (code path parity)
    sh = f"{a.shot}_bpar"
    SHOTS[sh] = dict(SHOTS[a.ref])
    sd = renders / sh
    shutil.rmtree(sd, ignore_errors=True)
    (sd / "assets").mkdir(parents=True)
    for f in ("task.npz", "regions.npz"):
        os.link(ref / "assets" / f, sd / "assets" / f)
    shutil.copytree(ref / "keyframes", sd / "keyframes", ignore=shutil.ignore_patterns("candidates*"))
    build_bundle(sh, "c4", schedules()["c4"])
    for f, keys in (("bundle.npz", ("video", "mask")), ("regions.npz", ("r2", "corridor"))):
        with np.load(ref / "bundles/c4" / f) as za, np.load(sd / "bundles/c4" / f) as zb:
            for k in keys:
                rep[f"bundle_c4:{f}:{k}"] = _diff(za[k], zb[k])
    rep["bundle_c4:j3"] = (json.loads((ref / "bundles/c4/j3_oneway.json").read_text())
                           == json.loads((sd / "bundles/c4/j3_oneway.json").read_text()))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


RES_COLOR = {"gpu_a": "#257de0", "gpu_b": "#f47230", "cpu": "#00b894"}  # reference categorical slots 1-3


def _res(where, gpus):
    if where.startswith("gpu"):
        return "gpu_a" if int(where[3:]) == gpus[0] else "gpu_b"
    return "cpu"


def cmd_plot(a):
    """Slide figure: sequential vs parallel cold-start Gantt (+ re-morph latency bars)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    seq = [json.loads(x) for x in Path(a.seq).read_text().splitlines() if x.strip()]
    fast = json.loads(Path(a.fast).read_text())
    gpus = fast["gpus"]
    seq_res = {"assets": "gpu_a", "keyframes_genset_s1": "gpu_a", "render_worker_2jobs": "gpu_a"}
    seq_rows, t = [], 0.0
    t_base = seq[0]["t0"]
    for r in seq:
        sec = r["sec"]
        if r["stage"] == "render_worker_2jobs":
            sec = r["sec"] - a.seq_warm_render  # the reference worker rendered 2 jobs: drop the 2nd (warm) one
        seq_rows.append((r["stage"].replace("_s1", "").replace("render_worker_2jobs", "wan load+compile+render"),
                         r["t0"] - t_base if r["stage"] != "post" else t, sec, seq_res.get(r["stage"], "cpu")))
        t = seq_rows[-1][1] + sec
    keep = ("sam2_load", "sam2_track", "sift", "plate_all", "qwen_load", "keys", "bundle", "plate_fill", "wan_load",
            "render_first", "post", "source_cache_write", "assets_write", "footprint")
    fast_rows = [(e["stage"], e["start"], e["sec"], _res(e["where"], gpus) if e["where"] != "cpu_pool" else "cpu")
                 for e in fast["events"] if e["stage"] in keep]
    total_seq, total_fast = t, max(e["end"] for e in fast["events"])
    nfig = 2 if a.remorph else 1
    fig, axes = plt.subplots(nfig, 1, figsize=(11, 3.6 * nfig + 0.6), dpi=150)
    axes = np.atleast_1d(axes)
    ax = axes[0]
    lane_of = {"qwen_load": 1, "keys": 1}  # Qwen worker lane; SAM 2 / Wan lane 2; CPU lane 0
    for name, st, sec, res in seq_rows:
        ax.barh(3.3, sec, left=st, height=0.7, color=RES_COLOR[res], edgecolor="white", linewidth=2)
        if sec > 12:
            ax.text(st + sec / 2, 3.3, name, ha="center", va="center", fontsize=7.5, color="white")
    sub = {"sam2_load": -0.19, "sam2_track": -0.19, "wan_load": 0.19}  # concurrent on GPU a: two half-lanes
    for name, st, sec, res in fast_rows:
        y = lane_of.get(name, 2 if res != "cpu" else 0) + sub.get(name, 0)
        hgt = 0.36 if name in sub else 0.7
        ax.barh(y, sec, left=st, height=hgt, color=RES_COLOR[res], edgecolor="white", linewidth=1.5)
        if sec > 12 or name == "sam2_track":
            ax.text(st + sec / 2 if sec > 12 else st + sec + 1, y, name.replace("sam2_track", "SAM 2"),
                    ha="center" if sec > 12 else "left", va="center", fontsize=7, color="white" if sec > 12
                    else "#191919")
    ax.text(total_seq + 3, 3.3, f"{total_seq:.0f} s", va="center", fontsize=10, color="#191919", fontweight="bold")
    ax.text(total_fast + 3, 2, f"{total_fast:.0f} s", va="center", fontsize=10, color="#191919", fontweight="bold")
    ax.set_yticks([3.3, 2, 1, 0])
    ax.set_yticklabels(["sequential\n(1 GPU)", f"parallel: SAM 2 / Wan\n(GPU {gpus[0]})",
                        f"parallel: Qwen\n(GPU {gpus[-1]}{a.gpu_b_note})", "parallel: CPU\n(48-proc pool)"], fontsize=8.5,
                       color="#191919")
    ax.set_xlabel("seconds from start (cold: models not loaded)", color="#666666")
    ax.set_title(f"Cal cold start, 81 f 832x480, lx2v4 s27: {total_seq:.0f} s -> {total_fast:.0f} s",
                 loc="left", fontsize=11, color="#191919")
    ax.legend(handles=[Patch(color=RES_COLOR[k], label=v) for k, v in
                       (("gpu_a", "GPU a: SAM 2 / Wan"), ("gpu_b", "GPU b: Qwen"), ("cpu", "CPU"))],
              loc="upper right", fontsize=8, frameon=False, bbox_to_anchor=(1.0, 0.72))
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    if a.remorph:
        rm = json.loads(Path(a.remorph).read_text())
        ax = axes[1]
        reqs = [r for r in rm["requests"] if not r["request"].endswith(":c4")]
        names = [r["request"].replace("sched:", "schedule ").replace("species:", "species -> ") for r in reqs]
        y = np.arange(len(reqs))[::-1]
        for yi, r in zip(y, reqs):
            left = 0.0
            for e in r["events"]:
                if e["stage"] == "t5_prompts":  # runs on GPU a hidden under the keys (overlapped)
                    continue
                res = _res(e["where"], gpus) if e["where"].startswith("gpu") else "cpu"
                ax.barh(yi, e["sec"], left=e["start"], height=0.6, color=RES_COLOR[res], edgecolor="white",
                        linewidth=1.5)
                left = max(left, e["end"])
            ax.text(r["to_final_mp4_sec"] + 0.4, yi, f"{r['to_final_mp4_sec']:.1f} s", va="center", fontsize=9,
                    color="#191919", fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=9, color="#191919")
        ax.axvspan(16, 30, color="#f2f2f2", zorder=0)
        ax.text(23, y.max() + 0.38, "target 16-30 s", ha="center", fontsize=8, color="#666666")
        ax.set_xlabel("seconds from request (source_cache.npz load -> final.mp4), warm models", color="#666666")
        ax.set_title("Interactive re-morph (warm Wan + warm Qwen)", loc="left", fontsize=11, color="#191919")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(a.out)
    print(a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--renders", required=True)
    s.add_argument("--register", action="append", default=[])
    s.add_argument("--times", required=True)
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    def common(p):
        p.add_argument("--renders", required=True)
        p.add_argument("--shot", default="cal_p4")
        p.add_argument("--base", default="cal_hl1_81w")
        p.add_argument("--gpus", default="1", help="gpu_a[,gpu_b]: SAM 2 + Wan on a, Qwen on b")
        p.add_argument("--seed", type=int, default=27)
        p.add_argument("--keyseed", type=int, default=1)
        p.add_argument("--tag", default="fast")
        p.add_argument("--disk-bundle", action="store_true", help="fb_render bundle + fb_plate_fill via disk "
                       "(the original code path) instead of the bit-identical in-memory build_bundle_mem")
        p.add_argument("--engine-cache", default="/data/backups/rganapa/Sebastian/morph_runs/next_gen_opt/"
                       "phase4_interactive/engine_cache")
    p = sub.add_parser("prep")
    common(p)
    p.add_argument("--animal", default="golden bear")
    p.add_argument("--prompts")
    p.add_argument("--schedule", default="c4")
    p.add_argument("--bundle", default="c4")
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--render", action="store_true", help="also cold-start the Wan engine, render + post")
    p.add_argument("--wan-after", action="store_true", help="start the Wan engine only after the prep (1 GPU)")
    r = sub.add_parser("remorph")
    common(r)
    r.add_argument("--requests", default="sched:c4,sched:early,sched:late,species:lion,species:wolf")
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--bundle", default="c4")
    c.add_argument("--run-a")
    c.add_argument("--run-b")
    c.add_argument("--out", required=True)
    f = sub.add_parser("fidelity")
    common(f)
    f.add_argument("--ref", default="cal_p4s")
    f.add_argument("--workers", type=int, default=48)
    f.add_argument("--out", required=True)
    g = sub.add_parser("plot")
    g.add_argument("--seq", required=True, help="run_seq.sh <tag>_stages.jsonl")
    g.add_argument("--seq-warm-render", type=float, required=True, help="the reference worker's 2nd job render_sec")
    g.add_argument("--fast", required=True, help="prep timeline json")
    g.add_argument("--remorph")
    g.add_argument("--gpu-b-note", default="")
    g.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plot":
        return cmd_plot(a)
    if a.cmd == "fidelity":
        return cmd_fidelity(a)
    if a.cmd == "stage":
        return cmd_stage(a, rest)
    return {"prep": cmd_prep, "remorph": cmd_remorph, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Workstream B (next_gen_opt Phase 1): native-720p rider factorial worker.

One persistent Engine (speed/engine.py, not modified) + speed/anchored.AnchoredRenderer per worker process, lx2v4
(4-step lightx2v distill LoRA, Euler shift 5, CFG 1.0). Each job renders one cell / seed:

  shot   beach (frontier_r2 hf_soft_k4t50 recipe, 49 f) | uwh (Washington uwh_hl1_81w w22 recipe, 81 f)
  bundle dir with bundle.npz + regions.npz (+ j3_oneway.json for uwh): the ORIGINAL recipe bundle (copied) or a
         ws_b_bundles.py rebuild with resolution-proportional margins (x1.5)
  size   [832, 480] or [1280, 720]  (the 480p bundle is resized inside run_vace_anchored.load_inputs: RGB LANCZOS,
         masks NEAREST; that is the production native-720p path)
  match  optional dir from ws_b_bundles.py `match`: 720p lock assets. After load_inputs, the locked key pixels are
         replaced by the Qwen-refined 720p keys (keys.npz) and, for football, every locked source-equal pixel plus
         the bg_end human anchor clip by the REAL 720p broadcast source (source_720.npy).

  source scripts/env_gpu.sh G; $RT next_gen/ws_b_720.py --gpu G --jobs jobs.json > worker.log 2>&1
  jobs.json: [{"name", "shot", "bundle", "seed", "size": [w, h], "out_dir", "match"?: dir, "shift"?: f, "cfg"?: f}]
Each job writes <out_dir>/out.mp4 and log.json; existing out.mp4 are skipped.
"""
import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for p in (SCRIPTS, SCRIPTS / "speed", SCRIPTS / "football"):
    sys.path.insert(0, str(p))

WORK = Path("/data/backups/rganapa/Sebastian")
MR = WORK / "morph_runs"
FR2 = MR / "visual_experiments/frontier_r2"
FCFG = MR / "visual_experiments/frontier/cfg"
BEACH_TASK = MR / "inputs_mirror/repo/data/study/replacement-beach-panther/task.npz"
UWH = "uwh_hl1_81w"
CACHE = MR / "speed/_cache"


def _txt(p):
    return Path(p).read_text().strip("\n")


def beach_argv(bundle, seed, steps, size):
    """baselines/render.beach_argv (frontier_r2 hf_soft_k4t50) with the bundle and size swapped in."""
    b = Path(bundle)
    return ["--bundle", f"{b}/bundle.npz", "--regions", f"{b}/regions.npz", "--task", str(BEACH_TASK),
            "--p_mode", "bg_end", "--xattn_blend", "j3", "--prompt_h", _txt(FCFG / "prompt_h.txt"),
            "--prompt_m", _txt(FCFG / "prompt_m_orig.txt"), "--prompt_a", _txt(FCFG / "prompt_a_orig.txt"),
            "--xattn_weights", str(FR2 / "cfg/j3_k1smooth.json"), "--animal_facing", "right",
            "--conditioning-scale", "0.85", "--gpu", "0", "--width", str(size[0]), "--height", str(size[1]),
            "--steps", str(steps), "--no-teacache", "--cfg", "5.5", "--seed", str(seed),
            "--negative-prompt", _txt(FR2 / "cfg/neg_hair.txt"),
            "--prompt_m_return", _txt(FR2 / "cfg/prompt_m_return.txt"),
            "--endpoint_weights", "1,1,0,0,0,0,0,0,0,0,0,0,1", "--out_mp4", "/dev/null"]


def job_argv(job, steps):
    size = tuple(job["size"])
    if job["shot"] == "beach":
        return beach_argv(job["bundle"], job["seed"], steps, size)
    import fb_render
    return fb_render.shot_argv(UWH, job["bundle"], job["seed"], steps, 0.85, None, size)


# ------------------------------------------------------------------------------------------ matched 720p locks
_MATCH = {"dir": None}


def apply_match(inp, mdir):
    """In-place: put the 720p lock assets of ``mdir`` into load_inputs' resized dict. Only mask==0 (preserve) pixels
    change, so the VACE invariant (RGB under generate == 128) is untouched."""
    import cv2
    mdir = Path(mdir)
    video, mask = inp["video"], inp["mask"]
    n, h, w = mask.shape
    stats = {"key_px": 0, "source_px": 0}
    with np.load(mdir / "keys.npz") as z:
        frames, keys, locks = z["frames"], z["keys"], z["locks"]
    for f, k, lk in zip(frames, keys, locks):
        if k.shape[:2] != (h, w):
            raise ValueError(f"match key {k.shape} vs render {h}x{w}")
        sel = lk.astype(bool) & (mask[f] == 0)
        video[f][sel] = k[sel]
        stats["key_px"] += int(sel.sum())
    src_p = mdir / "source_720.npy"
    if src_p.exists():
        s720 = np.load(src_p)[:n]
        with np.load(mdir / "source_locked.npz") as z:
            sl = z["m"]  # [N, 480, 832] bool: locked pixels whose bundle RGB == the 480p source
        sl = np.stack([cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) for x in sl]).astype(bool)
        sel = sl & (mask == 0)
        video[sel] = s720[sel]
        stats["source_px"] = int(sel.sum())
        inp["src"] = s720.copy()  # bg_end human anchor = the real 720p clip
        inp["task"]["source"] = s720.copy()
    inp["match_stats"] = stats
    return inp


def install_match_hook():
    import run_vace_anchored as rva
    orig = rva.load_inputs

    def load_inputs(args):
        inp = orig(args)
        if _MATCH["dir"]:
            apply_match(inp, _MATCH["dir"])
        return inp
    rva.load_inputs = load_inputs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--preset", default="lx2v4")
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    import torch
    import anchored
    import engine as eng
    knobs, needs_lora = anchored.PRESETS[a.preset]
    t0 = time.monotonic()
    e = eng.Engine(str(CACHE), compile=a.compile, lora=anchored.LORA if needs_lora else None)
    r = anchored.AnchoredRenderer(e)
    install_match_hook()
    print(json.dumps({"ready": True, "load_sec": round(time.monotonic() - t0, 1)}), flush=True)
    last_match = "unset"
    for job in json.loads(Path(a.jobs).read_text()):
        out = Path(job["out_dir"])
        if (out / "out.mp4").exists():
            continue
        try:
            opts = replace(eng.RenderOptions(), **knobs)
            if "cfg" in job:
                opts = replace(opts, cfg=float(job["cfg"]))
            if "shift" in job:  # resolution-dependent flow shift probe (cell E)
                opts = replace(opts, shift=float(job["shift"]))
            args = anchored.parse_anchored(job_argv(job, opts.steps))
            _MATCH["dir"] = job.get("match")
            if _MATCH["dir"] != last_match:  # the anchor cache key ignores the matched source: drop it
                r._anchors.clear()
                last_match = _MATCH["dir"]
            out.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            _, st = r.render(args, opts, None, out / "out.mp4")
            st.update(job=job, wall=round(time.monotonic() - tj, 1),
                      peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
            (out / "log.json").write_text(json.dumps(st, indent=1, default=str))
            print(json.dumps({"name": job.get("name"), "render_sec": st["render_sec"]}), flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": job, "error": traceback.format_exc()[-800:]}), flush=True)
    print(json.dumps({"worker_done": True}), flush=True)


if __name__ == "__main__":
    main()

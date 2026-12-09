#!/usr/bin/env python3
"""Workstream E2 (next_gen_opt Phase 2): actor-centric canonical stabilization, football Texas (tex b6) + Washington
(uwh w22), lx2v4, seeds 0-3.

Geometry (all in the 1280x720 broadcast coordinates of assets/source_720.npy; the 832x480 task / bundle are the same
field of view, x * 832/1280, y * 480/720):
  1. track the ball carrier: bbox of task["runner"] per frame -> centre (Gaussian sigma 3 f) and height (sigma 6 f)
  2. canonical window: aspect 832:480, isotropic scale s = window_h / 480 (720-px per canvas px), centred on the
     smoothed carrier. Arms:
       full  the frozen full-frame recipe (identity: canvas = the 480p frame)
       c22   context window = 2.2 x smoothed carrier height (the speed-study context rule), never clamped; parts of the
             window outside the broadcast frame are PRESERVED padding (clean plate, edge-replicated) and are thrown
             away by the inverse warp
       cfit  the tightest smooth window that still contains every edited pixel of the frozen bundle (+6 %) and
             >= 1.1 x carrier height, clamped inside the frame: the most actor pixels this recipe allows
  3. canonical bundle = the frozen bundle (tex b6 copy / uwh w22 rebuilt bit-exactly by ws_b_bundles.py) warped
     frame by frame with the window affine: preserve pixels that equal the 480p source are taken from the REAL 720p
     source, key / plate-fill locks from the bundle (LANCZOS-upscaled), masks / regions NEAREST, generate mask by
     area > 0.25 (generous), RGB under generate re-set to 128. Every pixel margin of the recipe therefore scales with
     the actor (the per-frame equivalent of ws_b_bundles' margin x scale). Task source / plate / runner warped the
     same way (bg_end human anchor = warped real 720p source). j3 weights, prompts, timing: unchanged.
  4. render lx2v4 (CFG 1, 4 steps, Euler shift 5) at 832x480 (WS-B: 480p grid = no riders; never larger)
  5. inverse warp the 832x480 render into the 720p broadcast clip (LANCZOS), composite inside the frozen corridor
     (regions r2 | wide | shadow, fb_720.post's feather 27 matte) over the real 720p source, real tracked defenders
     pasted back (fb_defenders mask, tex), payoff key group = untouched source -- identical post for every arm
     (`full` = fb_720 post of the full-frame render).

  cd scripts; $RT -m next_gen.ws_e2 prep                    -> ws_e2/inputs/<shot>_<arm>/ + previews/
  source env_gpu.sh 3; $RT -m next_gen.ws_e2 render --gpu 3 --jobs ws_e2/jobs.json > ws_e2/logs/worker.log 2>&1
  $RT -m next_gen.ws_e2 post | score --device cuda | sheets | figs | report
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for p in (SCRIPTS, SCRIPTS / "speed", SCRIPTS / "football"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

WORK = Path("/data/backups/rganapa/Sebastian")
MR = WORK / "morph_runs"
FB = MR / "football/renders"
WS = MR / "next_gen_opt/phase2_algorithms/ws_e2"
DELIV = WORK / "180_final_project/deliverables/next_gen/ws_e2"
CACHE = MR / "speed/_cache"
W720, H720 = 1280, 720
CW, CH = 832, 480
ASP = CW / CH
SEEDS = (0, 1, 2, 3)
ARMS = ("full", "c22", "cfit")
SHOTS = {
    "tex": {"dir": "tex_hl1_81w", "bundle": FB / "tex_hl1_81w/bundles/b6", "defenders": True, "lock": list(range(76, 81)),
            "cr": "tex", "window": (10, 70)},
    "uwh": {"dir": "uwh_hl1_81w", "bundle": WS / "inputs/uwh_w22", "defenders": False, "lock": list(range(0, 5)),
            "cr": "uw", "window": (12, 76)},
}
BASELINE_RUNS = {  # existing full-frame renders of the same recipe / seeds (cross-check only)
    "tex": MR / "eval_framework/credibility_run/step2_fair_baselines/tex/B5_s{seed}/out.mp4",
    "uwh": MR / "next_gen_opt/phase1_mechanisms/ws_b/runs/uwh_c480_s{seed}/out.mp4",
}


# ------------------------------------------------------------------------------------------------ geometry
def gsmooth(x, sigma):
    """1-D Gaussian smoothing with edge replication (sigma in frames; 0 = copy)."""
    x = np.asarray(x, np.float64)
    if sigma <= 0:
        return x.copy()
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


def rolling_max(x, half):
    x = np.asarray(x, np.float64)
    p = np.pad(x, half, mode="edge")
    return np.array([p[i:i + 2 * half + 1].max() for i in range(len(x))])


def bbox(m):
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float64)


def to720(b, src_hw=(480, 832)):
    """bbox in an image of size src_hw (same field of view) -> 720p coordinates."""
    kx, ky = W720 / src_hw[1], H720 / src_hw[0]
    return b * np.array([kx, ky, kx, ky])


def track_actor(runner):
    """runner [N,h,w] bool -> dict of raw + smoothed carrier centre / height in 720p coords."""
    bb = [bbox(m) for m in runner]
    last = next(b for b in bb if b is not None)
    raw = []
    for b in bb:  # hold the last box through empty frames
        last = b if b is not None else last
        raw.append(to720(last, runner.shape[1:]))
    raw = np.stack(raw)
    cx, cy = (raw[:, 0] + raw[:, 2]) / 2, (raw[:, 1] + raw[:, 3]) / 2
    h = raw[:, 3] - raw[:, 1]
    return {"bbox": raw, "cx": gsmooth(cx, 3), "cy": gsmooth(cy, 3), "h": gsmooth(h, 6), "h_raw": h}


def window_affine(cx, cy, wh):
    """Canvas (832x480) -> 720p affine [2,3] for a window of height wh centred at (cx, cy) (isotropic)."""
    s = wh / CH
    return np.array([[s, 0, cx - (CW - 1) / 2 * s], [0, s, cy - (CH - 1) / 2 * s]], np.float64)


def full_affine():
    """Canvas -> 720p affine of the frozen full-frame recipe (pixel-centre convention, 2.6 % anisotropic)."""
    kx, ky = W720 / CW, H720 / CH
    return np.array([[kx, 0, 0.5 * kx - 0.5], [0, ky, 0.5 * ky - 0.5]], np.float64)


def compose_to(A, hw):
    """Canvas -> 720p affine A  ->  canvas -> (image of size hw with the same field of view) affine."""
    kx, ky = hw[1] / W720, hw[0] / H720
    S = np.array([[kx, 0, 0.5 * kx - 0.5], [0, ky, 0.5 * ky - 0.5], [0, 0, 1]])
    return (S @ np.vstack([A, [0, 0, 1]]))[:2]


def invert(A):
    return cv2.invertAffineTransform(A)


def window_params(arm, track, edit_bb):
    """-> per-frame (cx, cy, wh) for a canonical arm. edit_bb: [N,4] 720p bbox of edited pixels (nan rows = none)."""
    cx, cy, h = track["cx"].copy(), track["cy"].copy(), track["h"]
    if arm == "c22":
        wh = 2.2 * h
        need = _need(cx, cy, edit_bb)
        wh = np.maximum(wh, need)
        return cx, cy, wh, {"clamped": False}
    if arm == "cfit":
        need = np.maximum(_need(cx, cy, edit_bb), 1.1 * track["h_raw"])
        wh = gsmooth(rolling_max(need, 4), 2)
        wh = np.maximum(wh, need)  # containment is a hard constraint
        wh = np.minimum(wh, H720)
        ww = wh * ASP
        cx = np.clip(cx, ww / 2 - 0.5, W720 - ww / 2 - 0.5)  # in-frame windows only (keeps containment)
        cy = np.clip(cy, wh / 2 - 0.5, H720 - wh / 2 - 0.5)
        return cx, cy, wh, {"clamped": True}
    raise ValueError(arm)


def _need(cx, cy, edit_bb, margin=1.06):
    """Window height needed to contain the edit bbox around (cx, cy)."""
    out = np.zeros(len(cx))
    for f, b in enumerate(edit_bb):
        if not np.isfinite(b).all():
            continue
        x0, y0, x1, y1 = b
        out[f] = 2 * margin * max(cy[f] - y0, y1 - cy[f], (cx[f] - x0) / ASP, (x1 - cx[f]) / ASP)
    return out


# ------------------------------------------------------------------------------------------------ warps
def warp_rgb(img, A, hw_src=None, border=cv2.BORDER_REPLICATE):
    """img (any size, same field of view as 720p) -> canvas, A = canvas->720p. Anti-aliased when shrinking."""
    hw = img.shape[:2]
    M = compose_to(A, hw)
    step = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))  # source px per canvas px
    if step > 1.25:
        img = cv2.GaussianBlur(img, (0, 0), 0.45 * step)
    # LANCZOS (v2): v1 used bilinear here, which softened the canonical conditioning below the full-frame resize
    # (720p round-trip HF energy 30.1 vs 41.2 tex) and the generator matched that softness (resampling_ceiling.json)
    return cv2.warpAffine(img, M, (CW, CH), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=border)


def warp_mask(m, A, thr=None):
    """bool / float mask -> canvas. thr None: NEAREST (bool); else linear area > thr."""
    M = compose_to(A, m.shape[:2])
    if thr is None:
        return cv2.warpAffine(m.astype(np.uint8), M, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    w = cv2.warpAffine(m.astype(np.float32), M, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return w > thr if thr is not False else w


def inside_frame(A):
    """Canvas pixels whose 720p pre-image is inside the broadcast frame."""
    ones = np.ones((H720, W720), np.float32)
    w = cv2.warpAffine(ones, A, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0)
    return w > 0.999


def inverse_warp(canvas, A, interp=cv2.INTER_LANCZOS4):
    """canvas (832x480) -> 720p frame; returns (frame, valid mask [720,1280] bool)."""
    Ai = invert(A)  # 720p -> canvas
    out = cv2.warpAffine(canvas, Ai, (W720, H720), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    ones = np.ones((CH, CW), np.float32)
    v = cv2.warpAffine(ones, Ai, (W720, H720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, v > 0.999


def up720(x, interp=cv2.INTER_NEAREST):
    return cv2.resize(x.astype(np.uint8) if x.dtype == bool else x, (W720, H720), interpolation=interp)


# ------------------------------------------------------------------------------------------------ prep
def load_shot(shot):
    s = SHOTS[shot]
    d = FB / s["dir"]
    with np.load(d / "assets/task.npz") as t:
        task = {k: t[k] for k in t.files}
    with np.load(s["bundle"] / "bundle.npz") as b:
        bd = {k: b[k] for k in b.files}
    with np.load(s["bundle"] / "regions.npz") as r:
        reg = {k: r[k] for k in r.files}
    s720 = np.load(d / "assets/source_720.npy")
    return task, bd, reg, s720


def edit_mask(bd, src480):
    return (bd["mask"] == 255) | (np.abs(bd["video"].astype(np.int16) - src480.astype(np.int16)).max(-1) > 8)


def plan(shot, arm, task, bd):
    n = len(bd["mask"])
    if arm == "full":
        A = np.repeat(full_affine()[None], n, 0)
        return A, {"arm": arm}
    tr = track_actor(task["runner"])
    ed = edit_mask(bd, task["source"])
    eb = np.stack([to720(b) if b is not None else np.full(4, np.nan) for b in (bbox(m) for m in ed)])
    cx, cy, wh, info = window_params(arm, tr, eb)
    A = np.stack([window_affine(cx[f], cy[f], wh[f]) for f in range(n)])
    zoom = (H720 / wh)  # actor magnification vs the full-frame 480p canvas (480 px over 720 rows)
    info.update(arm=arm, cx=cx.round(2).tolist(), cy=cy.round(2).tolist(), wh=wh.round(2).tolist(),
                zoom_vs_full=zoom.round(4).tolist(), actor_h720=tr["h"].round(2).tolist(),
                context_x_actor=(wh / tr["h"]).round(3).tolist())
    return A, info


def build_canonical(shot, arm, out):
    """Write <out>/bundle.npz, regions.npz, task.npz, j3_oneway.json, warp.npz (A [N,2,3] canvas->720p), plan.json."""
    from morph_study_bundle import write_npz
    task, bd, reg, s720 = load_shot(shot)
    src_bundle = SHOTS[shot]["bundle"]
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    A, info = plan(shot, arm, task, bd)
    np.savez_compressed(out / "warp.npz", A=A)
    for f in ("j3_oneway.json", "settings.json", "fb_bundle_cmd.json", "plate_fill.json"):
        if (src_bundle / f).exists():
            shutil.copy(src_bundle / f, out / f)
    if arm == "full":
        for f in ("bundle.npz", "regions.npz"):
            shutil.copy(src_bundle / f, out / f)
        shutil.copy(FB / SHOTS[shot]["dir"] / "assets/task.npz", out / "task.npz")
        (out / "plan.json").write_text(json.dumps(info))
        return info
    n = len(bd["mask"])
    gen = bd["mask"] == 255
    srclock = (~gen) & (np.abs(bd["video"].astype(np.int16) - task["source"].astype(np.int16)).max(-1) <= 2)
    V, Mk = np.empty((n, CH, CW, 3), np.uint8), np.zeros((n, CH, CW), np.uint8)
    T = {k: np.empty((n, CH, CW, 3), np.uint8) for k in ("source", "clean_plate", "plate_all")}
    Tb = {k: np.zeros((n, CH, CW), bool) for k in ("runner", "other", "plate_holes")}
    R = {k: (np.zeros((n, CH, CW), np.float32) if v.dtype != bool else np.zeros((n, CH, CW), bool))
         for k, v in reg.items()}
    pad_pct, gen_kept = [], []
    for f in range(n):
        a = A[f]
        inside = inside_frame(a)
        plate720 = up720(task["clean_plate"][f], cv2.INTER_CUBIC)
        # out-of-frame padding: edge-replicated clean plate (no actor copies), heavily blurred (no streak texture)
        pad = cv2.GaussianBlur(warp_rgb(plate720, a), (0, 0), 20) if not inside.all() else warp_rgb(plate720, a)
        cond = up720(bd["video"][f], cv2.INTER_LANCZOS4)
        sl = up720(srclock[f]).astype(bool) | up720(gen[f]).astype(bool)
        cond[sl] = s720[f][sl]  # real 720p source on source-locked pixels (and under generate, re-grayed below)
        v = np.where(inside[..., None], warp_rgb(cond, a), pad)
        g = warp_mask(gen[f], a, thr=0.25) & inside
        v[g] = 128
        V[f], Mk[f] = v, np.where(g, 255, 0)
        gen_kept.append(float(g.sum()))
        pad_pct.append(round(100 * float((~inside).mean()), 2))
        T["source"][f] = np.where(inside[..., None], warp_rgb(s720[f], a), pad)
        T["clean_plate"][f] = pad
        T["plate_all"][f] = np.where(inside[..., None], warp_rgb(up720(task["plate_all"][f], cv2.INTER_CUBIC), a), pad)
        for k in Tb:
            Tb[k][f] = warp_mask(task[k][f], a) & inside
        for k, x in reg.items():
            R[k][f] = (warp_mask(x[f], a) & inside) if x.dtype == bool else warp_mask(x[f], a, thr=False) * inside
    write_npz(out / "bundle.npz", video=V, mask=Mk, metadata=bd["metadata"])
    np.savez_compressed(out / "regions.npz", **R)
    np.savez_compressed(out / "task.npz", **T, **Tb)
    info.update(pad_pct=pad_pct, generate_pct=round(100 * float((Mk == 255).mean()), 3),
                generate_pct_full=round(100 * float(gen.mean()), 3),
                edit_px_outside_canvas=_containment(A, edit_mask(bd, task["source"])))
    (out / "plan.json").write_text(json.dumps(info))
    return info


def _containment(A, ed):
    """Edited 480p pixels whose canvas position falls outside the canvas (should be 0)."""
    bad = 0
    for f in range(len(ed)):
        ys, xs = np.nonzero(ed[f])
        if not len(ys):
            continue
        p720 = np.stack([(xs + 0.5) * W720 / CW - 0.5, (ys + 0.5) * H720 / CH - 0.5, np.ones(len(xs))])
        c = invert(A[f]) @ p720
        bad += int(((c[0] < -0.5) | (c[0] > CW - 0.5) | (c[1] < -0.5) | (c[1] > CH - 0.5)).sum())
    return bad


def preview(shot, arm, d, frames=(8, 24, 36, 44, 52, 64)):
    """Canonical canvas preview: top = 720p source with the window drawn, bottom = canonical bundle (generate tinted)."""
    with np.load(d / "bundle.npz") as b:
        v, m = b["video"], b["mask"]
    A = np.load(d / "warp.npz")["A"]
    s720 = np.load(FB / SHOTS[shot]["dir"] / "assets/source_720.npy")
    top, bot = [], []
    for f in frames:
        im = s720[f].copy()
        corners = np.array([[-0.5, -0.5, 1], [CW - 0.5, -0.5, 1], [CW - 0.5, CH - 0.5, 1], [-0.5, CH - 0.5, 1]]).T
        pts = (A[f] @ corners).T.round().astype(np.int32)
        big = np.zeros((H720 * 3, W720 * 3, 3), np.uint8)
        big[H720:2 * H720, W720:2 * W720] = im
        cv2.polylines(big, [pts + [W720, H720]], True, (255, 255, 0), 8)
        x0, y0 = max(0, pts[:, 0].min() + W720 - 10), max(0, pts[:, 1].min() + H720 - 10)
        x1, y1 = min(3 * W720, pts[:, 0].max() + W720 + 10), min(3 * H720, pts[:, 1].max() + H720 + 10)
        x0, y0, x1, y1 = min(x0, W720), min(y0, H720), max(x1, 2 * W720), max(y1, 2 * H720)
        crop = big[y0:y1, x0:x1]
        crop = cv2.resize(crop, (int(208 * crop.shape[1] / crop.shape[0] * 1.0), 208))
        crop = cv2.resize(crop, (360, 208))
        cv2.putText(crop, f"f{f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        top.append(crop)
        c = v[f].copy()
        g = m[f] == 255
        c[g] = (0.5 * c[g] + 0.5 * np.array([255, 60, 60])).astype(np.uint8)
        bot.append(cv2.resize(c, (360, 208)))
    img = np.vstack([np.hstack(top), np.hstack(bot)])
    hdr = np.full((26, img.shape[1], 3), 255, np.uint8)
    cv2.putText(hdr, f"{shot} {arm}: top = 720p broadcast + canonical window (yellow; outside frame = padding), "
                     f"bottom = canonical bundle (red = generate)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return np.vstack([hdr, img])


def cmd_prep(a):
    (WS / "previews").mkdir(parents=True, exist_ok=True)
    rep = {}
    for shot in a.shots.split(","):
        for arm in a.arms.split(","):
            d = WS / "inputs" / f"{shot}_{arm}"
            info = build_canonical(shot, arm, d)
            if arm != "full":
                z = np.array(info["zoom_vs_full"])
                cx = np.array(info["context_x_actor"])
                rep[f"{shot}_{arm}"] = {"zoom_mean": round(float(z.mean()), 3), "zoom_min": round(float(z.min()), 3),
                                        "zoom_max": round(float(z.max()), 3),
                                        "context_x_actor_mean": round(float(cx.mean()), 3),
                                        "pad_pct_mean": round(float(np.mean(info["pad_pct"])), 2),
                                        "generate_pct": info["generate_pct"], "generate_pct_full": info["generate_pct_full"],
                                        "edit_px_outside_canvas": info["edit_px_outside_canvas"]}
                cv2.imwrite(str(WS / "previews" / f"canvas_{shot}_{arm}.jpg"), preview(shot, arm, d)[:, :, ::-1],
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(shot, arm, json.dumps(rep.get(f"{shot}_{arm}", {})), flush=True)
    p = WS / "prep_summary.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(rep)
    p.write_text(json.dumps(old, indent=1))


# ------------------------------------------------------------------------------------------------ render
def job_argv(job, steps):
    import fb_render
    shot = SHOTS[job["shot"]]["dir"]
    d = Path(job["inputs"])
    argv = fb_render.shot_argv(shot, str(d), job["seed"], steps, 0.85, None, (CW, CH))
    argv[argv.index("--task") + 1] = str(d / "task.npz")
    return argv


def cmd_jobs(a):
    jobs = []
    for seed in SEEDS:
        for shot in a.shots.split(","):
            for arm in a.arms.split(","):
                name = f"{shot}_{arm}_s{seed}"
                jobs.append({"name": name, "shot": shot, "arm": arm, "seed": seed,
                             "inputs": str(WS / "inputs" / f"{shot}_{arm}"), "out_dir": str(WS / "runs" / name)})
    (WS / "jobs.json").write_text(json.dumps(jobs, indent=1))
    print(len(jobs), "jobs")


def cmd_render(a):
    from dataclasses import replace
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    import torch
    import anchored
    import engine as eng
    knobs, needs_lora = anchored.PRESETS["lx2v4"]
    t0 = time.monotonic()
    e = eng.Engine(str(CACHE), compile=False, lora=anchored.LORA)
    r = anchored.AnchoredRenderer(e)
    print(json.dumps({"ready": True, "load_sec": round(time.monotonic() - t0, 1)}), flush=True)
    for job in json.loads(Path(a.jobs).read_text()):
        out = Path(job["out_dir"])
        if (out / "out.mp4").exists() or (WS / "STOP").exists():
            continue
        try:
            opts = replace(eng.RenderOptions(), **knobs)
            args = anchored.parse_anchored(job_argv(job, opts.steps))
            r._anchors.clear()  # the anchor cache key ignores the (warped) task source
            out.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            tj = time.monotonic()
            _, st = r.render(args, opts, None, out / "out.mp4")
            st.update(job=job, wall=round(time.monotonic() - tj, 1),
                      peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
            (out / "log.json").write_text(json.dumps(st, indent=1, default=str))
            print(json.dumps({"name": job["name"], "render_sec": st["render_sec"]}), flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": job, "error": traceback.format_exc()[-800:]}), flush=True)
    print(json.dumps({"worker_done": True}), flush=True)


# ------------------------------------------------------------------------------------------------ post (inverse warp)
def read(path):
    cap = cv2.VideoCapture(str(path))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return np.stack(fr)


def write(path, frames, fps=16, crf=14):
    h, w = frames.shape[1:3]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                          str(path)], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames).tobytes())
    p.stdin.close()
    p.wait()


_MATTE = {}


def matte(shot, feather=27.0):
    """Per-frame 720p weight of the REAL source (1 = source), fb_720.post's matte (corridor r2 | wide) plus the
    shadow band of the frozen bundle; identical for every arm."""
    if shot not in _MATTE:
        from preserve_morph_background import outside_weight
        with np.load(SHOTS[shot]["bundle"] / "regions.npz") as r:
            reg = r["r2"] | r["wide"] | r["shadow"]
        _MATTE[shot] = np.stack([outside_weight(~up720(x).astype(bool), feather) for x in reg]).astype(np.float32)
    return _MATTE[shot]


def composite(shot, raw, A, s720, feather_valid=4.0):
    """raw canvas frames [N,480,832,3] + per-frame canvas->720p affines -> 720p final (inverse warp + matte +
    defenders + payoff lock)."""
    n = len(raw)
    wsrc = matte(shot)
    fin = np.empty((n, H720, W720, 3), np.uint8)
    valid_cover = []
    for f in range(n):
        up, valid = inverse_warp(raw[f], A[f])
        vw = cv2.GaussianBlur(cv2.erode(valid.astype(np.float32), np.ones((9, 9), np.uint8)), (0, 0), feather_valid)
        wr = (1 - wsrc[f]) * vw  # render weight
        valid_cover.append(float(((1 - wsrc[f]) > 0.5).sum() and ((wr > 0.5).sum() / ((1 - wsrc[f]) > 0.5).sum())))
        fin[f] = np.clip(wr[..., None] * up + (1 - wr[..., None]) * s720[f], 0, 255).round().astype(np.uint8)
    if SHOTS[shot]["defenders"]:
        import fb_defenders
        m, _ = fb_defenders.defender_mask(FB / SHOTS[shot]["dir"], 10, 43)
        for f in range(min(n, len(m))):
            if m[f].any():
                al = cv2.GaussianBlur(up720(m[f]).astype(np.float32), (7, 7), 0)[..., None]
                fin[f] = np.clip(al * s720[f] + (1 - al) * fin[f], 0, 255).astype(np.uint8)
    lock = SHOTS[shot]["lock"]
    fin[lock] = s720[lock]
    return fin, valid_cover


def strip(frames, idx, th=180):
    tiles = []
    for f in idx:
        t = cv2.resize(frames[f], (int(th * frames.shape[2] / frames.shape[1]), th), interpolation=cv2.INTER_AREA)
        cv2.putText(t, str(f), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        tiles.append(t)
    return np.hstack(tiles)


STRIP_FRAMES = {"tex": (8, 16, 24, 30, 34, 38, 42, 48, 56, 64), "uwh": (24, 32, 38, 44, 48, 52, 56, 62, 68, 76)}


def cmd_post(a):
    names = a.runs.split(",") if a.runs else sorted(p.parent.name for p in (WS / "runs").glob("*/out.mp4"))
    for name in names:
        d = WS / "runs" / name
        if (d / "final720.mp4").exists() and not a.force:
            continue
        shot, arm = name.split("_")[:2]
        A = np.load(WS / "inputs" / f"{shot}_{arm}" / "warp.npz")["A"]
        s720 = np.load(FB / SHOTS[shot]["dir"] / "assets/source_720.npy")
        raw = read(d / "out.mp4")
        assert raw.shape[1:3] == (CH, CW), raw.shape
        fin, cover = composite(shot, raw, A, s720[:len(raw)])
        write(d / "final720.mp4", fin)
        write(d / "final720_halfspeed.mp4", fin, 8)
        cv2.imwrite(str(d / "strip.jpg"), strip(fin, STRIP_FRAMES[shot])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        (d / "post.json").write_text(json.dumps({"render_cover_of_matte_min": round(min(cover), 4)}))
        print(name, "post", round(min(cover), 4), flush=True)


# ------------------------------------------------------------------------------------------------ metrics
def hf_energy(frames, region):
    """R1 high-frequency energy: mean squared (gray - Gaussian(sigma 1.5)) over region pixels, per frame (720p)."""
    out = []
    for f, r in zip(frames, region):
        if r.sum() < 500:
            out.append(np.nan)
            continue
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), 1.5)
        out.append(float((hp[r] ** 2).mean()))
    return np.array(out)


_R1 = {}


def r1_region(shot):
    """Generated-body region at 720p: frozen bundle generate mask, upscaled nearest, eroded 6 px."""
    if shot not in _R1:
        with np.load(SHOTS[shot]["bundle"] / "bundle.npz") as b:
            g = b["mask"] == 255
        k = np.ones((13, 13), np.uint8)
        _R1[shot] = np.stack([cv2.erode(up720(x), k).astype(bool) for x in g])
    return _R1[shot]


def sharpness(shot, frames):
    reg = r1_region(shot)
    w0, w1 = SHOTS[shot]["window"]
    e = hf_energy(frames[w0:w1], reg[w0:w1])
    return round(float(np.nanmean(e)), 3), [None if not np.isfinite(x) else round(float(x), 2) for x in e]


def cmd_score(a):
    from eval_bench import credibility as cr
    from eval_bench import eval_v2 as ev
    from eval_bench.common import Models
    from eval_bench.score import TaskCtx, score_clip
    models = Models(a.device)
    dst = WS / "scores.json"
    res = json.loads(dst.read_text()) if dst.exists() else {}
    ctx = {}
    for d in sorted(p.parent for p in (WS / "runs").glob("*/final720.mp4")):
        if d.name in res and not a.force:
            continue
        shot, arm, seed = d.name.split("_")
        S = cr.SHOTS[SHOTS[shot]["cr"]]
        if shot not in ctx:
            dd = FB / S["dir"]
            t720 = cr.make_task_720(dd / "assets/task.npz", WS / f"tasks/{shot}_720.npz", dd / "assets/source_720.npy",
                                    S["animal"])
            ref = [f"{dd / 'keyframes/k0.png'}@{80 if S['reverse'] else 0}"]
            ctx[shot] = (TaskCtx(t720, ref, models, animal=S["animal"]), ev.Task(t720), cr.shot_schedule(S), S)
        c1, c2, sched, S = ctx[shot]
        from eval_bench.timing import parse_schedule
        r = score_clip(d / "final720.mp4", c1, sched)
        sm = cr.summarize(r, False)
        g, legs = parse_schedule(sched, c1.n)
        v2, _ = ev.score_v2(d / "final720.mp4", c2, models, legs, with_lpips=False)
        fin = read(d / "final720.mp4")
        sh, sh_pf = sharpness(shot, fin)
        ev_ = r["timing"]["events"]
        res[d.name] = {
            "shot": shot, "arm": arm, "seed": int(seed[1:]), "schedule": sched,
            "onset_err": sm["onset_err"], "arrival_err": sm["arrival_err"], "events": ev_,
            "midpoint_err": [m.get("error_frames") for m in r["timing"].get("midpoints", [])],
            "E_schedule": r["timing"]["E_schedule"], "spill_cam_pct_max": v2.get("spill_cam_pct_max"),
            "spill_cam_oh015": (v2.get("overhang_sens") or {}).get("0.15"),
            "spill_v1_pct_max": r.get("spill_pct_max"), "spill_ladder": v2.get("spill_ladder"), "structural_flag": v2["structural"]["flag"],
            "structural_frames": v2["structural"].get("bad_frames"),
            "sharp_hf": sh, "sharp_hf_per_frame": sh_pf, "pass_strict": sm.get("pass_strict"),
            "failed_strict": sm.get("failed_strict"), "s_hat": r["s_hat"]}
        dst.write_text(json.dumps(res, indent=1, default=str))
        print(d.name, json.dumps({k: res[d.name][k] for k in ("onset_err", "midpoint_err", "spill_cam_pct_max",
                                                               "structural_flag", "sharp_hf")}), flush=True)
    # source reference sharpness (real broadcast inside the same region)
    for shot in SHOTS:
        s720 = np.load(FB / SHOTS[shot]["dir"] / "assets/source_720.npy")
        res[f"_source_{shot}"] = {"sharp_hf": sharpness(shot, s720)[0]}
    dst.write_text(json.dumps(res, indent=1, default=str))


# ------------------------------------------------------------------------------------------------ review sheets / figures
def actor_crop_box(shot, f, pad=1.35):
    """Fixed-size 720p crop around the smoothed carrier (for zoom figures / rider sheets)."""
    with np.load(FB / SHOTS[shot]["dir"] / "assets/task.npz") as t:
        tr = track_actor(t["runner"])
    h = min(H720, pad * float(tr["h"].max()))
    w = h * 0.8
    cx = float(np.clip(tr["cx"][f], w / 2, W720 - w / 2))
    cy = float(np.clip(tr["cy"][f], h / 2, H720 - h / 2))
    return int(cx - w / 2), int(cy - h / 2), int(w), int(h)


def cmd_sheets(a):
    """Rider hand-check sheets: per shot, rows = run (arm x seed), cols = transition frames, 720p actor crops."""
    (WS / "sheets").mkdir(exist_ok=True)
    for shot in SHOTS:
        rows = []
        for arm in ARMS:
            for seed in SEEDS:
                p = WS / "runs" / f"{shot}_{arm}_s{seed}" / "final720.mp4"
                if not p.exists():
                    continue
                fr = read(p)
                tiles = []
                for f in STRIP_FRAMES[shot]:
                    x, y, w, h = actor_crop_box(shot, f)
                    t = cv2.resize(fr[f][y:y + h, x:x + w], (150, int(150 * h / w)), interpolation=cv2.INTER_AREA)
                    cv2.putText(t, str(f), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                    tiles.append(t)
                row = np.hstack(tiles)
                lab = np.full((row.shape[0], 90, 3), 255, np.uint8)
                cv2.putText(lab, f"{arm}", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(lab, f"s{seed}", (4, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                rows.append(np.hstack([lab, row]))
        if rows:
            cv2.imwrite(str(WS / "sheets" / f"riders_{shot}.jpg"), np.vstack(rows)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            print("sheet", shot, len(rows))


def cmd_side(a):
    """Side-by-side full-frame vs canonical (cfit, c22) 720p finals, half speed, one seed per shot."""
    (WS / "review").mkdir(exist_ok=True)
    for spec in a.pairs.split(","):
        shot, seed = spec.split(":")
        clips = []
        for arm in ARMS:
            p = WS / "runs" / f"{shot}_{arm}_s{seed}" / "final720.mp4"
            fr = read(p)
            fr = np.stack([cv2.resize(x, (640, 360), interpolation=cv2.INTER_AREA) for x in fr])
            for i, x in enumerate(fr):
                cv2.putText(x, f"{arm} s{seed} f{i}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            clips.append(fr)
        n = min(len(c) for c in clips)
        side = np.concatenate([c[:n] for c in clips], 2)
        write(WS / "review" / f"side_{shot}_s{seed}_full_vs_canonical_halfspeed.mp4", side, 8)
        print("side", shot, seed)


def cmd_zoom(a):
    """Zoom-crop figure: 720p actor crops at 3 transition frames, rows = arms, for one seed per shot."""
    DELIV.mkdir(parents=True, exist_ok=True)
    blocks = []
    for spec in a.pairs.split(","):
        shot, seed, frames = spec.split(":")
        frames = [int(x) for x in frames.split("/")]
        rows = []
        for arm in ARMS:
            fr = read(WS / "runs" / f"{shot}_{arm}_s{seed}" / "final720.mp4")
            tiles = []
            for f in frames:
                x, y, w, h = actor_crop_box(shot, f, pad=1.1)
                tiles.append(cv2.resize(fr[f][y:y + h, x:x + w], (300, int(300 * h / w)), interpolation=cv2.INTER_CUBIC))
            row = np.hstack(tiles)
            lab = np.full((row.shape[0], 110, 3), 255, np.uint8)
            cv2.putText(lab, arm, (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            cv2.putText(lab, f"{shot} s{seed}", (6, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            rows.append(np.hstack([lab, row]))
        hdr = np.full((28, rows[0].shape[1], 3), 255, np.uint8)
        cv2.putText(hdr, f"{shot}: 720p zoom crops, frames {frames}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        blocks.append(np.vstack([hdr] + rows))
    wmax = max(b.shape[1] for b in blocks)
    blocks = [np.pad(b, ((0, 10), (0, wmax - b.shape[1]), (0, 0)), constant_values=255) for b in blocks]
    img = np.vstack(blocks)
    cv2.imwrite(str(WS / "fig_ws_e2_zoom.png"), img[:, :, ::-1])
    shutil.copy(WS / "fig_ws_e2_zoom.png", DELIV / "fig_ws_e2_zoom.png")
    print("zoom fig", img.shape)


def cmd_table(a):
    """scores.json + hand_check.json -> ws_e2_table.json / .md + fig_ws_e2_metrics.png (paired by seed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc = json.loads((WS / "scores.json").read_text())
    hc = json.loads((WS / "hand_check.json").read_text())
    arms_t = ARMS + ("c22lin", "cfitlin")  # *lin = v1 canonical arms with the bilinear forward warp (superseded)
    plans = {f"{sh}_{arm}": json.loads((WS / "inputs" / f"{sh}_{arm}" / "plan.json").read_text())
             for sh in SHOTS for arm in arms_t[1:] if (WS / "inputs" / f"{sh}_{arm}" / "plan.json").exists()}
    rows, out = [], {}
    for shot in SHOTS:
        for arm in arms_t:
            rs = [sc[f"{shot}_{arm}_s{s}"] for s in SEEDS if f"{shot}_{arm}_s{s}" in sc]
            if not rs or any(f"{shot}_{arm}_s{r['seed']}" not in hc for r in rs):
                continue
            base = [sc[f"{shot}_full_s{r['seed']}"]["sharp_hf"] for r in rs]
            ab = lambda xs: [abs(x) for x in xs if x is not None]  # noqa: E731
            mids = ab([m for r in rs for m in r["midpoint_err"]])
            ons = ab([r["onset_err"] for r in rs])
            zoom = 1.0 if arm == "full" else float(np.mean(plans[f"{shot}_{arm}"]["zoom_vs_full"]))
            d = {"n": len(rs), "zoom": round(zoom, 3), "sharp_hf": round(float(np.mean([r["sharp_hf"] for r in rs])), 2),
                 "sharp_vs_full": round(float(np.mean([r["sharp_hf"] / b for r, b in zip(rs, base)])), 3),
                 "riders": sum(bool(hc[f"{shot}_{arm}_s{r['seed']}"]["rider"]) for r in rs),
                 "onset_abs": round(float(np.mean(ons)), 2) if ons else None,
                 "onset_signed": [r["onset_err"] for r in rs],
                 "mid_abs": round(float(np.mean(mids)), 2) if mids else None,
                 "mid_signed": [r["midpoint_err"][0] if r["midpoint_err"] else None for r in rs],
                 "E_schedule": round(float(np.mean([r["E_schedule"] for r in rs])), 3),
                 "spill_cam": round(float(np.mean([r["spill_cam_pct_max"] for r in rs])), 2),
                 "spill_cam_oh015": round(float(np.mean([r["spill_cam_oh015"] for r in rs if r["spill_cam_oh015"] is not None])), 2),
                 "structural": sum(bool(r["structural_flag"]) for r in rs),
                 "pass_strict": sum(bool(r["pass_strict"]) for r in rs)}
            out[f"{shot}_{arm}"] = d
            rows.append(f"| {shot} | {arm} | {d['zoom']} | {d['sharp_hf']} | {d['sharp_vs_full']} | {d['riders']}/{d['n']} | "
                        f"{d['onset_abs']} ({', '.join(str(x) for x in d['onset_signed'])}) | "
                        f"{d['mid_abs']} ({', '.join(str(x) for x in d['mid_signed'])}) | {d['E_schedule']} | "
                        f"{d['spill_cam_oh015']} | {d['structural']}/{d['n']} |")
    src = {k: v for k, v in sc.items() if k.startswith("_source")}
    hdr = ("| shot | arm | actor zoom vs full | R1 HF energy (720p) | HF vs full (paired) | riders (eye) | |onset err| f "
           "(signed per seed) | |midpoint err| f (signed) | E_schedule | spill_cam % (oh 0.15) | structural flag |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|")
    md = hdr + "\n" + "\n".join(rows) + "\n\nSource 720p HF energy in the same region: " + \
        ", ".join(f"{k[8:]} {v['sharp_hf']}" for k, v in src.items()) + "\n"
    (WS / "ws_e2_table.md").write_text(md)
    (WS / "ws_e2_table.json").write_text(json.dumps(out, indent=1))
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    cols = {"full": "#7f7f7f", "c22": "#d62728", "cfit": "#1f77b4"}
    for i, (key, title) in enumerate([("sharp_vs_full", "R1 HF energy vs full (720p)"), ("riders", "riders (by eye, of 4)"),
                                      ("mid_abs", "|midpoint error| (frames)"), ("spill_cam_oh015", "spill_cam % (oh 0.15)")]):
        for j, shot in enumerate(SHOTS):
            for k, arm in enumerate(ARMS):
                v = out.get(f"{shot}_{arm}", {}).get(key)
                if v is not None:
                    ax[i].bar(j * 4 + k, v, color=cols[arm], label=arm if j == 0 else None)
        ax[i].set_xticks([1, 5])
        ax[i].set_xticklabels(list(SHOTS))
        ax[i].set_title(title, fontsize=10)
        ax[i].spines[["top", "right"]].set_visible(False)
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("WS-E2 canonical stabilization vs full-frame (lx2v4, seeds 0-3; full = frozen recipe, c22 = 2.2x context "
                 "window, cfit = tightest window containing all edits)", fontsize=10)
    fig.tight_layout()
    fig.savefig(WS / "fig_ws_e2_metrics.png", dpi=130)
    DELIV.mkdir(parents=True, exist_ok=True)
    shutil.copy(WS / "fig_ws_e2_metrics.png", DELIV / "fig_ws_e2_metrics.png")
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--shots", default="tex,uwh")
    p.add_argument("--arms", default="full,c22,cfit")
    j = sub.add_parser("jobs")
    j.add_argument("--shots", default="tex,uwh")
    j.add_argument("--arms", default="full,c22,cfit")
    r = sub.add_parser("render")
    r.add_argument("--gpu", required=True)
    r.add_argument("--jobs", default=str(WS / "jobs.json"))
    q = sub.add_parser("post")
    q.add_argument("--runs")
    q.add_argument("--force", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--device", default="cuda")
    s.add_argument("--force", action="store_true")
    sub.add_parser("sheets")
    sd = sub.add_parser("side")
    sd.add_argument("--pairs", default="tex:0,uwh:0")
    z = sub.add_parser("zoom")
    z.add_argument("--pairs", default="tex:0:30/38/48,uwh:0:44/52/62")
    sub.add_parser("table")
    a = ap.parse_args()
    {"table": cmd_table, "prep": cmd_prep, "jobs": cmd_jobs, "render": cmd_render, "post": cmd_post, "score": cmd_score,
     "sheets": cmd_sheets, "side": cmd_side, "zoom": cmd_zoom}[a.cmd](a)


if __name__ == "__main__":
    main()

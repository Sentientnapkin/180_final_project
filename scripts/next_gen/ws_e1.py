#!/usr/bin/env python3
"""Workstream E1 (next-gen phase 2): dense geometric proxy -> VACE refinement (Beach, lx2v4).

The frozen beach recipe (frontier_r2 hf_soft_k4t50 = B5) conditions VACE on SPARSE anchors: source locks f0-4 /
f44-48, partial Qwen key locks k1-k4 at f13/21/28/37, and neutral gray (128) everywhere the mask says "generate".
E1 fills that gray with a CONTINUOUS rough proxy of the transformation, built classically:

  proxy  anchors  A = [src f4 | k1 f13 | k2 f21 | k3 f28 | k4 f37 | src f44]; between two anchors a -> b, frame f:
         subject(a), subject(b) brought to frame f (source side = the LIVE source runner at f, i.e. real gait; a key
         side = the key's subject (|key - plate| > 28) moved with the source runner box, ws_d.retime_key's affine),
         N arc-length contour landmarks per silhouette (cyclic start aligned), interpolated L_t = (1-t) L_a + t L_b
         (t = smoothstep), both subjects MLS-warped onto L_t with morph/stage3/warp.warp_rgba, colours alpha-blended,
         silhouette = the filled interpolated contour (one body by construction), composited over clean_plate[f].
  encode only the bundle's generate pixels (mask == 255) are rewritten; locks / mask / regions are untouched:
         sil   soft layout mask: 128 - depth * blur(silhouette)                      (no texture at all)
         edge  Canny of the (lightly blurred) proxy frame + the silhouette outline, white 2 px on gray 128
         blur  128 + strength * (GaussianBlur(proxy, sigma) - 128)  (heavy blur, half strength)

  ws_e1.py proxy                           proxy.npz + previews (CPU)
  ws_e1.py bundles                         bundles/<enc>/{bundle,regions}.npz + conditioning sheets (CPU)
  ws_e1.py render --gpu G [--arms ..] [--seeds ..] [--preset lx2v4|lx2v8]
  ws_e1.py link                            baseline (WS-A lx2v4 / lx2v8 frozen recipe) run dirs as symlinks
  ws_e1.py score [--device cuda]           eval-bench strict + structural per run
  ws_e1.py report                          table, figure, strips, half-speed / stacked mp4s
  ws_e1.py e3prep                          E3: Stage 2 pose -> Stage 4 tau -> per-token slot maps (e3_tau.npz)
  ws_e1.py render --arms e3o20,e3o20+edge  E3 renders (per-token J3 wave; '+enc' = on an E1 proxy bundle)
Run from scripts/ after `source env_gpu.sh G`.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPO = SCRIPTS.parent
for p in (SCRIPTS, SCRIPTS / "speed", SCRIPTS / "football", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

WORK = Path("/data/backups/rganapa/Sebastian")
MR = WORK / "morph_runs"
OUT = MR / "next_gen_opt/phase2_algorithms/ws_e1"
DELIV = REPO / "deliverables/next_gen/ws_e1"
FR2 = MR / "visual_experiments/frontier_r2"
FROZEN = FR2 / "beach/bundles/hf_soft_k4t50"
WSA = MR / "next_gen_opt/phase1_mechanisms/ws_a/runs/beach"
SEEDS = (0, 1, 2, 3, 23)
ENCODINGS = ("sil", "edge", "blur")
ANCHORS = ((4, "src"), (13, 1), (21, 2), (28, 3), (37, 4), (44, "src"))  # (frame, key index | source)
N_LM = 96
SPEC = "sched_sym_242"
ENC_PARAMS = dict(sil_depth=88, sil_sigma=6.0, edge_lo=40, edge_hi=110, edge_pre_sigma=1.5, edge_px=2,
                  blur_sigma=12.0, blur_strength=0.5)


# ---------------------------------------------------------------------------------------------- pure helpers
def smoothstep(x):
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def segment_of(f, anchors=ANCHORS):
    """(i, t_lin): frame f lies in [anchors[i], anchors[i+1]); t_lin in [0, 1). None outside the anchor span."""
    fr = [a[0] for a in anchors]
    if f < fr[0] or f >= fr[-1]:
        return None
    i = int(np.searchsorted(fr, f, side="right") - 1)
    return i, (f - fr[i]) / (fr[i + 1] - fr[i])


def resample_closed(pts, n):
    """n points equally spaced by arc length along a closed polyline pts [K,2] (starting at pts[0])."""
    pts = np.asarray(pts, np.float64)
    loop = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(loop, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return np.repeat(pts[:1], n, 0)
    s = np.linspace(0.0, cum[-1], n, endpoint=False)
    return np.stack([np.interp(s, cum, loop[:, 0]), np.interp(s, cum, loop[:, 1])], 1)


def _norm(c):
    c = np.asarray(c, np.float64)
    ctr = c.mean(0)
    h = max(np.ptp(c[:, 1]), 1.0)
    return (c - ctr) / h


def align_cyclic(a, b):
    """Cyclic shift of b (same orientation, same n) minimizing the normalized (centroid / height) L2 to a."""
    na, nb = _norm(a), _norm(b)
    costs = [np.sum((na - np.roll(nb, -k, 0)) ** 2) for k in range(len(b))]
    k = int(np.argmin(costs))
    return np.roll(np.asarray(b), -k, 0), k


def mask_contour(mask, n=N_LM):
    """Largest outer contour of a boolean mask, resampled to n arc-length points (OpenCV orientation)."""
    import cv2
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise ValueError("empty mask")
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    return resample_closed(c, n)


def fill_contour(pts, shape):
    import cv2
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return m.astype(bool)


def encode_sil(base, gen, sil, depth=88, sigma=6.0):
    """Generate pixels -> gray 128 darkened by a blurred silhouette (layout-only, no texture)."""
    import cv2
    a = cv2.GaussianBlur(sil.astype(np.float32), (0, 0), sigma)
    v = np.clip(128.0 - depth * a, 0, 255).astype(np.uint8)
    out = base.copy()
    out[gen] = np.repeat(v[..., None], 3, 2)[gen]
    return out


def encode_edges(base, gen, frame, sil, lo=40, hi=110, pre_sigma=1.5, px=2):
    """Generate pixels -> gray 128 with white Canny edges of the blurred proxy + the silhouette outline."""
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (0, 0), pre_sigma)
    e = cv2.Canny(g, lo, hi) > 0
    cs, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ol = np.zeros(sil.shape, np.uint8)
    cv2.drawContours(ol, cs, -1, 1, 1)
    e = e | (ol > 0)
    if px > 1:
        e = cv2.dilate(e.astype(np.uint8), np.ones((px, px), np.uint8)) > 0
    v = np.where(e, 255, 128).astype(np.uint8)
    out = base.copy()
    out[gen] = np.repeat(v[..., None], 3, 2)[gen]
    return out


def encode_blur(base, gen, frame, sigma=12.0, strength=0.5):
    """Generate pixels -> heavily blurred proxy RGB pulled toward gray 128 (low pixel-level strength)."""
    import cv2
    b = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), sigma)
    v = np.clip(128.0 + strength * (b - 128.0), 0, 255).round().astype(np.uint8)
    out = base.copy()
    out[gen] = v[gen]
    return out


def encode(enc, base, gen, frame, sil, p=ENC_PARAMS):
    if enc == "sil":
        return encode_sil(base, gen, sil, p["sil_depth"], p["sil_sigma"])
    if enc == "edge":
        return encode_edges(base, gen, frame, sil, p["edge_lo"], p["edge_hi"], p["edge_pre_sigma"], p["edge_px"])
    if enc == "blur":
        return encode_blur(base, gen, frame, p["blur_sigma"], p["blur_strength"])
    raise KeyError(enc)


# ---------------------------------------------------------------------------------------------- proxy
def load_beach():
    import cv2
    from eval_bench.baselines.tasks import TASKS
    with np.load(TASKS["beach"]["task"]) as t:
        T = {k: t[k] for k in ("source", "clean_plate")}
    with np.load(FROZEN / "regions.npz") as r:
        r1 = r["r1"].astype(bool)
    kd = FR2 / "beach/keyframes_halfface"
    H, W = T["source"].shape[1:3]
    keys = {}
    for i in range(1, 5):
        im = cv2.cvtColor(cv2.imread(str(kd / f"k{i}.png")), cv2.COLOR_BGR2RGB)
        keys[i] = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) if im.shape[:2] != (H, W) else im
    return T, r1, keys


def _clean(m):
    import cv2
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m.astype(bool)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def mirror_cut_row(mask, k=40, min_iou=0.35):
    """Ground line of a subject standing on a mirror (wet sand): the row y (lowest 40% of the mask) maximizing the
    IoU between the k rows above y flipped vertically and the k rows below y. None if no row mirrors well."""
    ys = np.flatnonzero(mask.any(1))
    if len(ys) < 2 * k:
        return None
    y0, y1 = ys[0], ys[-1]
    best, by = 0.0, None
    for y in range(max(int(y0 + 0.6 * (y1 - y0)), int(y0) + k), min(int(y1), mask.shape[0]) - k + 1):
        up, dn = mask[y - k:y][::-1], mask[y:y + k]
        u = np.logical_or(up, dn).sum()
        iou = np.logical_and(up, dn).sum() / u if u else 0.0
        if iou > best:
            best, by = iou, y
    return by if best >= min_iou else None


def key_subject(key, plate_f, threshold=28):
    """(rgb, mask) of a key's subject: largest component of |key - plate| > threshold (bundle lock threshold),
    with the wet-sand reflection the Qwen keys add under the body cut at the mirror line."""
    from build_beach_bundle import animal_fg
    m = _clean(animal_fg(key[None], plate_f[None], threshold=threshold)[0])
    if m[-8:].any():  # the body's component runs into its reflection down to the frame bottom
        y = mirror_cut_row(m)
        if y is not None:
            m[y + 2:] = False
            m = _clean(m)
    return key, m


def move_subject(rgb, mask, track, fc, fn):
    """ws_d.retime_key's affine: follow the source runner box (cx, foot, height) from frame fc to fn."""
    import cv2
    if fc == fn:
        return rgb, mask
    cx, foot, h = track
    s = float(np.clip(h[fn] / max(h[fc], 1.0), 0.8, 1.25))
    M = np.array([[s, 0, cx[fn] - s * cx[fc]], [0, s, foot[fn] - s * foot[fc]]], np.float32)
    H, W = mask.shape
    wr = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wm = cv2.warpAffine(mask.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    return wr, wm


def build_proxy(n=49, method="mls"):
    """Proxy RGB [n,H,W,3] uint8, silhouette [n,H,W] bool, per-frame info."""
    from morph.stage3.warp import warp_rgba
    from next_gen.ws_d import runner_track
    T, r1, keys = load_beach()
    src, plate = T["source"], T["clean_plate"]
    H, W = src.shape[1:3]
    track = runner_track(r1)
    ksub = {i: key_subject(keys[i], plate[f]) for f, i in ANCHORS if i != "src"}
    kframe = {i: f for f, i in ANCHORS if i != "src"}
    rgb = src.copy()
    sil = r1.copy()
    info = []
    for f in range(n):
        seg = segment_of(f)
        if seg is None:
            info.append({"f": f, "kind": "source"})
            continue
        i, tl = seg
        (fa, ia), (fb, ib) = ANCHORS[i], ANCHORS[i + 1]
        if tl == 0 and ia != "src":  # exactly a key frame: the key itself
            k_rgb, k_m = ksub[ia]
            rgb[f] = np.where(k_m[..., None], k_rgb, plate[f])
            sil[f] = k_m
            info.append({"f": f, "kind": f"k{ia}"})
            continue
        t = float(smoothstep(tl))

        def subj(idx):
            if idx == "src":
                return src[f], _clean(r1[f])
            kr, km = ksub[idx]
            return move_subject(kr, km, track, kframe[idx], f)
        (ra, ma), (rb, mb) = subj(ia), subj(ib)
        ca = mask_contour(ma)
        cb, shift = align_cyclic(ca, mask_contour(mb))
        lt = (1 - t) * ca + t * cb
        wa = warp_rgba(np.dstack([ra, ma.astype(np.uint8) * 255]), ca.astype(np.float32), lt.astype(np.float32),
                       (H, W), method=method)
        wb = warp_rgba(np.dstack([rb, mb.astype(np.uint8) * 255]), cb.astype(np.float32), lt.astype(np.float32),
                       (H, W), method=method)
        aa, ab = wa[..., 3:4] / 255.0 * (1 - t), wb[..., 3:4] / 255.0 * t
        den = aa + ab
        col = (wa[..., :3] * aa + wb[..., :3] * ab) / np.maximum(den, 1e-6)
        s = fill_contour(lt, (H, W))
        hole = s & (den[..., 0] < 1e-3)
        if (~hole & s).any():
            col[hole] = col[s & ~hole].mean(0)
        fr = plate[f].astype(np.float64)
        fr[s] = col[s]
        rgb[f] = np.clip(fr, 0, 255).astype(np.uint8)
        sil[f] = s
        info.append({"f": f, "kind": "morph", "a": str(ia), "b": str(ib), "t": round(t, 3), "shift": shift,
                     "area": int(s.sum())})
    return rgb, sil, info


def cmd_proxy(a):
    from eval_bench.common import write_clip
    t0 = time.monotonic()
    rgb, sil, info = build_proxy(method=a.method)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "proxy.npz", rgb=rgb, sil=sil)
    (OUT / "proxy_info.json").write_text(json.dumps({"anchors": [list(map(str, x)) for x in ANCHORS],
                                                     "n_landmarks": N_LM, "warp": a.method, "frames": info,
                                                     "sec": round(time.monotonic() - t0, 1)}, indent=1))
    prev = OUT / "proxy_preview"
    prev.mkdir(exist_ok=True)
    write_clip(prev / "proxy_rgb.mp4", rgb, fps=16)
    write_clip(prev / "proxy_rgb_halfspeed.mp4", np.repeat(rgb, 2, 0), fps=16)
    sheet(rgb, prev / "proxy_sheet.jpg", sil=sil)
    print(json.dumps({"proxy_sec": round(time.monotonic() - t0, 1)}))


def sheet(frames, path, sil=None, every=None, idx=None, label=""):
    import cv2
    idx = idx if idx is not None else list(range(5, 45, every or 3))
    tiles = []
    for f in idx:
        im = frames[f].copy()
        if sil is not None:
            cs, _ = cv2.findContours(sil[f].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, (255, 60, 0), 2)
        im = cv2.resize(im, (277, 160), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"{label}f{f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        tiles.append(im)
    while len(tiles) % 7:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 7]) for i in range(0, len(tiles), 7)]
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ---------------------------------------------------------------------------------------------- bundles
def bundle_dir(enc):
    return OUT / "bundles" / enc


def cmd_bundles(a):
    import shutil
    from eval_bench.common import write_clip
    from morph_study_bundle import write_npz
    with np.load(OUT / "proxy.npz") as z:
        rgb, sil = z["rgb"], z["sil"]
    with np.load(FROZEN / "bundle.npz") as z:
        video, mask, metadata = z["video"], z["mask"], z["metadata"]
    gen = mask == 255
    assert (video[gen] == 128).all(), "frozen generate pixels must be neutral gray"
    for enc in ENCODINGS:
        d = bundle_dir(enc)
        d.mkdir(parents=True, exist_ok=True)
        v = np.stack([encode(enc, video[f], gen[f], rgb[f], sil[f]) for f in range(len(video))])
        assert np.array_equal(v[~gen], video[~gen]), "locks must be untouched"
        write_npz(d / "bundle.npz", video=v, mask=mask, metadata=metadata)
        shutil.copy(FROZEN / "regions.npz", d / "regions.npz")
        (d / "encoding.json").write_text(json.dumps({"encoding": enc, "params": ENC_PARAMS,
                                                     "generate_pct": round(100 * float(gen.mean()), 3)}, indent=1))
        sheet(v, d / "conditioning.jpg", label=f"{enc} ")
        write_clip(OUT / "proxy_preview" / f"cond_{enc}.mp4", v, fps=16)
        print(enc, "written", flush=True)
    sheet(video, OUT / "proxy_preview" / "cond_frozen.jpg", label="frozen ")


# ---------------------------------------------------------------------------------------------- E3 (stretch)
# Stage 4 geodesic onset field -> per-token J-3way prompt weights. tau(x, y, t) in [0, 1] (0 = transforms first:
# nose / paws; 1 = last: spine / pelvis) from Stage 2 pose (mask heuristic on the source runner R1, coco ->
# canonical) and Stage 4 compute_skeleton_tau. Each subject token p in slot s reads the frozen J3 slot table at
# s' = s + offset * L * (1 - 2 tau(p, s)), L = outbound transition length in slots (f4 -> f21 = 4.25 slots), so
# early regions lead and late regions lag by up to offset * L slots (offset 0.15-0.25 = a 15-25% regional wave).
E3_L_SLOTS = 17 / 4.0
TOK = (30, 52)  # 480/16 x 832/16 DiT tokens per latent slot


def slot_frames(n=49):
    """Frames feeding each Wan latent slot (slot 0 = frame 0, slot k = frames 4k-3 .. 4k)."""
    return [[0]] + [list(range(4 * k - 3, 4 * k + 1)) for k in range(1, (n - 1) // 4 + 1)]


def shifted_rows(table, pos):
    """Linear interpolation of slot-table rows [S, C] at fractional slot positions pos (clamped)."""
    table = np.asarray(table, np.float64)
    pos = np.clip(np.asarray(pos, np.float64), 0, len(table) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(table) - 1)
    f = (pos - lo)[..., None]
    return table[lo] * (1 - f) + table[hi] * f


def e3_token_table(table, tau, region, offset, L=E3_L_SLOTS):
    """table [S, C] slot weights; tau / region [S, h, w] -> per-token weights [S*h*w, C] (slot-major, row-major)."""
    S, h, w = tau.shape
    base = np.arange(S, dtype=np.float64)[:, None, None]
    pos = base + offset * L * (1.0 - 2.0 * np.asarray(tau, np.float64)) * np.asarray(region, np.float64)
    out = shifted_rows(table, pos.reshape(-1))
    return out.reshape(S * h * w, -1)


def cmd_e3prep(a):
    import cv2
    from morph.stage2.correspondence import coco_to_canonical
    from morph.stage2.pose import estimate_human_pose
    from morph.stage4.geodesic import compute_skeleton_tau
    from eval_bench.baselines.tasks import TASKS
    with np.load(TASKS["beach"]["task"]) as t:
        src = t["source"]
    with np.load(FROZEN / "regions.npz") as r:
        r1, cor = r["r1"].astype(bool), r["corridor"].astype(bool)
    pose = estimate_human_pose(src, r1, backend="heuristic")
    can, facing = coco_to_canonical(pose.keypoints, facing="right")
    H, W = r1.shape[1:]
    tau_f = np.stack([compute_skeleton_tau(can[f], (H, W)) for f in range(len(src))])
    sf = slot_frames(len(src))
    tau = np.stack([cv2.resize(tau_f[fr].mean(0), TOK[::-1], interpolation=cv2.INTER_AREA) for fr in sf])
    reg = np.stack([cv2.resize(cor[fr].any(0).astype(np.float32), TOK[::-1], interpolation=cv2.INTER_AREA) > 0.15
                    for fr in sf])
    np.savez_compressed(OUT / "e3_tau.npz", tau=tau.astype(np.float32), region=reg, tau_frames=tau_f.astype(np.float16),
                        canonical=can, backend=pose.backend)
    tiles = []
    for f in (4, 9, 13, 21, 28, 33, 37, 41):
        im = src[f].copy()
        hm = cv2.applyColorMap((tau_f[f] * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
        m = cor[f]
        im[m] = (0.45 * im[m] + 0.55 * hm[m]).astype(np.uint8)
        for x, y in can[f]:
            cv2.circle(im, (int(x), int(y)), 4, (255, 255, 255), -1)
        im = cv2.resize(im, (277, 160), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"tau f{f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        tiles.append(im)
    cv2.imwrite(str(OUT / "proxy_preview" / "e3_tau.jpg"), cv2.cvtColor(np.vstack([np.hstack(tiles[:4]),
                                                                                   np.hstack(tiles[4:])]),
                                                                          cv2.COLOR_RGB2BGR))
    print(json.dumps({"pose_backend": pose.backend, "facing": facing, "tau_slots": list(tau.shape),
                      "region_tokens": int(reg.sum())}))


def install_e3_blend(offset):
    """anchored.StaticBlend -> per-token J3 weights (slot table recovered from the repeated token weights)."""
    import torch
    import anchored
    z = np.load(OUT / "e3_tau.npz")
    tau, reg = z["tau"], z["region"]
    base_cls = getattr(anchored, "_ws_e1_base_blend", anchored.StaticBlend)
    anchored._ws_e1_base_blend = base_cls

    class E3Blend(base_cls):
        def __init__(self, base, token_weights, text_len, conditions):
            S = tau.shape[0]
            tw = token_weights.float().cpu().numpy()
            per = tw.shape[0] // S
            assert per == TOK[0] * TOK[1], (tw.shape, S)
            table = tw.reshape(S, per, -1)[:, 0]
            new = e3_token_table(table, tau, reg, offset)
            token_weights = torch.as_tensor(new.astype(np.float32)).to(token_weights.device)
            super().__init__(base, token_weights, text_len, conditions)
    anchored.StaticBlend = E3Blend if offset else base_cls


def parse_arm(arm):
    """'edge' -> ('edge', 0); 'e3o20' -> (None, 0.20); 'e3o20+edge' -> ('edge', 0.20)."""
    enc, off = None, 0.0
    for part in arm.split("+"):
        if part.startswith("e3o"):
            off = int(part[3:]) / 100.0
        else:
            enc = part
    return enc, off


# ---------------------------------------------------------------------------------------------- render
def run_dir(arm, seed):
    return OUT / "runs" / f"{arm}_s{seed}"


def run_argv(enc, seed, steps):
    from eval_bench.baselines.render import beach_argv
    argv = beach_argv(seed, steps)
    if enc is not None:
        b = bundle_dir(enc)
        argv[argv.index("--bundle") + 1] = str(b / "bundle.npz")
        argv[argv.index("--regions") + 1] = str(b / "regions.npz")
    return argv


def install_proxy_loader():
    """run_vace_anchored.load_inputs asserts the VACE inpainting invariant (RGB under generate == 128). E1 rewrites
    exactly those pixels, so: validate / load everything from the FROZEN bundle (same mask, regions, locks), then
    swap in the encoded video after checking that mask and every preserved pixel are identical."""
    import run_vace_anchored as rva
    if getattr(rva.load_inputs, "_ws_e1", False):
        return
    orig = rva.load_inputs

    def load_inputs(args):
        b = Path(args.bundle)
        if b.parent.parent != OUT / "bundles":
            return orig(args)
        args.bundle = str(FROZEN / "bundle.npz")
        try:
            inp = orig(args)
        finally:
            args.bundle = str(b)
        with np.load(b) as z, np.load(FROZEN / "bundle.npz") as fz:
            v, m, fv, fm = z["video"], z["mask"], fz["video"], fz["mask"]
        if not np.array_equal(m, fm) or not np.array_equal(v[m == 0], fv[m == 0]):
            raise ValueError("E1 bundle must share the frozen mask and locks")
        if inp["video"].shape != v.shape:
            raise ValueError("E1 bundles are native 832x480 only")
        inp["video"] = v
        return inp
    load_inputs._ws_e1 = True
    rva.load_inputs = load_inputs


def cmd_render(a):
    import torch
    from dataclasses import replace
    import anchored
    import engine as eng
    from eval_bench.baselines.render import write_mp4
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    install_proxy_loader()
    e = eng.Engine(str(MR / "speed/_cache"), compile=a.compile, lora=anchored.LORA)
    r = anchored.AnchoredRenderer(e)
    knobs, _ = anchored.PRESETS[a.preset]
    opts = replace(eng.RenderOptions(), **knobs)
    warmed = not a.compile
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else SEEDS
    arms = a.arms.split(",") if a.arms else ENCODINGS
    sfx = "" if a.preset == "lx2v4" else f"_{a.preset}"
    for seed in seeds:
        for enc in arms:
            d = run_dir(enc + sfx, seed)
            if (d / "out.mp4").exists():
                continue
            if (OUT / "STOP").exists():
                return
            try:
                enc_b, off = parse_arm(enc)
                install_e3_blend(off)
                args = anchored.parse_anchored(run_argv(enc_b, seed, opts.steps))
                if not warmed:
                    r.render(args, opts, None)
                    warmed = True
                torch.cuda.reset_peak_memory_stats()
                t0 = time.monotonic()
                frames, st = r.render(args, opts, None)
                st.update(arm=enc + sfx, encoding=enc_b, e3_offset=off, seed=seed, gpu=a.gpu,
                          wall=round(time.monotonic() - t0, 1), compile=a.compile, preset=a.preset,
                          bundle=str(bundle_dir(enc_b)) if enc_b else str(FROZEN),
                          peak_vram_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
                d.mkdir(parents=True, exist_ok=True)
                write_mp4(d / "out.mp4", eng.to_uint8(frames) if frames.dtype != np.uint8 else frames)
                (d / "log.json").write_text(json.dumps(st, indent=1, default=str))
                print(json.dumps({"run": d.name, "render_sec": st.get("render_sec")}), flush=True)
            except Exception:
                traceback.print_exc()
                print(json.dumps({"job": [enc, seed], "error": traceback.format_exc()[-600:]}), flush=True)


def cmd_link(a):
    """Controls = WS-A's frozen-recipe renders on identical seeds (lx2v4 none == B5 recipe; lx2v8 none)."""
    for arm, src in (("base", "lx2v4_cfg1_none"), ("lx2v8", "lx2v8_cfg1_none")):
        for seed in SEEDS:
            s = WSA / f"{src}_s{seed}"
            d = run_dir(arm, seed)
            d.mkdir(parents=True, exist_ok=True)
            for f in ("out.mp4", "log.json"):
                if (s / f).exists() and not (d / f).exists():
                    (d / f).symlink_to(s / f)
    print("linked")


# ---------------------------------------------------------------------------------------------- score
ARMS_ALL = ("base", "sil", "edge", "blur", "lx2v8", "sil_lx2v8", "edge_lx2v8", "blur_lx2v8")
STACK_ARMS = ("base", "sil", "edge", "blur", "lx2v8")
E3_ARMS = ("base", "e3o15", "e3o25", "edge", "e3o20+edge")


def all_runs():
    for arm in sorted({p.name.rsplit("_s", 1)[0] for p in (OUT / "runs").glob("*_s*")}):
        for seed in SEEDS:
            if (run_dir(arm, seed) / "out.mp4").exists():
                yield arm, seed


def cmd_score(a):
    from eval_bench import structural as ST
    from eval_bench.baselines.fair import summarize
    from eval_bench.baselines.tasks import TASKS
    from eval_bench.common import Models, read_clip, write_clip
    from eval_bench.eval_v2 import Task as V2Task, load_clip
    from eval_bench.metrics import composite
    from eval_bench.score import TaskCtx, score_clip
    models = Models(a.device)
    t = TASKS["beach"]
    ctx = TaskCtx(t["task"], t["score_refs"], models, animal=t["animal"])
    vt = V2Task(t["task"])
    for arm, seed in all_runs():
        d = run_dir(arm, seed)
        if (d / "score.json").exists() and not a.force:
            continue
        out, _ = read_clip(d / "out.mp4", size=(ctx.w, ctx.h))
        write_clip(d / "comp.mp4", composite(out, ctx.src, ctx.reg["r3"]))
        rec = {"arm": arm, "seed": seed, "spec": SPEC}
        for tag, p in (("native", d / "out.mp4"), ("comp", d / "comp.mp4")):
            r = score_clip(p, ctx, SPEC)
            (d / f"score_{tag}.json").write_text(json.dumps(r, indent=1))
            rec[tag] = summarize(r, True)
            rec[tag]["s_hat"] = r["s_hat"]
        fg = ST.generated_fg(load_clip(d / "out.mp4", vt), vt.plate, vt.allowed, vt.reg["geo"], vt.height,
                             vt.nontarget)
        sd = ST.detect(fg, vt.height, allowed=vt.allowed)
        rec["structural"] = {k: sd.get(k) for k in ("flag", "fired", "bad_runs")}
        (d / "score.json").write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
                                                 else str(o)))
        print(arm, seed, "pass", rec["comp"]["pass"], rec["comp"]["n_ok"], "struct", sd.get("flag"), flush=True)


# ---------------------------------------------------------------------------------------------- report
def load_scores():
    rows = {}
    for arm, seed in all_runs():
        p = run_dir(arm, seed) / "score.json"
        if p.exists():
            rows[(arm, seed)] = json.loads(p.read_text())
    return rows


def label_frame(im, txt, color=(255, 255, 255)):
    import cv2
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(im, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return im


def run_review(arm, seed):
    """Per-run half-speed mp4 + 4-frame-stride strip."""
    import cv2
    from eval_bench.common import read_clip, write_clip
    d = run_dir(arm, seed)
    fr, _ = read_clip(d / "out.mp4")
    write_clip(d / "review_halfspeed.mp4", np.repeat(np.stack([label_frame(x, f"{arm} s{seed} f{i:02d}")
                                                               for i, x in enumerate(fr)]), 2, 0), fps=16)
    tiles = []
    for f in range(1, 49, 3):
        t = cv2.resize(fr[f], (208, 120), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"f{f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(t)
    cv2.imwrite(str(d / "strip.jpg"), cv2.cvtColor(np.vstack([np.hstack(tiles[:8]), np.hstack(tiles[8:])]),
                                                   cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def seed_sheet(seed, arms, path, f0=5, f1=45, step=3):
    """Rows = arms, cols = frames f0..f1 (hand-check contact sheet)."""
    import cv2
    from eval_bench.common import read_clip
    rows = []
    for arm in arms:
        if not (run_dir(arm, seed) / "out.mp4").exists():
            continue
        fr, _ = read_clip(run_dir(arm, seed) / "out.mp4")
        tiles = []
        for f in range(f0, f1 + 1, step):
            t = cv2.resize(fr[f], (240, 138), interpolation=cv2.INTER_AREA)
            cv2.putText(t, f"{arm} f{f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def stacked(seed, arms, path, slow=True):
    from eval_bench.common import read_clip, write_clip
    rows = []
    for arm in arms:
        fr, _ = read_clip(run_dir(arm, seed) / "out.mp4")
        rows.append(np.stack([label_frame(x, f"{arm}  seed {seed}  f{i:02d}") for i, x in enumerate(fr)]))
    st = np.concatenate(rows, 1)
    write_clip(Path(path), np.repeat(st, 2, 0) if slow else st, fps=16)


def hand_labels():
    p = OUT / "hand_check.json"
    return json.loads(p.read_text()) if p.exists() else {}


def is_single(label):
    return label is not None and label.split()[0][0] in "CH"


def fig(rows, hand, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = [a for a in ARMS_ALL if any((a, s) in rows for s in SEEDS)]
    cols = {"base": "#555555", "sil": "#2a6fdb", "edge": "#d9480f", "blur": "#2b8a3e", "lx2v8": "#9c36b5",
            "sil_lx2v8": "#74a9f0", "edge_lx2v8": "#f59f6b", "blur_lx2v8": "#69c27c"}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    x = np.arange(len(arms))
    sb = [sum(is_single(hand.get(a, {}).get(f"s{s}")) for s in SEEDS if (a, s) in rows) for a in arms]
    npass = [sum(rows[(a, s)]["comp"]["pass"] for s in SEEDS if (a, s) in rows) for a in arms]
    nrun = [sum((a, s) in rows for s in SEEDS) for a in arms]
    ax[0].bar(x - 0.2, sb, 0.4, color=[cols.get(a, "k") for a in arms], label="single body (hand)")
    ax[0].bar(x + 0.2, npass, 0.4, color="white", edgecolor=[cols.get(a, "k") for a in arms], hatch="//",
              label="strict pass")
    ax[0].set_xticks(x, [a.replace("_", "\n") for a in arms], fontsize=8)
    ax[0].set_ylim(0, 5.5)
    ax[0].set_title("Beach seeds 0,1,2,3,23: single-body (hand) / strict pass")
    ax[0].legend(fontsize=8)
    for j, a in enumerate(arms):
        v = [rows[(a, s)]["comp"]["lpips_t_bbox"] for s in SEEDS if (a, s) in rows]
        ax[1].scatter(np.full(len(v), j) + np.linspace(-0.15, 0.15, len(v)), v, color=cols.get(a, "k"), s=28)
        ax[1].plot([j - 0.25, j + 0.25], [np.median(v)] * 2, color="k", lw=1.5)
    ax[1].axhline(0.20, color="0.6", ls="--", lw=1)
    ax[1].set_xticks(x, [a.replace("_", "\n") for a in arms], fontsize=8)
    ax[1].set_title("peak LPIPS-T (bbox legs; Gradual gate 0.20 dashed)")
    from eval_bench.timing import parse_schedule, smooth
    g, _ = parse_schedule(SPEC, 49)
    ax[2].plot(g, color="k", ls="--", lw=1.2, label="requested")
    for a in STACK_ARMS:
        if (a, 23) in rows:
            ax[2].plot(smooth(np.asarray(rows[(a, 23)]["comp"]["s_hat"], float)), color=cols.get(a, "k"), lw=1.8,
                       label=a)
    ax[2].set_title("seed 23 calibrated progress ŝ")
    ax[2].set_xlabel("frame")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def cmd_report(a):
    rows = load_scores()
    hand = hand_labels()
    arms = [x for x in ARMS_ALL if any((x, s) in rows for s in SEEDS)]
    arms += sorted({k[0] for k in rows} - set(arms))
    for arm, seed in rows:
        if a.force or not (run_dir(arm, seed) / "strip.jpg").exists():
            run_review(arm, seed)
    sh = OUT / "sheets"
    sh.mkdir(exist_ok=True)
    for seed in SEEDS:
        seed_sheet(seed, [x for x in ARMS_ALL if (x, seed) in rows], sh / f"beach_s{seed}_arms.jpg")
        present = [x for x in STACK_ARMS if (x, seed) in rows]
        stacked(seed, present, OUT / f"ws_e1_stack_s{seed}_halfspeed.mp4")
        e3 = [x for x in E3_ARMS if (x, seed) in rows]
        if any(x.startswith("e3") for x in e3):
            stacked(seed, e3, OUT / f"ws_e3_stack_s{seed}_halfspeed.mp4")
            seed_sheet(seed, e3, sh / f"beach_s{seed}_e3.jpg")
    fig(rows, hand, OUT / "fig_ws_e1.png")
    lines = ["| arm | seed | hand label | strict pass (n_ok/6) | failed conds | peak LPIPS-T | timing err (f) | "
             "E_sched | v1 single_body | structural |", "|---|---|---|---|---|---|---|---|---|---|"]
    summ = ["| arm | single body (hand) | strict pass | heuristic multi | structural flag | median peak LPIPS-T | "
            "mean timing err |", "|---|---|---|---|---|---|---|"]
    for arm in arms:
        ss = [s for s in SEEDS if (arm, s) in rows]
        for s in ss:
            r = rows[(arm, s)]["comp"]
            failed = [k for k, v in r["conds"].items() if not v]
            lab = hand.get(arm, {}).get(f"s{s}", "?")
            te = r["timing_err"]
            lines.append(f"| {arm} | {s} | {lab} | {'PASS' if r['pass'] else 'fail'} ({r['n_ok']}/6) | "
                         f"{','.join(failed) or '-'} | {r['lpips_t_bbox']:.3f} | {te if te is not None else '-'} | "
                         f"{r['E_schedule']:.3f} | {'multi' if r['single_body_flag'] else 'single'} | "
                         f"{'FLAG' if rows[(arm, s)]['structural']['flag'] else 'ok'} |")
        rs = [rows[(arm, s)] for s in ss]
        te = [r["comp"]["timing_err"] for r in rs if r["comp"]["timing_err"] is not None]
        summ.append(f"| {arm} | {sum(is_single(hand.get(arm, {}).get(f's{s}')) for s in ss)}/{len(ss)} | "
                    f"{sum(r['comp']['pass'] for r in rs)}/{len(ss)} | "
                    f"{sum(r['comp']['single_body_flag'] for r in rs)}/{len(ss)} | "
                    f"{sum(bool(r['structural']['flag']) for r in rs)}/{len(ss)} | "
                    f"{np.median([r['comp']['lpips_t_bbox'] for r in rs]):.3f} | "
                    f"{np.mean(te) if te else float('nan'):.1f} |")
    txt = "\n".join(summ) + "\n\n" + "\n".join(lines) + "\n"
    (OUT / "ws_e1_table.md").write_text(txt)
    (OUT / "ws_e1_results.json").write_text(json.dumps({f"{k[0]}_s{k[1]}": v for k, v in rows.items()}, indent=1,
                                                       default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("proxy", "bundles", "render", "link", "score", "report", "e3prep"))
    ap.add_argument("--gpu")
    ap.add_argument("--seeds")
    ap.add_argument("--arms")
    ap.add_argument("--preset", default="lx2v4", choices=("lx2v4", "lx2v8"))
    ap.add_argument("--method", default="mls", choices=("mls", "tps"))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"proxy": cmd_proxy, "bundles": cmd_bundles, "render": cmd_render, "link": cmd_link, "score": cmd_score,
     "report": cmd_report, "e3prep": cmd_e3prep}[a.cmd](a)


if __name__ == "__main__":
    main()

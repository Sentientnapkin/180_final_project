#!/usr/bin/env python3
"""Workstream B task 1 (zero diffusion): what Wan2.1-VACE actually sees of the conditioning masks / locks at 832x480
vs 1280x720, for the Beach (frontier_r2 hf_soft_k4t50) and Washington (uwh_hl1_81w w22) bundles.

The production native-720p path (run_vace_anchored.load_inputs) reads the 480p bundle and resizes it: RGB LANCZOS,
masks NEAREST. Wan then sees
  * VACE mask channel: 8x8 space-to-depth (64 channels per latent cell, exact) and temporal 'nearest-exact'
    resampling N -> (N+3)//4 frames, i.e. ONE pixel frame per latent slot: floor((k + 0.5) * N / T);
  * VACE inactive / reactive video latents and the anchors: causal VAE, slot 0 = frame 0, slot k = frames 4k-3..4k,
    8 px spatial stride;
  * the DiT: 2x2 patchify of the latent grid = one token per 16x16 px.
Everything is measured on these grids at both sizes. Outputs (--out): ws_b_latent_mask_diff.jpg, ws_b_latent_metrics.json.

  $RT next_gen/ws_b_latent_viz.py --out <ws_b dir> [--runs <ws_b/runs>]   (CPU only)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from ws_b_bundles import BASE_MARGINS, BEACH_TASK, UWH_DIR, key_locks, margins_as_fraction, scale_margins, shot_plate  # noqa: E402

SIZES = {"480": (832, 480), "720": (1280, 720)}
VAE, TOK = 8, 16


# ------------------------------------------------------------------------------------------- pure helpers
def mask_channel_frames(n):
    """Pixel frame sampled for each latent slot by WanVACEPipeline.prepare_masks (F.interpolate nearest-exact)."""
    t = (n + 3) // 4
    return [min(n - 1, int(np.floor((k + 0.5) * n / t))) for k in range(t)]


def slot_frames(k):
    return [0] if k == 0 else list(range(4 * k - 3, 4 * k + 1))


def cell_frac(m, stride):
    """[H, W] bool -> [H/stride, W/stride] fraction of True pixels per cell."""
    h, w = m.shape
    return m.reshape(h // stride, stride, w // stride, stride).mean((1, 3))


def mixed_fraction(frac):
    """Share of touched cells that are only partly covered (the boundary cells)."""
    touched = frac > 0
    return float(((frac > 0) & (frac < 1)).sum() / max(touched.sum(), 1))


def grid_alignment(m, stride):
    """Share of mask boundary edges (between horizontally / vertically adjacent pixels) lying on the stride grid."""
    m = m.astype(np.int8)
    xs = np.nonzero(np.diff(m, axis=1))[1] + 1
    ys = np.nonzero(np.diff(m, axis=0))[0] + 1
    e = np.concatenate([xs, ys])
    return float((e % stride == 0).mean()) if len(e) else float("nan")


def resize_mask(m, size):
    return np.stack([cv2.resize(x.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) for x in m]).astype(bool)


def lapvar(im, m=None):
    g = cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F)
    return float(g[m].var() if m is not None else g.var())


def bbox_h(m):
    ys = np.where(m.any(1))[0]
    return int(ys[-1] - ys[0] + 1) if len(ys) else 0


def flow_sigmas(steps, shift):
    """The lx2v4 scheduler's sigmas (speed/anchored.anchored_euler = diffusers FlowMatchEuler, static shift)."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    s = FlowMatchEulerDiscreteScheduler(shift=shift)
    s.set_timesteps(steps)
    return s.sigmas[:-1].numpy()


def equiv_sigma(sigma, ratio):
    """SD3 resolution shift: the 480p-equivalent noise level of sigma at a resolution with ``ratio`` x the pixels."""
    a = np.sqrt(ratio)
    return sigma / (a - (a - 1) * sigma)


# ------------------------------------------------------------------------------------------- shot loading
def load_shot(shot, ws):
    b = ws / "inputs" / shot / "orig"
    with np.load(b / "bundle.npz") as z:
        video, mask = z["video"], z["mask"]
    with np.load(b / "regions.npz") as z:
        reg = {k: z[k] for k in ("r1", "corridor", "animal_alpha")}
    settings = json.loads((b / "settings.json").read_text())
    prog = np.asarray(settings["progress"])
    task = BEACH_TASK if shot == "beach" else UWH_DIR / "assets/task.npz"
    with np.load(task) as t:
        src = t["source"]
    if shot == "uwh":  # reverse shot: bundle/regions are in output time, settings progress in role time
        prog = prog[::-1]
        runner = np.load(UWH_DIR / "assets/task.npz")["runner"].astype(bool)
    else:
        runner = reg["r1"].astype(bool)
    foot = reg["animal_alpha"].astype(np.float32) > 0.5
    gen = mask == 255
    locks = key_locks(b, shot_plate(shot))
    key = np.zeros_like(gen)
    for f, m in locks.items():
        key[f] = m
    key_frames = sorted(locks)
    return dict(video=video, mask=mask, gen=gen, key=key, key_frames=key_frames, runner=runner, foot=foot, prog=prog,
                src=src, settings=settings, m15=ws / "inputs" / shot / "m15")


def blank_envelope(gen, foot, margin):
    """Generated pixels outside the dilated animal footprint = the human-shaped envelope nothing conditions."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
    return np.stack([g & ~cv2.dilate(f.astype(np.uint8), k).astype(bool) for g, f in zip(gen, foot)])


def analyse(shot, d, size, scale):
    """Metrics at one render size; scale = (sx, sy) of the NEAREST resize from 480p."""
    n = len(d["gen"])
    gen = resize_mask(d["gen"], size)
    key = resize_mask(d["key"], size)
    runner = resize_mask(d["runner"], size)
    foot = resize_mask(d["foot"], size)
    slots = (n - 1) // 4 + 1
    act_h = float(np.median([bbox_h(r) for r in runner if r.any()]))
    m_base = BASE_MARGINS[shot]
    m_px = scale_margins(m_base, scale[1])  # the margins the 480p bundle carries after the NEAREST resize
    out = {"size": list(size), "actor_h_px_median": act_h, "tokens_per_slot": (size[0] // TOK) * (size[1] // TOK),
           "actor_h_tokens": round(act_h / TOK, 2), "margins_px_effective": m_px,
           "margins_frac_of_actor_h": margins_as_fraction(m_px, act_h)}
    # allowed (generate) region on the DiT token grid, per latent slot (VAE mixes the slot's 4 frames)
    gtok, mixed16, mixed8, al8, al16 = [], [], [], [], []
    for k in range(slots):
        g = np.any(gen[slot_frames(k)], 0)
        fr = cell_frac(g, TOK)
        gtok.append(int((fr > 0).sum()))
        mixed16.append(mixed_fraction(fr))
        mixed8.append(mixed_fraction(cell_frac(g, VAE)))
        al8.append(grid_alignment(g, VAE))
        al16.append(grid_alignment(g, TOK))
    out.update(gen_tokens_per_slot=gtok, gen_tokens_total=int(sum(gtok)),
               gen_token_share=round(sum(gtok) / (slots * out["tokens_per_slot"]), 4),
               boundary_mixed_token_share_16=round(float(np.mean(mixed16)), 4),
               boundary_mixed_cell_share_8=round(float(np.mean(mixed8)), 4),
               edge_on_8px_grid=round(float(np.nanmean(al8)), 4), edge_on_16px_grid=round(float(np.nanmean(al16)), 4))
    # key locks: how much of each lock is clean (whole-token) vs boundary, and whether the mask channel sees it
    mcf = mask_channel_frames(n)
    locks = []
    for f in d["key_frames"]:
        fr = cell_frac(key[f], TOK)
        slot = (f + 3) // 4
        locks.append({"frame": f, "slot": slot, "lock_px": int(key[f].sum()), "lock_tokens_any": int((fr > 0).sum()),
                      "lock_tokens_full": int((fr == 1).sum()),
                      "full_token_share": round(float((fr == 1).sum() / max((fr > 0).sum(), 1)), 3),
                      "mask_channel_frame_for_slot": mcf[slot], "lock_in_mask_channel": mcf[slot] == f,
                      "vae_slot_frames": slot_frames(slot)})
    out["key_locks"] = locks
    # the blank human envelope in the animal phase (the 480p rider cause), plate-fill margin scaled
    animal = [f for f in range(n) if d["prog"][f] >= 0.99 and d["gen"][f].any()]
    trans = [f for f in range(n) if 0.3 <= d["prog"][f] < 0.99 and d["gen"][f].any()]
    blank = blank_envelope(gen, foot, m_px.get("plate_margin", m_px["padding"]))
    run_area = np.array([r.sum() for r in runner], np.float64)
    act_area = float(np.median(run_area[run_area > 0]))

    def phase(fs):
        if not fs:
            return None
        bt = [int((cell_frac(blank[f], TOK) >= 0.5).sum()) for f in fs]
        return {"frames": [fs[0], fs[-1]], "blank_px_over_actor_area": round(float(np.mean([blank[f].sum() for f in fs])) / act_area, 3),
                "blank_tokens_mean": round(float(np.mean(bt)), 1),
                "blank_share_of_gen": round(float(np.mean([blank[f].sum() / max(gen[f].sum(), 1) for f in fs])), 3),
                "blank_tokens_over_actor_tokens": round(float(np.mean(bt)) / (act_area / TOK ** 2), 3)}
    out["animal_phase"] = phase(animal)
    out["transition_phase"] = phase(trans)
    return out


def softness(d, shot):
    """HF detail of the lock / anchor content at 720p (LANCZOS-upscaled 480p) relative to real 720p content."""
    rep = {}
    if shot == "uwh":
        s720 = np.load(UWH_DIR / "assets/source_720.npy")
        r = []
        for f in range(0, len(s720), 8):
            up = cv2.resize(d["src"][f], (1280, 720), interpolation=cv2.INTER_LANCZOS4)
            r.append(lapvar(up) / max(lapvar(s720[f]), 1e-6))
        rep["upscaled_vs_real720_lapvar_ratio"] = round(float(np.mean(r)), 3)
    lk = []
    for f in d["key_frames"]:
        m = d["key"][f]
        v480 = lapvar(d["video"][f], m)
        up = cv2.resize(d["video"][f], (1280, 720), interpolation=cv2.INTER_LANCZOS4)
        m7 = cv2.resize(m.astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST).astype(bool)
        lk.append({"frame": f, "lapvar_480": round(v480, 1), "lapvar_720_upscaled": round(lapvar(up, m7), 1)})
    rep["key_locks"] = lk
    return rep


# ------------------------------------------------------------------------------------------- figure
def token_view(gen_f, key_f, size):
    """Token-grid picture: per 16 px token, red = fraction generate, green = fraction key lock, grey grid."""
    fr_g, fr_k = cell_frac(gen_f, TOK), cell_frac(key_f, TOK)
    img = np.zeros(fr_g.shape + (3,), np.float32)
    img[..., 0] = fr_g
    img[..., 1] = fr_k
    img[..., 2] = ((fr_g > 0) & (fr_g < 1)) * 0.8  # boundary (partly generated) tokens in blue/magenta
    big = cv2.resize((img * 255).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    big[::TOK, :] = (big[::TOK, :] * 0.5 + 40).astype(np.uint8)
    big[:, ::TOK] = (big[:, ::TOK] * 0.5 + 40).astype(np.uint8)
    return big


def overlay(rgb, gen_f, key_f, blank_f):
    o = rgb.astype(np.float32).copy()
    o[gen_f] = o[gen_f] * 0.45 + np.array([255, 40, 40]) * 0.55
    o[blank_f] = o[blank_f] * 0.35 + np.array([255, 220, 0]) * 0.65
    o[key_f] = o[key_f] * 0.5 + np.array([40, 255, 80]) * 0.5
    return o.clip(0, 255).astype(np.uint8)


def label(im, text, scale=0.6):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(im, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def crop_box(masks, pad=0.25):
    ys, xs = np.where(np.any(masks, 0))
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = y1 - y0, x1 - x0
    s = max(h, w * 480 / 832) * (1 + 2 * pad)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    hh, ww = s, s * 832 / 480
    y0, x0 = int(max(0, cy - hh / 2)), int(max(0, cx - ww / 2))
    return y0, int(min(480, y0 + hh)), x0, int(min(832, x0 + ww))


def figure(shots, ws, out_path):
    rows = []
    TW = 420
    for shot, d in shots.items():
        n = len(d["gen"])
        animal = [f for f in range(n) if d["prog"][f] >= 0.99 and d["gen"][f].any()]
        frames = sorted(set([d["key_frames"][len(d["key_frames"]) // 2], animal[len(animal) // 2]]))
        for f in frames:
            box = crop_box(d["gen"][max(0, f - 2):f + 3] | d["runner"][max(0, f - 2):f + 3])
            tiles = []
            for res, size in SIZES.items():
                sx, sy = size[0] / 832, size[1] / 480
                g = resize_mask(d["gen"][f:f + 1], size)[0]
                k = resize_mask(d["key"][f:f + 1], size)[0]
                ft = resize_mask(d["foot"][f:f + 1], size)[0]
                m = scale_margins(BASE_MARGINS[shot], sy)
                bl = blank_envelope(g[None], ft[None], m.get("plate_margin", m["padding"]))[0]
                rgb = cv2.resize(d["src"][f], size, interpolation=cv2.INTER_LANCZOS4)
                y0, y1, x0, x1 = (int(box[0] * sy), int(box[1] * sy), int(box[2] * sx), int(box[3] * sx))
                y1, x1 = y0 + (y1 - y0) // TOK * TOK, x0 + (x1 - x0) // TOK * TOK
                ov = overlay(rgb, g, k, bl)[y0:y1, x0:x1]
                tv = token_view(g, k, size)[y0:y1, x0:x1]
                th = int(TW * ov.shape[0] / ov.shape[1])
                tiles.append(label(cv2.resize(ov, (TW, th), interpolation=cv2.INTER_AREA), f"{shot} f{f} {res}p pixels"))
                tiles.append(label(cv2.resize(tv, (TW, th), interpolation=cv2.INTER_NEAREST),
                                   f"{res}p DiT tokens ({size[0] // TOK}x{size[1] // TOK})"))
            # difference: 720 token map vs 480 token map, both shown on the 720 pixel canvas
            d7 = cv2.resize(cell_frac(resize_mask(d["gen"][f:f + 1], (1280, 720))[0], TOK), (1280, 720),
                            interpolation=cv2.INTER_NEAREST)
            d4 = cv2.resize(cell_frac(d["gen"][f], TOK), (1280, 720), interpolation=cv2.INTER_NEAREST)
            diff = d7 - d4
            dimg = np.zeros((720, 1280, 3), np.uint8)
            dimg[..., 0] = (np.clip(diff, 0, 1) * 255).astype(np.uint8)
            dimg[..., 2] = (np.clip(-diff, 0, 1) * 255).astype(np.uint8)
            dimg[..., 1] = (np.minimum(d7, d4) * 90).astype(np.uint8)
            y0, y1, x0, x1 = (int(box[0] * 1.5), int(box[1] * 1.5), int(box[2] * 1280 / 832), int(box[3] * 1280 / 832))
            dc = dimg[y0:y1, x0:x1]
            th = tiles[0].shape[0]
            tiles.append(label(cv2.resize(dc, (TW, th), interpolation=cv2.INTER_NEAREST),
                               f"token gen frac 720-480 (red +, blue -)"))
            th = min(t.shape[0] for t in tiles)
            rows.append(np.concatenate([t[:th] for t in tiles], 1))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0))) for r in rows]
    sheet = np.concatenate(rows, 0)
    legend = np.zeros((34, w, 3), np.uint8)
    cv2.putText(legend, "pixels: red = generate, yellow = generate AND outside the dilated animal footprint (blank "
                "human envelope), green = key lock.  tokens: red = gen fraction, green = lock fraction, magenta = "
                "partly generated (boundary) token", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    sheet = np.concatenate([legend, sheet], 0)
    cv2.imwrite(str(out_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="ws_b dir (inputs/ must exist)")
    a = ap.parse_args()
    ws = Path(a.out)
    shots = {s: load_shot(s, ws) for s in ("beach", "uwh")}
    rep = {}
    for shot, d in shots.items():
        rep[shot] = {res: analyse(shot, d, size, (size[0] / 832, size[1] / 480)) for res, size in SIZES.items()}
        # the hypothetical the spec worried about: a bundle built natively at 720p with the SAME pixel margins
        h7 = rep[shot]["720"]["actor_h_px_median"]
        rep[shot]["hypothetical_fixed_px_720"] = margins_as_fraction(BASE_MARGINS[shot], h7)
        rep[shot]["softness"] = softness(d, shot)
        rep[shot]["mask_channel_frames"] = mask_channel_frames(len(d["gen"]))
    sig = flow_sigmas(4, 5.0)
    rep["noise"] = {"lx2v4_sigmas_shift5": [round(float(x), 4) for x in sig],
                    "480p_equivalent_of_720p_shift5": [round(float(equiv_sigma(x, 2.25)), 4) for x in sig],
                    "lx2v4_sigmas_shift7.5": [round(float(x), 4) for x in flow_sigmas(4, 7.5)],
                    "note": "SD3 resolution shift: same sigma keeps sqrt(2.25)=1.5x more low-frequency SNR at 720p; "
                            "shift 7.5 at 720p = shift 5 at 480p"}
    (ws / "ws_b_latent_metrics.json").write_text(json.dumps(rep, indent=1, default=str))
    figure(shots, ws, ws / "ws_b_latent_mask_diff.jpg")
    print(json.dumps({s: {r: {k: rep[s][r][k] for k in ("actor_h_px_median", "gen_tokens_total",
                                                       "boundary_mixed_token_share_16", "edge_on_8px_grid")}
                          for r in SIZES} for s in shots}))


if __name__ == "__main__":
    main()

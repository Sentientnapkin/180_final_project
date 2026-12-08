"""Metric engine. Pure-numpy helpers (testable on CPU, no models) + model-backed scorers taking a common.Models.

Semantic progress (reference-calibrated, NO per-clip min-max):
  s_t      = CLIP(I_t, "a photo of a <animal>") - CLIP(I_t, "a photo of a person")   on a fixed source-R1 crop
  s_hat_t  = (s_t - s_src) / max(s_tgt - s_src, eps)  with task anchors s_src (source frames) and s_tgt (clean
             animal reference). Raw magnitude (max_t s_t - s_src) and raw midpoint margin are always reported too.
CCI per leg = max|ds| / sum|ds| over the leg window, reported only with raw magnitude, sum|ds|, transition duration
and the semantic-reversal count.
Fidelity (R3 LPIPS/MSE raw + composited, spill, endpoint DINO, R3 flow stability) and motion (centroid path,
direction / speed consistency, peak acceleration, ground-contact drift, articulation) are kept separate.
"""
import cv2
import numpy as np

from .common import crop, morph, square_box

EPS = 1e-3
FLOW_W = 416  # Farneback working width (aspect kept)


# ----------------------------------------------------------------------------------------- semantic trajectory
def calibrate(s, s_src, s_tgt, eps=EPS):
    return (np.asarray(s, float) - s_src) / max(s_tgt - s_src, eps)


def leg_window(leg, n, pad=6):
    return max(0, leg["start"] - pad), min(n - 1, leg["end"] + 1 + pad)


def count_reversals(x, tol):
    """Sign changes of the (tolerance-filtered) first difference: semantic back-and-forth within a leg."""
    d = np.diff(np.asarray(x, float))
    d = d[np.abs(d) > tol]
    return int((np.sign(d[1:]) != np.sign(d[:-1])).sum()) if len(d) > 1 else 0


def cci_legs(s_hat, s_raw, legs, s_src, pad=6, rev_tol=0.08):
    """Per leg: CCI = max|ds| / sum|ds| (ds on calibrated s_hat), with the raw magnitude, sum|ds|, the transition
    duration (frames between 15% and 85% crossings, None if not crossed) and the reversal count."""
    n = len(s_hat)
    out = []
    for leg in legs:
        a, b = leg_window(leg, n, pad)
        seg = np.asarray(s_hat[a:b + 1], float)
        d = np.abs(np.diff(seg))
        tot = float(d.sum())
        k = int(np.argmax(d)) if len(d) else 0
        prog = seg if leg["dir"] > 0 else 1 - seg
        lo = np.where(prog > 0.15)[0]
        hi = np.where(prog >= 0.85)[0]
        dur = int(hi[0] - lo[0]) if len(lo) and len(hi) and hi[0] >= lo[0] else None
        out.append({"dir": leg["dir"], "window": [a, b], "CCI": round(float(d.max()) / tot, 3) if tot > EPS else None,
                    "max_abs_ds": round(float(d.max()) if len(d) else 0.0, 4), "max_ds_frame": a + k + 1,
                    "sum_abs_ds": round(tot, 4), "transition_frames": dur,
                    "reversals": count_reversals(seg, rev_tol),
                    "raw_magnitude": round(float(np.max(np.asarray(s_raw[a:b + 1])) - s_src), 4)})
    return out


def peak_in_legs(series, legs, n, pad=4):
    """Peak of a per-transition series (index i = transition i -> i+1) inside each leg window."""
    res = []
    for leg in legs:
        a, b = leg_window(leg, n, pad)
        seg = np.asarray(series[a:b], float)
        k = int(np.nanargmax(seg)) if len(seg) and np.isfinite(seg).any() else 0
        res.append({"dir": leg["dir"], "peak": round(float(seg[k]), 4) if len(seg) else None, "frame": a + k + 1})
    return res


# ----------------------------------------------------------------------------------------- motion (pure numpy)
def accel_stats(cxy):
    """Centroid acceleration |c_{t+1} - 2c_t + c_{t-1}| over frames where all three are finite.
    Fixes the old bug where an all-NaN track reported peak -1.0: no finite triple -> None everywhere."""
    cxy = np.asarray(cxy, float)
    if len(cxy) < 3:
        return {"accel_peak_px": None, "accel_peak_frame": None, "accel_median_px": None, "accel_spike_ratio": None}
    acc = np.linalg.norm(cxy[2:] - 2 * cxy[1:-1] + cxy[:-2], axis=1)
    fin = np.isfinite(acc)
    if not fin.any():
        return {"accel_peak_px": None, "accel_peak_frame": None, "accel_median_px": None, "accel_spike_ratio": None}
    k = int(np.argmax(np.where(fin, acc, -np.inf)))
    med = float(np.median(acc[fin]))
    return {"accel_peak_px": round(float(acc[k]), 2), "accel_peak_frame": k + 1, "accel_median_px": round(med, 2),
            "accel_spike_ratio": round(float(acc[k]) / max(med, 1.0), 2)}


def motion_consistency(c_out, c_src, height):
    """Centroid path error (px and x subject height), direction cosine / speed ratio vs the source subject."""
    c_out, c_src = np.asarray(c_out, float), np.asarray(c_src, float)
    ok = np.isfinite(c_out).all(1) & np.isfinite(c_src).all(1)
    if ok.sum() < 3:
        return {"path_err_px": None, "path_err_rel": None, "dir_cos_median": None, "speed_ratio_median": None,
                "valid_frames": int(ok.sum())}
    err = np.linalg.norm(c_out[ok] - c_src[ok], axis=1)
    v_o, v_s = np.diff(c_out, axis=0), np.diff(c_src, axis=0)
    okv = np.isfinite(v_o).all(1) & np.isfinite(v_s).all(1)
    so, ss = np.linalg.norm(v_o[okv], axis=1), np.linalg.norm(v_s[okv], axis=1)
    moving = ss > 0.5
    cos = (v_o[okv][moving] * v_s[okv][moving]).sum(1) / np.maximum(so[moving] * ss[moving], 1e-6)
    return {"path_err_px": round(float(np.median(err)), 2), "path_err_rel": round(float(np.median(err)) / height, 4),
            "dir_cos_median": round(float(np.median(cos)), 3) if moving.any() else None,
            "speed_ratio_median": round(float(np.median(so[moving] / ss[moving])), 3) if moving.any() else None,
            "valid_frames": int(ok.sum())}


def foreground_masks(frames, plate, allowed, thr=28, min_frac=0.15):
    """Output foreground inside the permitted region R1 u R2: |out - plate| (luma, 5px blur) > thr, opened, and
    connected components >= min_frac of the largest kept. Returns bool [N,H,W] (empty frames stay empty)."""
    out = np.zeros(allowed.shape, bool)
    for t in range(len(frames)):
        d = np.abs(frames[t].astype(np.int16) - plate[t].astype(np.int16)).max(-1).astype(np.uint8)
        d = cv2.GaussianBlur(d, (5, 5), 0) > thr
        d = cv2.morphologyEx((d & allowed[t]).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        k, lab, st, _ = cv2.connectedComponentsWithStats(d, 8)
        if k <= 1:
            continue
        areas = st[1:, cv2.CC_STAT_AREA]
        keep = np.where(areas >= min_frac * areas.max())[0] + 1
        out[t] = np.isin(lab, keep)
    return out


def mask_track(masks, min_px=200):
    """Per-frame centroid (x, y) and ground-contact bottom y (99th pct) of a mask stack; NaN where too small."""
    c = np.full((len(masks), 2), np.nan)
    bottom = np.full(len(masks), np.nan)
    for t, m in enumerate(masks):
        ys, xs = np.where(m)
        if len(xs) >= min_px:
            c[t] = (xs.mean(), ys.mean())
            bottom[t] = np.percentile(ys, 99)
    return c, bottom


def articulation(frames, masks, c, min_px=200):
    """Internal (non-translational) change of the subject: mean |I_t - I_{t+1}| over the subject after shifting
    t+1 by the centroid displacement. A frozen / sliding cut-out scores ~0; a striding body scores high."""
    vals = []
    for t in range(len(frames) - 1):
        if masks[t].sum() < min_px or not (np.isfinite(c[t]).all() and np.isfinite(c[t + 1]).all()):
            continue
        dx, dy = c[t + 1] - c[t]
        mtx = np.float32([[1, 0, -dx], [0, 1, -dy]])
        nxt = cv2.warpAffine(frames[t + 1], mtx, frames.shape[2:0:-1], borderMode=cv2.BORDER_REPLICATE)
        g0 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY).astype(np.float32)
        g1 = cv2.cvtColor(nxt, cv2.COLOR_RGB2GRAY).astype(np.float32)
        vals.append(float(np.abs(g0 - g1)[masks[t]].mean()))
    return float(np.median(vals)) if vals else None


# ----------------------------------------------------------------------------------------- fidelity (pure numpy)
def masked_mse(a, b, mask):
    d = ((a.astype(np.float32) - b.astype(np.float32)) / 255.0) ** 2
    m = mask.astype(bool)
    return float(d.mean(-1)[m].mean()) if m.any() else None


def composite(out, src, r3):
    """Method-independent composite: R3 replaced by the source."""
    return np.where(r3[..., None], src, out)


def spill_pct(out, src, allowed, thr=40):
    """% of strongly changed pixels (|out - src| luma > thr) that fall OUTSIDE R1 u R2 (per frame, max + mean)."""
    vals = []
    for t in range(len(out)):
        d = np.abs(out[t].astype(np.int16) - src[t].astype(np.int16)).max(-1) > thr
        d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        n = d.sum()
        vals.append(100.0 * (d & ~allowed[t]).sum() / n if n > 50 else 0.0)
    vals = np.array(vals)
    return {"spill_pct_max": round(float(vals.max()), 2), "spill_pct_mean": round(float(vals.mean()), 2),
            "spill_frame": int(vals.argmax())}


def _flow_gray(frames):
    h, w = frames.shape[1:3]
    size = (FLOW_W, int(round(h * FLOW_W / w)))
    return [cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for f in frames], size


def r3_flow_stability(out, src, r3, erode=4):
    """Farneback flow ONLY on R3: per transition, mean end-point error between the output's and the source's
    background flow (px at FLOW_W width). Background that drifts, swims or is repainted differently frame to frame
    raises it. Foreground motion is measured separately (centroid / contact), never with flow."""
    go, size = _flow_gray(out)
    gs, _ = _flow_gray(src)
    reg = [cv2.resize(morph(m, -erode).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool) for m in r3]
    epe = []
    for t in range(len(go) - 1):
        m = reg[t] & reg[t + 1]
        if m.sum() < 100:
            epe.append(np.nan)
            continue
        fo = cv2.calcOpticalFlowFarneback(go[t], go[t + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        fs = cv2.calcOpticalFlowFarneback(gs[t], gs[t + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        epe.append(float(np.linalg.norm(fo - fs, axis=-1)[m].mean()))
    epe = np.array(epe)
    fin = np.isfinite(epe)
    if not fin.any():
        return {"r3_flow_epe_mean": None, "r3_flow_epe_peak": None, "r3_flow_epe_frame": None}
    k = int(np.argmax(np.where(fin, epe, -np.inf)))
    return {"r3_flow_epe_mean": round(float(epe[fin].mean()), 3), "r3_flow_epe_peak": round(float(epe[k]), 3),
            "r3_flow_epe_frame": k + 1}


def source_flow_mag(src, r3, erode=4):
    """Mean Farneback magnitude of the SOURCE background (R3) flow: the camera-motion scale used to normalise
    r3_flow_epe (a panning broadcast camera has far larger absolute EPE than a locked-off beach shot)."""
    gs, size = _flow_gray(src)
    reg = [cv2.resize(morph(m, -erode).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool) for m in r3]
    mags = [float(np.linalg.norm(cv2.calcOpticalFlowFarneback(gs[t], gs[t + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0),
                                 axis=-1)[reg[t] & reg[t + 1]].mean()) for t in range(len(gs) - 1)]
    return float(np.mean(mags))


def flow_rel(epe, src_mag, floor=1.0):
    return None if epe is None else round(epe / max(src_mag, floor), 4)


# ----------------------------------------------------------------------------------------- model-backed
def clip_scores(models, images, animal):
    """Raw s = cos(img, animal text) - cos(img, person text) for a list of RGB crops."""
    img = models.clip_images(list(images))
    txt = models.clip_texts([f"a photo of a {animal}", "a photo of a person"])
    sims = (img @ txt.T).cpu().numpy()
    return sims[:, 0] - sims[:, 1]


def clip_trajectory(models, frames, boxes, animal):
    """Raw s_t on the fixed per-frame source-R1 crops (boxes: one (x0,y0,x1,y1) per frame)."""
    return clip_scores(models, [crop(f, b) for f, b in zip(frames, boxes)], animal)


def lpips_t(models, frames, boxes=None, down=None):
    """Adjacent-frame LPIPS (transition i -> i+1). boxes (per frame) -> both frames of pair i cropped with box i,
    resized to 224; else full frame (optionally downscaled to width `down`)."""
    if boxes is not None:
        rs = lambda f, b: cv2.resize(crop(f, b), (224, 224), interpolation=cv2.INTER_AREA)  # noqa: E731
        a = np.stack([rs(frames[i], boxes[i]) for i in range(len(frames) - 1)])
        b = np.stack([rs(frames[i + 1], boxes[i]) for i in range(len(frames) - 1)])
        return models.lpips(a, b)
    elif down:
        h, w = frames.shape[1:3]
        x = np.stack([cv2.resize(f, (down, int(round(h * down / w))), interpolation=cv2.INTER_AREA) for f in frames])
    else:
        x = frames
    return models.lpips(x[:-1], x[1:])


def r3_lpips(models, out, src, r3):
    """Spatial LPIPS-alex averaged over R3 pixels, per frame -> (mean, peak, frame)."""
    sp = models.lpips_spatial(out, src)
    v = np.array([float(sp[t][r3[t]].mean()) if r3[t].any() else np.nan for t in range(len(out))])
    k = int(np.nanargmax(v))
    return {"r3_lpips_mean": round(float(np.nanmean(v)), 4), "r3_lpips_peak": round(float(v[k]), 4), "r3_lpips_frame": k}


def endpoint_dino(models, out, src, idx):
    if not len(idx):
        return None
    a = models.dino_cls([out[i] for i in idx])
    b = models.dino_cls([src[i] for i in idx])
    return round(float((a * b).sum(-1).min()), 4)


def fg_boxes(regions, key="r1"):
    """Fixed per-frame foreground crops: square box around source-only R1 (or R1 u R2 for key='allowed')."""
    m = regions["r1"] | regions["r2"] if key == "allowed" else regions[key]
    return [square_box(x, pad=0.05) for x in m]

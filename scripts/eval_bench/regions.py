"""Method-independent evaluation regions, built ONLY from the task's source video (subject mask + source-derived
clean plate) before any output is looked at. Never from a method's own corridor / envelope.

  R1  permitted anatomical transformation region: the source subject dilated by a body-scale margin, plus a
      quadruped envelope standing on the source ground-contact point (length ~1.3 x subject height, height ~0.75 x).
  R2  permitted shadow / scene-interaction region: ground-contact footprint ellipse, the measured directional shadow
      (source darker than the plate near the feet), and the footprint swept along the fitted shadow direction; minus R1.
  R3  immutable background: everything outside R1 u R2.

All sizes scale with the measured subject height (median over frames), so nothing is tied to 832x480 or to a fixed
frame count. `sweep(..., deltas=(-10, 0, 10))` gives the +-10 px dilation sensitivity variants (R1 u R2 grown or
shrunk, R3 = complement).
"""
import cv2
import numpy as np

from .common import morph

R1_MARGIN = 0.08      # x subject height
QUAD_LEN = 1.3        # quadruped envelope length, x subject height
QUAD_H = 0.75         # quadruped envelope height above the contact line, x subject height
FOOT_AX = (0.65, 0.07)  # footprint ellipse semi-axes, x subject height
SHADOW_RATIO, SHADOW_MIN_DIFF = 0.85, 10.0


def _luma(x):
    x = x.astype(np.float32)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def subject_geometry(person):
    """Per-frame bbox / ground contact of the source subject. Frames with no subject are interpolated."""
    n = len(person)
    geo = np.full((n, 5), np.nan)  # x0, y0, x1, foot_y, foot_x
    for t, m in enumerate(person):
        ys, xs = np.where(m)
        if len(xs) < 20:
            continue
        foot_y = np.percentile(ys, 99.5)
        low = ys >= foot_y - 0.06 * (ys.max() - ys.min() + 1)
        geo[t] = (xs.min(), ys.min(), xs.max(), foot_y, np.median(xs[low]))
    ok = np.isfinite(geo[:, 0])
    if not ok.any():
        raise ValueError("source subject mask is empty in every frame")
    for j in range(5):
        geo[~ok, j] = np.interp(np.where(~ok)[0], np.where(ok)[0], geo[ok, j])
    height = float(np.median(geo[:, 3] - geo[:, 1]))
    return geo, height


def measure_shadow(source, plate, person, geo, height):
    """Directional shadow from the source only: pixels darker than the source-derived plate near the feet."""
    n, h, w = person.shape
    shadow = np.zeros_like(person)
    vecs = []
    yy, xx = np.mgrid[0:h, 0:w]
    for t in range(n):
        if plate is None:
            break
        ls, lp = _luma(source[t]), _luma(plate[t])
        fy, fx = geo[t, 3], geo[t, 4]
        band = (yy > fy - 0.15 * height) & (yy < fy + 0.25 * height) & (np.abs(xx - fx) < 1.5 * height)
        dark = (ls < SHADOW_RATIO * lp) & (lp - ls > SHADOW_MIN_DIFF) & band & ~morph(person[t], 3)
        dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        shadow[t] = dark
        if dark.sum() > 30:
            vecs.append((xx[dark].mean() - fx, yy[dark].mean() - fy, np.percentile(np.hypot(xx[dark] - fx, yy[dark] - fy), 95)))
    if vecs:
        v = np.median(np.array(vecs), 0)
        norm = max(np.hypot(v[0], v[1]), 1e-6)
        direction, length = (v[0] / norm, v[1] / norm), float(v[2])
    else:
        direction, length = (0.0, 0.0), 0.0
    return shadow, direction, length


def build_regions(source, person, plate=None):
    """source uint8 [N,H,W,3], person bool [N,H,W] (source subject), plate optional source-derived clean plate."""
    n, h, w = person.shape
    geo, height = subject_geometry(person)
    shadow, direction, length = measure_shadow(source, plate, person, geo, height)
    r1 = np.zeros((n, h, w), bool)
    r2 = np.zeros((n, h, w), bool)
    foot = np.zeros((n, h, w), bool)
    margin = max(2, int(round(R1_MARGIN * height)))
    for t in range(n):
        fy, fx = geo[t, 3], geo[t, 4]
        m = morph(person[t], margin).astype(np.uint8)
        x0, x1 = int(fx - QUAD_LEN * height / 2), int(fx + QUAD_LEN * height / 2)
        y0, y1 = int(fy - QUAD_H * height), int(fy + 0.03 * height)
        cv2.rectangle(m, (max(0, x0), max(0, y0)), (min(w - 1, x1), min(h - 1, y1)), 1, -1)
        r1[t] = m.astype(bool)
        f = np.zeros((h, w), np.uint8)
        ax = (int(FOOT_AX[0] * height), max(2, int(FOOT_AX[1] * height)))
        cv2.ellipse(f, (int(fx), int(fy)), ax, 0, 0, 360, 1, -1)
        for k in np.linspace(0, 1.0, 6)[1:]:  # sweep the footprint along the measured shadow direction
            if length > 0:
                c = (int(fx + direction[0] * length * k), int(fy + direction[1] * length * k))
                cv2.ellipse(f, c, ax, 0, 0, 360, 1, -1)
        foot[t] = f.astype(bool)
        r2[t] = (foot[t] | morph(shadow[t], 6)) & ~r1[t]
    r3 = ~(r1 | r2)
    meta = {"subject_height_px": round(height, 1), "shadow_dir": [round(float(d), 3) for d in direction],
            "shadow_len_px": round(length, 1), "shadow_px_mean": float(shadow.sum((1, 2)).mean()),
            "r1_pct": round(100 * float(r1.mean()), 2), "r2_pct": round(100 * float(r2.mean()), 2),
            "r3_pct": round(100 * float(r3.mean()), 2), "frames": n, "hw": [h, w]}
    return {"r1": r1, "r2": r2, "r3": r3, "shadow": shadow, "footprint": foot, "geo": geo}, meta


def sweep(regions, deltas=(-10, 0, 10)):
    """+-delta px dilation of the permitted region (R1 u R2) -> {delta: r3}."""
    allowed = regions["r1"] | regions["r2"]
    return {d: ~morph(allowed, d) for d in deltas}


def bbox_of(mask, pad=8):
    """Union bbox over all frames of a [N,H,W] or [H,W] mask -> (x0,y0,x1,y1), clipped."""
    m = mask.any(0) if mask.ndim == 3 else mask
    ys, xs = np.where(m)
    h, w = m.shape
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(w, int(xs.max()) + pad + 1),
            min(h, int(ys.max()) + pad + 1))


def load_task(path):
    """Task npz -> (source, person, plate, animal). Accepts beach/road tasks (background mask) and football tasks
    (runner mask)."""
    with np.load(path) as z:
        src = z["source"]
        if "runner" in z.files:
            person = z["runner"].astype(bool)
        elif "background" in z.files:
            person = ~z["background"].astype(bool)
        else:
            person = (z["head"] | z["torso"] | z["limbs"]).astype(bool)
        plate = z["clean_plate"] if "clean_plate" in z.files else None
        animal = str(z["animal"]) if "animal" in z.files else None
    return src, person, plate, animal

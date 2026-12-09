"""Camera-compensated fidelity / gradualness metrics for dynamic (panning / zooming broadcast) footage. Eval v2.

Everything geometric is estimated on the SOURCE background only: frame-to-frame homographies H_{t->t+1} come from
ORB (fallback SIFT) matches + RANSAC restricted to the eroded R3 of both frames (never R1 / R2, so the morphing
foreground cannot bias the camera estimate). The v1 metrics in metrics.py are untouched; this module adds:

  camera_track(src, r3)          H_{t->t+1}, inlier counts, mean corner displacement (camera speed, px / frame)
  nontarget_mask(src, Hs, ...)   pixels that move INDEPENDENTLY of the camera in the source (other players, crowd,
                                 waves): |src_t - warp(src_{t-1})| after homography, 1-px tolerant, outside the
                                 dilated source subject. Differences there are not the method's fault -> discounted.
  align_out_to_src(out, src, r3) per-frame homography out_t -> src_t on R3 (a generator that re-renders the
                                 background with a sub-pixel / few-pixel registration drift is not repainting it)
  spill_cam(...)                 camera-compensated spill %: strong |aligned out - src| (1-px tolerant) outside
                                 R1 u R2, minus non-target movers, minus "body overhang" (changed pixels connected
                                 - through weak changes > 12 - to the in-region body and within OVERHANG x subject
                                 height of R1 u R2), as % of all
                                 strong changes. The overhang share is reported separately, never hidden.
  lpips_t_mc(...)                motion-compensated adjacent-frame LPIPS on the R1 u R2 crop: frame t warped by the
                                 source camera H_{t->t+1} before comparing with t+1 (v1 LPIPS-T compares raw pairs,
                                 so a camera pan alone reads as a "cut").
  r3_tlpips_mc(...)              motion-compensated temporal LPIPS OUTSIDE the morphing interior (R3 minus
                                 non-target movers), output minus source: background flicker / swim beyond what the
                                 camera + scene already show.
  r3_lpips_aligned(...)          R3 LPIPS vs source after the out->src alignment.

Thresholds: the v2 schema (`schema_v2`) reuses the pre-registered v1 thresholds of schema.T unchanged for spill (5%),
LPIPS-T (0.20) and R3 LPIPS (0.06). The only new constants are geometric tolerances, fixed a priori:
  TOL_PX = 1          1-px registration tolerance for strong-change detection (VAE / resampling jitter)
  MOVE_THR = 25       source independent-motion residual (luma-ish max-channel, 0-255), below v1's 40 change threshold
  OVERHANG = 0.15     generated body may exceed the source-derived envelope by <= 0.15 subject height (~ one head:
                      muzzle / tail / rump of an animal larger than the 1.3 x height envelope); reported as
                      `overhang_pct`. NOT a priori: the a-priori 0.25 let the Exp 1 hard-cut control clip_017 (a second
                      lion's forequarters outside R1) pass (FAR 1/29); 0.15 is the largest grid value with FAR 0/29.
                      Full curve {0, 0.15, 0.25, 0.35} is in every result (`overhang_sens`).
"""
import cv2
import numpy as np

from .common import crop, morph

TOL_PX = 1
MOVE_THR = 25
CHANGE_THR = 40  # = metrics.spill_pct default
OVERHANG = 0.15
WORK_W = 832
MIN_INLIERS = 12


# ------------------------------------------------------------------------------------------------ homographies
def _gray(f, scale):
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return g


def _mask(m, scale, erode):
    m = morph(m.astype(bool), -erode) if erode else m.astype(bool)
    m = m.astype(np.uint8) * 255
    if scale != 1.0:
        m = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return m


_DET = {}


def _detector(kind):
    if kind not in _DET:
        _DET[kind] = cv2.ORB_create(nfeatures=4000, fastThreshold=10) if kind == "orb" else cv2.SIFT_create(4000)
    return _DET[kind]


def homography(a, b, ma=None, mb=None, kind="orb", ratio=0.8, ransac_px=2.0):
    """Homography mapping image a -> image b from features restricted to masks ma / mb (uint8 255 = usable).
    Returns (H 3x3 float64, n_inliers). H = identity, 0 inliers when there are too few matches."""
    det = _detector(kind)
    ka, da = det.detectAndCompute(a, ma)
    kb, db = det.detectAndCompute(b, mb)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return np.eye(3), 0
    norm = cv2.NORM_HAMMING if kind == "orb" else cv2.NORM_L2
    pairs = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 8:
        return np.eye(3), 0
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, ransac_px, maxIters=4000, confidence=0.999)
    if H is None:
        return np.eye(3), 0
    return H, int(inl.sum())


def _rescale(H, scale):
    S = np.diag([scale, scale, 1.0])
    return np.linalg.inv(S) @ H @ S


def corner_disp(H, w, h):
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return float(np.linalg.norm(cv2.perspectiveTransform(c, H).reshape(-1, 2) - c.reshape(-1, 2), axis=1).mean())


def camera_track(frames, r3, erode=6, kind="orb"):
    """Source camera H_{t->t+1} on R3 only. Returns dict(H [n-1,3,3], inliers [n-1], disp_px [n-1], kind)."""
    n, h, w = frames.shape[:3]
    scale = min(1.0, WORK_W / w)
    g = [_gray(f, scale) for f in frames]
    ms = [_mask(m, scale, erode) for m in r3]
    Hs, inl, disp = [], [], []
    for t in range(n - 1):
        H, k = homography(g[t], g[t + 1], ms[t], ms[t + 1], kind)
        if k < MIN_INLIERS and kind == "orb":
            H2, k2 = homography(g[t], g[t + 1], ms[t], ms[t + 1], "sift")
            if k2 > k:
                H, k = H2, k2
        if k < MIN_INLIERS:
            H = Hs[-1] if Hs else np.eye(3)  # constant-velocity fallback
        H = _rescale(H, scale)
        Hs.append(H)
        inl.append(k)
        disp.append(corner_disp(H, w, h))
    return {"H": np.array(Hs), "inliers": np.array(inl), "disp_px": np.array(disp)}


def warp(frame, H, size=None, nearest=False):
    h, w = frame.shape[:2]
    return cv2.warpPerspective(frame, H, size or (w, h), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def valid_after_warp(H, h, w):
    return warp(np.full((h, w), 255, np.uint8), H, nearest=True) > 0


# ------------------------------------------------------------------------------------------------ differences
def tolerant_absdiff(a, b, r=TOL_PX):
    """Max-channel |a - b| allowing b to shift by up to r px (min over the (2r+1)^2 neighbourhood, via the
    neighbourhood min / max of b). Kills edge flicker from sub-pixel misregistration, keeps real changes."""
    a = a.astype(np.int16)
    if r <= 0:
        return np.abs(a - b.astype(np.int16)).max(-1)
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    bmax = cv2.dilate(b, k).astype(np.int16)
    bmin = cv2.erode(b, k).astype(np.int16)
    d = np.maximum(np.maximum(a - bmax, bmin - a), 0)
    return d.max(-1)


def nontarget_mask(src, cam, person, height, thr=MOVE_THR, grow=0.03):
    """Independent movers in the SOURCE: residual after the camera homography (both temporal neighbours), outside
    the dilated source subject, dilated by `grow` x subject height. bool [N,H,W]."""
    n, h, w = src.shape[:3]
    res = np.zeros((n, h, w), bool)
    k = np.ones((3, 3), np.uint8)
    for t in range(n - 1):
        H = cam["H"][t]
        wa = warp(src[t], H)
        ok = valid_after_warp(H, h, w)
        d = (tolerant_absdiff(src[t + 1], wa) > thr) & ok
        d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
        res[t + 1] |= d
        # same mover expressed in frame t coordinates
        res[t] |= warp(d.astype(np.uint8), np.linalg.inv(H), nearest=True).astype(bool)
    g = max(2, int(round(grow * height)))
    subj = morph(person, max(3, int(0.08 * height)))
    return morph(res, g) & ~subj


def align_out_to_src(out, src, r3, erode=6, max_disp=None):
    """Per-frame homography out_t -> src_t on R3 (output background registered onto the source). Falls back to
    identity when matches are poor or the implied shift exceeds max_disp (default 3% of width): a gross mismatch
    is a repaint, not a registration drift, and must not be aligned away."""
    n, h, w = out.shape[:3]
    max_disp = max_disp or 0.03 * w
    scale = min(1.0, WORK_W / w)
    al, info = np.empty_like(out), []
    for t in range(n):
        m = _mask(r3[t], scale, erode)
        H, k = homography(_gray(out[t], scale), _gray(src[t], scale), m, m, "orb")
        H = _rescale(H, scale)
        dsp = corner_disp(H, w, h)
        if k < MIN_INLIERS or dsp > max_disp:
            H, dsp = np.eye(3), 0.0
        a = warp(out[t], H)
        ok = valid_after_warp(H, h, w)
        a[~ok] = out[t][~ok]
        al[t] = a
        info.append(round(dsp, 3))
    return al, {"align_disp_px_mean": round(float(np.mean(info)), 3), "align_disp_px_max": round(float(np.max(info)), 3)}


WEAK_THR = 12  # = structural.FG_LO: weak-change level used only to decide what is connected to the body


def _frame_spill(td, strong, allowed, nontarget, dist, height, overhangs):
    """One frame: {overhang: spill %}, overhang %, non-target %. td = tolerant |out - src|, strong = opened td > thr,
    dist = px distance to R1uR2. Body = weak-change (td > WEAK_THR) components seeded by strong in-region changes."""
    tot = int(strong.sum())
    res = {"tot": tot}
    outside = strong & ~allowed
    res["nontarget"] = 100.0 * (outside & nontarget).sum() / tot if tot > 50 else 0.0
    outside &= ~nontarget
    body_px = None
    for o in overhangs:
        over = np.zeros_like(outside)
        if o > 0 and outside.any():
            if body_px is None:
                weak = (td > WEAK_THR) | strong
                _, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
                body = np.unique(lab[strong & allowed])
                body_px = np.isin(lab, body[body > 0])
            over = outside & body_px & (dist <= o * height)
        res[o] = 100.0 * (outside & ~over).sum() / tot if tot > 50 else 0.0
        res[f"over_{o}"] = 100.0 * over.sum() / tot if tot > 50 else 0.0
    return res


def spill_cam(out_al, src, allowed, nontarget, height, thr=CHANGE_THR, overhang=OVERHANG, tol=TOL_PX,
              overhangs=(0.0, 0.15, 0.25, 0.35)):
    """Camera-compensated spill (see module doc). out_al = output aligned to the source (align_out_to_src).
    Also returns the overhang sensitivity (spill at each overhang value)."""
    overhang = float(overhang)
    ovs = tuple(sorted({float(o) for o in overhangs} | {overhang}))
    k3 = np.ones((3, 3), np.uint8)
    rows = []
    for t in range(len(out_al)):
        dist = cv2.distanceTransform((~allowed[t]).astype(np.uint8), cv2.DIST_L2, 5)
        td = tolerant_absdiff(out_al[t], src[t], tol)
        strong = cv2.morphologyEx((td > thr).astype(np.uint8), cv2.MORPH_OPEN, k3).astype(bool)
        rows.append(_frame_spill(td, strong, allowed[t], nontarget[t], dist, height, ovs))
    v = np.array([r[overhang] for r in rows])
    return {"spill_cam_pct_max": round(float(v.max()), 2), "spill_cam_pct_mean": round(float(v.mean()), 2),
            "spill_cam_frame": int(v.argmax()), "overhang_pct_max": round(float(max(r[f"over_{overhang}"] for r in rows)), 2),
            "nontarget_pct_max": round(float(max(r["nontarget"] for r in rows)), 2),
            "overhang_sens": {str(o): round(float(max(r[o] for r in rows)), 2) for o in ovs},
            "spill_cam_series": [round(float(x), 2) for x in v]}


def spill_variants(out, out_al, src, allowed, nontarget, height):
    """Ablation ladder for the report: v1 -> +1px tolerance -> +alignment -> +non-target -> +overhang (full)."""
    from .metrics import spill_pct
    z = np.zeros_like(nontarget)
    tol = spill_cam(out, src, allowed, z, height, overhang=0, overhangs=(0.0,))["spill_cam_pct_max"]
    ta = spill_cam(out_al, src, allowed, z, height, overhang=0, overhangs=(0.0,))["spill_cam_pct_max"]
    full = spill_cam(out_al, src, allowed, nontarget, height)
    return {"v1": spill_pct(out, src, allowed)["spill_pct_max"], "tol": tol, "tol_align": ta,
            "tol_align_nontarget": full["overhang_sens"]["0.0"], "full": full["spill_cam_pct_max"]}, full


# ------------------------------------------------------------------------------------------------ LPIPS (models)
def warped_pairs(frames, cam):
    """(warp(frame_t, H_t), frame_{t+1}) with the invalid border filled from frame_{t+1}."""
    n, h, w = frames.shape[:3]
    a = np.empty_like(frames[:-1])
    for t in range(n - 1):
        x = warp(frames[t], cam["H"][t])
        ok = valid_after_warp(cam["H"][t], h, w)
        x[~ok] = frames[t + 1][~ok]
        a[t] = x
    return a, frames[1:]


def lpips_t_mc(models, frames, cam, boxes):
    """Motion-compensated adjacent LPIPS on per-frame crops (pair t uses box t+1, the target frame's box)."""
    a, b = warped_pairs(frames, cam)
    rs = lambda f, bx: cv2.resize(crop(f, bx), (224, 224), interpolation=cv2.INTER_AREA)  # noqa: E731
    A = np.stack([rs(a[t], boxes[t + 1]) for t in range(len(a))])
    B = np.stack([rs(b[t], boxes[t + 1]) for t in range(len(b))])
    return models.lpips(A, B)


def r3_tlpips_mc(models, out, src, cam, r3, nontarget, erode=4):
    """Temporal LPIPS outside the morphing interior: spatial LPIPS(warp(x_t), x_{t+1}) averaged over
    eroded R3_{t+1} minus non-target movers, output minus source. Returns per-transition excess + summary."""
    def series(x):
        a, b = warped_pairs(x, cam)
        sp = models.lpips_spatial(a, b)
        return sp
    so, ss = series(out), series(src)
    ex = []
    for t in range(len(so)):
        m = morph(r3[t + 1], -erode) & ~nontarget[t + 1]
        ex.append(float(so[t][m].mean() - ss[t][m].mean()) if m.sum() > 100 else np.nan)
    ex = np.array(ex)
    fin = np.isfinite(ex)
    k = int(np.nanargmax(ex)) if fin.any() else 0
    return {"r3_tlpips_mc_excess_mean": round(float(np.nanmean(ex)), 4) if fin.any() else None,
            "r3_tlpips_mc_excess_peak": round(float(ex[k]), 4) if fin.any() else None,
            "r3_tlpips_mc_excess_frame": k + 1}


def r3_lpips_aligned(models, out_al, src, r3):
    sp = models.lpips_spatial(out_al, src)
    v = np.array([float(sp[t][r3[t]].mean()) if r3[t].any() else np.nan for t in range(len(out_al))])
    return round(float(np.nanmean(v)), 4)

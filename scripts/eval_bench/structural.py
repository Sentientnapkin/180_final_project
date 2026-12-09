"""Structural single-body detector (Eval v2). DIAGNOSTIC / v2 SingleBody gate; v1 `single_body.py` is unchanged.

Works on a foreground mask of the GENERATED content: |out - source clean plate| inside the source-derived permitted
region R1 u R2 (hysteresis 28 / 12 on the max-channel difference, `hysteresis_fg`), cut at the source ground-contact line (drops wet-sand reflections and
contact shadows), optionally minus non-target movers (`motion_eval.nontarget_mask`). No SAM 2 is needed: the clean
plate is per frame and source-derived, so other players / waves stay in the plate and cancel.

Per frame cues (all sizes relative to the silhouette's own bbox or the source subject height: resolution free):
  multi_body   >= 2 large connected components (each >= 25% of the largest) separated by > 4% subject height
               (same rule as v1 single_body, kept for continuity).
  two_peaks    the silhouette's top profile (height above the bbox bottom per column) has >= 2 peaks, each with
               topographic prominence >= PROM x silhouette height and >= PEAK_SEP x silhouette width apart: two heads
               (double lion), a rider's head above an animal head, or a person overlapping an animal (dissolve).
  mass_split   column mass (vertical fg density) of the UPPER half of the silhouette has two body-sized lobes (each
               >= half the peak column mass) >= PEAK_SEP x width apart with a valley < MASS_VALLEY x
               the smaller lobe: two bodies side by side inside one blob (ghost trail / overlap).
  extra_legs   median count of separate vertical runs ("legs") on scanlines in the leg band (65-85% of the silhouette
               height) > MAX_LEGS: more limbs on the ground than one quadruped can show (stacked bodies).
  tower        on a wide silhouette (bbox w/h >= 1), the highest top-profile point rises >= 0.35 x height above the
               median top line (the back) and is <= 0.35 x width wide at half that relief: a torso + head standing above a quadruped body (rider / centaur).
  abstain      frames whose fg fills > 50% of R1 u R2 (a repainted region, not a body) are not scored.
Temporal cues (on the per-frame area, width and bbox aspect series): a transient spike = value / centred rolling
median (+-SPIKE_WIN frames) > SPIKE or < 1/SPIKE. A step change (hard cut) moves the centred median with it and so only
spikes for <= SPIKE_WIN frames; a transient extra body spikes and returns.

Clip verdict: a cue fires when it holds for >= MIN_RUN consecutive frames (temporal persistence), after bridging
single-frame dropouts (GAP = 1). `flag` = any
per-frame cue persistent (multi_body, two_peaks, mass_split, extra_legs). Temporal spikes are reported (`spike_*`) but
only count toward `flag` when they co-occur with a per-frame cue in the same run (`flag_spike_support`), because a
spike alone is also what a legitimate fast pose change produces.

Parameters are fixed on general shape priors, never tuned per clip:
  PROM 0.12        a head / second torso rises >= 1/8 of body height above the back or neck between the peaks
  PEAK_SEP 0.25    the two peaks are >= a quarter body length apart (not two ears / mane tufts)
  MASS_VALLEY 0.5  half-depth valley between lobes
  MAX_LEGS 4       a single quadruped shows at most 4 ground limbs
  MIN_RUN 3        >= 3 consecutive frames (~0.19 s at 16 fps): not codec / single-frame noise
`sensitivity()` re-runs the clip verdict over a grid of these values for the report.
"""
import cv2
import numpy as np

PROM = 0.12
PEAK_SEP = 0.25
MASS_VALLEY = 0.5
MAX_LEGS = 4
MIN_RUN = 3
ABSTAIN_FILL = 0.5  # fg filling > half of R1 u R2 is a repainted region, not a body: abstain on that frame
TOWER_PROM, TOWER_W, TOWER_ASPECT = 0.35, 0.35, 1.0
GAP = 1  # single-frame dropouts inside a cue run are bridged before the persistence test
SPIKE, SPIKE_WIN = 1.35, 6
LEG_BAND = (0.65, 0.85)
MIN_PX = 300
DEFAULTS = dict(prom=PROM, peak_sep=PEAK_SEP, mass_valley=MASS_VALLEY, max_legs=MAX_LEGS, min_run=MIN_RUN)
CUES = ("multi_body", "two_peaks", "mass_split", "extra_legs", "tower")


# ------------------------------------------------------------------------------------------------ mask prep
def clean_mask(m, foot_y=None, height=None, rel=0.15):
    """Close small gaps, cut below the source ground line (+3% height), keep components >= rel x largest."""
    m = m.astype(np.uint8)
    if foot_y is not None and height:
        cut = int(round(foot_y + 0.03 * height)) + 1
        m[max(cut, 0):] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if k <= 1:
        return np.zeros(m.shape, bool)
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= rel * areas.max())[0] + 1
    return np.isin(lab, keep)


FG_HI, FG_LO = 28, 12  # hysteresis on the max-channel |out - plate| (HI = metrics.foreground_masks threshold)


def hysteresis_fg(frame, plate, allowed, height, hi=FG_HI, lo=FG_LO):
    """Generated foreground of one frame: weak-change (> lo) components that contain a strong change (> hi), inside
    R1 u R2, closed with a disk of 2% subject height and hole-filled. A low-contrast body part (dark fur on dark grass)
    stays attached to its strongly changed parts instead of splitting the silhouette into fake 'bodies'."""
    d = np.abs(frame.astype(np.int16) - plate.astype(np.int16)).max(-1).astype(np.uint8)
    d = cv2.GaussianBlur(d, (5, 5), 0)
    weak = ((d > lo) & allowed).astype(np.uint8)
    weak = cv2.morphologyEx(weak, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k, lab = cv2.connectedComponents(weak, connectivity=8)
    if k <= 1:
        return np.zeros(allowed.shape, bool)
    seeds = np.unique(lab[(d > hi) & (weak > 0)])
    m = np.isin(lab, seeds[seeds > 0]).astype(np.uint8)
    r = max(2, int(round(0.02 * height)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    ff = m.copy()  # fill holes: flood the background from the border
    pad = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 1)
    return (m | (1 - ff)).astype(bool) if not m[0, 0] else m.astype(bool)


def generated_fg(frames, plate, allowed, geo=None, height=None, nontarget=None):
    """Foreground of the generated content inside R1 u R2 (hysteresis |out - plate|), minus non-target movers,
    cut at the source ground line, components >= 15% of the largest."""
    h = height or 0.5 * frames.shape[1]
    out = []
    for t in range(len(frames)):
        m = hysteresis_fg(frames[t], plate[t], allowed[t], h)
        if nontarget is not None:
            m &= ~nontarget[t]
        out.append(clean_mask(m, None if geo is None else geo[t, 3], height))
    return np.stack(out)


# ------------------------------------------------------------------------------------------------ 1-D helpers
def _smooth1d(x, w):
    w = max(1, int(w) | 1)
    if w <= 1 or len(x) < w:
        return np.asarray(x, float)
    k = np.ones(w) / w
    return np.convolve(np.pad(np.asarray(x, float), w // 2, mode="edge"), k, mode="valid")


def peaks_with_prominence(y):
    """Local maxima of y (plateaus collapsed) with topographic prominence. Returns [(index, prominence)]."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 3:
        return []
    out = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and y[j + 1] == y[i]:
            j += 1
        left = y[i - 1] if i > 0 else -np.inf
        right = y[j + 1] if j + 1 < n else -np.inf
        if y[i] > left and y[i] > right:
            c = (i + j) // 2
            # prominence: lowest point before reaching higher-or-equal ground on each side (or the end)
            lmin = y[i]
            k = i - 1
            while k >= 0 and y[k] < y[i]:
                lmin = min(lmin, y[k])
                k -= 1
            lbase = lmin
            rmin = y[i]
            k = j + 1
            while k < n and y[k] < y[i]:
                rmin = min(rmin, y[k])
                k += 1
            rbase = rmin
            out.append((c, float(y[i] - max(lbase, rbase))))
        i = j + 1
    return out


def two_lobes(y, min_sep, prom_abs):
    """Return (ok, (i, j)) if y has two peaks >= min_sep apart, each with prominence >= prom_abs."""
    pk = [(i, p) for i, p in peaks_with_prominence(y) if p >= prom_abs]
    for a in range(len(pk)):
        for b in range(a + 1, len(pk)):
            if abs(pk[b][0] - pk[a][0]) >= min_sep:
                return True, (pk[a][0], pk[b][0])
    return False, None


def runs_of(flags):
    """[(start, end_inclusive)] of True runs."""
    out, s = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and s is None:
            s = i
        elif not f and s is not None:
            out.append((s, i - 1))
            s = None
    return out


def bridge(flags, gap=1):
    """Fill isolated dropouts of <= gap frames between flagged frames (a per-frame cue that blinks off for one frame
    is still one event)."""
    f = np.array(flags, bool)
    runs = runs_of(f)
    for (a0, a1), (b0, b1) in zip(runs[:-1], runs[1:]):
        if b0 - a1 - 1 <= gap:
            f[a1 + 1:b0] = True
    return f.tolist()


def persistent(flags, min_run):
    return [r for r in runs_of(flags) if r[1] - r[0] + 1 >= min_run]


def centred_spike(x, win=SPIKE_WIN, ratio=SPIKE):
    x = np.asarray(x, float)
    out = np.zeros(len(x), bool)
    for t in range(len(x)):
        seg = x[max(0, t - win):t + win + 1]
        seg = seg[np.isfinite(seg)]
        if not np.isfinite(x[t]) or len(seg) < 3:
            continue
        med = np.median(seg)
        if med > 0:
            out[t] = x[t] / med > ratio or x[t] / med < 1 / ratio
    return out


# ------------------------------------------------------------------------------------------------ per frame
def frame_features(m, height, prom=PROM, peak_sep=PEAK_SEP, mass_valley=MASS_VALLEY, max_legs=MAX_LEGS):
    """Shape cues of one bool mask [H,W]. height = source subject height (px)."""
    from .single_body import components, separated
    ys, xs = np.where(m)
    f = {"area": int(len(xs)), "width": None, "aspect": None, "multi_body": False, "two_peaks": False,
         "mass_split": False, "extra_legs": False, "tower": False, "legs": 0, "peaks": None, "abstain": False}
    if len(xs) < MIN_PX:
        return f
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    f.update(width=int(bw), aspect=round(float(bw / bh), 4))
    boxes = components(m)
    f["multi_body"] = bool(len(boxes) >= 2 and separated(boxes, 0.04 * height))
    sub = m[y0:y1 + 1, x0:x1 + 1]
    col = sub.sum(0).astype(float)
    has = col > 0
    top = np.where(has, sub.argmax(0), bh)  # first fg row per column
    prof = np.where(has, bh - top, 0).astype(float)  # height above the bbox bottom
    prof = np.pad(_smooth1d(prof, max(3, int(0.03 * bw))), 1)  # height 0 outside the silhouette
    ok, pk = two_lobes(prof, peak_sep * bw, prom * bh)
    f["two_peaks"] = bool(ok)
    if bw / bh >= TOWER_ASPECT:  # rider: a narrow tall protrusion (torso + head) above a wide (quadruped) body
        back = float(np.median(prof[1:-1][has]))  # the silhouette's typical top line (the back)
        i = int(np.argmax(prof))
        relief = prof[i] - back
        if relief >= TOWER_PROM * bh:
            above = prof > back + relief / 2
            a, b = i, i
            while a > 0 and above[a - 1]:
                a -= 1
            while b + 1 < len(prof) and above[b + 1]:
                b += 1
            f["tower"] = bool(b - a + 1 <= TOWER_W * bw)
    f["peaks"] = None if pk is None else [int(x0 + pk[0] - 1), int(x0 + pk[1] - 1)]
    upper = sub[: max(1, bh // 2)].sum(0).astype(float)  # legs excluded: a stride legitimately splits leg mass
    mass = _smooth1d(upper, max(3, int(0.10 * bw)))
    big = [i for i, _ in peaks_with_prominence(np.pad(mass, 1)) if mass[max(i - 1, 0)] >= 0.5 * mass.max()]
    big = [i - 1 for i in big]  # body-sized lobes only (>= half the peak column mass); tails / rumps are not bodies
    for ia in range(len(big)):
        for ib in range(ia + 1, len(big)):
            a, b = sorted((big[ia], big[ib]))
            if b - a >= peak_sep * bw and mass[a:b + 1].min() < mass_valley * min(mass[a], mass[b]):
                f["mass_split"] = True
    legs = []
    min_leg = max(2, int(0.01 * height))
    for fr in np.linspace(*LEG_BAND, 5):
        row = sub[int(fr * (bh - 1))]
        legs.append(sum(1 for s, e in runs_of(row) if e - s + 1 >= min_leg))
    f["legs"] = int(np.median(legs))
    f["extra_legs"] = bool(f["legs"] > max_legs)
    return f


# ------------------------------------------------------------------------------------------------ clip
def verdict(feats, min_run=MIN_RUN):
    """Persistence + spike logic over per-frame features."""
    n = len(feats)
    res = {}
    any_run = []
    for c in CUES:
        fl = [bool(f[c]) for f in feats]
        runs = persistent(bridge(fl, GAP), min_run)
        res[f"{c}_frames"] = [i for i, v in enumerate(fl) if v]
        res[f"{c}_runs"] = runs
        res[f"flag_{c}"] = bool(runs)
        any_run += runs
    for key in ("area", "width", "aspect"):
        x = np.array([np.nan if f[key] in (None, 0) else float(f[key]) for f in feats])
        sp = centred_spike(x)
        res[f"spike_{key}_runs"] = persistent(sp, min_run)
    spike_frames = {t for k in ("area", "width", "aspect") for a, b in res[f"spike_{k}_runs"] for t in range(a, b + 1)}
    cue_frames = {t for a, b in any_run for t in range(a, b + 1)}
    res["flag_spike_support"] = bool(spike_frames & cue_frames)
    res["flag"] = bool(any_run)
    bad = np.zeros(n, bool)
    for a, b in any_run:
        bad[a:b + 1] = True
    res["bad_frames"] = np.where(bad)[0].tolist()
    res["bad_runs"] = runs_of(bad)
    res["fired"] = [c for c in CUES if res[f"flag_{c}"]]
    return res


def detect(fg, height, params=None, allowed=None):
    """fg bool [N,H,W] (generated foreground, see generated_fg); height = source subject height px; allowed = R1 u R2
    (frames where fg fills > ABSTAIN_FILL of it are not scored: abstain)."""
    p = {**DEFAULTS, **(params or {})}
    feats = []
    for t, m in enumerate(fg):
        if allowed is not None and m.sum() > ABSTAIN_FILL * allowed[t].sum():
            feats.append({"area": int(m.sum()), "width": None, "aspect": None, "abstain": True, "legs": 0,
                          "peaks": None, **{c: False for c in CUES}})
        else:
            feats.append(frame_features(m, height, p["prom"], p["peak_sep"], p["mass_valley"], p["max_legs"]))
    res = verdict(feats, p["min_run"])
    res["params"] = p
    res["per_frame"] = [{k: v for k, v in f.items()} for f in feats]
    res["abstain_frames"] = [t for t, f in enumerate(feats) if f.get("abstain")]
    res["note"] = "structural CC/profile/leg/tower/spike detector on |out - plate| fg; v2 SingleBody cue"
    return res


GRID = {"prom": [0.08, 0.10, 0.12, 0.15, 0.20], "peak_sep": [0.15, 0.25, 0.35], "max_legs": [4, 5, 6],
        "min_run": [2, 3, 4, 5]}


def sensitivity(fg, height, allowed=None):
    """One-at-a-time sweep of each parameter around DEFAULTS -> {param: {value: flag}}."""
    out = {}
    for k, vals in GRID.items():
        out[k] = {}
        for v in vals:
            out[k][str(v)] = detect(fg, height, {k: v}, allowed)["flag"]
    return out

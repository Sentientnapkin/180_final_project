"""Requested morph schedules g_t in [0,1] (0 = source human, 1 = full animal), frame/time/VAE-slot mapping,
observed event detection on the calibrated CLIP trajectory, and E_schedule.

Schedule specs (inclusive frame ranges; ramp frames are strictly between the end states):
  rt:a,b,c,d    round trip: human < a, outbound ramp a..b, animal hold b+1..c-1, return ramp c..d, human > d
  a2h:a,b       one-way animal -> human: animal < a, ramp a..b, human > b
  h2a:a,b       one-way human -> animal
  const0 / const1   no transformation requested (controls)
  named: sched_sym_242, sched_early_long, sched_late_fast, sched_late_fast_offgrid (see SCHEDULES).

E_schedule = mean_t |s_hat_t - g_t| is a CLIP proxy (foreground crop, reference-calibrated); it is meant to be
paired with human onset / arrival / return annotations, not to replace them.
"""
import numpy as np

FPS = 16
SCHEDULES = {
    "sched_sym_242": "rt:5,20,29,44",
    "sched_early_long": "rt:5,12,37,44",
    "sched_late_fast": "rt:17,24,33,40",
    # off-grid boundary probe: ramps start / end mid VAE chunk (slot s = frames 4s-3..4s)
    "sched_late_fast_offgrid": "rt:15,22,35,42",
}
LO, HI = 0.15, 0.85  # event thresholds on the calibrated trajectory


def vae_slot(f):
    """Wan 4x temporal VAE: latent slot 0 = frame 0, slot s = frames 4s-3..4s."""
    f = np.asarray(f)
    return np.where(f == 0, 0, (f + 3) // 4)


def _ramp(n, a, b, up=True):
    t = np.arange(n, dtype=float)
    r = np.clip((t - a + 1) / (b - a + 2), 0, 1)
    return r if up else 1 - r


def parse_schedule(spec, n):
    """spec -> (g [n], legs). legs: list of dict(dir=+1|-1, start=a, end=b) in frame indices."""
    spec = SCHEDULES.get(spec, spec)
    kind, _, args = spec.partition(":")
    v = [int(x) for x in args.split(",")] if args else []
    if kind == "rt":
        a, b, c, d = v
        if not 0 < a <= b < c <= d < n - 1:
            raise ValueError(f"bad round-trip schedule {spec} for {n} frames")
        g = np.minimum(_ramp(n, a, b, True), _ramp(n, c, d, False))
        legs = [dict(dir=1, start=a, end=b), dict(dir=-1, start=c, end=d)]
    elif kind in ("a2h", "h2a"):
        a, b = v
        if not 0 < a <= b < n - 1:
            raise ValueError(f"bad one-way schedule {spec} for {n} frames")
        up = kind == "h2a"
        g = _ramp(n, a, b, up)
        legs = [dict(dir=1 if up else -1, start=a, end=b)]
    elif kind in ("const0", "const1"):
        g = np.full(n, float(kind == "const1"))
        legs = []
    else:
        raise ValueError(f"unknown schedule spec {spec!r}")
    return g, legs


def schedule_table(spec, n, fps=FPS):
    """Frame / timestamp / VAE-slot mapping of a schedule (for schedules.json and reports)."""
    g, legs = parse_schedule(spec, n)
    ev = requested_events(g, legs)
    return {
        "spec": SCHEDULES.get(spec, spec), "frames": n, "fps": fps, "vae_slots": int(vae_slot(n - 1)) + 1,
        "g": [round(float(x), 4) for x in g],
        "legs": [{**leg, "start_s": round(leg["start"] / fps, 4), "end_s": round(leg["end"] / fps, 4),
                  "start_slot": int(vae_slot(leg["start"])), "end_slot": int(vae_slot(leg["end"])),
                  "start_on_slot_boundary": bool(leg["start"] % 4 == 1),
                  "end_on_slot_boundary": bool(leg["end"] % 4 == 0)} for leg in legs],
        "events": {k: (None if f is None else {"frame": int(f), "t_s": round(f / fps, 4), "slot": int(vae_slot(f))})
                   for k, f in ev.items() if k != "hold_frames"},
        "hold_frames": ev["hold_frames"],
    }


def requested_events(g, legs):
    ev = {"onset": None, "arrival": None, "return_onset": None, "recovery": None}
    for leg in legs:
        if leg["dir"] > 0:
            ev["onset"] = leg["start"]
            ev["arrival"] = leg["end"] + 1
        else:
            ev["return_onset"] = leg["start"]
            ev["recovery"] = leg["end"] + 1
    ev["hold_frames"] = int((g >= 1 - 1e-6).sum())
    return ev


def smooth(x, k=3):
    """3-frame running median then 3-tap mean (edge-padded)."""
    x = np.asarray(x, float)
    p = np.pad(x, k // 2, mode="edge")
    med = np.array([np.median(p[i:i + k]) for i in range(len(x))])
    p = np.pad(med, 1, mode="edge")
    return (p[:-2] + p[1:-1] + p[2:]) / 3


def _first_sustained(cond, start, stop, run=2):
    for t in range(max(0, start), min(len(cond), stop)):
        if cond[t:t + run].all() and t + run <= len(cond):
            return t
    return None


def observed_events(s_hat, g, legs, lo=LO, hi=HI, search=16):
    """Event frames from the smoothed calibrated trajectory, searched within +-`search` frames of each leg."""
    s = smooth(s_hat)
    n = len(s)
    ev = {"onset": None, "arrival": None, "return_onset": None, "recovery": None}
    for leg in legs:
        a, b = leg["start"], leg["end"]
        lo_win, hi_win = a - search, b + 1 + search
        if leg["dir"] > 0:
            ev["onset"] = _first_sustained(s > lo, lo_win, hi_win)
            ev["arrival"] = _first_sustained(s >= hi, (ev["onset"] or lo_win), hi_win)
        else:
            ev["return_onset"] = _first_sustained(s < hi, lo_win, hi_win)
            ev["recovery"] = _first_sustained(s < lo, (ev["return_onset"] or lo_win), hi_win)
    above = s >= hi
    best = cur = 0
    for v in above:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    ev["hold_frames"] = int(best)
    return ev


def timing_errors(s_hat, g, legs, fps=FPS):
    """Per-event frame errors (observed - requested; None = event never observed) + E_schedule."""
    req, obs = requested_events(g, legs), observed_events(s_hat, g, legs)
    err = {}
    for k in ("onset", "arrival", "return_onset", "recovery"):
        if req[k] is None:
            continue
        err[k] = {"requested": req[k], "observed": obs[k],
                  "error_frames": None if obs[k] is None else int(obs[k] - req[k]),
                  "error_s": None if obs[k] is None else round((obs[k] - req[k]) / fps, 4),
                  "requested_slot": int(vae_slot(req[k])),
                  "observed_slot": None if obs[k] is None else int(vae_slot(obs[k]))}
    err["hold"] = {"requested": req["hold_frames"], "observed": obs["hold_frames"],
                   "error_frames": obs["hold_frames"] - req["hold_frames"]}
    e_sched = float(np.mean(np.abs(np.clip(s_hat, -0.5, 1.5) - g)))
    return {"events": err, "E_schedule": round(e_sched, 4),
            "E_schedule_note": "CLIP proxy (mean |s_hat - g|, s_hat clipped to [-0.5,1.5]); pair with human annotations"}


def midpoint_errors(s_hat, legs, search=16):
    """Per leg: frame where the smoothed calibrated trajectory first (sustained 2 frames) crosses 0.5 in the leg's
    direction vs the requested midpoint (start + end) / 2. Robust to the noisy 15%/85% plateaus; None = never."""
    s = smooth(s_hat)
    out = []
    for leg in legs:
        req = (leg["start"] + leg["end"]) / 2.0
        cond = s >= 0.5 if leg["dir"] > 0 else s < 0.5
        obs = None  # a real crossing: previous frame on the other side, then 2 sustained frames
        for t in range(max(1, leg["start"] - search), min(len(s) - 1, leg["end"] + 1 + search)):
            if not cond[t - 1] and cond[t:t + 2].all():
                obs = t
                break
        out.append({"dir": leg["dir"], "requested": req, "observed": obs,
                    "error_frames": None if obs is None else round(obs - req, 1)})
    return out

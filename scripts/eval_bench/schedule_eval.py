"""Counterfactual-schedule scoring (Workstream D): K renders of the SAME source + animal + seed that differ only in
the requested schedule (e.g. Early / Centered / Late). Reuses timing.py for events and E_schedule.

Per render (calibrated progress s_hat, requested schedule spec):
  measured onset / arrival (timing.observed_events: sustained 15% / 85% crossings), 50% midpoint
  (timing.midpoint_errors), boundary error in frames (observed - requested) and E_schedule.
Across renders (ordered by requested onset):
  monotonic       measured onsets (and arrivals, midpoints) are strictly increasing in the requested order,
                  with a tolerance: consecutive measured values must differ in the requested direction by at
                  least MIN_SEP frames (default 1). Events never observed break monotonicity.
  shift_gain      slope of measured midpoint vs requested midpoint (1.0 = the schedule moves the morph frame for
                  frame; 0 = the morph ignores the requested timing).
  timing_collapse True when the K progress curves are essentially the same curve: max pairwise mean |s_i - s_j|
                  < COLLAPSE_L1 AND the measured midpoint spread < COLLAPSE_SPREAD frames while the requested
                  midpoint spread is >= 2x that. (The model renders one timing whatever it is asked.)
Constants are frame / progress units, fixed a priori: MIN_SEP 1 f, COLLAPSE_L1 0.08 (~ the CLIP s_hat noise floor
on static-camera clips), COLLAPSE_SPREAD 2 f (half the 4-frame OnTime tolerance of schema.T).
"""
import numpy as np

from .timing import midpoint_errors, observed_events, parse_schedule, requested_events, smooth, timing_errors

MIN_SEP = 1
COLLAPSE_L1 = 0.08
COLLAPSE_SPREAD = 2.0


def _req_mid(legs):
    up = [lg for lg in legs if lg["dir"] > 0] or legs
    return (up[0]["start"] + up[0]["end"]) / 2.0 if up else None


def render_events(s_hat, spec):
    s_hat = np.asarray(s_hat, float)
    g, legs = parse_schedule(spec, len(s_hat))
    req, obs = requested_events(g, legs), observed_events(s_hat, g, legs)
    te = timing_errors(s_hat, g, legs)
    mids = midpoint_errors(s_hat, legs)
    m_up = next((m for m in mids if m["dir"] > 0), mids[0] if mids else None)
    out = {"spec": spec, "E_schedule": te["E_schedule"],
           "requested": {k: req[k] for k in ("onset", "arrival", "return_onset", "recovery")},
           "observed": {k: obs[k] for k in ("onset", "arrival", "return_onset", "recovery")},
           "requested_mid": m_up["requested"] if m_up else None, "observed_mid": m_up["observed"] if m_up else None}
    out["boundary_error"] = {k: (None if out["observed"][k] is None or out["requested"][k] is None
                                 else int(out["observed"][k] - out["requested"][k]))
                             for k in out["requested"] if out["requested"][k] is not None}
    errs = [abs(v) if v is not None else np.inf for v in out["boundary_error"].values()]
    out["max_abs_boundary_error"] = None if not errs or not np.isfinite(max(errs)) else int(max(errs))
    out["mid_error"] = None if out["observed_mid"] is None else round(out["observed_mid"] - out["requested_mid"], 1)
    return out


def is_monotonic(values, min_sep=MIN_SEP):
    if any(v is None for v in values):
        return False
    return all(b - a >= min_sep for a, b in zip(values[:-1], values[1:]))


def score_counterfactual(curves, specs, names=None):
    """curves: list of s_hat arrays (same length), specs: requested schedule per curve. Returns a dict."""
    if len(curves) != len(specs) or len(curves) < 2:
        raise ValueError("need >= 2 curves with one schedule each")
    n = len(curves[0])
    if any(len(c) != n for c in curves):
        raise ValueError("all counterfactual renders must have the same frame count")
    names = names or [f"r{i}" for i in range(len(curves))]
    per = [render_events(c, s) for c, s in zip(curves, specs)]
    order = np.argsort([p["requested"]["onset"] if p["requested"]["onset"] is not None else p["requested_mid"]
                        for p in per], kind="stable")
    on = [per[i]["observed"]["onset"] for i in order]
    ar = [per[i]["observed"]["arrival"] for i in order]
    md = [per[i]["observed_mid"] for i in order]
    rq = [per[i]["requested_mid"] for i in order]
    sm = [smooth(np.asarray(c, float)) for c in curves]
    l1 = max(float(np.mean(np.abs(sm[i] - sm[j]))) for i in range(len(sm)) for j in range(i + 1, len(sm)))
    md_ok = [m for m in md if m is not None]
    req_spread = float(max(rq) - min(rq))
    obs_spread = float(max(md_ok) - min(md_ok)) if len(md_ok) >= 2 else 0.0
    collapse = bool(l1 < COLLAPSE_L1 or (obs_spread < COLLAPSE_SPREAD and req_spread >= 2 * COLLAPSE_SPREAD))
    gain = None
    pairs = [(r, m) for r, m in zip(rq, md) if m is not None]
    if len(pairs) >= 2 and np.ptp([p[0] for p in pairs]) > 0:
        gain = round(float(np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)[0]), 3)
    return {"order": [names[i] for i in order], "per_render": {names[i]: per[i] for i in range(len(per))},
            "monotonic_onset": is_monotonic(on), "monotonic_arrival": is_monotonic(ar),
            "monotonic_mid": is_monotonic(md), "monotonic": is_monotonic(on) and is_monotonic(ar),
            "mean_abs_boundary_error": round(float(np.mean([p["max_abs_boundary_error"] for p in per
                                                            if p["max_abs_boundary_error"] is not None])), 2)
            if any(p["max_abs_boundary_error"] is not None for p in per) else None,
            "E_schedule_mean": round(float(np.mean([p["E_schedule"] for p in per])), 4),
            "max_pairwise_curve_L1": round(l1, 4), "requested_mid_spread": req_spread,
            "observed_mid_spread": obs_spread, "shift_gain": gain, "timing_collapse": collapse}


def synthetic_curve(spec, n, lag=0, noise=0.0, seed=0, amp=1.0):
    """Ideal calibrated progress for a schedule (the requested g), shifted by `lag` frames, plus Gaussian noise."""
    g, _ = parse_schedule(spec, n)
    idx = np.clip(np.arange(n) - lag, 0, n - 1)
    rng = np.random.default_rng(seed)
    return amp * g[idx] + noise * rng.standard_normal(n)

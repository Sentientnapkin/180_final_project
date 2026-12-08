"""Conjunctive pass schema: Pass = Complete & Return & SingleBody & Gradual & OnTime & Preserved.

Thresholds are pre-registered here (set from the beach dev notes BEFORE Exp 1 labels were scored, not tuned on them).
Each per-metric flag below is one "detector" in the Exp 1 stress matrix. SingleBody uses the diagnostic heuristic
here only because no human labels exist yet; with human labels, SingleBody comes from the raters.
"""
import numpy as np

T = {
    "complete_s_hat": 0.60,       # calibrated peak progress needed for a full transformation
    "complete_raw": 0.020,        # raw CLIP magnitude max_t s_t - s_src
    "return_s_hat": 0.35,         # calibrated end-state progress must fall back below this (if return requested)
    "cci_max": 0.45,              # one adjacent step carrying > 45% of a leg's semantic change = cut
    "lpips_t_bbox": 0.20,         # peak adjacent LPIPS on the R1/R2 crop inside a leg
    "reversals_max": 2,
    "timing_frames": 4,           # |onset / arrival / return / recovery error| (frames)
    "r3_lpips": 0.06,             # R3 LPIPS raw (repaint)
    "r3_flow_epe": 0.60,          # R3 background flow EPE vs source / max(source R3 flow magnitude, 1 px)
    "endpoint_dino": 0.90,
    "spill_pct": 5.0,
    "speed_ratio": (0.5, 1.8),    # subject speed vs source
    "path_err_rel": 0.35,         # centroid path error / subject height
    "articulation_ratio": 0.45,   # subject internal motion vs source
}

CONDITIONS = ("Complete", "Return", "SingleBody", "Gradual", "OnTime", "Preserved")


def _bad(x, thr, above=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return x > thr if above else x < thr


def metric_flags(r, t=None):
    """Per-metric failure flags (True = metric says FAIL, False = pass, None = not computable).
    t: optional threshold dict overriding T (recalibrate_schema.py); default = the pre-registered strict T."""
    T = globals()["T"] if t is None else {**globals()["T"], **t}
    f = {}
    f["raw_clip_mag"] = _bad(r.get("raw_magnitude"), T["complete_raw"], above=False)
    f["s_hat_peak"] = _bad(r.get("s_hat_peak"), T["complete_s_hat"], above=False)
    f["return"] = None if r.get("s_hat_end") is None else bool(r["s_hat_end"] > T["return_s_hat"])
    ccis = [leg["CCI"] for leg in r.get("legs", []) if leg.get("CCI") is not None]
    f["cci"] = (max(ccis) > T["cci_max"]) if ccis else None
    revs = [leg["reversals"] for leg in r.get("legs", [])]
    f["reversals"] = (max(revs) > T["reversals_max"]) if revs else None
    pk = [p["peak"] for p in r.get("lpips_t_bbox_legs", []) if p.get("peak") is not None]
    f["lpips_t_bbox"] = (max(pk) > T["lpips_t_bbox"]) if pk else None
    pkf = [p["peak"] for p in r.get("lpips_t_full_legs", []) if p.get("peak") is not None]
    f["lpips_t_full"] = (max(pkf) > T["lpips_t_bbox"]) if pkf else None
    mids = r.get("timing", {}).get("midpoints")
    if mids is not None:  # gate on the robust 50%-crossing per leg; 15/85% event errors are reported, not gated
        errs = [abs(e["error_frames"]) if e.get("error_frames") is not None else 99 for e in mids]
    else:
        errs = [abs(e["error_frames"]) if e.get("error_frames") is not None else 99
                for k, e in r.get("timing", {}).get("events", {}).items() if k != "hold"]
    f["timing"] = (max(errs) > T["timing_frames"]) if errs else None
    f["r3_lpips"] = _bad(r.get("r3_lpips_mean"), T["r3_lpips"])
    f["r3_flow"] = _bad(r.get("r3_flow_epe_rel", r.get("r3_flow_epe_mean")), T["r3_flow_epe"])
    f["endpoint_dino"] = _bad(r.get("endpoint_dino"), T["endpoint_dino"], above=False)
    f["spill"] = _bad(r.get("spill_pct_max"), T["spill_pct"])
    sr = r.get("motion", {}).get("speed_ratio_median")
    pe = r.get("motion", {}).get("path_err_rel")
    f["motion"] = None if sr is None else bool(sr < T["speed_ratio"][0] or sr > T["speed_ratio"][1]
                                               or (pe is not None and pe > T["path_err_rel"]))
    ar = r.get("articulation_ratio")
    f["articulation"] = _bad(ar, T["articulation_ratio"], above=False)
    f["single_body_heur"] = r.get("single_body", {}).get("flag")
    return f


def conditions(f, return_requested=True):
    """Map metric flags to the six schema conditions (True = condition holds)."""
    def ok(*keys):
        vals = [f.get(k) for k in keys if f.get(k) is not None]
        return not any(vals)
    c = {"Complete": ok("raw_clip_mag", "s_hat_peak"),
         "Return": ok("return") if return_requested else True,
         "SingleBody": ok("single_body_heur"),
         "Gradual": ok("cci", "lpips_t_bbox"),  # reversals: reported alongside CCI, not gated (spec E1.2)
         "OnTime": ok("timing"),
         "Preserved": ok("r3_lpips", "r3_flow", "endpoint_dino", "spill")}
    c["Pass"] = all(c[k] for k in CONDITIONS)
    return c


def failure_rates(rows):
    """rows: list of condition dicts -> per-condition failure rate."""
    n = max(len(rows), 1)
    return {k: round(sum(not r[k] for r in rows) / n, 3) for k in CONDITIONS + ("Pass",)}

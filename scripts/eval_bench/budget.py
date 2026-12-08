"""Compute-budget accounting. Cold-start end-to-end latency counts every stage (SAM 2, plate, keyframes, preview
screening INCLUDING failed seeds, diffusion, compositing, API calls); amortized latency spreads one-time stages over
the clips that reuse them. Summaries: single-sample, equal-N and equal-time.
"""
STAGES = ("sam2", "plate", "keyframes", "screening", "diffusion", "composite", "api")


def cold_start(stages):
    """stages: {stage: seconds} -> total (missing stages count 0 but are listed)."""
    return {"total_s": round(sum(float(stages.get(k, 0) or 0) for k in STAGES), 2),
            "missing": [k for k in STAGES if k not in stages]}


def amortized(stages, shared=("sam2", "plate", "keyframes"), n_clips=1):
    per = sum(float(stages.get(k, 0) or 0) for k in STAGES if k not in shared)
    one = sum(float(stages.get(k, 0) or 0) for k in shared)
    return round(per + one / max(n_clips, 1), 2)


def summary(runs, budget_s=None, n=None):
    """runs: list of {method, seconds, gpu_s, vram_gb, api_usd, passed}. Returns single-sample, equal-N (first n
    per method) and equal-time (runs fitting in budget_s, in order) pass rates per method."""
    out = {}
    for m in sorted({r["method"] for r in runs}):
        rs = [r for r in runs if r["method"] == m]
        eq_n = rs[:n] if n else rs
        t, eq_t = 0.0, []
        for r in rs:
            if budget_s is not None and t + r["seconds"] > budget_s:
                break
            t += r["seconds"]
            eq_t.append(r)
        rate = lambda xs: round(sum(bool(x["passed"]) for x in xs) / len(xs), 3) if xs else None  # noqa: E731
        out[m] = {"N": len(rs), "single_sample_pass": bool(rs[0]["passed"]), "equal_N_pass_rate": rate(eq_n),
                  "equal_time_pass_rate": rate(eq_t), "equal_time_n": len(eq_t),
                  "gpu_s": round(sum(r.get("gpu_s", 0) for r in rs), 1),
                  "vram_gb_max": max(r.get("vram_gb", 0) for r in rs), "api_usd": sum(r.get("api_usd", 0) for r in rs)}
    return out

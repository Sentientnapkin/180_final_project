"""Run metrics: timing of every step, API usage, output stats and transition-quality heuristics.

Every `run` appends one entry to <out>/metrics.json (so a keyframes run and a later video run
on the same folder are both kept) and rewrites <out>/metrics.csv (one row per step, all runs).
The file is saved after every step, so a crash keeps everything recorded up to that point.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

import cv2
import numpy as np


def usage_dict(obj) -> dict:
    """Token usage from an Interaction (`.usage`) or a generate_content response (`.usage_metadata`)."""
    u = getattr(obj, "usage", None)
    if u is not None:
        out = {k: getattr(u, k, None) for k in ("total_input_tokens", "total_output_tokens",
                                                 "total_thought_tokens", "total_cached_tokens",
                                                 "total_tokens")}
        return {k: v for k, v in out.items() if v is not None}
    u = getattr(obj, "usage_metadata", None)
    if u is not None:
        out = dict(total_input_tokens=getattr(u, "prompt_token_count", None),
                   total_output_tokens=getattr(u, "candidates_token_count", None),
                   total_thought_tokens=getattr(u, "thoughts_token_count", None),
                   total_cached_tokens=getattr(u, "cached_content_token_count", None),
                   total_tokens=getattr(u, "total_token_count", None))
        return {k: v for k, v in out.items() if v is not None}
    return {}


class Metrics:
    def __init__(self, out_dir: str | None, command: str = "", args: dict | None = None):
        self.out_dir = out_dir
        self.t0 = time.time()
        self.run = dict(run_id=uuid.uuid4().hex[:8], command=command,
                        started=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        args=args or {}, host=platform.node(), python=platform.python_version(),
                        steps=[], quality=[], summary={})
        self._runs = []
        if out_dir:
            p = os.path.join(out_dir, "metrics.json")
            if os.path.exists(p):
                try:
                    with open(p) as f:
                        self._runs = json.load(f).get("runs", [])
                except (json.JSONDecodeError, OSError):
                    self._runs = []

    @contextmanager
    def step(self, stage: str, name: str = "", **info):
        """Time a step. The yielded dict can be filled with extra fields (usage, ids, sizes...)."""
        rec = dict(stage=stage, name=name, start_s=round(time.time() - self.t0, 3), **info)
        t = time.perf_counter()
        try:
            yield rec
            rec.setdefault("status", "ok")
        except BaseException as e:
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"[:500]
            raise
        finally:
            rec["seconds"] = round(time.perf_counter() - t, 3)
            self.run["steps"].append(rec)
            self.save()

    def skipped(self, stage: str, name: str = "", reason: str = "reused", **info):
        self.run["steps"].append(dict(stage=stage, name=name, status=reason, seconds=0.0, **info))
        self.save()

    def quality(self, kind: str, name: str, **values):
        self.run["quality"].append(dict(kind=kind, name=name, **values))
        self.save()

    def _summary(self) -> dict:
        by_stage: dict[str, dict] = {}
        tokens: dict[str, dict] = {}
        for s in self.run["steps"]:
            b = by_stage.setdefault(s["stage"], dict(count=0, ok=0, errors=0, reused=0, seconds=0.0))
            b["count"] += 1
            b["seconds"] = round(b["seconds"] + s.get("seconds", 0.0), 3)
            b["ok" if s.get("status") == "ok" else "errors" if s.get("status") == "error" else "reused"] += 1
            model = s.get("model")
            if model and s.get("usage"):
                t = tokens.setdefault(model, {})
                for k, v in s["usage"].items():
                    t[k] = t.get(k, 0) + (v or 0)
        for b in by_stage.values():
            b["mean_seconds"] = round(b["seconds"] / b["ok"], 3) if b["ok"] else None
        gen_seconds = sum(s.get("requested_seconds", 0) for s in self.run["steps"]
                          if s["stage"] in ("segment", "generate_video", "refine") and s.get("status") == "ok")
        return dict(wall_seconds=round(time.time() - self.t0, 3), by_stage=by_stage,
                    tokens_by_model=tokens, generated_video_seconds=gen_seconds,
                    images_generated=by_stage.get("keyframe", {}).get("ok", 0),
                    api_calls=sum(1 for s in self.run["steps"] if s.get("model") and s.get("status") == "ok"))

    def save(self):
        self.run["summary"] = self._summary()
        if not self.out_dir:
            return
        runs = [r for r in self._runs if r.get("run_id") != self.run["run_id"]] + [self.run]
        with open(os.path.join(self.out_dir, "metrics.json"), "w") as f:
            json.dump(dict(runs=runs), f, indent=2, default=str)
        cols = ["run_id", "stage", "name", "status", "seconds", "start_s", "model",
                "requested_seconds", "input_tokens", "output_tokens", "thought_tokens",
                "total_tokens", "bytes", "error"]
        with open(os.path.join(self.out_dir, "metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in runs:
                for s in r["steps"]:
                    u = s.get("usage") or {}
                    w.writerow(dict(s, run_id=r["run_id"], input_tokens=u.get("total_input_tokens"),
                                    output_tokens=u.get("total_output_tokens"),
                                    thought_tokens=u.get("total_thought_tokens"),
                                    total_tokens=u.get("total_tokens")))

    def print_summary(self, log=print):
        s = self._summary()
        log(f"metrics: wall {s['wall_seconds']:.1f}s, {s['api_calls']} API calls, "
            f"{s['images_generated']} images, {s['generated_video_seconds']}s of video generated")
        for stage, b in s["by_stage"].items():
            mean = f", mean {b['mean_seconds']:.1f}s" if b["mean_seconds"] else ""
            log(f"  {stage:<15} x{b['count']:<3} {b['seconds']:7.1f}s{mean}"
                + (f"  ({b['reused']} reused)" if b["reused"] else "")
                + (f"  ({b['errors']} errors)" if b["errors"] else ""))


# --------------------------------------------------------------------------- local stats
def video_stats(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = dict(fps=round(fps, 3), frames=n, duration_s=round(n / fps, 3) if fps else None,
               width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
               height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), bytes=os.path.getsize(path))
    cap.release()
    return out


def _small_gray(img: np.ndarray, size=(160, 90)) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.GaussianBlur(cv2.resize(g, size, interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)


def _frames(path: str) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(_small_gray(f))
    cap.release()
    return out


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def segment_quality(video: str, first_img: str, last_img: str) -> dict:
    """Heuristics for one generated transition (grayscale, 160x90, blurred; 0-255 scale).

    endpoint_*_mad   how far the segment's first/last frame is from its keyframe (lower = anchored)
    pop_ratio        largest frame-to-frame change / median change (high = a sudden jump)
    progress_*       p(t) = d(f,first) / (d(f,first) + d(f,last)) should rise steadily 0 -> 1.
                     linearity_err is the mean |p - linear ramp|; late_frac is how much of the
                     progress happens in the final third (~0.33 = even; near 1 = hold-then-pop).
    Motion and camera movement also change pixels, so treat these as relative indicators for
    comparing runs, not absolute truths.
    """
    fr = _frames(video)
    if len(fr) < 3:
        return dict(frames=len(fr))
    k0, k1 = _small_gray(cv2.imread(first_img)), _small_gray(cv2.imread(last_img))
    diffs = np.array([_mad(a, b) for a, b in zip(fr, fr[1:])])
    d0 = np.array([_mad(f, k0) for f in fr])
    d1 = np.array([_mad(f, k1) for f in fr])
    p = d0 / np.maximum(d0 + d1, 1e-6)
    ramp = np.linspace(0, 1, len(p))
    third = len(p) // 3
    total = p[-1] - p[0]
    late = (p[-1] - p[-third - 1]) / total if third and abs(total) > 1e-6 else None
    return dict(frames=len(fr), endpoint_first_mad=round(float(d0[0]), 2),
                endpoint_last_mad=round(float(d1[-1]), 2),
                median_frame_diff=round(float(np.median(diffs)), 3),
                pop_ratio=round(float(diffs.max() / max(np.median(diffs), 1e-6)), 2),
                pop_at_s=round(float(diffs.argmax() + 1) / 24.0, 2),
                progress_linearity_err=round(float(np.abs(p - ramp).mean()), 3),
                progress_late_frac=round(float(late), 3) if late is not None else None,
                max_progress_jump=round(float(np.diff(p).max()), 3))


def join_quality(video: str, boundaries_s: list[float], fps: float) -> list[dict]:
    """At each stitch boundary: frame difference across the join vs the median nearby change."""
    fr = _frames(video)
    diffs = np.array([_mad(a, b) for a, b in zip(fr, fr[1:])])
    out = []
    for t in boundaries_s:
        i = int(round(t * fps)) - 1                     # diff between frame i and i+1
        if not 0 <= i < len(diffs):
            continue
        local = np.concatenate([diffs[max(0, i - 12):i], diffs[i + 1:i + 13]])
        med = float(np.median(local)) if len(local) else float(np.median(diffs))
        out.append(dict(at_s=round(t, 3), join_diff=round(float(diffs[i]), 3),
                        local_median=round(med, 3), spike_ratio=round(float(diffs[i] / max(med, 1e-6)), 2)))
    return out


def keyframe_step_mad(paths: list[str]) -> list[float]:
    """How different each keyframe is from the previous one (lower = smaller steps)."""
    imgs = [_small_gray(cv2.imread(p)) for p in paths]
    return [round(_mad(a, b), 2) for a, b in zip(imgs, imgs[1:])]

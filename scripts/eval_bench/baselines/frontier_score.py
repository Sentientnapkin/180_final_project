#!/usr/bin/env python3
"""Track 1 (prompt-only / naive baselines) + Tier 2 (commercial drop folder) scoring, and the Track 1 vs Track 2
report. Every clip gets exactly the Step 2 treatment plus two extra layers:

  1. fair scorer (eval_bench/score.py, strict pre-registered schema) on the RAW output and on the uniform-R3
     composite built exactly as Step 2 (fair.py cmd_score: metrics.composite with the bench R3 from the source mask
     only; tex additionally gets the same real-defender paste);
  2. Eval v2 camera-compensated spill / source-excess LPIPS-T / aligned R3 LPIPS (eval_v2.score_v2 + flags_v2,
     schema.T thresholds unchanged) on cal / tex, both views;
  3. VBench-style metrics (eval_bench/vbench_style.py), both views.

  frontier_score.py track1 [--wait]      frontier_baselines/<task>/<arm>_s<seed>/out.mp4 (arm != B*) -> score_*.json,
                                         v2_*.json, vbench_*.json; --wait polls STATUS.md until both
                                         "L RENDERS DONE" and "Q RENDERS DONE" are posted and every clip is scored
  frontier_score.py step2v2              Eval v2 on the Step 2 cal / tex seeds 0-3 (Track 2 comparison)
  frontier_score.py tier2 [--trim ...]   tier2_commercial/{beach,cal,texas}.mp4 (+ the Gemini Omni beach reference)
                                         -> tier2_commercial/scored/<name>/ + TIER2_SCORES.md
  frontier_score.py report               frontier_baselines/FRONTIER_REPORT.md + frontier_scores.json + grids
Run from scripts/:  $RT -m eval_bench.baselines.frontier_score <cmd>
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from .. import schema
from ..common import read_clip, write_clip
from .fair import CONDS, defender_paste, summarize
from .tasks import ARMS, MR, OUT as STEP2, SEEDS, TASKS

CRED = MR / "eval_framework/credibility_run"
FR = CRED / "frontier_baselines"
T2 = CRED / "tier2_commercial"
GEMINI_RAW81 = MR / "visual_experiments/track_a/wave3_5/gemini/gate81/raw81.mp4"
GEMINI_OFFSET = 29  # beach49 task frame i == beach81 frame i + 29 (source match, mean |diff| <= 6.5)
TIER2_NAMES = {"beach": "beach", "cal": "cal", "texas": "tex"}


def fit_frames(frames, n):
    """Uniformly resample a clip to n frames (same rule as eval_v2.load_clip / score._fit_frames)."""
    if len(frames) == n:
        return frames
    return frames[np.round(np.linspace(0, len(frames) - 1, n)).astype(int)]


def write_lossless(path, frames, fps=16):
    """RGB frames -> lossless H.264 (qp 0, yuv444p): the fitted raw view adds no re-encode loss."""
    import subprocess
    n, h, w, _ = frames.shape
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r",
           str(fps), "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)


def trim_frames(frames, fps, start=None, end=None):
    """Keep [start, end) seconds of a clip decoded at fps (None = clip start / end)."""
    a = 0 if start is None else int(round(start * fps))
    b = len(frames) if end is None else int(round(end * fps))
    if not 0 <= a < b <= len(frames):
        raise ValueError(f"bad trim {start}-{end}s for {len(frames)} frames @ {fps} fps")
    return frames[a:b]


def excess_legs(v1, src_lpips_t, legs, n):
    from ..metrics import peak_in_legs
    ex = np.asarray(v1["lpips_t_bbox"], float) - src_lpips_t
    return [round(float(x), 4) for x in ex], peak_in_legs(ex, legs, n)


class Scorer:
    def __init__(self, device=None, vbench=True):
        from ..common import Models
        from ..vbench_style import VBModels
        self.models = Models(device)
        self.vbm = VBModels(self.models.device) if vbench else None
        self.ctx, self.v2 = {}, {}

    def task_ctx(self, name):
        from ..score import TaskCtx
        if name not in self.ctx:
            t = TASKS[name]
            self.ctx[name] = TaskCtx(t["task"], t["score_refs"], self.models, animal=t["animal"])
        return self.ctx[name]

    def v2_task(self, name):
        from .. import eval_v2
        from ..metrics import lpips_t
        if name not in self.v2:
            tk = eval_v2.Task(TASKS[name]["task"])
            tk.src_lpips_t = lpips_t(self.models, tk.src, boxes=tk.boxes_allowed)
            self.v2 = {name: tk}  # one camera-tracked task in memory at a time
        return self.v2[name]

    def prepare(self, name, d, frames=None, src_name="out.mp4"):
        """Raw frames (task size, task length) -> d/out_fit.mp4 if they had to be resized / resampled; then the
        uniform-R3 composite d/comp.mp4. Returns (native path, comp path, prep info)."""
        from ..metrics import composite
        ctx, t = self.task_ctx(name), TASKS[name]
        info = {}
        if frames is None:
            frames, meta = read_clip(d / src_name, size=(ctx.w, ctx.h))
            info.update(native_hw=meta["native_hw"], native_frames=meta["frames"], fps=meta["fps"])
        native = d / src_name
        if len(frames) != ctx.n or info.get("native_hw", [ctx.h, ctx.w]) != [ctx.h, ctx.w] or src_name != "out.mp4":
            frames = fit_frames(frames, ctx.n)
            native = d / "out_fit.mp4"
            write_lossless(native, frames)
            info["fitted"] = (f"resized to {ctx.w}x{ctx.h} and uniformly resampled to {ctx.n} frames "
                              "(lossless H.264 4:4:4, so no extra generation loss in the raw view)")
        t0 = time.monotonic()
        comp = composite(frames, ctx.src, ctx.reg["r3"])
        if t["defenders"]:
            comp = defender_paste(t, comp, ctx.src)
        write_clip(d / "comp.mp4", comp)
        info["composite_sec"] = round(time.monotonic() - t0, 2)
        return native, d / "comp.mp4", info

    def score_dir(self, name, d, frames=None, src_name="out.mp4", force=False, extra=None):
        from .. import eval_v2
        from ..score import score_clip
        from ..timing import parse_schedule
        from ..vbench_style import score_path
        t = TASKS[name]
        if (d / "vbench_comp.json").exists() and not force:
            return
        native, comp, info = self.prepare(name, d, frames, src_name)
        info.update(extra or {})
        (d / "prep.json").write_text(json.dumps(info, indent=1))
        ctx = self.task_ctx(name)
        _, legs = parse_schedule(t["schedule"], ctx.n)
        for tag, p in (("native", native), ("comp", comp)):
            r = score_clip(p, ctx, t["schedule"])
            r.update(task=name, view=tag, **{k: v for k, v in info.items() if k == "composite_sec"})
            (d / f"score_{tag}.json").write_text(json.dumps(r, indent=1))
            if name != "beach":
                self.score_v2(name, p, r, d / f"v2_{tag}.json")
            if self.vbm is not None:
                (d / f"vbench_{tag}.json").write_text(json.dumps(score_path(p, self.vbm), indent=1))
        print(name, d.name, "scored", flush=True)

    def score_v2(self, name, path, r1, dst):
        from .. import eval_v2
        from ..timing import parse_schedule
        tk = self.v2_task(name)
        _, legs = parse_schedule(TASKS[name]["schedule"], tk.n)
        v2, _ = eval_v2.score_v2(path, tk, self.models, legs)
        v2["lpips_t_excess"], v2["lpips_t_excess_legs"] = excess_legs(r1, tk.src_lpips_t, legs, tk.n)
        f2 = eval_v2.flags_v2(r1, v2)
        c2 = schema.conditions(f2, return_requested=False)
        keep = {k: v2.get(k) for k in ("spill_cam_pct_max", "overhang_sens", "r3_lpips_aligned", "lpips_t_excess_legs",
                                       "r3_tlpips_mc_mean", "lpips_t_mc_src_peak")}
        keep["structural"] = {k: v2["structural"].get(k) for k in ("flag", "fired", "bad_runs")}
        dst.write_text(json.dumps({"v2": keep, "flags_v2": f2, "cond_v2": c2}, indent=1,
                                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# ------------------------------------------------------------------------------------------------ discovery
def track1_dirs():
    for name in TASKS:
        for d in sorted((FR / name).glob("*_s*")):
            if d.is_dir() and not re.match(r"B\d_s", d.name) and (d / "out.mp4").exists():
                yield name, d


def parse_run(d):
    arm, _, s = d.name.rpartition("_s")
    return arm, int(s) if s.isdigit() else s


def status_done():
    # unquoted announcements only (instructions like 'then write "Q RENDERS DONE"' must not count)
    lines = (FR / "STATUS.md").read_text().splitlines()
    done = lambda k: any(k in ln and f'"{k}"' not in ln for ln in lines)  # noqa: E731
    return done("L RENDERS DONE") and done("Q RENDERS DONE")


def stable(p, age=90):
    """A render is picked up once its mp4 has not changed for `age` s (writers may still be muxing). "Now" is read
    from the same filesystem (a touched probe file): the NFS server clock runs ~9 min ahead of this host's."""
    probe = p.parent / ".mtime_probe"
    probe.touch()
    now = probe.stat().st_mtime
    probe.unlink()
    return now - p.stat().st_mtime > age


def cmd_track1(a):
    sc = Scorer(a.device)
    while True:
        for name, d in track1_dirs():
            if (d / "vbench_comp.json").exists() and not a.force:
                continue
            if not stable(d / "out.mp4"):
                continue
            try:
                sc.score_dir(name, d, force=a.force)
            except Exception as e:  # one bad render must not stop the poller
                print("FAILED", name, d.name, repr(e), flush=True)
                (d / "score_error.txt").write_text(repr(e))
        if not a.wait:
            break
        if status_done() and all((d / "vbench_comp.json").exists() or (d / "score_error.txt").exists()
                                 for _, d in track1_dirs()):
            break
        time.sleep(120)
    print("track1 scoring done", flush=True)


def cmd_step2v2(a):
    sc = Scorer(a.device, vbench=False)
    for name in ("cal", "tex"):
        for arm in ARMS:
            for s in SEEDS:
                d = STEP2 / name / f"{arm}_s{s}"
                for tag, p in (("native", d / "out.mp4"), ("comp", d / "comp.mp4")):
                    dst = d / f"v2_{tag}.json"
                    if dst.exists() and not a.force:
                        continue
                    r1 = json.loads((d / f"score_{tag}.json").read_text())
                    sc.score_v2(name, p, r1, dst)
                print(name, arm, s, "v2 done", flush=True)


# ------------------------------------------------------------------------------------------------ tier 2
def cmd_tier2(a):
    sc = Scorer(a.device)
    trims = {}
    for spec in a.trim or []:  # name=start:end seconds
        k, _, v = spec.partition("=")
        s, _, e = v.partition(":")
        trims[k] = (float(s) if s else None, float(e) if e else None)
    items = []
    for fname, task in TIER2_NAMES.items():
        p = T2 / f"{fname}.mp4"
        if p.exists():
            items.append((fname, task, p))
    if a.gemini and GEMINI_RAW81.exists():
        items.append(("gemini_omni_beach_ref", "beach", GEMINI_RAW81))
    rows = []
    for label, task, p in items:
        d = T2 / "scored" / label
        d.mkdir(parents=True, exist_ok=True)
        ctx = sc.task_ctx(task)
        frames, meta = read_clip(p, size=(ctx.w, ctx.h))
        extra = {"input": str(p), "native_hw": meta["native_hw"], "native_frames": meta["frames"], "fps": meta["fps"]}
        if label == "gemini_omni_beach_ref":
            frames = frames[GEMINI_OFFSET:GEMINI_OFFSET + ctx.n]
            extra["window"] = f"beach81 frames {GEMINI_OFFSET}-{GEMINI_OFFSET + ctx.n - 1} (= beach49 task frames 0-48)"
        elif label in trims:
            frames = trim_frames(frames, meta["fps"], *trims[label])
            extra["trim_s"] = trims[label]
        sc.score_dir(task, d, frames=frames, src_name="input.mp4", force=True, extra=extra)
        rows.append((label, task, d))
    write_tier2_table(rows)


def load_view(d, tag, task):
    r = json.loads((d / f"score_{tag}.json").read_text())
    s = summarize(r, task == "beach")
    vb = d / f"vbench_{tag}.json"
    s["vbench"] = json.loads(vb.read_text()) if vb.exists() else None
    v2 = d / f"v2_{tag}.json"
    if v2.exists():
        x = json.loads(v2.read_text())
        c2 = x["cond_v2"]
        s["v2"] = {"pass": bool(c2["Pass"]), "n_ok": sum(bool(c2[k]) for k in CONDS), "conds": c2,
                   "spill_cam": x["v2"]["spill_cam_pct_max"]}
    else:
        s["v2"] = None
    return s


def write_tier2_table(rows):
    L = ["# Tier 2 commercial drop folder: scores", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by "
         "`scripts/eval_bench/score_tier2.sh`. Strict pre-registered schema; Return required on beach only; "
         "Eval v2 (camera-compensated) on cal / tex only.", "",
         "| clip | task | view | pass (strict) | checks met /6 | failed | Eval v2 pass / checks | R3 LPIPS | spill % "
         "(v2 cam) | timing err f | LPIPS-T crop | VBench bg cons | motion smooth | temporal flicker | imaging q | "
         "subject cons (diag.) |", "|" + "---|" * 16]
    for label, task, d in rows:
        for tag in ("native", "comp"):
            s = load_view(d, tag, task)
            vb = s["vbench"] or {}
            v2 = s["v2"]
            failed = ",".join(k for k in CONDS if not s["conds"][k]) or "none"
            v2c = "-" if v2 is None else f"{'PASS' if v2['pass'] else 'fail'} / {v2['n_ok']}"
            sp = f"{s['spill']:.1f}" + ("" if v2 is None else f" ({v2['spill_cam']:.1f})")
            view = "Raw Output" if tag == "native" else "Post-Composited (uniform R3)"
            te = "-" if s["timing_err"] is None else s["timing_err"]
            vcols = " | ".join(str(vb.get(k, "-")) for k in ("background_consistency", "motion_smoothness",
                                                             "temporal_flickering", "imaging_quality",
                                                             "subject_consistency_diag"))
            L.append(f"| {label} | {task} | {view} | {'PASS' if s['pass'] else 'fail'} | {s['n_ok']} | {failed} | "
                     f"{v2c} | {s['r3_lpips']:.3f} | {sp} | {te} | {s['lpips_t_bbox'] or 0:.3f} | {vcols} |")
    L += ["", "Subject consistency (DINO) is a diagnostic only: a genuine morph changes the subject, so lower is "
          "expected and is not a failure.", ""]
    if any(lb == "gemini_omni_beach_ref" for lb, _, _ in rows):
        L += ["**Gemini Omni reference (beach).** `" + str(GEMINI_RAW81) + "` is the existing retimed Omni clip on the "
              "81-frame beach timeline (no new API call). Its frames align spatially with the 49-frame beach task "
              f"at offset {GEMINI_OFFSET} (beach49 f0-48 = beach81 f29-77), but its morph schedule does not: Omni "
              "starts transforming at beach81 f6 and is already mostly lion at beach49 f0. So Complete / Return / "
              "OnTime / timing are not comparable for this clip; R3 LPIPS, spill and the VBench-style columns are.", ""]
    (T2 / "TIER2_SCORES.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ hand-check sheets
_REG = {}


def task_boxes(name):
    """Per-frame square R1 u R2 boxes of a task (CPU, source-only)."""
    from ..metrics import fg_boxes
    from ..regions import build_regions, load_task
    if name not in _REG:
        src, person, plate, _ = load_task(TASKS[name]["task"])
        reg, _ = build_regions(src, person, plate)
        bx = fg_boxes(reg, "allowed")
        ok = [i for i, b in enumerate(bx) if b is not None]
        _REG[name] = [b if b is not None else bx[min(ok, key=lambda j: abs(j - i))] for i, b in enumerate(bx)]
    return _REG[name]


def contact_sheet(name, path, step=None, cols=9, tile=200, grow=1.5):
    """Dense subject-centred contact sheet for eyeballing riders / double bodies / identity breaks: every `step`-th
    frame (beach 2, football 3), cropped to the task's R1 u R2 box grown by `grow`, frame index stamped."""
    import cv2
    frames, _ = read_clip(path, size=(832, 480))
    n = len(frames)
    step = step or (2 if n <= 49 else 3)
    boxes = task_boxes(name)
    tiles = []
    for i in range(0, n, step):
        x0, y0, x1, y1 = boxes[min(i, len(boxes) - 1)]
        cx, cy, hs = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * grow / 2
        a, b = int(max(0, cx - hs)), int(max(0, cy - hs))
        c, e = int(min(832, cx + hs)), int(min(480, cy + hs))
        t = cv2.resize(frames[i][b:e, a:c], (tile, tile), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"f{i}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[k:k + cols], 1) for k in range(0, len(tiles), cols)]
    return np.concatenate(rows, 0)


def cmd_sheets(a):
    import cv2
    dst = FR / "hand_check_sheets"
    dst.mkdir(exist_ok=True)
    dirs = list(track1_dirs())
    for arm in (a.step2_arms.split(",") if a.step2_arms else []):  # Track 2 runs (Step 2 dirs), seeds 0-3
        dirs += [(name, STEP2 / name / f"{arm}_s{s}") for name in TASKS for s in SEEDS]
    for name, d in dirs:
        p = dst / f"{name}__{d.name}.jpg"
        if (p.exists() and not a.force) or not stable(d / "out.mp4"):
            continue
        sh = contact_sheet(name, d / "out.mp4")
        cv2.imwrite(str(p), cv2.cvtColor(sh, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(p.name, flush=True)


# ------------------------------------------------------------------------------------------------ report
def gather():
    """All Track 2 (Step 2 B0-B5, seeds 0-3) and Track 1 rows: {task, arm, seed, track, native, comp}."""
    rows = []
    for name in TASKS:
        for arm in ARMS:
            for s in SEEDS:
                d = STEP2 / name / f"{arm}_s{s}"
                if (d / "score_comp.json").exists():
                    lg = json.loads((d / "log.json").read_text())
                    rows.append(dict(task=name, arm=arm, seed=s, track=2, dir=str(d), render_sec=lg.get("render_sec"),
                                     native=load_view(d, "native", name), comp=load_view(d, "comp", name)))
    for name, d in track1_dirs():
        if not (d / "vbench_comp.json").exists():
            continue
        arm, s = parse_run(d)
        lg = json.loads((d / "log.json").read_text()) if (d / "log.json").exists() else {}
        rows.append(dict(task=name, arm=arm, seed=s, track=1, dir=str(d), render_sec=lg.get("render_sec"),
                         native=load_view(d, "native", name), comp=load_view(d, "comp", name)))
    return rows


def _m(v, f="{:.3f}"):
    v = [x for x in v if x is not None]
    return f.format(np.mean(v)) if v else "-"


DISPLAY = {"T1_lucy11": "Lucy-Edit 1.1", "T1_ditto_local": "Ditto (local)", "T1_ditto_global": "Ditto (global)",
           "T1_qwen_perframe": "per-frame Qwen-Image-Edit", "T1_wan22_vace": "Wan2.2-VACE-Fun (B2 conditioning)",
           "T1_wan22_vace_keys": "Wan2.2-VACE-Fun + our keys (B3 conditioning)",
           "B0": "B0 cross-dissolve", "B1": "B1 FLF2V chain", "B2": "B2 vanilla VACE", "B3": "B3 VACE + our keys",
           "B4": "**B4 Ours full40**", "B5": "**B5 Ours lx2v4**"}
ORDER = ["T1_lucy11", "T1_ditto_local", "T1_ditto_global", "T1_qwen_perframe", "T1_wan22_vace", "T1_wan22_vace_keys",
         "B0", "B1", "B2", "B3", "B4", "B5"]


def arm_list(rows):
    arms = {(r["track"], r["arm"]) for r in rows}
    return sorted(arms, key=lambda x: (x[0], ORDER.index(x[1]) if x[1] in ORDER else 99, x[1]))


def cmd_report(a):
    rows = gather()
    hc = json.loads((FR / "hand_check.json").read_text()) if (FR / "hand_check.json").exists() else {}
    arms = arm_list(rows)
    out = {"rows": rows, "hand_check": hc}
    sel = lambda task, tr, arm: [r for r in rows if r["task"] == task and r["arm"] == arm and r["track"] == tr]  # noqa
    L = ["# Frontier baselines: Track 1 (prompt-only / naive) vs Track 2 (matched conditioning)", "",
         "Seeds 0-3 per arm (Track 1 arms: whatever seeds rendered; n column). Strict pre-registered schema; Return "
         "required on beach only. Eval v2 = camera-compensated schema (cal, tex only). Bodies = hand-checked from "
         "dense contact sheets (hand_check.json): max simultaneous bodies; clips with a rider or a double body / "
         "clips checked.", ""]
    # ---- task-macro summary
    L += ["## Summary (task-macro: each task weighted equally)", "",
          "| track | arm | tasks | pass rate Raw Output | pass rate Post-Composited | checks met /6 Raw Output | "
          "checks met /6 Post-Composited | rider or double (hand) |", "|" + "---|" * 8]
    macro = {}
    for tr, arm in arms:
        per = []
        for task in TASKS:
            rs = sel(task, tr, arm)
            if rs:
                per.append({k: float(np.mean([float(r[v][m]) for r in rs]))
                            for k, (v, m) in {"pn": ("native", "pass"), "pc": ("comp", "pass"),
                                              "on": ("native", "n_ok"), "oc": ("comp", "n_ok")}.items()})
        hcs = [hc[k] for k in hc if k.split("/")[1].rpartition("_s")[0] == arm]
        m = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        macro[f"{tr}/{arm}"] = m | {"tasks": len(per)}
        rd = f"{sum(bool(h['rider'] or h['double_body']) for h in hcs)}/{len(hcs)}" if hcs else "not hand-checked"
        L.append(f"| {tr} | {DISPLAY.get(arm, arm)} | {len(per)} | {m['pn']:.2f} | {m['pc']:.2f} | {m['on']:.2f} | "
                 f"{m['oc']:.2f} | {rd} |")
    out["macro"] = macro
    L.append("")
    for view, title in (("native", "Raw Output"), ("comp", "Post-Composited (uniform R3)")):
        L += [f"## {title}", "", "| task | track | arm | n | pass (strict) | checks met /6 | Eval v2 pass / checks "
              "| R3 LPIPS (bg change) | spill % (v2 cam) | temporal flicker | timing err f | render s / clip | "
              "auto multi-body flag | hand-checked bodies (max; rider or double) |", "|" + "---|" * 14]
        for task in TASKS:
            for tr, arm in arms:
                rs = sel(task, tr, arm)
                if not rs:
                    continue
                v = [r[view] for r in rs]
                v2 = [x["v2"] for x in v if x["v2"]]
                v2c = (f"{sum(x['pass'] for x in v2)}/{len(v2)} / {np.mean([x['n_ok'] for x in v2]):.2f}"
                       if v2 else "-")
                sp = _m([x["spill"] for x in v], "{:.1f}") + (f" ({_m([x['spill_cam'] for x in v2], '{:.1f}')})"
                                                             if v2 else "")
                hcs = [hc.get(f"{task}/{r['arm']}_s{r['seed']}") for r in rs]
                hcs = [h for h in hcs if h]
                bodies = (f"{max(h['bodies'] for h in hcs)}; {sum(bool(h['rider'] or h['double_body']) for h in hcs)}"
                          f"/{len(hcs)}" if hcs else "not hand-checked")
                rsec = _m([r["render_sec"] for r in rs], "{:.0f}")
                mb = f"{sum(x['single_body_flag'] for x in v)}/{len(v)}"
                L.append(f"| {task} | {tr} | {DISPLAY.get(arm, arm)} | {len(rs)} | {sum(x['pass'] for x in v)}/{len(v)} | "
                         f"{np.mean([x['n_ok'] for x in v]):.2f} | {v2c} | {_m([x['r3_lpips'] for x in v])} | {sp} | "
                         f"{_m([(x['vbench'] or {}).get('temporal_flickering') for x in v])} | "
                         f"{_m([x['timing_err'] for x in v], '{:.1f}')} | {rsec} | {mb} | {bodies} |")
        L.append("")
    L += ["## VBench-style (mean over seeds; Raw Output / Post-Composited)", "",
          "| task | track | arm | background consistency | motion smoothness | temporal flickering | imaging quality "
          "(MUSIQ) | subject consistency (DINO), diagnostic¹ |", "|" + "---|" * 8]
    vs = FR / "vbench_source.json"  # the real source window (vbench_style clip inputs/<task>_source.mp4)
    vsrc = {Path(x["path"]).name.split("_")[0].replace("texas", "tex"): x for x in json.loads(vs.read_text())} \
        if vs.exists() else {}
    keys = ("background_consistency", "motion_smoothness", "temporal_flickering", "imaging_quality",
            "subject_consistency_diag")
    for task in TASKS:
        if task in vsrc:
            L.append(f"| {task} | - | source footage (reference) | " +
                     " | ".join(f"{vsrc[task][k]:.3f}" for k in keys) + " |")
        for tr, arm in arms:
            rs = sel(task, tr, arm)
            if rs:
                L.append(f"| {task} | {tr} | {DISPLAY.get(arm, arm)} | " + " | ".join(
                    " / ".join(_m([(r[v]["vbench"] or {}).get(k) for r in rs]) for v in ("native", "comp"))
                    for k in keys) + " |")
    L.append("")
    (FR / "FRONTIER_REPORT.md").write_text("\n".join(L) + "\n")
    (FR / "frontier_scores.json").write_text(json.dumps(out, indent=1, default=str))
    print("\n".join(L))


def best_seed(rs, view="comp"):
    """Equal-N pick, same method-independent rule as Step 2: most checks met (composite), then lowest LPIPS-T."""
    return min(rs, key=lambda r: (-r[view]["n_ok"], r[view]["lpips_t_bbox"] if r[view]["lpips_t_bbox"] is not None
                                  else 9))


def cmd_grids(a):
    """Raw-output qualitative grid per task: every Track 1 arm + Track 2 B3 / B5 (best seed by the Step 2 rule),
    7 frames across the transition window -> deliverables/eval/fig_frontier_qualitative_<task>.png (< 2 MB)."""
    import cv2
    from ..timing import parse_schedule
    rows = gather()
    dst = Path(a.out) if a.out else Path(__file__).resolve().parents[3] / "deliverables/eval"
    order = ["T1_lucy11", "T1_ditto_local", "T1_ditto_global", "T1_qwen_perframe", "T1_wan22_vace",
             "T1_wan22_vace_keys", "B3", "B5"]
    for task, t in TASKS.items():
        n = t["n"]
        _, legs = parse_schedule(t["schedule"], n)
        lo, hi = max(0, legs[0]["start"] - 4), min(n - 1, legs[-1]["end"] + 4)
        idx = np.round(np.linspace(lo, hi, 7)).astype(int)
        tw, th, lw = 168, 97, 150
        arms = [x for x in order if any(r["task"] == task and r["arm"] == x for r in rows)]
        arms += sorted({r["arm"] for r in rows if r["task"] == task and r["track"] == 1} - set(arms))
        strips = []
        for arm in arms:
            rs = [r for r in rows if r["task"] == task and r["arm"] == arm and (r["track"] == 1 or r["seed"] in SEEDS)]
            if not rs or (arm.startswith("B") and arm not in ("B3", "B5")):
                continue
            b = best_seed(rs)
            v, _ = read_clip(Path(b["dir"]) / "out.mp4", size=(tw, th))
            v = fit_frames(v, n)
            lab = np.full((th, lw, 3), 255, np.uint8)
            name = arm.replace("T1_", "")
            cv2.putText(lab, name[:16], (4, th // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
            cv2.putText(lab, f"{'T1' if b['track'] == 1 else 'T2'} s{b['seed']} {b['native']['n_ok']}/6 raw",
                        (4, th // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (70, 70, 70), 1)
            strips.append(np.concatenate([lab] + [v[i] for i in idx], 1))
        if not strips:
            continue
        head = np.full((20, strips[0].shape[1], 3), 255, np.uint8)
        for j, i in enumerate(idx):
            cv2.putText(head, f"f{i}", (lw + j * tw + 4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)
        im = np.concatenate([head] + strips, 0)
        p = dst / f"fig_frontier_qualitative_{task}.png"
        cv2.imwrite(str(p), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 9])
        print(p, round(p.stat().st_size / 1e6, 2), "MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("track1", "step2v2", "tier2", "sheets", "report", "grids"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--step2-arms", default="", help="sheets: also Track 2 arms, e.g. B3,B5")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--trim", nargs="*", help="tier2: name=start:end seconds, e.g. cal=1.0:6.0")
    ap.add_argument("--no-gemini", dest="gemini", action="store_false")
    a = ap.parse_args()
    {"track1": cmd_track1, "step2v2": cmd_step2v2, "tier2": cmd_tier2, "sheets": cmd_sheets,
     "report": cmd_report, "grids": cmd_grids}[a.cmd](a)


if __name__ == "__main__":
    main()

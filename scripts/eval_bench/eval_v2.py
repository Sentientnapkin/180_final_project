#!/usr/bin/env python3
"""Eval v2 validation run: camera-compensated metrics (motion_eval) + structural single-body (structural) on top of
the stored v1 scores, then the v2 schema (v1 thresholds unchanged, camera-compensated inputs).

  eval_v2 run       Exp 1 (34 clips) + football finals (4 shots x 480p/720p) + beach 720p seeds -> clips/*.json
  eval_v2 report    before/after tables, TP/FP/FN, FAR, figures -> EVAL_V2_REPORT.md, eval_v2_results.json
Run with:  source scripts/env_gpu.sh <gpu>; cd scripts; $RT -m eval_bench.eval_v2 <cmd>

v2 schema = schema.conditions over schema.metric_flags with four inputs swapped for their camera-compensated /
structural versions (thresholds from schema.T, unchanged):
  spill          spill_pct_max          -> spill_cam_pct_max            (T spill_pct 5.0)
  lpips_t_bbox   raw adjacent LPIPS     -> LPIPS-T in EXCESS of the source's own LPIPS-T on the same crop and
                                           transition (T lpips_t_bbox 0.20). The background-homography motion-
                                           compensated LPIPS-T is reported as a diagnostic only: the crop follows a
                                           camera-tracked subject, so warping by the background H misaligns the subject
                                           and RAISES the value (source uw 0.19 -> 0.29, beach 0.18 -> 0.21).
  r3_lpips       R3 LPIPS raw           -> min(raw, R3 LPIPS after out->src align) (T r3_lpips 0.06)
  single_body    v1 CC + CLIP split, unchanged by default; structural.flag is reported and only gates SingleBody
                 with gate_structural=True (its false positives on genuine transition hybrids cost too much FRR).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import motion_eval as ME
from . import schema
from . import structural as ST
from .common import EVAL_ROOT, MORPH_RUNS, read_clip

OUT = MORPH_RUNS / "next_gen_opt/phase3_eval_v2"
E1 = EVAL_ROOT / "exp1_stress_test"
S1 = EVAL_ROOT / "credibility_run/step1_finals"
POSITIVE_STRUCT = {"rider", "cross_dissolve"}  # mandatory structural positives (Exp 1 tags)
SECONDARY_STRUCT = {"crumple_cape"}  # structural failures reported separately
BEACH_LABELS = {"s3": True, "s0": None, "s23": False, "s99": False, "s11_st40": False}  # visual audit (None = ambiguous)


class Task:
    """Source-only context for one task: regions, camera track, non-target movers (no output looked at)."""

    def __init__(self, path):
        from .regions import build_regions, load_task
        self.src, self.person, plate, _ = load_task(path)
        self.plate = plate if plate is not None else np.median(self.src, 0).astype(np.uint8)[None].repeat(len(self.src), 0)
        self.n, self.h, self.w = self.person.shape
        self.reg, self.meta = build_regions(self.src, self.person, plate)
        self.allowed = self.reg["r1"] | self.reg["r2"]
        self.height = self.meta["subject_height_px"]
        self.cam = ME.camera_track(self.src, self.reg["r3"])
        self.nontarget = ME.nontarget_mask(self.src, self.cam, self.person, self.height)
        from .metrics import fg_boxes
        self.boxes_allowed = fg_boxes(self.reg, "allowed")
        self.meta.update({"cam_disp_px_median": round(float(np.median(self.cam["disp_px"])), 3),
                          "cam_disp_px_max": round(float(self.cam["disp_px"].max()), 3),
                          "cam_inliers_median": int(np.median(self.cam["inliers"])),
                          "nontarget_pct": round(100 * float(self.nontarget.mean()), 2)})


def load_clip(path, task):
    out, meta = read_clip(path, size=(task.w, task.h))
    if len(out) != task.n:
        out = out[np.round(np.linspace(0, len(out) - 1, task.n)).astype(int)]
    return out


def score_v2(path, task, models, legs, with_lpips=True):
    from .metrics import peak_in_legs
    out = load_clip(path, task)
    out_al, al = ME.align_out_to_src(out, task.src, task.reg["r3"])
    r = {"path": str(path), **al}
    r["spill_ladder"], full = ME.spill_variants(out, out_al, task.src, task.allowed, task.nontarget, task.height)
    r.update(full)
    fg = ST.generated_fg(out, task.plate, task.allowed, task.reg["geo"], task.height, task.nontarget)
    sd = ST.detect(fg, task.height, allowed=task.allowed)
    sd["sensitivity"] = ST.sensitivity(fg, task.height, task.allowed)
    r["structural"] = sd
    if with_lpips:
        lp = ME.lpips_t_mc(models, out, task.cam, task.boxes_allowed)
        lp_src = ME.lpips_t_mc(models, task.src, task.cam, task.boxes_allowed)
        r["lpips_t_mc"] = [round(float(v), 4) for v in lp]
        r["lpips_t_mc_src_peak"] = round(float(lp_src.max()), 4)
        r["lpips_t_mc_legs"] = peak_in_legs(lp, legs, task.n)
        r.update(ME.r3_tlpips_mc(models, out, task.src, task.cam, task.reg["r3"], task.nontarget))
        r["r3_lpips_aligned"] = ME.r3_lpips_aligned(models, out_al, task.src, task.reg["r3"])
    return r, fg


def flags_v2(r1, v2, gate_structural=False):
    """v1 metric flags with the camera-compensated / structural inputs swapped in (schema.T thresholds)."""
    f = dict(schema.metric_flags(r1))
    T = schema.T
    sp = (v2.get("overhang_sens") or {}).get(str(float(ME.OVERHANG)), v2.get("spill_cam_pct_max"))
    if sp is not None:
        f["spill"] = bool(sp > T["spill_pct"])
    pk = [p["peak"] for p in v2.get("lpips_t_excess_legs", []) if p.get("peak") is not None]
    if pk:  # LPIPS-T on the R1uR2 crop beyond the source's own change at the same transition
        f["lpips_t_bbox"] = bool(max(pk) > T["lpips_t_bbox"])
    if v2.get("r3_lpips_aligned") is not None:  # alignment is a nuisance correction: credited only if it helps
        raw = r1.get("r3_lpips_mean")
        v = v2["r3_lpips_aligned"] if raw is None else min(raw, v2["r3_lpips_aligned"])
        f["r3_lpips"] = bool(v > T["r3_lpips"])
    f["single_body_v1"] = f.get("single_body_heur")
    f["structural"] = v2["structural"]["flag"]
    if gate_structural:
        f["single_body_heur"] = bool(f.get("single_body_heur")) or bool(v2["structural"]["flag"])
    return f


# ------------------------------------------------------------------------------------------------ clip sets
def exp1_items():
    from .exp1 import TASKS
    man = json.loads((E1 / "exp1_manifest.json").read_text())
    key = json.loads((E1 / "exp1_key.json").read_text())
    for c in man["clips"]:
        r1 = json.loads((E1 / "scores" / f"{c['id']}.json").read_text())
        yield {"set": "exp1", "id": c["id"], "task_path": str(TASKS[c["task"]]["task"]), "task": c["task"],
               "path": c["path"], "schedule": c["schedule"], "tag": key[c["id"]]["tag"], "desc": key[c["id"]]["desc"],
               "v1": r1, "rr": r1.get("s_hat_end") is not None}


def finals_items():
    from .credibility import FB, SHOTS
    res = json.loads((S1 / "football_finals_scores.json").read_text())
    for tag, e in res.items():
        k, rs = tag.split("_")
        yield {"set": "football", "id": tag, "task_path": e["task"], "task": f"{k}_{rs}", "path": e["clip"],
               "schedule": e["schedule"], "tag": "final", "desc": e.get("bundle", ""), "v1": e["full"],
               "rr": e["summary"]["s_hat_end"] is not None or e["schedule"].startswith("a2h")}


def beach_items():
    res = json.loads((S1 / "beach720_audit.json").read_text())
    for tag, e in res.items():
        if not tag.endswith("_480"):  # 720p outputs scored on the 832x480 bench task (comparable with Exp 1)
            continue
        seed = tag[:-4]
        yield {"set": "beach720", "id": seed, "task_path": e["task"], "task": "beach49", "path": e["clip"],
               "schedule": e["schedule"], "tag": "beach_seed", "desc": "hero720_hfsoft_k4t50", "v1": e["full"],
               "rr": True, "struct_label": BEACH_LABELS.get(seed)}


def cmd_run(args):
    from .common import Models
    from .timing import parse_schedule
    models = Models(args.device)
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    (OUT / "fg").mkdir(parents=True, exist_ok=True)
    tasks = {}
    items = list(finals_items()) + list(beach_items()) + list(exp1_items())
    if args.only:
        items = [i for i in items if i["set"] in args.only.split(",")]
    for it in items:
        dst = OUT / "clips" / f"{it['set']}_{it['id']}.json"
        if dst.exists() and not args.force:
            continue
        if it["task_path"] not in tasks:
            tasks[it["task_path"]] = Task(it["task_path"])
            print("task", it["task"], tasks[it["task_path"]].meta, flush=True)
        task = tasks[it["task_path"]]
        _, legs = parse_schedule(it["schedule"], task.n)
        v2, fg = score_v2(it["path"], task, models, legs)
        np.savez_compressed(OUT / "fg" / f"{it['set']}_{it['id']}.npz", fg=np.packbits(fg, axis=-1), shape=fg.shape)
        f1 = schema.metric_flags(it["v1"])
        c1 = schema.conditions(f1, return_requested=it["rr"])
        f2 = flags_v2(it["v1"], v2)
        c2 = schema.conditions(f2, return_requested=it["rr"])
        rec = {k: v for k, v in it.items() if k != "v1"}
        rec.update({"task_meta": task.meta, "v2": v2, "flags_v1": f1, "cond_v1": c1, "flags_v2": f2, "cond_v2": c2,
                    "v1_spill": it["v1"].get("spill_pct_max"), "v1_r3_lpips": it["v1"].get("r3_lpips_mean"),
                    "v1_lpips_t_bbox_leg_peak": max([p["peak"] for p in it["v1"].get("lpips_t_bbox_legs", [])
                                                     if p.get("peak") is not None], default=None)})
        dst.write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        print(it["set"], it["id"], it["tag"], "pass v1", c1["Pass"], "v2", c2["Pass"],
              "spill", rec["v1_spill"], "->", v2["spill_cam_pct_max"], "struct", v2["structural"]["fired"],
              v2["structural"]["bad_runs"], flush=True)


def cmd_struct(args):
    """Refresh pass: recompute alignment + spill ladder, the structural detector (fg + cues + sensitivity) and the
    source-excess LPIPS-T for every scored clip
    and refresh the v2 flags / conditions (camera-compensated fields are kept). Needs the LPIPS model once per task."""
    from .common import Models
    from .metrics import lpips_t, peak_in_legs
    from .timing import parse_schedule
    models = Models(args.device)
    tasks = {}
    for p in sorted((OUT / "clips").glob("*.json")):
        rec = json.loads(p.read_text())
        if rec["task_path"] not in tasks:
            tasks = {rec["task_path"]: Task(rec["task_path"])}  # keep one task in memory
            t0 = tasks[rec["task_path"]]
            t0.src_lpips_t = lpips_t(models, t0.src, boxes=t0.boxes_allowed)
        task = tasks[rec["task_path"]]
        v1 = _v1_record(rec)
        _, legs = parse_schedule(rec["schedule"], task.n)
        ex = np.asarray(v1["lpips_t_bbox"], float) - task.src_lpips_t
        rec["v2"]["lpips_t_excess"] = [round(float(x), 4) for x in ex]
        rec["v2"]["lpips_t_excess_legs"] = peak_in_legs(ex, legs, task.n)
        rec["v2"]["src_lpips_t_bbox_peak"] = round(float(task.src_lpips_t.max()), 4)
        out = load_clip(rec["path"], task)
        out_al, al = ME.align_out_to_src(out, task.src, task.reg["r3"])
        rec["v2"].update(al)
        rec["v2"]["spill_ladder"], full = ME.spill_variants(out, out_al, task.src, task.allowed, task.nontarget,
                                                            task.height)
        rec["v2"].update(full)
        fg = ST.generated_fg(out, task.plate, task.allowed, task.reg["geo"], task.height, task.nontarget)
        sd = ST.detect(fg, task.height, allowed=task.allowed)
        sd["sensitivity"] = ST.sensitivity(fg, task.height, task.allowed)
        rec["v2"]["structural"] = sd
        np.savez_compressed(OUT / "fg" / f"{rec['set']}_{rec['id']}.npz", fg=np.packbits(fg, axis=-1), shape=fg.shape)
        rec["flags_v2"] = flags_v2(v1, rec["v2"])
        rec["cond_v2"] = schema.conditions(rec["flags_v2"], return_requested=rec["rr"])
        p.write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        print(rec["set"], rec["id"], rec["tag"], "struct", sd["fired"], sd["bad_runs"], "v2 pass", rec["cond_v2"]["Pass"],
              flush=True)


def cmd_struct_fast(args):
    """CPU: structural verdicts only, from the saved fg masks (fg/*.npz) + the task's R1 u R2. Refreshes flags_v2."""
    from .regions import build_regions, load_task
    cache = {}
    for p in sorted((OUT / "clips").glob("*.json")):
        rec = json.loads(p.read_text())
        if rec["task_path"] not in cache:
            src, person, plate, _ = load_task(rec["task_path"])
            reg, meta = build_regions(src, person, plate)
            cache = {rec["task_path"]: (reg["r1"] | reg["r2"], meta["subject_height_px"])}
        allowed, height = cache[rec["task_path"]]
        z = np.load(OUT / "fg" / f"{rec['set']}_{rec['id']}.npz")
        shape = tuple(z["shape"])
        fg = np.unpackbits(z["fg"], axis=-1)[..., :shape[2]].astype(bool)
        sd = ST.detect(fg, height, allowed=allowed)
        sd["sensitivity"] = ST.sensitivity(fg, height, allowed)
        rec["v2"]["structural"] = sd
        rec["flags_v2"] = flags_v2(_v1_record(rec), rec["v2"])
        rec["cond_v2"] = schema.conditions(rec["flags_v2"], return_requested=rec["rr"])
        p.write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        print(rec["set"], rec["id"], rec["tag"], "struct", sd["fired"], sd["bad_runs"], flush=True)


def _v1_record(rec):
    items = {"exp1": exp1_items, "football": finals_items, "beach720": beach_items}[rec["set"]]()
    return next(i["v1"] for i in items if i["id"] == rec["id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "struct", "struct_fast", "report"])
    ap.add_argument("--device")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "struct":
        cmd_struct(a)
    elif a.cmd == "struct_fast":
        cmd_struct_fast(a)
    else:
        from .eval_v2_report import write_report
        write_report(OUT)


if __name__ == "__main__":
    main()

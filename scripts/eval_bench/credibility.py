#!/usr/bin/env python3
"""Credibility run, Step 1: score the 4 final football shots and audit the unreviewed beach 720p seeds.

  credibility finals   football best/{uw,tex,psu,cal}_hl1_{480p,720p}.mp4 -> step1_finals/football_finals_scores.json
                                                                           + FOOTBALL_FINALS_SCORES.md
  credibility beach720 hero720_hfsoft_k4t50_{s0,s3,s23,s99,s11_st40}  -> step1_finals/beach720_audit.json
                                                                           + beach720_audit_strip.jpg
Regions are method-independent: built by `regions.build_regions` from each shot's SOURCE segmentation (SAM 2 runner
mask in assets/task.npz) plus the source-derived clean plate (ground shadow estimated from source vs plate). The
generation envelopes (bundles/*/regions.npz, fb_plate_fill, T-v2) are never read.
720p tasks: football uses the real 720p source window (assets/source_720.npy) with the 480p runner mask / plate
upsampled; the beach source only exists at 480p, so its 720p task is the bicubic-upscaled 480p source (caveat).
Run with:  source scripts/env_gpu.sh <gpu>; cd scripts; $RT -m eval_bench.credibility <cmd>
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import schema
from .common import EVAL_ROOT, MORPH_RUNS, read_clip

OUT = EVAL_ROOT / "credibility_run"
S1 = OUT / "step1_finals"
FB = MORPH_RUNS / "football/renders"
BEACH_TASK = MORPH_RUNS / "inputs_mirror/repo/data/study/replacement-beach-panther/task.npz"
BEACH_REF = MORPH_RUNS / "visual_experiments/beach_ceiling/ref_lion_white.png"
BEACH_RUNS = MORPH_RUNS / "visual_experiments/frontier_r2/beach/runs"

# Requested schedule = the winning bundle's role timing (settings.json "timing" = animal_exit, human_enter).
# Reverse (player -> animal) shots are rendered on the time-reversed task: role r -> output frame 80 - r.
# k0 = the in-scene animal keyframe; its output frame is 80 for reverse shots and 0 for tex.
SHOTS = {
    "uw": {"dir": "uwh_hl1_81w", "animal": "husky", "direction": "player->husky", "bundle": "w22 lx2v4 s7",
           "timing": (28, 66), "reverse": True, "upscaled_720": True},
    "tex": {"dir": "tex_hl1_81w", "animal": "longhorn", "direction": "longhorn->player",
            "bundle": "b6 lx2v4 s4 + defender paste", "timing": (18, 60), "reverse": False, "upscaled_720": True},
    "psu": {"dir": "psu_hl1_81w", "animal": "mountain lion", "direction": "player->mountain lion",
            "bundle": "q13 lx2v4 s8", "timing": (18, 60), "reverse": True, "upscaled_720": True},
    "cal": {"dir": "cal_hl1_81w", "animal": "golden bear", "direction": "player->golden bear",
            "bundle": "c4 lx2v4 s27", "timing": (28, 66), "reverse": True, "upscaled_720": False},
}
BEACH_SEEDS = ["s0", "s3", "s23", "s99", "s11_st40"]
BEACH_SCHED = "sched_sym_242"


def shot_schedule(s, n=81):
    a, b = s["timing"]
    return f"h2a:{n - 1 - b},{n - 1 - a}" if s["reverse"] else f"a2h:{a},{b}"


def _up(x, size, nearest=False):
    return np.stack([cv2.resize(f.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC)
                     for f in x])


def make_task_720(task, dst, source_720=None, animal=None):
    """480p task -> 720p task npz (source = real 720p window if given, else bicubic upscale; masks nearest)."""
    from .regions import load_task
    if dst.exists():
        return dst
    src, person, plate, task_animal = load_task(task)
    size = (1280, 720)
    s720 = np.load(source_720) if source_720 is not None else _up(src, size)
    out = {"source": s720, "runner": _up(person, size, nearest=True).astype(bool),
           "animal": np.array(animal or task_animal or "")}
    if plate is not None:
        out["clean_plate"] = _up(plate, size)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **out)
    return dst


def summarize(r, return_requested):
    """Compact per-clip summary + strict-schema verdict (thresholds unchanged, schema.py)."""
    f = schema.metric_flags(r)
    c = schema.conditions(f, return_requested=return_requested)
    legs = r.get("legs", [])
    sb = r.get("single_body", {})
    bad = set(sb.get("multi_body_frames", [])) | set(sb.get("rider_frames", []))
    ev = r["timing"]["events"]
    mids = r["timing"].get("midpoints") or []
    m = r.get("motion", {})
    return {
        "r3_lpips": r["r3_lpips_mean"], "r3_lpips_d-10": r.get("r3_lpips_mean_d-10"),
        "r3_lpips_d+10": r.get("r3_lpips_mean_d+10"), "r3_lpips_comp": 0.0,
        "r3_mse": r["r3_mse"], "r3_mse_d-10": r.get("r3_mse_d-10"), "r3_mse_d+10": r.get("r3_mse_d+10"),
        "r3_mse_comp": r["r3_mse_comp"],
        "endpoint_dino": r["endpoint_dino"], "endpoint_dino_comp": r["endpoint_dino_comp"],
        "spill_pct_max": r["spill_pct_max"], "spill_frame": r["spill_frame"],
        "s_hat_peak": r["s_hat_peak"], "s_hat_end": r["s_hat_end"], "raw_magnitude": r["raw_magnitude"],
        "E_schedule": r["timing"]["E_schedule"],
        "onset_err": (ev.get("onset") or ev.get("return_onset") or {}).get("error_frames"),
        "arrival_err": (ev.get("arrival") or ev.get("recovery") or {}).get("error_frames"),
        "midpoint_err": mids[0]["error_frames"] if mids else None,
        "lpips_t_bbox_peak": r["lpips_t_bbox_peak"], "lpips_t_full_peak": r["lpips_t_full_peak"],
        "lpips_t_bbox_peak_comp": r["lpips_t_bbox_peak_comp"], "lpips_t_full_peak_comp": r["lpips_t_full_peak_comp"],
        "lpips_t_bbox_leg_peak": max([p["peak"] for p in r.get("lpips_t_bbox_legs", []) if p.get("peak") is not None], default=None),
        "lpips_t_full_leg_peak": max([p["peak"] for p in r.get("lpips_t_full_legs", []) if p.get("peak") is not None], default=None),
        "cci_max": max([x["CCI"] for x in legs if x.get("CCI") is not None], default=None),
        "reversals_max": max([x["reversals"] for x in legs], default=None),
        "r3_flow_epe_rel": r.get("r3_flow_epe_rel"), "path_err_rel": m.get("path_err_rel"),
        "speed_ratio": m.get("speed_ratio_median"),
        "single_body_flag": sb.get("flag"), "single_body_bad_rate": round(len(bad) / r["frames"], 3),
        "flags_strict": f, "cond_strict": c, "pass_strict": c["Pass"],
        "failed_strict": [k for k in schema.CONDITIONS if not c[k]],
    }


def regions_check(ctx, path, frames=(0, 40, 80)):
    """R1 red / R2 yellow / R3 untouched overlay on source frames (audit that regions come from the source)."""
    tiles = []
    for t in [min(t, ctx.n - 1) for t in frames]:
        im = ctx.src[t].astype(np.float32).copy()
        im[ctx.reg["r1"][t]] = 0.55 * im[ctx.reg["r1"][t]] + 0.45 * np.array([255, 0, 0])
        im[ctx.reg["r2"][t]] = 0.55 * im[ctx.reg["r2"][t]] + 0.45 * np.array([255, 220, 0])
        tiles.append(cv2.resize(im.astype(np.uint8), (416, int(416 * ctx.h / ctx.w))))
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def _score(models, task, refs, animal, clip, sched, tag, rr):
    from .score import TaskCtx, score_clip
    ctx = TaskCtx(task, refs, models, animal=animal)
    r = score_clip(clip, ctx, sched)
    regions_check(ctx, S1 / "regions" / f"{tag}.jpg")
    return {"tag": tag, "clip": str(clip), "task": str(task), "schedule": sched, "regions_meta": ctx.meta,
            "summary": summarize(r, rr), "full": r}


def cmd_finals(args):
    from .common import Models
    models = Models(args.device)
    (S1 / "regions").mkdir(parents=True, exist_ok=True)
    res = {}
    dst = S1 / "football_finals_scores.json"
    if dst.exists():
        res = json.loads(dst.read_text())
    for k, s in SHOTS.items():
        d = FB / s["dir"] / "assets"
        sched = shot_schedule(s)
        kf = FB / s["dir"] / "keyframes/k0.png"
        ref = [f"{kf}@{80 if s['reverse'] else 0}"]
        rr = not s["reverse"]
        for res_tag in ("480p", "720p"):
            tag = f"{k}_{res_tag}"
            if tag in res and not args.force:
                continue
            task = d / "task.npz" if res_tag == "480p" else \
                make_task_720(d / "task.npz", S1 / "tasks" / f"{k}_720.npz", d / "source_720.npy", s["animal"])
            clip = FB / "best" / f"{k}_hl1_{res_tag}.mp4"
            e = _score(models, task, ref, s["animal"], clip, sched, tag, rr)
            e.update({"shot": k, "res": res_tag, "direction": s["direction"], "bundle": s["bundle"],
                      "render": ("fb_720 post: 480p morph upscaled over the real 720p source" if s["upscaled_720"]
                                 else "native 720p render") if res_tag == "720p" else "native 480p render"})
            res[tag] = e
            dst.write_text(json.dumps(res, indent=1))
            sm = e["summary"]
            print(tag, "pass", sm["pass_strict"], "failed", sm["failed_strict"], flush=True)
    write_finals_md(res)


def _fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (list, tuple)):
        return f"{_fmt(v[0], nd)} @f{v[1]}"
    if isinstance(v, float):
        return f"{v:.2e}" if 0 < abs(v) < 0.01 else f"{v:.{nd}f}"
    return str(v)


COLS = [("R3 LPIPS", "r3_lpips"), ("R3 LPIPS -10/+10", None), ("R3 MSE", "r3_mse"), ("R3 MSE comp", "r3_mse_comp"),
        ("end DINO", "endpoint_dino"), ("spill %", "spill_pct_max"), ("s_hat peak", "s_hat_peak"),
        ("raw mag", "raw_magnitude"), ("E_sched", "E_schedule"), ("onset/arr/mid err (f)", None),
        ("LPIPS-T crop (clip peak)", "lpips_t_bbox_peak"), ("LPIPS-T full (clip peak)", "lpips_t_full_peak"),
        ("LPIPS-T crop/full in legs (gated)", None), ("CCI", "cci_max"),
        ("rev", "reversals_max"), ("R3 flow rel", "r3_flow_epe_rel"), ("centroid err", "path_err_rel"),
        ("1-body bad-frame rate", "single_body_bad_rate"), ("strict pass", "pass_strict"), ("failed", None)]


def table(rows, first="clip"):
    hdr = "| " + first + " | " + " | ".join(c for c, _ in COLS) + " |"
    lines = [hdr, "|" + "---|" * (len(COLS) + 1)]
    for name, s in rows:
        cells = []
        for c, key in COLS:
            if key:
                cells.append(_fmt(s.get(key)))
            elif c.startswith("R3 LPIPS -10"):
                cells.append(f"{_fmt(s.get('r3_lpips_d-10'))}/{_fmt(s.get('r3_lpips_d+10'))}")
            elif c.startswith("LPIPS-T crop/full"):
                cells.append(f"{_fmt(s.get('lpips_t_bbox_leg_peak'))}/{_fmt(s.get('lpips_t_full_leg_peak'))}")
            elif c.startswith("onset"):
                cells.append(f"{_fmt(s.get('onset_err'))}/{_fmt(s.get('arrival_err'))}/{_fmt(s.get('midpoint_err'))}")
            else:
                cells.append(", ".join(s["failed_strict"]) or "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def write_finals_md(res):
    for e in res.values():
        e["summary"] = summarize(e["full"], e["summary"]["s_hat_end"] is not None or e["schedule"].startswith("a2h"))
    rows = [(f"{e['shot']} {e['res']}" + (" (upscaled)" if "upscaled" in e["render"] else ""), e["summary"])
            for e in res.values()]
    L = ["# Football finals: method-independent scores (credibility run, Step 1)", "",
         "Generated by `scripts/eval_bench/credibility.py finals`. Regions R1/R2/R3 are rebuilt from each shot's SOURCE "
         "SAM 2 runner mask + source-derived clean plate (shadow estimated as source darker than plate near the feet), "
         "never from fb_plate_fill / T-v2 envelopes. R3 sweep: R1uR2 dilated -10/+10 px. Strict schema = "
         "`schema.py` thresholds unchanged (pre-registered on the beach dev clips).", "",
         "Requested schedule = the winning bundle's role timing (reverse shots mirrored to output time): "
         + ", ".join(f"{k} `{shot_schedule(s)}`" for k, s in SHOTS.items()) + ". "
         "720p: uw/tex/psu are `fb_720 post` (480p morph upscaled over the real 720p source); cal is a native 720p render. "
         "R3 LPIPS composited is 0 by construction (R3 replaced by source), so only the composited MSE is shown.", ""]
    L += table(rows)
    L += ["", "LPIPS-T entries are `peak @ transition index` (transition i-1 -> i). Endpoint DINO uses the human-side "
          "frames only (g = 0). Single-body: fraction of frames flagged multi-body or rider by the CC + CLIP-split "
          "heuristic (diagnostic).", ""]
    (S1 / "FOOTBALL_FINALS_SCORES.md").write_text("\n".join(L) + "\n")


def cmd_beach720(args):
    from .common import Models
    models = Models(args.device)
    (S1 / "regions").mkdir(parents=True, exist_ok=True)
    dst = S1 / "beach720_audit.json"
    res = json.loads(dst.read_text()) if dst.exists() else {}
    t720 = make_task_720(BEACH_TASK, S1 / "tasks/beach49_720_upscaled.npz", None, "lion")
    clips = [(f"{s}_{r}", BEACH_RUNS / f"hero720_hfsoft_k4t50_{s}/out.mp4", r) for s in BEACH_SEEDS for r in ("480", "720")]
    clips += [("ref480_s11_480", BEACH_RUNS / "f_hfsoft_k4t50_s11/out.mp4", "480")]
    for tag, clip, r in clips:
        if tag in res and not args.force:
            continue
        task = BEACH_TASK if r == "480" else t720
        e = _score(models, task, [str(BEACH_REF)], "lion", clip, BEACH_SCHED, f"beach_{tag}", True)
        e["scored_at"] = "832x480 bench task (output downscaled)" if r == "480" else \
            "1280x720 native output vs bicubic-upscaled 480p source"
        res[tag] = e
        dst.write_text(json.dumps(res, indent=1))
        print(tag, "pass", e["summary"]["pass_strict"], e["summary"]["failed_strict"], flush=True)
    strip(res)
    write_beach_md(res)


def write_beach_md(res):
    md = ["# Beach 720p audit (zero new renders)", "", "hero720_hfsoft_k4t50 seeds; schedule `sched_sym_242`. "
          "`_480` = scored on the 832x480 bench task (comparable with Exp 1), `_720` = native 1280x720 output vs the "
          "bicubic-upscaled 480p source (the beach source has no 720p original). `ref480_s11` = the accepted 480p hero.", ""]
    md += table([(k, e["summary"]) for k, e in res.items()], "seed")
    (S1 / "BEACH720_AUDIT.md").write_text("\n".join(md) + "\n")


def strip(res, frames=(0, 12, 20, 24, 28, 36, 48)):
    rows = []
    for s in BEACH_SEEDS + ["ref480_s11"]:
        key = f"{s}_720" if f"{s}_720" in res else f"{s}_480"
        e = res.get(key)
        if e is None:
            continue
        fr, _ = read_clip(e["clip"], size=(416, 240))
        row = np.concatenate([fr[min(t, len(fr) - 1)] for t in frames], 1)
        sm = e["summary"]
        lab = f"{s}  strict:{'PASS' if sm['pass_strict'] else 'fail ' + ','.join(sm['failed_strict'])}"
        bar = np.full((22, row.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, lab, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.concatenate([bar, row], 0))
    cv2.imwrite(str(S1 / "beach720_audit_strip.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["finals", "beach720", "md"])
    ap.add_argument("--device")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "md":  # re-render the markdown tables from the saved scores (no models)
        res = json.loads((S1 / "football_finals_scores.json").read_text())
        write_finals_md(res)
        (S1 / "football_finals_scores.json").write_text(json.dumps(res, indent=1))
        b = json.loads((S1 / "beach720_audit.json").read_text())
        for e in b.values():
            e["summary"] = summarize(e["full"], True)
        (S1 / "beach720_audit.json").write_text(json.dumps(b, indent=1))
        write_beach_md(b)
        return
    {"finals": cmd_finals, "beach720": cmd_beach720}[a.cmd](a)


if __name__ == "__main__":
    main()

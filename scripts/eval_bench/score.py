"""Score one clip against a task: semantic trajectory, timing, gradualness, fidelity (raw + composited), motion,
single-body heuristic. Everything data-driven from the task (resolution, frame count, schedule, endpoints)."""
import numpy as np

from . import metrics as M
from . import single_body
from .common import crop, read_clip, read_image
from .regions import build_regions, load_task, sweep
from .timing import midpoint_errors, parse_schedule, smooth, timing_errors

N_END = 5


class TaskCtx:
    def __init__(self, task_path, refs, models, animal=None):
        self.src, self.person, plate, task_animal = load_task(task_path)
        self.animal = animal or task_animal
        self.plate = plate if plate is not None else np.median(self.src, 0).astype(np.uint8)[None].repeat(len(self.src), 0)
        self.n, self.h, self.w = self.person.shape
        self.reg, self.meta = build_regions(self.src, self.person, plate)
        self.allowed = self.reg["r1"] | self.reg["r2"]
        self.sweep = sweep(self.reg)
        self.boxes = M.fg_boxes(self.reg, "r1")
        self.boxes_allowed = M.fg_boxes(self.reg, "allowed")
        self.height = self.meta["subject_height_px"]
        self.c_src, self.foot_src = M.mask_track(self.person)
        self.art_src = M.articulation(self.src, self.person, self.c_src)
        self.models = models
        self.src_flow = M.source_flow_mag(self.src, self.reg["r3"])
        self.meta["r3_src_flow_mag"] = round(self.src_flow, 3)
        s = M.clip_trajectory(models, self.src, self.boxes, self.animal)
        self.s_src = float(np.median(s))
        ref = []
        for p in refs:  # "path" = whole clean reference image; "path@k" = crop of task box k (in-scene keyframe)
            path, _, k = str(p).partition("@")
            im = read_image(path, size=(self.w, self.h) if k else None)
            ref.append(crop(im, self.boxes[int(k)]) if k else im)
        self.s_tgt = float(np.median(M.clip_scores(models, ref, self.animal)))
        self.meta.update({"s_src": round(self.s_src, 4), "s_tgt": round(self.s_tgt, 4), "animal": self.animal,
                          "art_src": None if self.art_src is None else round(self.art_src, 2)})

    def calib(self, s):
        return M.calibrate(s, self.s_src, self.s_tgt)


def _fit_frames(frames, n):
    """Clip frame count != task frame count -> nearest-index resample (flagged in the result)."""
    if len(frames) == n:
        return frames, False
    idx = np.round(np.linspace(0, len(frames) - 1, n)).astype(int)
    return frames[idx], True


def score_clip(path, ctx, schedule, fps=16, with_vlm_sheet=False):
    m = ctx.models
    out, meta = read_clip(path, size=(ctx.w, ctx.h))
    out, resampled = _fit_frames(out, ctx.n)
    n, src = ctx.n, ctx.src
    g, legs = parse_schedule(schedule, n)
    r = {"path": str(path), "schedule": schedule, "frames": n, "native_hw": meta["native_hw"], "resized": meta["resized"],
         "resampled_frames": resampled, "native_frames": meta["frames"]}

    # semantic trajectory
    s = M.clip_trajectory(m, out, ctx.boxes, ctx.animal)
    sh = ctx.calib(s)
    shs = smooth(sh)
    r["s_raw"] = [round(float(x), 4) for x in s]
    r["s_hat"] = [round(float(x), 4) for x in sh]
    r["raw_magnitude"] = round(float(s.max() - ctx.s_src), 4)
    r["raw_min_magnitude"] = round(float(s.min() - ctx.s_src), 4)
    hold = g >= 1 - 1e-6
    r["raw_mid_margin"] = round(float(s[hold].mean() - ctx.s_src), 4) if hold.any() else None
    r["s_hat_peak"] = round(float(shs.max()), 4)
    r["s_hat_end"] = round(float(shs[-3:].mean()), 4) if g[-1] < 0.5 and g.max() > 0.5 else None
    r["s_hat_start"] = round(float(shs[:3].mean()), 4)
    r["legs"] = M.cci_legs(sh, s, legs, ctx.s_src)
    r["timing"] = timing_errors(sh, g, legs, fps)

    # gradualness: LPIPS-T full frame and on the R1 u R2 bbox (raw and composited)
    comp = M.composite(out, src, ctx.reg["r3"])
    for tag, x in (("", out), ("_comp", comp)):
        lf = M.lpips_t(m, x, down=416)
        lb = M.lpips_t(m, x, boxes=ctx.boxes_allowed)
        r[f"lpips_t_full_legs{tag}"] = M.peak_in_legs(lf, legs, n)
        r[f"lpips_t_bbox_legs{tag}"] = M.peak_in_legs(lb, legs, n)
        r[f"lpips_t_full_peak{tag}"] = [round(float(lf.max()), 4), int(lf.argmax()) + 1]
        r[f"lpips_t_bbox_peak{tag}"] = [round(float(lb.max()), 4), int(lb.argmax()) + 1]
        if not tag:
            r["lpips_t_bbox"] = [round(float(v), 4) for v in lb]

    # fidelity: R3 raw (+-10 px sweep) and composited
    sp = m.lpips_spatial(out, src)
    for d, r3 in ctx.sweep.items():
        v = np.array([float(sp[t][r3[t]].mean()) if r3[t].any() else np.nan for t in range(n)])
        key = "" if d == 0 else f"_d{d:+d}"
        r[f"r3_lpips_mean{key}"] = round(float(np.nanmean(v)), 4)
        r[f"r3_mse{key}"] = M.masked_mse(out, src, r3)
        if d == 0:
            r["r3_lpips_peak"] = [round(float(np.nanmax(v)), 4), int(np.nanargmax(v))]
    r["r3_mse_comp"] = M.masked_mse(comp, src, ctx.reg["r3"])
    r.update(M.spill_pct(out, src, ctx.allowed))
    end_idx = [i for i in list(range(N_END)) + list(range(n - N_END, n)) if g[i] < 1e-6]
    r["endpoint_dino"] = M.endpoint_dino(m, out, src, end_idx)
    r["endpoint_dino_comp"] = M.endpoint_dino(m, comp, src, end_idx)
    r["endpoint_frames"] = end_idx
    r.update(M.r3_flow_stability(out, src, ctx.reg["r3"]))
    r["r3_flow_epe_rel"] = M.flow_rel(r["r3_flow_epe_mean"], ctx.src_flow)
    r["timing"]["midpoints"] = midpoint_errors(sh, legs)

    # motion (foreground = output vs source-derived plate inside R1 u R2)
    fg = M.foreground_masks(out, ctx.plate, ctx.allowed)
    c_out, bottom = M.mask_track(fg)
    r["motion"] = M.motion_consistency(c_out, ctx.c_src, ctx.height)
    r["motion"].update(M.accel_stats(c_out))
    okb = np.isfinite(bottom) & np.isfinite(ctx.foot_src)
    r["motion"]["contact_drift_px_median"] = round(float(np.median(np.abs(bottom[okb] - ctx.foot_src[okb]))), 2) if okb.any() else None
    r["motion"]["contact_drift_px_max"] = round(float(np.max(np.abs(bottom[okb] - ctx.foot_src[okb]))), 2) if okb.any() else None
    art = M.articulation(out, fg, c_out)
    r["articulation"] = None if art is None else round(art, 2)
    r["articulation_ratio"] = round(art / ctx.art_src, 3) if art is not None and ctx.art_src else None

    # single-body heuristic (diagnostic)
    r["single_body"] = single_body.detect(out, fg, ctx.height,
                                          clip_fn=lambda crops: M.clip_scores(m, crops, ctx.animal), calib=ctx.calib)
    return r

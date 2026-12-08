#!/usr/bin/env python3
"""Wave metrics for beach-ceiling renders (full-clip animal replacement and reconstruction).

Per clip: Region-3 background MSE and LPIPS vs source (R3 = complement of the widest corridor, so every
variant is scored on the same untouched pixels), endpoint DINOv2-base CLS cosine vs source
(first five and last four frames; per-end targets src|abest for transition clips), foreground-cropped CLIP margin  sim("a photo of a <animal>") - sim("a photo
of a human")  per frame and averaged over the eight midpoint frames, peak adjacent
LPIPS(alex) jump + frame, a rough generated-foreground centroid offset vs the runner, foreground
centroid acceleration spikes (+frame), and the % of foreground pixels outside hull(R2) (what an R3-only
preservation composite would clip), self-flow stability with a motion floor and the centroid
acceleration spike ratio. Each clip also gets a ``suite7`` block (the reusable 7-metric suite:
R3 MSE raw, R3 MSE preserved [from the matching 'P:<label>' clip, if scored], endpoint DINOv2,
fg-cropped CLIP human/animal curves, peak adjacent LPIPS jump + frame, self-flow instability,
centroid acceleration spike). Clips not at 832x480 are resized (INTER_CUBIC) to 832x480 first;
they are flagged. --plot writes the per-frame CLIP margin curves (small multiples by label prefix).

Usage: beach_wave_metrics.py --regions regions.npz [--task task.npz] --out metrics.json [--abest a.mp4] [--plot p.png]
       label=path.mp4[:animal[:START,END]] ...   (START/END in {src, abest}; default src,src)
       beach_wave_metrics.py --plot_only metrics.json --plot p.png
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_beach_bundle import TASK, hull  # noqa: E402

W, H, N = 832, 480, 49
ENDPOINT = list(range(0, 5)) + list(range(45, 49))
MID = list(range(21, 29))


def read_clip(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"video has no decodable frames: {path}")
    native = frames[0].shape[:2]
    if native != (H, W):
        frames = [cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC) for f in frames]
    return np.stack(frames), native


FLOW_SIZE = (416, 240)
MOTION_FLOOR_PX = 1.0  # flow magnitude floor (at 416x240) so near-static frames don't inflate ratios


def self_flow_stability(frames, region, floor=MOTION_FLOOR_PX):
    """Self-flow stability: Farneback flow F_t (t -> t+1) on the clip itself at 416x240. Per t,
    instability_t = median_R |F_{t+1} - F_t| / max(median_R |F_t|, floor) over the subject region R
    (generated foreground of t U t+1 U t+2, dilated 8 px; R2 where no foreground is found). A pop / dissolve / identity swap breaks flow continuity and spikes it; the
    floor keeps slow frames from dividing by ~0. Also the flow-warp residual (mean |I_t - I_{t+1}(x+F)|
    in R, 0-255 gray) whose spikes mark content the motion does not explain."""
    gray = [cv2.cvtColor(cv2.resize(f, FLOW_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for f in frames]
    reg = [cv2.resize(r.astype(np.uint8), FLOW_SIZE, interpolation=cv2.INTER_NEAREST).astype(bool) for r in region]
    gx, gy = np.meshgrid(np.arange(FLOW_SIZE[0], dtype=np.float32), np.arange(FLOW_SIZE[1], dtype=np.float32))
    flows, resid = [], []
    for t in range(len(gray) - 1):
        fl = cv2.calcOpticalFlowFarneback(gray[t], gray[t + 1], None, 0.5, 4, 21, 3, 7, 1.5, 0)
        flows.append(fl)
        warped = cv2.remap(gray[t + 1], gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m = reg[t] | reg[t + 1]
        resid.append(float(np.abs(gray[t].astype(np.float32) - warped.astype(np.float32))[m].mean()))
    inst = []
    for t in range(len(flows) - 1):
        m = reg[t] | reg[t + 1] | reg[t + 2]
        change = np.linalg.norm(flows[t + 1] - flows[t], axis=-1)[m]
        motion = np.linalg.norm(flows[t], axis=-1)[m]
        inst.append(float(np.median(change) / max(float(np.median(motion)), floor)))
    inst, resid = np.array(inst), np.array(resid)
    ki, kr = int(np.argmax(inst)), int(np.argmax(resid))
    return {
        "self_flow_instability_peak": round(float(inst[ki]), 4),
        "self_flow_instability_frame": ki + 2,  # F_t -> F_{t+1} break = arrival frame t+2 (LPIPS convention)
        "self_flow_instability_mean": round(float(inst.mean()), 4),
        "self_flow_instability_curve": [round(float(v), 4) for v in inst],
        "flow_warp_residual_peak": round(float(resid[kr]), 3),
        "flow_warp_residual_frame": kr + 1,
        "flow_warp_residual_mean": round(float(resid.mean()), 3),
        "motion_floor_px": floor,
    }


def centroid_accel_spike(cxy):
    """Generated-foreground centroid acceleration |c_{t+1} - 2 c_t + c_{t-1}| (px); spike ratio =
    peak / max(median, 1 px) so a smooth tracking run scores ~1-3 and a body jump scores high."""
    acc = np.linalg.norm(cxy[2:] - 2 * cxy[1:-1] + cxy[:-2], axis=1)
    ok = np.where(np.isfinite(acc), acc, -1)
    k = int(np.argmax(ok))
    med = float(np.nanmedian(acc)) if np.isfinite(acc).any() else float("nan")
    return {"centroid_accel_peak_px": round(float(ok[k]), 1), "centroid_accel_peak_frame": k + 1,
            "centroid_accel_median_px": round(med, 2),
            "centroid_accel_spike_ratio": round(float(ok[k]) / max(med, 1.0), 2) if np.isfinite(med) else None}


SUITE7 = ("r3_background_mse", "r3_background_mse_preserved", "endpoint_dino_cos_min", "clip_margin_mid_21_28",
          "peak_lpips_jump", "peak_lpips_frame", "self_flow_instability_peak", "self_flow_instability_frame",
          "centroid_accel_spike_ratio", "centroid_accel_peak_frame")


def add_suite7(results):
    """Attach the 7-metric suite per raw clip; the preserved R3 MSE comes from 'P:<label>' if present."""
    for label, r in results.items():
        if "error" in r:
            continue
        pres = results.get(f"P:{label}", {}) if not label.startswith("P:") else r
        r["r3_background_mse_preserved"] = pres.get("r3_background_mse")
        r["suite7"] = {k: r.get(k) for k in SUITE7}
        r["suite7"]["clip_human_curve"] = r.get("clip_human_curve")
        r["suite7"]["clip_animal_curve"] = r.get("clip_animal_curve")


def dilate_px(mask, radius):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


# Categorical slots (fixed order) from the dataviz reference palette; gray for context lines.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CONTEXT = "#b4b4b4"


def plot_curves(results, path):
    """Small multiples of the per-frame CLIP margin (animal - human). Panels group labels by the part
    before the first '/', e.g. '1a/...', '1b/...', 'res/...'. Labels ending in '*' are drawn as gray context."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {}
    for label, r in results.items():
        if "clip_margin_curve" in r:
            groups.setdefault(label.split("/", 1)[0], []).append((label.split("/", 1)[-1], r["clip_margin_curve"]))
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.8), sharey=True, squeeze=False)
    for ax, (g, series) in zip(axes[0], groups.items()):
        slot = 0
        for name, curve in series:
            ctx = name.rstrip().endswith("*")
            color = CONTEXT if ctx else SERIES[slot % len(SERIES)]
            slot += 0 if ctx else 1
            ax.plot(range(len(curve)), curve, color=color, lw=1.2 if ctx else 2, label=name.rstrip(" *"),
                    zorder=1 if ctx else 2)
        ax.axhline(0, color="#666666", lw=0.8)
        length = len(series[0][1])
        for x0, x1 in ((0, 4), (length - 4, length - 1)):
            ax.axvspan(x0, x1, color="#efefef", zorder=0)
        ax.axvspan(length // 2 - 3, length // 2 + 4, color="#f6f6f6", zorder=0)
        ax.set_title(g, fontsize=11, color="#191919", loc="left")
        ax.set_xlabel("frame (shaded: endpoints and midpoint)", fontsize=8, color="#666666")
        ax.set_xlim(0, length - 1)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    axes[0][0].set_ylabel("CLIP margin: sim(animal) - sim(human)", fontsize=9, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--regions")
    p.add_argument("--task", default=str(TASK), help="task.npz (source, clean_plate, SAM 2 parts); default beach.")
    p.add_argument("--out")
    p.add_argument("--abest", help="A_best render, the endpoint target for ends marked 'abest'.")
    p.add_argument("--plot", help="Write CLIP-margin curves PNG.")
    p.add_argument("--transition-windows", help="Inclusive frame windows a:b,c:d (defaults for 49/81 frames).")
    p.add_argument("--plot_only", help="Existing metrics JSON to plot (skips scoring).")
    p.add_argument("clips", nargs="*")
    args = p.parse_args()
    if args.plot_only:
        plot_curves(json.loads(Path(args.plot_only).read_text())["clips"], args.plot)
        return

    import lpips
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    dev = "cuda"
    with np.load(args.task) as z:
        source, plate = z["source"], z["clean_plate"]
        runner = z["head"] | z["torso"] | z["limbs"]
    with np.load(args.regions) as z:
        r2, wide = z["r2"], z["wide"]
    N = len(source)
    if N < 9 or source.shape != (N, H, W, 3) or plate.shape != source.shape or runner.shape != source.shape[:-1]:
        p.error("task arrays must be aligned [N,480,832,...], N >= 9")
    if r2.shape != runner.shape or wide.shape != runner.shape:
        p.error("region arrays must exactly match task frame count and dimensions")
    if not np.issubdtype(r2.dtype, np.bool_) or not np.issubdtype(wide.dtype, np.bool_):
        p.error("region arrays must be boolean")
    ENDPOINT = list(range(5)) + list(range(N - 4, N))
    MID = list(range(N // 2 - 3, N // 2 + 5))
    window_text = args.transition_windows or ({49: "8:22,28:42", 81: "10:36,45:71"}.get(N))
    if window_text:
        try:
            windows = [tuple(map(int, part.split(":"))) for part in window_text.split(",")]
            if len(windows) != 2 or any(len(w) != 2 or not 0 <= w[0] < w[1] < N for w in windows):
                raise ValueError()
        except ValueError:
            p.error("transition windows must be two inclusive valid ranges a:b,c:d")
    else:
        windows = None
    r3 = ~(wide | r2)
    if not np.any(r3) or np.any(~r2.reshape(N, -1).any(axis=1)) or np.any(~r3.reshape(N, -1).any(axis=1)):
        p.error("each frame must have nonempty R2 and R3 regions")
    r2_hull = np.stack([hull(r2[f]) for f in range(N)])
    r3_t = torch.from_numpy(r3).to(dev)
    boxes = []
    for f in range(N):
        ys, xs = np.where(r2[f])
        boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    runner_cx = np.array([np.where(runner[f])[1].mean() for f in range(N)])

    dino_p = AutoImageProcessor.from_pretrained("facebook/dinov2-base", revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415")
    dino = AutoModel.from_pretrained("facebook/dinov2-base", revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415").to(dev).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268").to(dev).eval()
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    lp_sp = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(dev).eval()

    def feat(o):
        return o if isinstance(o, torch.Tensor) else o.pooler_output

    @torch.inference_mode()
    def dino_cls(images):
        b = dino_p(images=list(images), return_tensors="pt").to(dev)
        return normalize(dino(**b).last_hidden_state[:, 0])

    @torch.inference_mode()
    def clip_img(images):
        b = clip_p(images=list(images), return_tensors="pt").to(dev)
        return normalize(feat(clip.get_image_features(**b)))

    @torch.inference_mode()
    def clip_txt(texts):
        b = clip_p(text=texts, padding=True, return_tensors="pt").to(dev)
        return normalize(feat(clip.get_text_features(**b)))

    targets = {"src": dino_cls(source[ENDPOINT])}
    if args.abest:
        abest = read_clip(args.abest)[0]
        if len(abest) != N:
            p.error("abest clip must have the same number of frames as the task")
        targets["abest"] = dino_cls(abest[ENDPOINT])
    src_t = torch.from_numpy(source).permute(0, 3, 1, 2).float() / 127.5 - 1
    results = {}
    for spec in args.clips:
        label, rest = spec.split("=", 1)
        path, _, tail = rest.partition(":")
        animal, _, ends = tail.partition(":")
        animal = animal or "lion"
        start_ref, end_ref = (ends or "src,src").split(",")
        frames, native = read_clip(path)
        if len(frames) != N:
            results[label] = {"mp4": path, "error": f"{len(frames)} frames"}
            continue
        err = (frames.astype(np.float32) - source.astype(np.float32)) / 255
        r3_mse = float(np.mean((err ** 2).mean(-1)[r3]))
        feats = dino_cls(frames[ENDPOINT])
        end_cos = np.concatenate([(feats[:5] * targets[start_ref][:5]).sum(-1).cpu().numpy(),
                                  (feats[5:] * targets[end_ref][5:]).sum(-1).cpu().numpy()])
        # Region-3 LPIPS: spatial alex map at full res, averaged over R3 pixels.
        r3_lp = []
        with torch.inference_mode():
            for i in range(0, N, 7):
                x = torch.from_numpy(frames[i:i + 7]).permute(0, 3, 1, 2).to(dev, torch.float32) / 127.5 - 1
                sp = lp_sp(x, src_t[i:i + 7].to(dev))[:, 0]
                r3_lp.append(((sp * r3_t[i:i + 7]).sum((1, 2)) / r3_t[i:i + 7].sum((1, 2))).cpu().numpy())
        r3_lpips = float(np.concatenate(r3_lp).mean())
        crops = [frames[f][y0:y1, x0:x1] for f, (x0, y0, x1, y1) in enumerate(boxes)]
        tf = clip_txt([f"a photo of a {animal}", "a photo of a human"])
        sims = torch.cat([clip_img(crops[i:i + 16]) for i in range(0, N, 16)]) @ tf.T
        margin = (sims[:, 0] - sims[:, 1]).cpu().numpy()
        sim_animal, sim_human = sims[:, 0].cpu().numpy(), sims[:, 1].cpu().numpy()
        small = np.stack([cv2.resize(f, (256, 148), interpolation=cv2.INTER_AREA) for f in frames])
        px = torch.from_numpy(small).permute(0, 3, 1, 2).to(dev, torch.float32) / 127.5 - 1
        with torch.inference_mode():
            jumps = lp(px[:-1], px[1:]).flatten().cpu().numpy()
        k = int(np.argmax(jumps))
        transition_indices = [j for a, b in windows for j in range(max(1, a), b + 1)] if windows else []
        transition_peak = max(transition_indices, key=lambda j: jumps[j - 1]) if transition_indices else None
        # Rough generated-foreground centroid: pixels inside R2 that differ strongly from the plate.
        dx, cxy, outside, fgm = [], [], [], []
        for f in range(N):
            d0 = np.abs(frames[f].astype(np.int16) - plate[f].astype(np.int16)).max(-1) > 45
            d0 = cv2.morphologyEx(d0.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
            d = d0 & r2[f]
            fgm.append(dilate_px(d, 8) if d.sum() > 500 else r2[f])
            # Foreground spill that an R3-only composite would overwrite: changed pixels outside hull(R2)
            # but within 48 px of it (far-field differences are sea/sky codec noise, not the subject).
            ring = dilate_px(r2_hull[f], 48) & ~r2_hull[f]
            outside.append(100.0 * float((d0 & ring).sum()) / max(1, int(d.sum())))
            if d.sum() > 500:
                ys, xs = np.where(d)
                dx.append(xs.mean() - runner_cx[f])
                cxy.append((xs.mean(), ys.mean()))
            else:
                cxy.append((np.nan, np.nan))
        cxy = np.array(cxy)
        accel = centroid_accel_spike(cxy)
        flow = self_flow_stability(frames, np.stack(fgm))
        results[label] = {
            "mp4": path,
            "animal": animal,
            "native_hw": list(native),
            "resized_for_metrics": native != (H, W),
            "r3_background_mse": round(r3_mse, 6),
            "endpoint_dino_cos_min": round(float(end_cos.min()), 4),
            "endpoint_dino_cos_mean": round(float(end_cos.mean()), 4),
            "clip_margin_mid_21_28": round(float(margin[MID].mean()), 4),
            "clip_margin_mid": round(float(margin[MID].mean()), 4),
            "clip_margin_curve": [round(float(m), 4) for m in margin],
            "clip_animal_curve": [round(float(m), 4) for m in sim_animal],
            "clip_human_curve": [round(float(m), 4) for m in sim_human],
            "peak_transition_lpips_jump": round(float(jumps[transition_peak - 1]), 4) if transition_peak is not None else None,
            "peak_transition_lpips_frame": transition_peak,
            "peak_lpips_jump": round(float(jumps[k]), 4),
            "peak_lpips_frame": k + 1,
            "mean_lpips_jump": round(float(jumps.mean()), 4),
            "lpips_jump_curve": [round(float(j), 4) for j in jumps],  # index i = jump (i -> i+1)
            "fg_centroid_dx_vs_runner_px_median": round(float(np.median(dx)), 1) if dx else None,
            "r3_background_lpips": round(r3_lpips, 4),
            "endpoint_targets": [start_ref, end_ref],
            "endpoint_dino_cos_start_0_4": round(float(end_cos[:5].mean()), 4),
            "endpoint_dino_cos_end_45_48": round(float(end_cos[5:].mean()), 4),
            "endpoint_dino_cos_end_mean": round(float(end_cos[5:].mean()), 4),
            **accel,
            **flow,
            "fg_spill_outside_r2hull_pct_max": round(float(max(outside)), 2),
            "fg_spill_outside_r2hull_frame": int(np.argmax(outside)),
        }
    add_suite7(results)
    if args.plot:
        plot_curves(results, args.plot)
    meta = {
        "r3_definition": "complement of (R2 U wide corridor) from regions.npz; MSE vs source frames, [0,1] scale",
        "r3_pct": round(100 * float(r3.mean()), 2),
        "frame_count": N,
        "transition_windows": windows,
        "endpoint_frames": ENDPOINT,
        "clip_crop": "per-frame bbox of R2",
        "midpoint_frames": MID,
        "suite7": list(SUITE7) + ["clip_human_curve", "clip_animal_curve"],
        "self_flow": "Farneback 416x240; instability = median_R|F_t+1 - F_t| / max(median_R|F_t|, floor px)",
    }
    Path(args.out).write_text(json.dumps({"meta": meta, "clips": results}, indent=2))
    for k, v in results.items():
        print(k, {kk: v.get(kk) for kk in SUITE7})


if __name__ == "__main__":
    main()

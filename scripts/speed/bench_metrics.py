#!/usr/bin/env python3
"""Speed-experiment quality bench: per-frame baseline vs reuse variants.

Per variant clip (vs the baseline mp4):
  lpips_mean / lpips_max   per-frame LPIPS(alex) vs the baseline frame, at native resolution. Backend
                           'lpips' (pip package) if importable, else 'alexfeat' (torchvision AlexNet
                           feature distance, LPIPS-style but uncalibrated: compare only within one run).
  clip_gate_margin         True Morph Gate CLIP score: mean CLIP(ViT-B/32) sim("a photo of a <animal>") -
                           sim("a photo of a human") over the gate's animal window (true_morph_gate.
                           default_animal_window, or --animal-window). Full frame unless --regions gives
                           r2 boxes (then foreground-cropped like beach_wave_metrics).
  flicker_warp_err         temporal warping error: mean |I_t - W(I_{t+1}, F_t->t+1)| (0-255) over pixels
                           that pass the forward/backward flow consistency check. Flow backend 'raft'
                           (torchvision RAFT-large, weights in TORCH_HOME) else 'farneback'.
  frame_diff_mean          plain mean |I_t - I_{t+1}| (0-255), no warp.
  seam_pop_max / _mean     seam pop ratio at each chained-plan join (run_chained_morph.plan_segments):
                           max(d_{j-1->j}, d_{j->j+1}) / median of the nearby diffs (+-12, join excluded),
                           d = mean abs diff of 160x90 blurred gray frames (genmorph join_quality logic).
  global_pop_ratio         max frame diff / median frame diff over the clip (genmorph segment_quality).
  wall_s, speedup, model_calls, full_calls, skipped_calls, full_res_equiv_calls, peak_vram_gb
                           from the variant's JSON log (scripts/speed/engine + run_matrix schema: wall_s =
                           wall.json wall_parallel_sec for multi-GPU variants, else render_sec; top-level
                           model_calls / full_calls / skipped_calls / full_res_equiv_calls; peak_vram_gb =
                           peak_alloc_gb); speedup = baseline wall / variant wall. Other logs: first of the
                           generic WALL/CALL/VRAM keys. Exp-2 'est' rows carry wall_s from their RESULTS.

Usage
  bench_metrics.py --baseline base.mp4 VARIANT_DIR_OR_MP4 [label=path ...] [--out-dir DIR]
  bench_metrics.py --baseline a.mp4 b.mp4 --md /tmp/ab.md          # any two mp4s
Variant dirs: every *.mp4 inside (halfspeed/preview files skipped) is a row; logs are <stem>.json, else
result.json, else the dir's only *.json (results.json, a bench output, is never read as a log). Outputs: <out-dir>/results.csv and <out-dir>/RESULTS.md (default
/data/backups/rganapa/Sebastian/morph_runs/speed).
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_chained_morph import plan_segments  # noqa: E402
from true_morph_gate import animal_margin, default_animal_window  # noqa: E402

SPEED_ROOT = Path("/data/backups/rganapa/Sebastian/morph_runs/speed")
CLIP_ID, CLIP_REV = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
POP_SIZE, POP_RADIUS = (160, 90), 12
WALL_KEYS = ("wall_parallel_sec", "render_sec", "wall_s", "wall_time_s", "wall_time", "total_wall_s", "total_s", "elapsed_s", "sec", "seconds")
CALL_KEYS = ("model_calls", "transformer_calls", "n_model_calls", "nfe", "calls")
VRAM_KEYS = ("peak_alloc_gb", "peak_vram_gb", "vram_peak_gb", "max_vram_gb", "peak_mem_gb", "vram_gb")
COLUMNS = ("variant", "frames", "lpips_mean", "lpips_max", "clip_gate_margin", "morph_on", "morph_off", "timing_corr",
           "flicker_warp_err",
           "frame_diff_mean", "seam_pop_max", "seam_pop_mean", "global_pop_ratio", "wall_s", "speedup",
           "gpus", "model_calls", "full_calls", "skipped_calls", "full_res_equiv_calls", "peak_vram_gb", "mp4")
LOG_FIELDS = ("wall_s", "gpus", "model_calls", "full_calls", "skipped_calls", "full_res_equiv_calls", "peak_vram_gb",
              "log")


# ------------------------------------------------------------------------------------------- pure helpers
def read_video(path):
    """-> (uint8 RGB [N,H,W,3], fps)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"no decodable frames: {path}")
    return np.stack(frames), fps


def seam_joins(n_frames, source_count=None, indices=None, segment_frames=None):
    """Output frames where consecutive chained segments meet (shared boundary frames), from the same
    plan_segments used to render. Default plan: source_count = n_frames (49 f -> 13, 21, 28, 37)."""
    source_count = source_count or n_frames
    total = None if segment_frames else n_frames
    positions, _, _ = plan_segments(source_count, indices, total=total, segment_frames=segment_frames)
    if positions[-1] + 1 != n_frames:
        raise ValueError(f"plan has {positions[-1] + 1} frames, clip has {n_frames}")
    return [int(p) for p in positions[1:-1]]


def pop_frame_diffs(frames):
    """Mean abs diff between consecutive 160x90 blurred gray frames (0-255); len N-1."""
    g = [cv2.GaussianBlur(cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), POP_SIZE, interpolation=cv2.INTER_AREA),
                          (5, 5), 0).astype(np.float32) for f in frames]
    return np.array([float(np.abs(a - b).mean()) for a, b in zip(g, g[1:])])


def seam_pop(diffs, joins, radius=POP_RADIUS):
    """Pop ratio per join j: the larger of the two diffs touching the shared frame j over the median of
    the diffs within +-radius (the two join diffs excluded)."""
    diffs = np.asarray(diffs, float)
    out = []
    for j in joins:
        touching = [i for i in (j - 1, j) if 0 <= i < len(diffs)]
        if not touching:
            continue
        lo, hi = max(0, j - 1 - radius), min(len(diffs), j + 1 + radius)
        local = np.array([diffs[i] for i in range(lo, hi) if i not in touching])
        med = float(np.median(local)) if len(local) else float(np.median(diffs))
        d = float(max(diffs[i] for i in touching))
        out.append({"join": int(j), "join_diff": round(d, 3), "local_median": round(med, 3),
                    "pop_ratio": round(d / max(med, 1e-6), 3)})
    return out


def morph_timing(curve, ref=None, k=5):
    """Morph timing from the per-frame CLIP animal-vs-human margin: smoothed (moving mean over k frames);
    morph_on / morph_off = first / last frame with smoothed margin > 0 (animal side); timing_corr = Pearson
    correlation of the smoothed curve with the baseline's (1 = same rise/fall timing)."""
    c = np.convolve(np.asarray(curve, float), np.ones(k) / k, mode="same")
    pos = np.where(c > 0)[0]
    out = {"morph_on": int(pos[0]) if len(pos) else None, "morph_off": int(pos[-1]) if len(pos) else None}
    if ref is not None and len(ref) == len(c):
        r = np.convolve(np.asarray(ref, float), np.ones(k) / k, mode="same")
        out["timing_corr"] = round(float(np.corrcoef(c, r)[0, 1]), 3)
    return out


def global_pop_ratio(diffs):
    diffs = np.asarray(diffs, float)
    return float(diffs.max() / max(float(np.median(diffs)), 1e-6))


def top_value(obj, keys):
    """First of ``keys`` present (numeric) at the top level of a JSON object."""
    for k in keys:
        v = obj.get(k) if isinstance(obj, dict) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def find_value(obj, keys):
    """First value for any of ``keys`` (priority order) anywhere in a nested JSON object."""
    found = {}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in keys and isinstance(v, (int, float)) and not isinstance(v, bool) and k not in found:
                    found[k] = v
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(obj)
    for k in keys:
        if k in found:
            return float(found[k])
    return None


def parse_log(data, wall_override=None):
    """Engine / run_matrix log dict -> LOG_FIELDS (top-level keys first; nested search only as a fallback,
    so per-segment / per-seam sub-stats never stand in for the totals)."""
    out = {}
    out["wall_s"] = wall_override if wall_override is not None else (
        top_value(data, WALL_KEYS) if top_value(data, WALL_KEYS) is not None else find_value(data, WALL_KEYS))
    for f, keys in (("model_calls", CALL_KEYS), ("full_calls", ("full_calls",)), ("skipped_calls", ("skipped_calls",)),
                    ("full_res_equiv_calls", ("full_res_equiv_calls",)), ("peak_vram_gb", VRAM_KEYS)):
        v = top_value(data, keys)
        out[f] = v if v is not None or f != "model_calls" else find_value(data, keys)
    gpus = set(data.get("parallel_segment_gpus") or []) | set(data.get("parallel_seam_gpus") or [])
    if data.get("gpu") is not None:
        gpus.add(data["gpu"])
    out["gpus"] = len(gpus) if gpus else None
    return out


def read_log(mp4, explicit=None):
    """Variant JSON log -> LOG_FIELDS + log path. Looks for <stem>.json, log.json, result.json, then the only
    *.json next to the mp4. A sibling wall.json (multi-GPU phase wall) overrides the log's render_sec."""
    mp4 = Path(mp4)
    if explicit:
        cands = [Path(explicit)]
    else:  # never read a bench/aggregate output (results.json) or wall.json as a render log
        others = [j for j in sorted(mp4.parent.glob("*.json")) if j.name not in ("results.json", "wall.json")]
        cands = [mp4.with_suffix(".json"), mp4.parent / "log.json", mp4.parent / "result.json"] + (
            others if len(others) == 1 else [])
    wall = None
    wf = mp4.parent / "wall.json"
    if wf.is_file():
        wall = top_value(json.loads(wf.read_text()), ("wall_parallel_sec",))
    for c in cands:
        if c.is_file():
            try:
                data = json.loads(c.read_text())
            except ValueError:
                continue
            return dict(parse_log(data, wall), log=str(c))
    return dict.fromkeys(LOG_FIELDS)


def expand_variants(specs):
    """'label=path' or path (mp4 or dir) -> [(label, mp4 path)]."""
    out = []
    for spec in specs:
        label, sep, path = spec.partition("=")
        if not sep:
            label, path = None, spec
        p = Path(path)
        if p.is_dir():
            mp4s = [m for m in sorted(p.glob("*.mp4")) if not any(s in m.stem for s in ("halfspeed", "preview", "tmp"))]
            for m in mp4s:
                out.append((label or (p.name if len(mp4s) == 1 else f"{p.name}/{m.stem}"), m))
        else:
            out.append((label or p.stem, p))
    return out


# ------------------------------------------------------------------------------------------- model backends
def _torch():
    import torch
    return torch


def _to_tensor(frames, dev):
    torch = _torch()
    return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).to(dev, torch.float32) / 127.5 - 1


class Flow:
    """Optical flow backend: torchvision RAFT-large if its weights are cached, else OpenCV Farneback."""

    def __init__(self, dev="cuda", force=None):
        self.dev, self.model = dev, None
        self.name = "farneback"
        if force in (None, "raft"):
            try:
                from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
                self.model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2, progress=False).to(dev).eval()
                self.name = "raft"
            except Exception as e:  # noqa: BLE001 - missing weights offline
                if force == "raft":
                    raise
                print(f"[flow] RAFT unavailable ({type(e).__name__}); using Farneback", file=sys.stderr)

    def __call__(self, a, b, batch=8):
        """Flow a[i] -> b[i] (uint8 RGB [B,H,W,3]) -> float32 [B,H,W,2] in pixels (x, y)."""
        a, b = np.asarray(a), np.asarray(b)
        if self.model is None:
            ga = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in a]
            gb = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in b]
            return np.stack([cv2.calcOpticalFlowFarneback(x, y, None, 0.5, 5, 21, 5, 7, 1.5, 0) for x, y in zip(ga, gb)])
        torch = _torch()
        h, w = a.shape[1:3]
        ph, pw = (-h) % 8, (-w) % 8
        out = []
        with torch.inference_mode():
            for i in range(0, len(a), batch):
                x, y = _to_tensor(a[i:i + batch], self.dev), _to_tensor(b[i:i + batch], self.dev)
                if ph or pw:
                    x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")
                    y = torch.nn.functional.pad(y, (0, pw, 0, ph), mode="replicate")
                f = self.model(x, y)[-1][:, :, :h, :w]
                out.append(f.permute(0, 2, 3, 1).float().cpu().numpy())
        return np.concatenate(out)


def backward_warp(img, flow):
    """img(x + flow(x)) with border replicate; img [H,W,C] any dtype -> float32."""
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def consistency_mask(fwd, bwd):
    """Non-occluded pixels of a: |F_ab(x) + F_ba(x + F_ab(x))|^2 < 0.01 (|F_ab|^2 + |F_ba(..)|^2) + 0.5."""
    bw = backward_warp(bwd, fwd)
    diff = ((fwd + bw) ** 2).sum(-1)
    return diff < 0.01 * ((fwd ** 2).sum(-1) + (bw ** 2).sum(-1)) + 0.5


class Scorer:
    """Holds the LPIPS / CLIP / flow models; score(frames, ref) -> metrics dict."""

    def __init__(self, dev="cuda", animal="lion", flow=None):
        self.dev, self.animal = dev, animal
        self._lp = self._clip = None
        self.flow = flow
        self.lpips_backend = None

    # LPIPS -------------------------------------------------------------------------------------------
    def _lpips_model(self):
        if self._lp is None:
            torch = _torch()
            try:
                import lpips
                self._lp = lpips.LPIPS(net="alex", verbose=False).to(self.dev).eval()
                self.lpips_backend = "lpips(alex)"
            except ImportError:
                from torchvision.models import AlexNet_Weights, alexnet
                feats = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).features.to(self.dev).eval()
                taps = (1, 4, 7, 9, 11)
                mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

                def alexfeat(x, y):
                    x, y = ((x + 1) / 2 - mean) / std, ((y + 1) / 2 - mean) / std
                    d = 0
                    for i, layer in enumerate(feats):
                        x, y = layer(x), layer(y)
                        if i in taps:
                            nx = x / (x.norm(dim=1, keepdim=True) + 1e-10)
                            ny = y / (y.norm(dim=1, keepdim=True) + 1e-10)
                            d = d + ((nx - ny) ** 2).sum(1).mean((1, 2))
                        if i >= taps[-1]:
                            break
                    return d
                self._lp = alexfeat
                self.lpips_backend = "alexfeat(uncalibrated LPIPS-style fallback)"
        return self._lp

    def lpips_curve(self, frames, ref, batch=8):
        torch = _torch()
        lp = self._lpips_model()
        out = []
        with torch.inference_mode():
            for i in range(0, len(frames), batch):
                out.append(lp(_to_tensor(frames[i:i + batch], self.dev), _to_tensor(ref[i:i + batch], self.dev))
                           .flatten().float().cpu().numpy())
        return np.concatenate(out)

    # CLIP --------------------------------------------------------------------------------------------
    def clip_margin_curve(self, frames, boxes=None):
        torch = _torch()
        from torch.nn.functional import normalize
        from transformers import CLIPModel, CLIPProcessor
        if self._clip is None:
            self._clip = (CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REV),
                          CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REV).to(self.dev).eval())
        proc, model = self._clip

        def feat(o):
            return o if isinstance(o, torch.Tensor) else o.pooler_output
        imgs = [f if boxes is None else f[y0:y1, x0:x1] for f, (x0, y0, x1, y1) in
                zip(frames, boxes if boxes is not None else [(0, 0, 0, 0)] * len(frames))]
        with torch.inference_mode():
            t = proc(text=[f"a photo of a {self.animal}", "a photo of a human"], padding=True, return_tensors="pt").to(self.dev)
            tf = normalize(feat(model.get_text_features(**t)))
            sims = []
            for i in range(0, len(imgs), 16):
                b = proc(images=list(imgs[i:i + 16]), return_tensors="pt").to(self.dev)
                sims.append(normalize(feat(model.get_image_features(**b))) @ tf.T)
            sims = torch.cat(sims)
        return (sims[:, 0] - sims[:, 1]).float().cpu().numpy()

    # flicker -----------------------------------------------------------------------------------------
    def flicker(self, frames):
        if self.flow is None:
            self.flow = Flow(self.dev)
        fwd = self.flow(frames[:-1], frames[1:])
        bwd = self.flow(frames[1:], frames[:-1])
        errs = []
        for t in range(len(frames) - 1):
            m = consistency_mask(fwd[t], bwd[t])
            warped = backward_warp(frames[t + 1], fwd[t])
            e = np.abs(frames[t].astype(np.float32) - warped).mean(-1)
            errs.append(float(e[m].mean()) if m.any() else float(e.mean()))
        return np.array(errs)

    # all ---------------------------------------------------------------------------------------------
    def score(self, frames, ref=None, joins=None, animal_window=None, boxes=None):
        n = len(frames)
        r = {"frames": n}
        if ref is not None:
            m = min(n, len(ref))
            if n != len(ref):
                r["frame_count_mismatch"] = [n, len(ref)]
            if frames.shape[1:3] != ref.shape[1:3]:
                ref = np.stack([cv2.resize(f, (frames.shape[2], frames.shape[1]), interpolation=cv2.INTER_AREA) for f in ref])
            lp = self.lpips_curve(frames[:m], ref[:m])
            r.update(lpips_mean=round(float(lp.mean()), 4), lpips_max=round(float(lp.max()), 4),
                     lpips_max_frame=int(lp.argmax()), lpips_curve=[round(float(v), 4) for v in lp])
        curve = self.clip_margin_curve(frames, boxes)
        win = list(animal_window or default_animal_window(n))
        r.update(clip_gate_margin=round(animal_margin(curve, win), 4), clip_window=win,
                 clip_margin_curve=[round(float(v), 4) for v in curve])
        fl = self.flicker(frames)
        r.update(flicker_warp_err=round(float(fl.mean()), 3), flicker_curve=[round(float(v), 3) for v in fl])
        diffs = pop_frame_diffs(frames)
        r["frame_diff_mean"] = round(float(np.mean([np.abs(a.astype(np.float32) - b).mean()
                                                    for a, b in zip(frames, frames[1:])])), 3)
        r["global_pop_ratio"] = round(global_pop_ratio(diffs), 3)
        seams = seam_pop(diffs, joins or [])
        r["seams"] = seams
        r["seam_pop_max"] = max((s["pop_ratio"] for s in seams), default=None)
        r["seam_pop_mean"] = round(float(np.mean([s["pop_ratio"] for s in seams])), 3) if seams else None
        return r

    def backends(self):
        return {"lpips": self.lpips_backend, "flow": self.flow.name if self.flow else None,
                "clip": f"{CLIP_ID}@{CLIP_REV[:8]}"}


def boxes_from_regions(path, n):
    with np.load(path) as z:
        r2 = z["r2"]
    if len(r2) != n:
        raise ValueError(f"regions has {len(r2)} frames, clip {n}")
    out = []
    for m in r2:
        ys, xs = np.where(m)
        out.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return out


# ------------------------------------------------------------------------------------------- report
def _fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_report(rows, csv_path, md_path, title, notes=(), columns=COLUMNS):
    csv_path, md_path = Path(csv_path), Path(md_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in columns})
    cols = [c for c in columns if c != "mp4"]
    lines = [f"# {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c), 4 if c.startswith("lpips") or c == "clip_gate_margin" else 2)
                                       for c in cols) + " |")
    lines += [""] + [f"- {n}" for n in notes] + [""]
    md_path.write_text("\n".join(lines))
    return md_path


def write_scatter(rows, png, title="Speedup vs LPIPS (vs per-frame baseline)"):
    """Speedup (x) vs mean LPIPS (y, lower = closer to baseline), one dot per variant, direct-labeled;
    single-GPU vs multi-GPU variants in two hues (legend)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [r for r in rows if r.get("speedup") and r.get("lpips_mean") is not None and r["variant"] != "baseline"]
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    groups = (("1 GPU", "#257de0", lambda r: (r.get("gpus") or 1) <= 1),
              ("multi-GPU", "#f47230", lambda r: (r.get("gpus") or 1) > 1))
    for name, color, sel in groups:
        g = [r for r in pts if sel(r)]
        if g:
            ax.scatter([r["speedup"] for r in g], [r["lpips_mean"] for r in g], s=64, color=color, label=name,
                       edgecolors="white", linewidths=2, zorder=3)
    placed = []  # (log2 x, y, above?) of labels so far: a close neighbour labelled above -> label below
    for r in sorted(pts, key=lambda r: r["speedup"]):
        x, y = np.log2(r["speedup"]), r["lpips_mean"]
        clash = any(abs(x - px) < 0.45 and abs(y - py) < 0.008 and up for px, py, up in placed)
        ax.annotate(r["variant"], (r["speedup"], y), xytext=(6, -11 if clash else 4), textcoords="offset points",
                    fontsize=8, color=ink)
        placed.append((x, y, not clash))
    ax.axvline(1.0, color=grid, lw=1, zorder=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("end-to-end speedup vs 40-step baseline (log2)", color=ink2)
    ax.set_ylabel("mean per-frame LPIPS vs baseline (lower = closer)", color=ink2)
    ax.set_title(title, color=ink, loc="left", fontsize=11)
    ax.grid(True, color=grid, lw=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(grid)
    ax.tick_params(colors=ink2)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.legend(frameon=False, loc="center left")
    fig.tight_layout()
    fig.savefig(png)
    plt.close(fig)
    return png


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", required=True, help="Per-frame (from-scratch) baseline mp4.")
    p.add_argument("--baseline-json", help="Baseline JSON log (default <stem>.json / result.json next to it).")
    p.add_argument("variants", nargs="+", help="Variant dirs, mp4s or label=path.")
    p.add_argument("--out-dir", default=str(SPEED_ROOT))
    p.add_argument("--csv", help="CSV path (default <out-dir>/results.csv).")
    p.add_argument("--md", help="Markdown path (default <out-dir>/RESULTS.md).")
    p.add_argument("--json", help="Full per-variant metrics JSON (default <out-dir>/results.json).")
    p.add_argument("--animal", default="lion")
    p.add_argument("--animal-window", help="a:b inclusive frames for the CLIP gate score.")
    p.add_argument("--regions", help="regions.npz with r2 -> foreground-cropped CLIP (else full frame).")
    p.add_argument("--joins", help="Comma list of seam frames (overrides the plan).")
    p.add_argument("--plan-source", type=int, help="plan_segments source_count (default = clip frames).")
    p.add_argument("--plan-segment-frames", type=int, help="plan_segments segment_frames (17/25 uniform).")
    p.add_argument("--flow", choices=["raft", "farneback"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--scatter", help="Speed-vs-LPIPS scatter PNG (default <out-dir>/speed_vs_lpips.png).")
    p.add_argument("--note", action="append", default=[], help="Extra note line(s) under the table.")
    p.add_argument("--title", default="Per-frame (baseline) vs reuse")
    args = p.parse_args()

    out = Path(args.out_dir)
    base, _ = read_video(args.baseline)
    n = len(base)
    joins = ([int(x) for x in args.joins.split(",")] if args.joins
             else seam_joins(n, args.plan_source, segment_frames=args.plan_segment_frames))
    win = tuple(map(int, args.animal_window.split(":"))) if args.animal_window else None
    boxes = boxes_from_regions(args.regions, n) if args.regions else None
    scorer = Scorer(args.device, args.animal, Flow(args.device, args.flow))
    base_log = read_log(args.baseline, args.baseline_json)
    rows, full = [], {}
    entries = [("baseline", Path(args.baseline), base, base_log)]
    for label, mp4 in expand_variants(args.variants):
        entries.append((label, mp4, None, read_log(mp4)))
    for label, mp4, frames, log in entries:
        if frames is None:
            frames, _ = read_video(mp4)
        vb = boxes if boxes is not None and len(frames) == n else None
        vj = joins if len(frames) == n else seam_joins(len(frames))
        m = scorer.score(frames, base, vj, win, vb)
        m.update({k: log.get(k) for k in LOG_FIELDS}, variant=label, mp4=str(mp4))
        m.update(morph_timing(m["clip_margin_curve"], full["baseline"]["clip_margin_curve"] if full else None))
        if base_log["wall_s"] and m["wall_s"]:
            m["speedup"] = round(base_log["wall_s"] / m["wall_s"], 2)
        full[label] = m
        rows.append(m)
        print(f"{label}: lpips {m.get('lpips_mean')} clip {m['clip_gate_margin']} flicker {m['flicker_warp_err']} "
              f"seam_pop {m['seam_pop_max']} wall {m['wall_s']}", flush=True)
    bk = scorer.backends()
    notes = [f"Baseline: `{args.baseline}`; seams at frames {joins}; CLIP gate window f{full['baseline']['clip_window'][0]}-"
             f"{full['baseline']['clip_window'][1]} ({'fg crop' if boxes else 'full frame'}).",
             f"Backends: LPIPS={bk['lpips']}, flow={bk['flow']}, CLIP={bk['clip']}.",
             "lpips vs baseline (lower = closer); clip_gate_margin > 0 passes the gate's animal check; "
             "flicker_warp_err = flow-warped temporal error, 0-255 (lower = steadier); seam_pop ~1 = invisible join.",
             "morph_on / morph_off = first / last frame whose 5-frame-smoothed CLIP lion-vs-human margin is > 0; "
             "timing_corr = correlation of that smoothed curve with the baseline's (morph timing match)."]
    notes += args.note
    md = write_report(rows, args.csv or out / "results.csv", args.md or out / "RESULTS.md", args.title, notes)
    write_scatter(rows, args.scatter or out / "speed_vs_lpips.png")
    jp = Path(args.json or out / "results.json")
    jp.write_text(json.dumps({"backends": bk, "joins": joins, "clips": full}, indent=1) + "\n")
    print(f"wrote {md}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Experiment 2, "between frames" reuse: render only every stride-th frame, then fill the gaps.

API
  kept_indices(n_frames, stride)   frames that are rendered: 0, s, 2s, ... and always the last frame.
  subsample(clip, stride)          clip[kept_indices(len(clip), stride)].
  fill(frames_kept, stride, method, n_frames=None, guide=None) -> full [n_frames, H, W, 3] uint8 clip
                                   (kept frames copied exactly).
Methods
  linear     cross-fade between neighbouring kept frames (floor reference, no motion model).
  rife       learned interpolator: RIFE v4.26 heavy IFNet (arbitrary timestep), arch from the ccvfi wheel in
             /data/backups/rganapa/Sebastian/.cache/speed_pylibs, weights in .cache/speed_models.
  flow       bidirectional optical flow between kept frames (RAFT-large if cached, else Farneback), linear-
             motion intermediate flows (Super-SloMo approximation), backward warp of both ends and an
             occlusion-aware temporal blend.
  propagate  EbSynth-style flow-guided propagation: a full-rate *guide* video (the source clip the render
             follows) gives flow guide_t -> guide_key; each kept output frame is warped along it to every
             gap frame and the two ends are blended by temporal distance x forward/backward consistency;
             pixels inconsistent from both ends take the 'flow' result. Without a guide it falls back to
             'flow'.

Validation (quality ceiling of exp 2):
  interp.py validate --clip out.mp4 [--strides 2 4] [--methods linear flow rife propagate]
                     [--guide task.npz] [--out DIR]
  -> reconstructed mp4s + bench_metrics vs the original -> DIR/results.csv, DIR/RESULTS.md, DIR/results.json.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from bench_metrics import (Flow, Scorer, SPEED_ROOT, backward_warp, consistency_mask, read_log,  # noqa: E402
                           read_video, seam_joins, write_report)

WORK_ROOT = Path("/data/backups/rganapa/Sebastian")
RIFE_LIBS = WORK_ROOT / ".cache/speed_pylibs"
RIFE_WEIGHTS = WORK_ROOT / ".cache/speed_models/RIFE_IFNet_v426_heavy.pkl"
METHODS = ("linear", "flow", "rife", "propagate")
DEFAULT_CLIP = WORK_ROOT / "morph_runs/visual_experiments/track_a/wave3_5/gpu5/chain_vace49_qwenkf/out.mp4"
DEFAULT_GUIDE = WORK_ROOT / "morph_runs/inputs_mirror/repo/data/study/replacement-beach-panther/task.npz"


# ------------------------------------------------------------------------------------------- pure parts
def kept_indices(n_frames, stride):
    if stride < 1 or n_frames < 1:
        raise ValueError("stride and n_frames must be >= 1")
    idx = list(range(0, n_frames, stride))
    if idx[-1] != n_frames - 1:
        idx.append(n_frames - 1)
    return idx


def subsample(clip, stride):
    return np.asarray(clip)[kept_indices(len(clip), stride)]


def default_n_frames(n_kept, stride):
    return (n_kept - 1) * stride + 1


def gaps(n_frames, stride):
    """[(a, b, [t ...])] per pair of consecutive kept frames: output frames a < t < b to synthesise."""
    idx = kept_indices(n_frames, stride)
    return [(a, b, list(range(a + 1, b))) for a, b in zip(idx, idx[1:])]


def _assemble(frames_kept, stride, n_frames):
    n = n_frames or default_n_frames(len(frames_kept), stride)
    idx = kept_indices(n, stride)
    if len(idx) != len(frames_kept):
        raise ValueError(f"{len(frames_kept)} kept frames do not match n_frames={n}, stride={stride} ({len(idx)})")
    out = np.zeros((n,) + frames_kept.shape[1:], np.uint8)
    out[idx] = frames_kept
    return out, n


# ------------------------------------------------------------------------------------------- interpolators
class _Rife:
    _model = None

    @classmethod
    def get(cls, dev):
        if cls._model is None:
            import torch
            if str(RIFE_LIBS) not in sys.path:
                sys.path.insert(0, str(RIFE_LIBS))
            from ccvfi.arch.ifnet_arch import IFNet
            m = IFNet()
            sd = torch.load(RIFE_WEIGHTS, map_location="cpu")
            res = m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
            if res.missing_keys:  # teacher.* / caltime.* are training-only extras in the release pkl
                raise RuntimeError(f"RIFE weights missing {res.missing_keys[:5]}")
            cls._model = m.to(dev).eval()
        return cls._model


def _rife_gap(a, b, ts, dev):
    import torch
    import torch.nn.functional as F
    model = _Rife.get(dev)
    h, w = a.shape[:2]
    H, W = -(-h // 64) * 64, -(-w // 64) * 64
    x = torch.from_numpy(np.stack([a, b])).permute(0, 3, 1, 2).to(dev, torch.float32) / 255
    x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
    k = len(ts)
    inp = torch.cat([x[0:1], x[1:2]], 1).expand(k, -1, -1, -1).contiguous()
    tmap = torch.tensor(ts, device=dev, dtype=torch.float32).view(k, 1, 1, 1).expand(k, 1, H, W).contiguous()
    with torch.inference_mode():
        y = model(inp, tmap, [16, 8, 4, 2, 1])
    y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
    return (y.clamp(0, 1) * 255 + 0.5).byte().permute(0, 2, 3, 1).cpu().numpy()


def _flow_gap(a, b, ts, flow, fwd=None, bwd=None):
    f01 = flow(a[None], b[None])[0] if fwd is None else fwd
    f10 = flow(b[None], a[None])[0] if bwd is None else bwd
    v0 = consistency_mask(f01, f10).astype(np.float32)  # a's pixels visible in b
    v1 = consistency_mask(f10, f01).astype(np.float32)
    out = []
    for t in ts:
        ft0 = -(1 - t) * t * f01 + t * t * f10
        ft1 = (1 - t) ** 2 * f01 - t * (1 - t) * f10
        w0 = (1 - t) * (backward_warp(v0, ft0) + 1e-3)
        w1 = t * (backward_warp(v1, ft1) + 1e-3)
        i0, i1 = backward_warp(a, ft0), backward_warp(b, ft1)
        y = (w0[..., None] * i0 + w1[..., None] * i1) / (w0 + w1)[..., None]
        out.append(np.clip(y + 0.5, 0, 255).astype(np.uint8))
    return np.stack(out)


def _propagate_gap(a, b, ia, ib, its, ts, guide, flow, fallback):
    """Warp output keyframes a (at guide ia) and b (at ib) to guide frames its along guide flow."""
    g_t = guide[its]
    fa = flow(g_t, np.repeat(guide[ia][None], len(its), 0))  # t -> a
    fb = flow(g_t, np.repeat(guide[ib][None], len(its), 0))
    fa_back = flow(np.repeat(guide[ia][None], len(its), 0), g_t)
    fb_back = flow(np.repeat(guide[ib][None], len(its), 0), g_t)
    out = []
    for k, t in enumerate(ts):
        ca = consistency_mask(fa[k], fa_back[k]).astype(np.float32)
        cb = consistency_mask(fb[k], fb_back[k]).astype(np.float32)
        wa, wb = (1 - t) * ca, t * cb
        ya, yb = backward_warp(a, fa[k]), backward_warp(b, fb[k])
        s = wa + wb
        y = np.where((s > 0)[..., None], (wa[..., None] * ya + wb[..., None] * yb) / np.maximum(s, 1e-6)[..., None],
                     fallback[k].astype(np.float32))
        out.append(np.clip(y + 0.5, 0, 255).astype(np.uint8))
    return np.stack(out)


def fill(frames_kept, stride, method="rife", n_frames=None, guide=None, device="cuda", flow=None):
    """Reconstruct the full clip from the kept frames (see module doc). ``guide`` [n_frames, H, W, 3] is
    only used by 'propagate'. ``flow`` lets callers share one Flow backend."""
    frames_kept = np.asarray(frames_kept)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    out, n = _assemble(frames_kept, stride, n_frames)
    if method in ("flow", "propagate") and flow is None:
        flow = Flow(device)
    if method == "propagate" and guide is not None and len(guide) != n:
        raise ValueError(f"guide has {len(guide)} frames, clip {n}")
    for a, b, mids in gaps(n, stride):
        if not mids:
            continue
        ts = [(t - a) / (b - a) for t in mids]
        A, B = out[a], out[b]
        if method == "linear":
            y = np.stack([np.clip((1 - t) * A + t * B + 0.5, 0, 255).astype(np.uint8) for t in ts])
        elif method == "rife":
            y = _rife_gap(A, B, ts, device)
        elif method == "flow" or guide is None:
            y = _flow_gap(A, B, ts, flow)
        else:
            y = _propagate_gap(A, B, a, b, mids, ts, guide, flow, _flow_gap(A, B, ts, flow))
        out[mids] = y
    return out


def retime(frames, count, method="rife", device="cuda"):
    """Uniformly retime a clip to ``count`` frames over the same span (first / last kept exactly): output j
    sits at input position j (len - 1) / (count - 1); integer positions copy, fractional ones are
    synthesised between the two neighbouring input frames (RIFE arbitrary-t, or linear cross-fade)."""
    frames = np.asarray(frames)
    n = len(frames)
    pos = np.arange(count) * (n - 1) / max(count - 1, 1)
    out = np.zeros((count,) + frames.shape[1:], np.uint8)
    pending = {}
    for j, p in enumerate(pos):
        i0 = int(np.floor(p + 1e-6))
        f = p - i0
        if f < 1e-3 or i0 >= n - 1:
            out[j] = frames[min(i0, n - 1)]
        elif f > 1 - 1e-3:
            out[j] = frames[i0 + 1]
        else:
            pending.setdefault(i0, []).append((j, f))
    for i0, items in pending.items():
        ts = [f for _, f in items]
        a, b = frames[i0], frames[i0 + 1]
        if method == "rife":
            y = _rife_gap(a, b, ts, device)
        elif method == "linear":
            y = np.stack([np.clip((1 - t) * a.astype(np.float32) + t * b + 0.5, 0, 255).astype(np.uint8) for t in ts])
        else:
            raise ValueError(f"retime method must be rife or linear, not {method}")
        for (j, _), yy in zip(items, y):
            out[j] = yy
    return out


# ------------------------------------------------------------------------------------------- validation
def write_mp4(path, frames, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                    "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                    str(path)], input=np.ascontiguousarray(frames).tobytes(), check=True)


def load_guide(spec, n):
    if not spec:
        return None
    p = Path(spec)
    if p.suffix == ".npz":
        with np.load(p) as z:
            g = z["source"]
    else:
        g = read_video(p)[0]
    if len(g) != n:
        raise SystemExit(f"guide has {len(g)} frames, clip {n}")
    return g


def validate(args):
    import torch
    dev = args.device
    clip, fps = read_video(args.clip)
    n = len(clip)
    out = Path(args.out)
    guide = load_guide(args.guide, n)
    if guide is not None and guide.shape[1:3] != clip.shape[1:3]:
        guide = np.stack([cv2.resize(f, (clip.shape[2], clip.shape[1]), interpolation=cv2.INTER_AREA) for f in guide])
    flow = Flow(dev)
    scorer = Scorer(dev, args.animal, flow)
    joins = seam_joins(n)
    base_wall = read_log(args.clip)["wall_s"]
    rows, full = [], {}
    m = scorer.score(clip, clip, joins)
    m.update(variant="original (per-frame)", stride=1, method="-", wall_s=base_wall, speedup_est=1.0, mp4=str(args.clip))
    rows.append(m)
    full[m["variant"]] = m
    if "rife" in args.methods:  # warm up / load outside the timed region
        _rife_gap(clip[0], clip[2], [0.5], dev)
    for stride in args.strides:
        kept = subsample(clip, stride)
        for method in args.methods:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rec = fill(kept, stride, method, n_frames=n, guide=guide, device=dev, flow=flow)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            label = f"s{stride}_{method}" + ("" if method != "propagate" or guide is not None else "_noguide")
            mp4 = out / f"{label}.mp4"
            write_mp4(mp4, rec, fps)
            r = scorer.score(rec, clip, joins)
            n_rendered = len(kept_indices(n, stride))
            est = (base_wall * n_rendered / n + dt) if base_wall else None
            r.update(variant=label, stride=stride, method=method, interp_s=round(dt, 2), rendered_frames=n_rendered,
                     wall_s=round(est, 1) if est else None, speedup_est=round(base_wall / est, 2) if est else None,
                     mp4=str(mp4))
            rows.append(r)
            full[label] = r
            print(f"{label}: lpips {r['lpips_mean']} clip {r['clip_gate_margin']} flicker {r['flicker_warp_err']} "
                  f"seam_pop {r['seam_pop_max']} interp {dt:.2f}s", flush=True)
    bk = scorer.backends()
    cols = ("variant", "stride", "method", "rendered_frames", "lpips_mean", "lpips_max", "clip_gate_margin",
            "flicker_warp_err", "frame_diff_mean", "seam_pop_max", "seam_pop_mean", "global_pop_ratio", "interp_s",
            "wall_s", "speedup_est", "mp4")
    notes = [f"Clip: `{args.clip}` ({n} f @ {fps:g} fps); seams {joins}; guide for propagate: `{args.guide}`.",
             f"Backends: LPIPS={bk['lpips']}, flow={bk['flow']}, CLIP={bk['clip']}, learned interp=RIFE v4.26 heavy.",
             "Metrics are vs the original clip (the 'ground truth' of exp 2), scored in memory before mp4 encode.",
             f"wall_s / speedup_est assume render time scales with rendered frames: base {base_wall} s x rendered/{n} "
             "+ interp_s (an upper bound on the speedup: Wan renders in 4n+1 latent chunks).",
             "Kept frames are exact copies, so LPIPS is averaged over all frames incl. the zero-error kept ones."]
    md = write_report(rows, out / "results.csv", out / "RESULTS.md", "Exp 2 (between frames): subsample + fill vs per-frame",
                      notes, cols)
    (out / "results.json").write_text(json.dumps({"backends": bk, "joins": joins, "clips": full}, indent=1) + "\n")
    print(f"wrote {md}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--clip", default=str(DEFAULT_CLIP))
    v.add_argument("--guide", default=str(DEFAULT_GUIDE), help="Full-rate guide (npz with 'source', or mp4); '' = none.")
    v.add_argument("--strides", type=int, nargs="+", default=[2, 4])
    v.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    v.add_argument("--out", default=str(SPEED_ROOT / "exp2_interp"))
    v.add_argument("--animal", default="lion")
    v.add_argument("--device", default="cuda")
    f = sub.add_parser("fill", help="Fill a kept-frames mp4 to full rate.")
    f.add_argument("--kept", required=True, help="mp4 of the kept frames only")
    f.add_argument("--stride", type=int, required=True)
    f.add_argument("--n-frames", type=int)
    f.add_argument("--method", default="rife", choices=METHODS)
    f.add_argument("--guide")
    f.add_argument("--fps", type=float, default=16.0)
    f.add_argument("--out", required=True)
    f.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.cmd == "validate":
        validate(args)
    else:
        kept, _ = read_video(args.kept)
        n = args.n_frames or default_n_frames(len(kept), args.stride)
        rec = fill(kept, args.stride, args.method, n, load_guide(args.guide, n), args.device)
        write_mp4(Path(args.out), rec, args.fps)


if __name__ == "__main__":
    main()

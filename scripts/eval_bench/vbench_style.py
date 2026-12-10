#!/usr/bin/env python3
"""VBench-style external video metrics (Huang et al., "VBench: Comprehensive Benchmark Suite for Video Generative
Models", CVPR 2024; code: github.com/Vchitect/VBench, pip vbench 0.1.5).

Method-independent, reference-free quality dimensions, computed per clip exactly as VBench's per-video
`video_results` (the dimension score VBench reports is the mean over videos):

  background_consistency  CLIP ViT-B/32 image embeddings of every frame (VBench clip_transform: bicubic resize of
                          the short side to 224 + center crop 224). Score = mean over frames t >= 1 of
                          ( max(0, cos(f_{t-1}, f_t)) + max(0, cos(f_0, f_t)) ) / 2. Whole frame, as in VBench.
  motion_smoothness       AMT-S frame interpolation (VBench's own checkpoint and config): keep the even frames,
                          interpolate the midpoint of each consecutive pair, score = (255 - mean_t MAE(odd original
                          frame, interpolated frame)) / 255.
  temporal_flickering     (255 - mean_t MAE(frame_t, frame_{t+1})) / 255 over all adjacent pairs. VBench applies
                          it only to static-scene prompts; here every clip has a moving subject (and the football
                          clips a moving camera), so it measures total temporal change, not flicker alone.
  imaging_quality         MUSIQ trained on SPAQ (pyiqa arch, VBench's checkpoint), preprocessing mode 'longer'
                          (VBench default: longer side resized to 512 if larger), mean over frames, / 100.
  subject_consistency     DIAGNOSTIC ONLY. DINO ViT-B/16 CLS features (VBench dino_transform: short side 224, no
                          crop), same first + previous-frame formula. A genuine morph changes the subject's
                          identity by design, so a correct morph SHOULD score lower than a no-op; never read it as
                          higher-is-better here.

Implementation: the VBench and pyiqa packages are imported from a no-deps target dir
(/data/backups/rganapa/Sebastian/.cache/venvs/vbench_pylibs) and VBench's own transforms, AMT network builder /
padder and the pyiqa MUSIQ arch are used unchanged. Frames come from our decoder (cv2, RGB) instead of decord, and
the per-video formulas are re-stated below so they work on in-memory arrays (CPU-tested in
tests/test_vbench_style.py). Deviations from stock VBench, all documented in the deliverable:
  * CLIP ViT-B/32 is the HF transformers port (openai/clip-vit-base-patch32), not the OpenAI `clip` JIT file
    (same weights; float32 here vs the JIT's fp16 on GPU).
  * DINO ViT-B/16 is the HF port (facebook/dino-vitb16, same weights as dino_vitbase16_pretrain.pth); position
    embeddings are interpolated by transformers' bicubic interpolate_pos_encoding (DINO hub code: bicubic + 0.1 offset).
  * aesthetic_quality is NOT computed: it needs CLIP ViT-L/14 (~1.7 GB), outside the small-download budget.
  * VBench evaluates its own prompt suite; we evaluate our task clips (49 f beach / 81 f football at 832x480).

CLI (run from scripts/, after `source env_gpu.sh <gpu>`):
  $RT -m eval_bench.vbench_style clip a.mp4 [b.mp4 ...] [--json out.json]
  $RT -m eval_bench.vbench_style runs ROOT [ROOT ...] [--force]   every ROOT/<task>/<arm>_s<seed>/{out,comp}.mp4
                                                                  -> vbench_{native,comp}.json next to it
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path("/data/backups/rganapa/Sebastian")
VB_LIBS = WORK / ".cache/venvs/vbench_pylibs"
HF_NEW = WORK / ".cache/hf_new/hub"
AMT_CKPT = HF_NEW / "models--lalala125--AMT/snapshots/31d0420ef7788f6dc22aad3445148705007141bb/amt-s.pth"
MUSIQ_CKPT = (HF_NEW / "models--chaofengc--IQA-PyTorch-Weights/snapshots/f480f1d8f73dfa374670097cb4098d4a13704165/"
              "musiq_spaq_ckpt-358bb6af.pth")
DINO_DIR = HF_NEW / "models--facebook--dino-vitb16/snapshots/f205d5d8e640a89a2b8ef0369670dfc37cc07fc2"
DIMENSIONS = ("background_consistency", "motion_smoothness", "temporal_flickering", "imaging_quality")
DIAGNOSTIC = ("subject_consistency",)
VERSION = "vbench_style v1 (vbench 0.1.5 formulas; AMT-S, MUSIQ-SPAQ, CLIP B/32, DINO B/16)"


# ------------------------------------------------------------------------------------------------ pure parts
def _unit(f):
    f = np.asarray(f, np.float64)
    return f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)


def consistency_score(feats):
    """VBench subject/background consistency for one video from per-frame features [T, D]:
    mean over t >= 1 of (max(0, cos(f_{t-1}, f_t)) + max(0, cos(f_0, f_t))) / 2."""
    f = _unit(feats)
    if len(f) < 2:
        raise ValueError("need at least 2 frames")
    prev = np.clip((f[1:] * f[:-1]).sum(-1), 0, None)
    first = np.clip((f[1:] * f[0]).sum(-1), 0, None)
    return float(np.mean((prev + first) / 2))


def frame_mae(a, b):
    """cv2.absdiff mean over all pixels and channels, in float (VBench calculate_mae / get_diff)."""
    return float(np.mean(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))))


def temporal_flickering(frames):
    """VBench temporal_flickering: (255 - mean adjacent-frame MAE) / 255."""
    if len(frames) < 2:
        raise ValueError("need at least 2 frames")
    return (255.0 - float(np.mean([frame_mae(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]))) / 255.0


def vfi_split(n):
    """Indices VBench motion_smoothness feeds the interpolator (even) and scores against (odd)."""
    return list(range(0, n, 2)), list(range(1, n, 2))


def motion_smoothness_from(frames, interp_mid):
    """VBench motion_smoothness given an interpolator interp_mid(a, b) -> midpoint frame (uint8 HxWx3).
    Even frames are kept, the midpoint of each consecutive even pair predicts the odd frame between them;
    score = (255 - mean MAE(odd, predicted)) / 255. With an odd frame count every odd frame is predicted; with an
    even count the trailing odd frame has no right neighbour and, as in VBench (zip over the shorter list), is
    dropped."""
    ev, od = vfi_split(len(frames))
    if len(ev) < 2:
        raise ValueError("need at least 3 frames")
    mids = [interp_mid(frames[a], frames[b]) for a, b in zip(ev[:-1], ev[1:])]
    scores = [frame_mae(frames[o], m) for o, m in zip(od, mids)]
    return (255.0 - float(np.mean(scores))) / 255.0


def musiq_size(h, w, side=512):
    """VBench imaging_quality preprocessing 'longer': if max(h, w) > 512, scale so the longer side is 512."""
    if max(h, w) <= side:
        return h, w
    s = side / max(h, w)
    return int(s * h), int(s * w)


# ------------------------------------------------------------------------------------------------ models
def _vb_path():
    p = str(VB_LIBS)
    if p not in sys.path:
        sys.path.append(p)  # appended: never shadows the runtime's own torch / transformers


class VBModels:
    """Lazy holder for the four VBench backbones on one device."""

    def __init__(self, device="cuda"):
        import torch
        self.torch = torch
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self._clip = self._dino = self._amt = self._musiq = None
        _vb_path()

    # ---- CLIP ViT-B/32 (background_consistency)
    def clip_feats(self, frames, bs=64):
        torch = self.torch
        from vbench.utils import clip_transform
        if self._clip is None:
            from transformers import CLIPModel
            from .common import CLIP_ID, CLIP_REV
            self._clip = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REV).to(self.device).eval()
        tf = clip_transform(224)
        x = tf(torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2))
        out = []
        with torch.inference_mode():
            for i in range(0, len(x), bs):
                o = self._clip.get_image_features(pixel_values=x[i:i + bs].to(self.device))
                o = o if isinstance(o, torch.Tensor) else o.pooler_output
                out.append(o.float().cpu())
        return torch.cat(out).numpy()

    # ---- DINO ViT-B/16 (subject_consistency, diagnostic)
    def dino_feats(self, frames, bs=32):
        torch = self.torch
        from vbench.utils import dino_transform
        if self._dino is None:
            from transformers import ViTModel
            self._dino = ViTModel.from_pretrained(str(DINO_DIR), add_pooling_layer=False).to(self.device).eval()
        tf = dino_transform(224)
        x = tf(torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2))
        out = []
        with torch.inference_mode():
            for i in range(0, len(x), bs):
                o = self._dino(pixel_values=x[i:i + bs].to(self.device), interpolate_pos_encoding=True)
                out.append(o.last_hidden_state[:, 0].float().cpu())
        return torch.cat(out).numpy()

    # ---- AMT-S (motion_smoothness)
    def _load_amt(self):
        if self._amt is None:
            torch = self.torch
            from omegaconf import OmegaConf
            from vbench.third_party.amt.utils.build_utils import build_from_cfg
            cfg = VB_LIBS / "vbench/third_party/amt/cfgs/AMT-S.yaml"
            net = build_from_cfg(OmegaConf.load(cfg).network)
            import typing
            with torch.serialization.safe_globals([typing.OrderedDict]):  # weights-only load; the ckpt pickles one
                net.load_state_dict(torch.load(AMT_CKPT, map_location="cpu")["state_dict"])
            self._amt = net.to(self.device).eval()
        return self._amt

    def motion_smoothness(self, frames):
        """VBench MotionSmoothness.motion_score on in-memory frames (same padder / embt / tensor2img path)."""
        torch = self.torch
        from vbench.third_party.amt.utils.utils import InputPadder, img2tensor, tensor2img
        net = self._load_amt()
        embt = torch.tensor(1 / 2).float().view(1, 1, 1, 1).to(self.device)
        padder = None

        def mid(a, b):
            nonlocal padder
            ta, tb = img2tensor(a).to(self.device), img2tensor(b).to(self.device)
            if padder is None:
                padder = InputPadder(ta.shape, 16)  # scale 1 (>= 1500 MB free VRAM) -> padding 16, as VBench
            ta, tb = padder.pad(ta, tb)
            with torch.no_grad():
                p = net(ta, tb, embt, scale_factor=1.0, eval=True)["imgt_pred"]
            return tensor2img(padder.unpad(p).cpu())

        return motion_smoothness_from(frames, mid)

    # ---- MUSIQ-SPAQ (imaging_quality)
    def imaging_quality(self, frames):
        torch = self.torch
        from torchvision import transforms
        if self._musiq is None:
            from pyiqa.archs.musiq_arch import MUSIQ
            m = MUSIQ(pretrained_model_path=str(MUSIQ_CKPT))
            m.to(self.device)
            m.training = False
            self._musiq = m
        x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
        h, w = musiq_size(*x.shape[-2:])
        if (h, w) != tuple(x.shape[-2:]):
            x = transforms.Resize(size=(h, w), antialias=False)(x)
        x = x / 255.0
        s = []
        with torch.no_grad():
            for i in range(len(x)):
                s.append(float(self._musiq(x[i:i + 1].to(self.device))))
        return float(np.mean(s)) / 100.0, s


def score_frames(frames, models, diagnostic=True):
    """All VBench-style dimensions for one clip (uint8 [T, H, W, 3] RGB). Returns a flat dict."""
    t0 = time.monotonic()
    r = {"n_frames": int(len(frames)), "hw": list(frames.shape[1:3]), "version": VERSION}
    r["background_consistency"] = round(consistency_score(models.clip_feats(frames)), 5)
    r["temporal_flickering"] = round(temporal_flickering(frames), 5)
    r["motion_smoothness"] = round(models.motion_smoothness(frames), 5)
    iq, per = models.imaging_quality(frames)
    r["imaging_quality"] = round(iq, 5)
    r["imaging_quality_min_frame"] = round(min(per) / 100.0, 5)
    if diagnostic:
        r["subject_consistency_diag"] = round(consistency_score(models.dino_feats(frames)), 5)
    r["sec"] = round(time.monotonic() - t0, 2)
    return r


def score_path(path, models, size=None, diagnostic=True):
    from .common import read_clip
    frames, meta = read_clip(path, size=size)
    r = score_frames(frames, models, diagnostic)
    r.update(path=str(path), native_hw=meta["native_hw"])
    return r


# ------------------------------------------------------------------------------------------------ CLI
def run_dirs(roots):
    for root in roots:
        for d in sorted(Path(root).glob("*/*_s*")):
            if d.is_dir() and (d / "out.mp4").exists():
                yield d


def cmd_runs(a, models):
    n = 0
    for d in run_dirs(a.roots):
        for tag, name in (("native", "out.mp4"), ("comp", "comp.mp4")):
            p, dst = d / name, d / f"vbench_{tag}.json"
            if not p.exists() or (dst.exists() and not a.force):
                continue
            r = score_path(p, models)
            dst.write_text(json.dumps(r, indent=1))
            n += 1
            print(d.parent.name, d.name, tag, {k: r[k] for k in DIMENSIONS}, r["sec"], "s", flush=True)
    print("scored", n)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clip")
    c.add_argument("paths", nargs="+")
    c.add_argument("--json")
    r = sub.add_parser("runs")
    r.add_argument("roots", nargs="+")
    r.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    models = VBModels(a.device)
    if a.cmd == "clip":
        res = [score_path(p, models) for p in a.paths]
        for x in res:
            print(json.dumps(x))
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1))
    else:
        cmd_runs(a, models)


if __name__ == "__main__":
    main()

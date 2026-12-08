"""Shared I/O and lazily loaded scoring models (CLIP ViT-B/32, DINOv2-base, LPIPS-alex), pinned revisions."""
import os
from pathlib import Path

import cv2
import numpy as np

FPS = 16  # default only; clip fps is read from the container
EVAL_ROOT = Path(os.environ.get("EVAL_ROOT", "/data/backups/rganapa/Sebastian/morph_runs/eval_framework"))
MORPH_RUNS = Path("/data/backups/rganapa/Sebastian/morph_runs")

CLIP_ID, CLIP_REV = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
DINO_ID, DINO_REV = "facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"


def read_clip(path, size=None):
    """mp4 -> (uint8 [N,H,W,3] RGB, meta). size=(w, h) resizes (INTER_AREA down, CUBIC up); None keeps native
    (callers pass the task's own resolution, never a hardcoded one)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or float(FPS)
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
    if size and native != (size[1], size[0]):
        interp = cv2.INTER_AREA if native[0] > size[1] else cv2.INTER_CUBIC
        frames = [cv2.resize(f, size, interpolation=interp) for f in frames]
    return np.stack(frames), {"native_hw": list(native), "fps": round(float(fps), 3), "frames": len(frames),
                              "resized": native != (size[1], size[0]) if size else False}


def read_image(path, size=None):
    im = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if size and im.shape[:2] != (size[1], size[0]):
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    return im


def write_clip(path, frames, fps=FPS):
    """Write RGB frames to an H.264 mp4 via ffmpeg (yuv420p, crf 16)."""
    import subprocess
    n, h, w, _ = frames.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r",
           str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def morph(mask, r):
    """Dilate (r > 0) or erode (r < 0) a bool mask [H,W] or [N,H,W] by |r| px (elliptical)."""
    if r == 0:
        return mask.copy()
    k = disk(abs(r))
    op = cv2.dilate if r > 0 else cv2.erode
    if mask.ndim == 3:
        return np.stack([op(m.astype(np.uint8), k).astype(bool) for m in mask])
    return op(mask.astype(np.uint8), k).astype(bool)


def square_box(mask, pad=0.12, min_side=96):
    """bool [H,W] -> square (x0, y0, x1, y1) around the mask bbox (may extend past the frame; see crop)."""
    h, w = mask.shape[-2:]
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    cx, cy = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
    side = max(min_side, (1 + 2 * pad) * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
    side = min(side, max(w, h))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    return x0, y0, x0 + int(side), y0 + int(side)


def crop(frame, box):
    """Crop with edge replication outside the frame."""
    x0, y0, x1, y1 = box
    h, w = frame.shape[:2]
    px0, py0, px1, py1 = max(0, -x0), max(0, -y0), max(0, x1 - w), max(0, y1 - h)
    if px0 or py0 or px1 or py1:
        frame = cv2.copyMakeBorder(frame, py0, py1, px0, px1, cv2.BORDER_REPLICATE)
        x0, x1, y0, y1 = x0 + px0, x1 + px0, y0 + py0, y1 + py0
    return frame[y0:y1, x0:x1]


def pick_device(pref=None):
    import torch
    if pref:
        return pref
    return "cuda" if torch.cuda.is_available() else "cpu"


class Models:
    """Lazy holder so CPU-only paths (tests, controls) never import torch models."""

    def __init__(self, device=None):
        self.device = pick_device(device)
        self._clip = self._dino = self._lp = self._lp_sp = None

    # ---- CLIP ----
    def _load_clip(self):
        if self._clip is None:
            from transformers import CLIPModel, CLIPProcessor
            self._clip = (CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REV),
                          CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REV).to(self.device).eval())
        return self._clip

    @staticmethod
    def _feat(o):
        import torch
        return o if isinstance(o, torch.Tensor) else o.pooler_output

    def clip_images(self, images, bs=32):
        """list of RGB uint8 crops -> L2-normalized [N,512] (images resized to 224x224, no center crop loss)."""
        import torch
        from torch.nn.functional import normalize
        proc, model = self._load_clip()
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), bs):
                batch = [cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in images[i:i + bs]]
                b = proc(images=batch, return_tensors="pt").to(self.device)
                out.append(normalize(self._feat(model.get_image_features(**b)).float()))
        return torch.cat(out)

    def clip_texts(self, texts):
        import torch
        from torch.nn.functional import normalize
        proc, model = self._load_clip()
        with torch.inference_mode():
            b = proc(text=list(texts), padding=True, return_tensors="pt").to(self.device)
            return normalize(self._feat(model.get_text_features(**b)).float())

    def clip_logit_scale(self):
        return float(self._load_clip()[1].logit_scale.exp().item())

    # ---- DINOv2 ----
    def dino_cls(self, images, bs=16):
        import torch
        from torch.nn.functional import normalize
        if self._dino is None:
            from transformers import AutoImageProcessor, AutoModel
            self._dino = (AutoImageProcessor.from_pretrained(DINO_ID, revision=DINO_REV),
                          AutoModel.from_pretrained(DINO_ID, revision=DINO_REV).to(self.device).eval())
        proc, model = self._dino
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), bs):
                b = proc(images=list(images[i:i + bs]), return_tensors="pt").to(self.device)
                out.append(normalize(model(**b).last_hidden_state[:, 0].float()))
        return torch.cat(out)

    # ---- LPIPS ----
    def lpips(self, a, b, bs=16):
        """Per-pair LPIPS-alex over uint8 [N,h,w,3] stacks -> np [N]."""
        import torch
        if self._lp is None:
            import lpips
            self._lp = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
        out = []
        with torch.inference_mode():
            for i in range(0, len(a), bs):
                x = torch.from_numpy(np.ascontiguousarray(a[i:i + bs])).permute(0, 3, 1, 2).to(self.device).float() / 127.5 - 1
                y = torch.from_numpy(np.ascontiguousarray(b[i:i + bs])).permute(0, 3, 1, 2).to(self.device).float() / 127.5 - 1
                out.append(self._lp(x, y).flatten().cpu().numpy())
        return np.concatenate(out)

    def lpips_spatial(self, a, b, bs=8):
        """Spatial LPIPS-alex map [N,H,W] (float32 numpy) for full-res frames."""
        import torch
        if self._lp_sp is None:
            import lpips
            self._lp_sp = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(self.device).eval()
        out = []
        with torch.inference_mode():
            for i in range(0, len(a), bs):
                x = torch.from_numpy(np.ascontiguousarray(a[i:i + bs])).permute(0, 3, 1, 2).to(self.device).float() / 127.5 - 1
                y = torch.from_numpy(np.ascontiguousarray(b[i:i + bs])).permute(0, 3, 1, 2).to(self.device).float() / 127.5 - 1
                out.append(self._lp_sp(x, y)[:, 0].cpu().numpy())
        return np.concatenate(out)

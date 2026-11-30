"""Runner segmentation.

* SAM2VideoSegmenter – SAM 2 video predictor: click/box prompts on one (or a few) frames,
  propagated through the clip with SAM 2's memory bank -> temporally consistent masks.
  Supports multiple objects, so you can prompt part-level masks (head, torso, arm_near,
  arm_far, leg_near, leg_far) for the layered warping in Stage 3.
* background_difference_masks – classical fallback when a clean plate is available
  (tripod + empty-field capture). No deep model required.
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field

# SAM 2 uses a few ops without MPS kernels; let them fall back to CPU on Apple silicon.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np

from .masks import clean_mask
from .video_io import write_frames

RUNNER = "runner"


# --------------------------------------------------------------------------- prompts
@dataclass
class Prompt:
    """A SAM 2 prompt for one object on one frame. Coordinates are in pixels of the
    frames passed to the segmenter (i.e. after any --max-side resize)."""
    obj: str = RUNNER
    frame: int = 0
    points: list = field(default_factory=list)   # [[x, y], ...]
    labels: list = field(default_factory=list)   # 1 = foreground, 0 = background
    box: list | None = None                      # [x0, y0, x1, y1]


def load_prompts(path: str) -> list[Prompt]:
    with open(path) as f:
        data = json.load(f)
    return [Prompt(**d) for d in data]


def save_prompts(path: str, prompts: list[Prompt]) -> None:
    with open(path, "w") as f:
        json.dump([asdict(p) for p in prompts], f, indent=2)


def scale_prompts(prompts: list[Prompt], s: float) -> list[Prompt]:
    out = []
    for p in prompts:
        out.append(Prompt(p.obj, p.frame, [[x * s, y * s] for x, y in p.points], list(p.labels),
                          [c * s for c in p.box] if p.box else None))
    return out


# --------------------------------------------------------------------------- SAM 2
def default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SAM2VideoSegmenter:
    """Thin wrapper around `sam2.sam2_video_predictor.SAM2VideoPredictor`.

    Either pass a Hugging Face model id (downloads automatically), or a local
    `checkpoint` + `config` (e.g. "configs/sam2.1/sam2.1_hiera_l.yaml").
    """

    def __init__(self, model_id: str = "facebook/sam2.1-hiera-large",
                 checkpoint: str | None = None, config: str | None = None,
                 device: str | None = None):
        try:
            import torch  # noqa: F401
            from sam2.build_sam import build_sam2_video_predictor
            from sam2.sam2_video_predictor import SAM2VideoPredictor
        except ImportError as e:
            raise ImportError(
                "SAM 2 is not installed. Install it with\n"
                '  pip install "git+https://github.com/facebookresearch/sam2.git" huggingface_hub\n'
                "or use --seg bgdiff / --masks-dir instead.") from e
        self.device = device or default_device()
        if checkpoint:
            if not config:
                raise ValueError("config is required with a local checkpoint")
            self.predictor = build_sam2_video_predictor(config, checkpoint, device=self.device)
        else:
            self.predictor = SAM2VideoPredictor.from_pretrained(model_id, device=self.device)

    def _autocast(self):
        import torch
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def segment(self, frames: np.ndarray, prompts: list[Prompt], exclusive_parts: bool = True,
                postprocess: bool = True, offload_to_cpu: bool = True) -> dict[str, np.ndarray]:
        """Segment and track every prompted object through the clip.

        Returns {obj_name: bool masks [T,H,W]}. Always contains "runner": if it was not
        prompted directly it is the union of all part masks.
        If `exclusive_parts`, overlapping part masks are resolved per pixel by highest
        SAM 2 logit, so each runner pixel belongs to exactly one part (needed for layering).
        """
        import torch
        if not prompts:
            raise ValueError("need at least one prompt")
        T, H, W, _ = frames.shape
        names = list(dict.fromkeys(p.obj for p in prompts))
        ids = {n: i + 1 for i, n in enumerate(names)}
        part_names = [n for n in names if n != RUNNER]
        out = {n: np.zeros((T, H, W), bool) for n in names}

        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode(), self._autocast():
            write_frames(tmp, frames, ext="jpg")  # SAM 2 loads a folder of <idx>.jpg
            state = self.predictor.init_state(video_path=tmp,
                                              offload_video_to_cpu=offload_to_cpu,
                                              offload_state_to_cpu=offload_to_cpu)
            for p in prompts:
                kw = {}
                if p.points:
                    kw["points"] = np.asarray(p.points, np.float32)
                    kw["labels"] = np.asarray(p.labels or [1] * len(p.points), np.int32)
                if p.box:
                    kw["box"] = np.asarray(p.box, np.float32)
                self.predictor.add_new_points_or_box(inference_state=state, frame_idx=p.frame,
                                                     obj_id=ids[p.obj], **kw)

            first = min(p.frame for p in prompts)
            passes = [False] + ([True] if first > 0 else [])
            for reverse in passes:
                for t, obj_ids, logits in self.predictor.propagate_in_video(
                        state, start_frame_idx=first, reverse=reverse):
                    logits = logits[:, 0].float().cpu().numpy()          # [N,H,W]
                    by_name = {names[i - 1]: logits[k] for k, i in enumerate(obj_ids)}
                    if RUNNER in by_name:
                        out[RUNNER][t] = by_name[RUNNER] > 0
                    if part_names:
                        stack = np.stack([by_name[n] for n in part_names])
                        if exclusive_parts:
                            win = stack.argmax(0)
                            pos = stack.max(0) > 0
                            for k, n in enumerate(part_names):
                                out[n][t] = pos & (win == k)
                        else:
                            for k, n in enumerate(part_names):
                                out[n][t] = stack[k] > 0
            self.predictor.reset_state(state)

        if RUNNER not in out:
            out[RUNNER] = np.any([out[n] for n in part_names], axis=0)
        if postprocess:
            out[RUNNER] = np.stack([clean_mask(m, open_px=1, close_px=2, keep_frac=0.02)
                                    for m in out[RUNNER]])
        return out


# --------------------------------------------------------------------------- classical
def background_difference_masks(frames: np.ndarray, plate: np.ndarray, thresh: float | None = None,
                                l_weight: float = 0.5, blur_px: int = 2,
                                clean_kw: dict | None = None) -> np.ndarray:
    """Foreground = pixels that differ from the clean plate.

    Distance is measured in CIELAB with the lightness channel down-weighted by `l_weight`,
    which makes soft cast shadows (mostly a luminance change) less likely to be included.
    `plate` is [H,W,3] (static) or [T,H,W,3] (per-frame, e.g. moving camera).
    If `thresh` is None it is chosen by Otsu over a sample of difference values.
    """
    T = len(frames)
    plates = plate if plate.ndim == 4 else None
    w = np.array([l_weight, 1.0, 1.0], np.float32)

    def lab(x):
        x = cv2.GaussianBlur(x, (2 * blur_px + 1,) * 2, 0) if blur_px else x
        return cv2.cvtColor(x, cv2.COLOR_RGB2LAB).astype(np.float32)

    plate_lab = None if plates is not None else lab(plate)
    dists = np.empty(frames.shape[:3], np.float32)
    for t in range(T):
        b = lab(plates[t]) if plates is not None else plate_lab
        dists[t] = np.sqrt((((lab(frames[t]) - b) * w) ** 2).sum(-1))

    if thresh is None:
        sample = dists[:: max(1, T // 20)].ravel()
        sample = np.clip(sample, 0, 255).astype(np.uint8)
        thresh, _ = cv2.threshold(sample.reshape(-1, 1), 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = max(float(thresh), 8.0)  # never threshold inside sensor noise
    kw = dict(open_px=2, close_px=4, keep_frac=0.05)
    kw.update(clean_kw or {})
    return np.stack([clean_mask(d > thresh, **kw) for d in dists])

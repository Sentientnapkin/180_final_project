"""ProPainter video inpainting wrapper (moving camera / parallax clean plates).

ProPainter (Zhou et al., ICCV 2023) propagates real background pixels along optical flow
from other frames into the masked region and hallucinates only what was never seen, so it
handles camera motion with parallax that a single homography cannot.

Setup (once):
    git clone https://github.com/sczhou/ProPainter third_party/ProPainter
    pip install -r third_party/ProPainter/requirements.txt
Pretrained weights are downloaded automatically into ProPainter/weights on first run.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from .clean_plate import CleanPlate
from .masks import dilate
from .video_io import read_frames, read_video, write_frames


def propainter_plate(frames: np.ndarray, masks: np.ndarray, propainter_dir: str,
                     dilate_px: int = 8, fp16: bool = False, subvideo_length: int = 80,
                     work_dir: str | None = None, python: str = sys.executable,
                     extra_args: list[str] | None = None) -> CleanPlate:
    """Inpaint the (dilated) runner out of every frame -> per-frame clean plates B_t."""
    script = os.path.join(propainter_dir, "inference_propainter.py")
    if not os.path.isfile(script):
        raise FileNotFoundError(f"{script} not found – clone ProPainter first (see module doc)")
    T, H, W, _ = frames.shape
    holes = dilate(masks, dilate_px)

    ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    work = ctx.name if ctx else work_dir
    try:
        vid_dir, mask_dir, out_dir = (os.path.join(work, d) for d in ("video", "masks", "out"))
        write_frames(vid_dir, frames, ext="png")
        write_frames(mask_dir, holes, ext="png")
        cmd = [python, script, "-i", vid_dir, "-m", mask_dir, "-o", out_dir,
               "--mask_dilation", "0", "--subvideo_length", str(subvideo_length),
               "--save_frames"]
        if fp16:
            cmd.append("--fp16")
        cmd += extra_args or []
        env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")
        subprocess.run(cmd, cwd=propainter_dir, check=True, env=env)

        res_dir = os.path.join(out_dir, os.path.basename(vid_dir))
        frame_dir = os.path.join(res_dir, "frames")
        if os.path.isdir(frame_dir) and os.listdir(frame_dir):
            out = read_frames(frame_dir)
        else:
            mp4s = glob.glob(os.path.join(res_dir, "inpaint_out*.mp4"))
            if not mp4s:
                raise RuntimeError(f"ProPainter produced no output in {res_dir}")
            out, _ = read_video(mp4s[0])
    finally:
        if ctx:
            ctx.cleanup()

    if len(out) != T:
        raise RuntimeError(f"ProPainter returned {len(out)} frames, expected {T}")
    if out.shape[1:3] != (H, W):  # ProPainter crops to a multiple of 8
        out = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) for f in out])
    # ProPainter only touches the hole region; keep the exact input pixels elsewhere
    out = np.where(holes[..., None], out, frames)
    # every pixel inside the hole is synthesized (propagated or hallucinated)
    return CleanPlate(out, holes, "propainter")

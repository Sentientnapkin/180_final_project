"""Video / frame-sequence I/O. All frames are uint8 RGB arrays of shape [T, H, W, 3]."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess

import cv2
import numpy as np

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _resize_max_side(frame: np.ndarray, max_side: int | None) -> np.ndarray:
    if not max_side:
        return frame
    h, w = frame.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return frame
    # keep dimensions even so H.264 / yuv420p encoding never needs padding
    nw, nh = int(round(w * s / 2)) * 2, int(round(h * s / 2)) * 2
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)


def read_video(path: str, max_frames: int | None = None, max_side: int | None = None,
               start: int = 0, step: int = 1, default_fps: float = 30.0):
    """Read a video file or a directory of images.

    Returns (frames [T,H,W,3] uint8 RGB, fps). `fps` is divided by `step`.
    """
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "*"))
                       if f.lower().endswith(IMG_EXTS))
        if not files:
            raise IOError(f"no images found in {path}")
        fps = default_fps
        source = (cv2.imread(f, cv2.IMREAD_COLOR) for f in files)
        cap = None
    else:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f"could not open video {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or default_fps

        def _gen():
            while True:
                ok, f = cap.read()
                if not ok:
                    return
                yield f
        source = _gen()

    frames = []
    try:
        for i, f in enumerate(source):
            if i < start or (i - start) % step:
                continue
            if f is None:
                raise IOError(f"failed to decode frame {i} of {path}")
            f = _resize_max_side(f, max_side)
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            if max_frames and len(frames) >= max_frames:
                break
    finally:
        if cap is not None:
            cap.release()
    if not frames:
        raise IOError(f"no frames read from {path}")
    return np.stack(frames), fps / step


def write_video(path: str, frames: np.ndarray, fps: float = 30.0) -> None:
    """Write RGB (or single-channel) frames to an .mp4. Uses ffmpeg/H.264 if available."""
    frames = np.asarray(frames)
    if frames.dtype == bool:
        frames = frames.astype(np.uint8) * 255
    if frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, axis=-1)
    frames = np.ascontiguousarray(frames[..., :3].astype(np.uint8))
    T, H, W, _ = frames.shape
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        proc.stdin.write(frames.tobytes())
        proc.stdin.close()
        if proc.wait() == 0:
            return
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


def write_frames(directory: str, frames: np.ndarray, ext: str = "png") -> None:
    """Write frames as 00000.<ext>, 00001.<ext>, ... RGB, RGBA or single-channel."""
    os.makedirs(directory, exist_ok=True)
    for t, f in enumerate(frames):
        f = np.asarray(f)
        if f.dtype == bool:
            f = f.astype(np.uint8) * 255
        if f.ndim == 3 and f.shape[2] == 3:
            f = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        elif f.ndim == 3 and f.shape[2] == 4:
            f = cv2.cvtColor(f, cv2.COLOR_RGBA2BGRA)
        params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in ("jpg", "jpeg") else []
        cv2.imwrite(os.path.join(directory, f"{t:05d}.{ext}"), f, params)


def read_frames(directory: str, grayscale: bool = False) -> np.ndarray:
    files = sorted(f for f in glob.glob(os.path.join(directory, "*"))
                   if f.lower().endswith(IMG_EXTS))
    if not files:
        raise IOError(f"no images found in {directory}")
    if grayscale:
        return np.stack([cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in files])
    return np.stack([cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                     for f in files])

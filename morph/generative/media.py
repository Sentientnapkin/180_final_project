"""Local video helpers: probing, trimming to the model's length limit, reference frames."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    fps: float
    frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frames / self.fps if self.fps else 0.0

    @property
    def aspect_ratio(self) -> str:
        """Closest aspect ratio Omni supports."""
        return "9:16" if self.height > self.width else "16:9"


def probe(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"could not open {path}")
    info = VideoInfo(path, cap.get(cv2.CAP_PROP_FPS) or 30.0,
                     int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                     int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def trim_video(src: str, dst: str, start: float = 0.0, duration: float | None = None,
               max_side: int | None = 1280, keep_audio: bool = False,
               crop_aspect: str | None = None) -> str:
    """Re-encode `src` to an H.264 mp4 window [start, start+duration] (ffmpeg).

    crop_aspect="16:9" / "9:16" center-crops to that aspect first (the generators only output
    these, so the real footage must share their framing for keyframes and joins to line up).
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required (brew install ffmpeg)")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", src]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    vf = ["pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    if crop_aspect:
        aw, ah = (int(x) for x in crop_aspect.split(":"))
        vf.insert(0, f"crop='min(iw,ih*{aw}/{ah})':'min(ih,iw*{ah}/{aw})'")
    if max_side:
        vf.insert(1 if crop_aspect else 0, f"scale='if(gt(iw,ih),min(iw,{max_side}),-2)':'if(gt(iw,ih),-2,min(ih,{max_side}))'")
    cmd += ["-vf", ",".join(vf), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]
    cmd += ["-c:a", "aac"] if keep_audio else ["-an"]
    subprocess.run(cmd + [dst], check=True)
    return dst


def read_frame_at(path: str, t: float) -> np.ndarray:
    """RGB frame nearest to time t (seconds)."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, f = cap.read()
    if not ok:  # past the end: fall back to the last frame
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 1))
        ok, f = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"could not read frame at {t:.2f}s from {path}")
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def sharpness(img: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def pick_sharp_times(path: str, n: int, candidates: list[float] | None = None,
                     window: float = 0.25, samples_per_window: int = 5) -> list[float]:
    """Choose `n` timestamps for reference frames.

    Around each candidate time (e.g. suggested by the VLM; default: evenly spaced) we
    sample a few nearby frames and keep the sharpest, avoiding motion-blurred refs.
    """
    info = probe(path)
    D = max(info.duration, 1e-3)
    if not candidates:
        candidates = list(np.linspace(0.1 * D, 0.9 * D, n))
    picked = []
    for c in candidates[:n]:
        ts = np.clip(np.linspace(c - window, c + window, samples_per_window), 0, D - 1e-3)
        best = max(ts, key=lambda t: sharpness(read_frame_at(path, float(t))))
        picked.append(round(float(best), 3))
    return picked


def extract_frames(path: str, times: list[float], out_dir: str, prefix: str,
                   max_side: int = 1024, mirror: bool = False) -> list[str]:
    """Save JPEG frames at `times` (optionally mirrored left-right); returns their paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for k, t in enumerate(times):
        f = read_frame_at(path, t)
        s = min(1.0, max_side / max(f.shape[:2]))
        if s < 1:
            f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if mirror:
            f = f[:, ::-1]
        p = os.path.join(out_dir, f"{prefix}_{k}_{t:.2f}s{'_mirrored' if mirror else ''}.jpg")
        cv2.imwrite(p, cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(p)
    return paths


def side_by_side(left: str, right: str, dst: str, height: int = 480) -> str:
    """Stack two videos horizontally (input | output) for comparison."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", left, "-i", right,
                    "-filter_complex",
                    f"[0:v]scale=-2:{height},setsar=1[a];[1:v]scale=-2:{height},setsar=1[b];"
                    "[a][b]hstack=inputs=2:shortest=1[v]",
                    "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", dst],
                   check=True)
    return dst


def max_timecode(prompt: str) -> float | None:
    """Largest end time in '[a-bs]' timecodes of a prompt, or None if there are none."""
    import re
    ends = [float(m) for m in re.findall(r"\[\s*[\d.]+\s*-\s*([\d.]+)\s*s\s*\]", prompt)]
    return max(ends) if ends else None

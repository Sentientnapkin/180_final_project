"""Clean-plate (empty background) recovery.

Three classical strategies, all returning a `CleanPlate`:
  * static_plate          – tripod shot: per-pixel temporal median over the frames in which
                            that pixel is *not* covered by the (dilated) runner mask.
  * plate_from_empty_clip – tripod shot + 2 s of empty field filmed before the run.
  * stabilized_plate      – moving camera: register frames to a common canvas with
                            background homographies, masked median there, warp back per frame.
For moving cameras with parallax use `propainter.propainter_plate` (video inpainting).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np

from .masks import dilate, feather
from .stabilization import canvas_from_homographies, estimate_homographies, match_homography, \
    _make_detector


@dataclass
class CleanPlate:
    """Background B_t for every frame.

    `plates` is [H,W,3] for a static camera (same plate for every t) or [T,H,W,3].
    `unobserved` marks pixels never seen without the runner in front of them; they were
    filled by inpainting and are less trustworthy (same static/per-frame layout).
    """
    plates: np.ndarray
    unobserved: np.ndarray
    method: str
    homographies: np.ndarray | None = None   # frame t -> canvas (stabilized only)
    panorama: np.ndarray | None = None       # canvas-space plate (stabilized only)

    @property
    def static(self) -> bool:
        return self.plates.ndim == 3

    def frame(self, t: int) -> np.ndarray:
        return self.plates if self.static else self.plates[t]

    def holes(self, t: int) -> np.ndarray:
        return self.unobserved if self.unobserved.ndim == 2 else self.unobserved[t]

    def as_video(self, T: int) -> np.ndarray:
        if self.static:
            return np.broadcast_to(self.plates, (T,) + self.plates.shape)
        return self.plates


# --------------------------------------------------------------------------- core
def _sample_indices(T: int, max_samples: int | None) -> np.ndarray:
    if not max_samples or T <= max_samples:
        return np.arange(T)
    return np.unique(np.linspace(0, T - 1, max_samples).round().astype(int))


def masked_temporal_median(frames: np.ndarray, exclude: np.ndarray | None = None,
                           max_samples: int | None = 120, chunk_rows: int = 32):
    """Per-pixel median over time, ignoring excluded samples (runner / out-of-frame).

    frames: [T,H,W,3] uint8; exclude: [T,H,W] bool (True = don't use this sample).
    Returns (median [H,W,3] uint8, unobserved [H,W] bool – excluded in every sample).
    Works row-chunk by row-chunk so memory stays ~T*chunk_rows*W*3 floats.
    """
    idx = _sample_indices(len(frames), max_samples)
    T, H, W, C = len(idx), *frames.shape[1:]
    med = np.zeros((H, W, C), np.uint8)
    unobs = np.zeros((H, W), bool)
    for r0 in range(0, H, chunk_rows):
        r1 = min(H, r0 + chunk_rows)
        x = frames[idx, r0:r1].astype(np.float32)
        if exclude is None:
            m = np.median(x, axis=0)
        else:
            ex = exclude[idx, r0:r1]
            x[ex] = np.nan
            unobs[r0:r1] = ex.all(0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
                m = np.nanmedian(x, axis=0)
            m = np.nan_to_num(m, nan=0.0)
        med[r0:r1] = np.clip(np.round(m), 0, 255).astype(np.uint8)
    return med, unobs


def fill_unobserved(img: np.ndarray, holes: np.ndarray, radius: int = 7,
                    valid: np.ndarray | None = None) -> np.ndarray:
    """Inpaint `holes` (Telea). `valid` limits the region considered real image (canvas)."""
    if not holes.any():
        return img
    h = holes.astype(np.uint8) * 255
    if valid is not None:
        # pixels outside the canvas footprint are neither data nor holes; mark them so the
        # inpainter does not bleed black borders in, then restore them afterwards
        out = cv2.inpaint(img, (h | (~valid).astype(np.uint8) * 255), radius, cv2.INPAINT_TELEA)
        out[~valid] = 0
        return out
    return cv2.inpaint(img, h, radius, cv2.INPAINT_TELEA)


# --------------------------------------------------------------------------- strategies
def static_plate(frames: np.ndarray, masks: np.ndarray | None = None, dilate_px: int = 10,
                 max_samples: int | None = 120) -> CleanPlate:
    """Tripod shot. With masks: masked median (robust even where the runner lingers).
    Without masks: plain median (fine if every pixel is uncovered > 50% of the time)."""
    exclude = dilate(masks, dilate_px) if masks is not None else None
    med, unobs = masked_temporal_median(frames, exclude, max_samples)
    if unobs.any():
        warnings.warn(f"{unobs.sum()} px never visible behind the runner; inpainting them "
                      "(film a few seconds of empty field to avoid this)")
    return CleanPlate(fill_unobserved(med, unobs), unobs, "static_median")


def plate_from_empty_clip(empty_frames: np.ndarray, target_shape=None,
                          align_to: np.ndarray | None = None,
                          align_exclude: np.ndarray | None = None) -> CleanPlate:
    """Median of an empty-field clip. If `align_to` (a frame of the running clip) is given,
    the plate is homography-aligned to it, which corrects a tripod that got bumped between
    the two recordings; `align_exclude` is that frame's (dilated) runner mask."""
    plate, _ = masked_temporal_median(empty_frames, None, max_samples=90)
    if target_shape is not None and plate.shape[:2] != tuple(target_shape[:2]):
        plate = cv2.resize(plate, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_AREA)
    unobs = np.zeros(plate.shape[:2], bool)
    if align_to is not None:
        det, norm = _make_detector(4000)
        m2 = None if align_exclude is None else (~align_exclude).astype(np.uint8) * 255
        f1 = det.detectAndCompute(cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY), None)
        f2 = det.detectAndCompute(cv2.cvtColor(align_to, cv2.COLOR_RGB2GRAY), m2)
        H, n = match_homography(f1, f2, norm)
        if H is not None and n >= 40:
            h, w = align_to.shape[:2]
            valid = cv2.warpPerspective(np.ones(plate.shape[:2], np.uint8), H, (w, h),
                                        flags=cv2.INTER_NEAREST) > 0
            plate = cv2.warpPerspective(plate, H, (w, h), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REFLECT)
            unobs = ~valid
            plate = fill_unobserved(plate, unobs)
        else:
            warnings.warn("could not align empty clip to running clip; using it unaligned")
    return CleanPlate(plate, unobs, "empty_clip")


def stabilized_plate(frames: np.ndarray, masks: np.ndarray | None, dilate_px: int = 10,
                     ref: int | None = None, max_samples: int | None = 120,
                     homographies: np.ndarray | None = None) -> CleanPlate:
    """Moving camera (pan/tilt/zoom, roughly planar scene).

    1. H_t: frame t -> reference, from background-only features.
    2. Warp a subset of frames + runner masks onto a shared canvas.
    3. Masked temporal median on the canvas => panorama of the empty scene.
    4. B_t = panorama warped back into frame t.
    """
    T, H, W, _ = frames.shape
    if homographies is None:
        homographies, inl = estimate_homographies(frames, masks, ref=ref)
    C, (ch, cw) = canvas_from_homographies(homographies, (H, W))

    excl = dilate(masks, dilate_px) if masks is not None else np.zeros((T, H, W), bool)
    idx = _sample_indices(T, max_samples)
    warped = np.zeros((len(idx), ch, cw, 3), np.uint8)
    wex = np.ones((len(idx), ch, cw), bool)
    ones = np.ones((H, W), np.uint8)
    seen_ever = np.zeros((ch, cw), bool)      # canvas pixels covered by any sampled frame
    for k, t in enumerate(idx):
        warped[k] = cv2.warpPerspective(frames[t], C[t], (cw, ch), flags=cv2.INTER_LINEAR)
        foot = cv2.warpPerspective(ones, C[t], (cw, ch), flags=cv2.INTER_NEAREST) > 0
        seen_ever |= foot
        # erode the footprint by 1px so interpolated black borders never enter the median
        valid = cv2.erode(foot.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        fg = cv2.warpPerspective(excl[t].astype(np.uint8), C[t], (cw, ch),
                                 flags=cv2.INTER_NEAREST) > 0
        wex[k] = ~valid | fg
    pano, unobs_all = masked_temporal_median(warped, wex, max_samples=None)
    holes = unobs_all & seen_ever             # inside some frame, but always behind runner
    pano = fill_unobserved(pano, holes, valid=seen_ever)
    # pixels outside every sampled frame (only possible when subsampling) -> fill too
    outside = ~seen_ever
    if outside.any():
        pano = cv2.inpaint(pano, outside.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)

    plates = np.zeros_like(frames)
    unobs = np.zeros((T, H, W), bool)
    hole_u8 = (holes | outside).astype(np.uint8)
    for t in range(T):
        Ci = np.linalg.inv(C[t])
        plates[t] = cv2.warpPerspective(pano, Ci, (W, H), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
        unobs[t] = cv2.warpPerspective(hole_u8, Ci, (W, H), flags=cv2.INTER_NEAREST) > 0
    return CleanPlate(plates, unobs, "stabilized_median", homographies=C, panorama=pano)


# --------------------------------------------------------------------------- harmonize
def match_plate_to_frames(plate: CleanPlate, frames: np.ndarray, masks: np.ndarray,
                          dilate_px: int = 10, exposure: bool = True,
                          paste_original: bool = False, feather_px: int = 6) -> CleanPlate:
    """Make B_t agree with I_t on the visible background.

    * exposure: per-frame, per-channel gain (median of I_t / B over background pixels)
      compensates clouds / auto-exposure drift that a single median plate can't capture.
    * paste_original: use the real frame pixels outside the (feathered, dilated) runner
      mask, so B_t == I_t away from the runner (only the region behind the runner is
      synthesised). Exact, but any mask error leaks runner pixels into B_t.
    """
    T = len(frames)
    excl = dilate(masks, dilate_px)
    out = np.empty_like(frames)
    for t in range(T):
        b = plate.frame(t).astype(np.float32)
        f = frames[t].astype(np.float32)
        bg = ~excl[t] & ~plate.holes(t)
        if exposure and bg.sum() > 100:
            gain = np.median(f[bg] + 1, axis=0) / np.median(b[bg] + 1, axis=0)
            b = b * np.clip(gain, 0.5, 2.0)
        if paste_original:
            a = feather(excl[t], feather_px)[..., None]
            a = np.maximum(a, excl[t][..., None].astype(np.float32))
            b = a * b + (1 - a) * f
        out[t] = np.clip(b, 0, 255).astype(np.uint8)
    unobs = plate.unobserved if plate.unobserved.ndim == 3 else \
        np.broadcast_to(plate.unobserved, (T,) + plate.unobserved.shape).copy()
    return CleanPlate(out, unobs, plate.method + "+matched", plate.homographies, plate.panorama)

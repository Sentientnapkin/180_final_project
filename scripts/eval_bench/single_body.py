"""Single-body heuristic detector. DIAGNOSTIC ONLY, never a pass/fail gate.

Grounding DINO is not cached locally (no download attempted, HF offline), so this is the fallback the spec allows:
connected components of the output foreground (|out - plate| inside R1 u R2) plus a CLIP region check.
Per frame it flags
  multi_body : >= 2 large components (each >= 25% of the largest) whose bboxes are separated horizontally or
               vertically by > 4% of the subject height (two actors side by side / ghost trail).
  rider      : the top third of the foreground bbox reads human (calibrated s_hat < 0.35) while the bottom two
               thirds read animal (s_hat > 0.65): a person on / above an animal body.
A clip is flagged when >= `min_frames` consecutive frames are flagged (single-frame noise is ignored).
"""
import cv2
import numpy as np

from .common import crop, square_box

TOP_HUMAN, BOTTOM_ANIMAL = 0.35, 0.65


def components(mask, rel=0.25):
    k, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if k <= 1:
        return []
    areas = st[1:, cv2.CC_STAT_AREA]
    big = [i + 1 for i in np.where(areas >= rel * areas.max())[0]]
    return [tuple(int(v) for v in st[i, :4]) for i in big]  # x, y, w, h


def separated(boxes, gap):
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (x0, y0, w0, h0), (x1, y1, w1, h1) = boxes[i], boxes[j]
            dx = max(x1 - (x0 + w0), x0 - (x1 + w1))
            dy = max(y1 - (y0 + h0), y0 - (y1 + h1))
            if max(dx, dy) > gap:
                return True
    return False


def longest_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def split_crops(frame, mask):
    """Top-third and bottom-two-thirds square crops of the foreground bbox (None if too small)."""
    ys, xs = np.where(mask)
    if len(xs) < 300:
        return None, None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    cut = y0 + (y1 - y0) // 3
    top = np.zeros_like(mask)
    top[y0:cut, x0:x1 + 1] = True
    bot = np.zeros_like(mask)
    bot[cut:y1 + 1, x0:x1 + 1] = True
    return crop(frame, square_box(top & mask, pad=0.1, min_side=48) or (x0, y0, x1, cut)), \
        crop(frame, square_box(bot & mask, pad=0.1, min_side=48) or (x0, cut, x1, y1))


def detect(frames, fg, height, clip_fn=None, calib=None, min_frames=3):
    """frames uint8 [N,H,W,3]; fg bool [N,H,W]; clip_fn(list_of_crops) -> raw s; calib(s) -> s_hat."""
    n = len(frames)
    multi = np.zeros(n, bool)
    rider = np.zeros(n, bool)
    gap = 0.04 * height
    tops, bots, idx = [], [], []
    for t in range(n):
        boxes = components(fg[t])
        multi[t] = len(boxes) >= 2 and separated(boxes, gap)
        if clip_fn is not None:
            a, b = split_crops(frames[t], fg[t])
            if a is not None:
                tops.append(a)
                bots.append(b)
                idx.append(t)
    top_hat = bot_hat = None
    if idx:
        st, sb = calib(clip_fn(tops)), calib(clip_fn(bots))
        rider[idx] = (st < TOP_HUMAN) & (sb > BOTTOM_ANIMAL)
        top_hat, bot_hat = np.full(n, np.nan), np.full(n, np.nan)
        top_hat[idx], bot_hat[idx] = st, sb
    res = {"multi_body_frames": np.where(multi)[0].tolist(), "rider_frames": np.where(rider)[0].tolist(),
           "multi_body_run": longest_run(multi), "rider_run": longest_run(rider)}
    res["flag_multi_body"] = res["multi_body_run"] >= min_frames
    res["flag_rider"] = res["rider_run"] >= min_frames
    res["flag"] = res["flag_multi_body"] or res["flag_rider"]
    res["note"] = "diagnostic heuristic (SAM-free CC + CLIP split), not a gate"
    if top_hat is not None:
        res["top_s_hat"] = [None if not np.isfinite(v) else round(float(v), 3) for v in top_hat]
        res["bottom_s_hat"] = [None if not np.isfinite(v) else round(float(v), 3) for v in bot_hat]
    return res

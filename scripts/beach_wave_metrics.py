#!/usr/bin/env python3
"""Wave metrics for beach-ceiling renders (full-clip animal replacement and reconstruction).

Per clip: Region-3 background MSE vs source (R3 = complement of the widest corridor, so every
variant is scored on the same untouched pixels), endpoint DINOv2-base CLS cosine vs source
(frames 0-4, 45-48), foreground-cropped CLIP margin  sim("a photo of a <animal>") - sim("a photo
of a human")  per frame and averaged over the midpoint latent chunks (frames 21-28), peak adjacent
LPIPS(alex) jump + frame, and a rough generated-foreground centroid offset vs the runner.
Clips not at 832x480 are resized (INTER_CUBIC) to 832x480 first; they are flagged.

Usage: beach_wave_metrics.py --regions regions.npz --out metrics.json label=path.mp4[:animal] ...
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_beach_bundle import TASK  # noqa: E402

W, H, N = 832, 480, 49
ENDPOINT = list(range(0, 5)) + list(range(45, 49))
MID = list(range(21, 29))


def read_clip(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    native = frames[0].shape[:2]
    if native != (H, W):
        frames = [cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC) for f in frames]
    return np.stack(frames[:N]), native


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--regions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("clips", nargs="+")
    args = p.parse_args()

    import lpips
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    dev = "cuda"
    with np.load(TASK) as z:
        source, plate = z["source"], z["clean_plate"]
        runner = z["head"] | z["torso"] | z["limbs"]
    with np.load(args.regions) as z:
        r2, wide = z["r2"], z["wide"]
    r3 = ~(wide | r2)
    boxes = []
    for f in range(N):
        ys, xs = np.where(r2[f])
        boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    runner_cx = np.array([np.where(runner[f])[1].mean() for f in range(N)])

    dino_p = AutoImageProcessor.from_pretrained("facebook/dinov2-base", revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415")
    dino = AutoModel.from_pretrained("facebook/dinov2-base", revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415").to(dev).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268").to(dev).eval()
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()

    def feat(o):
        return o if isinstance(o, torch.Tensor) else o.pooler_output

    @torch.inference_mode()
    def dino_cls(images):
        b = dino_p(images=list(images), return_tensors="pt").to(dev)
        return normalize(dino(**b).last_hidden_state[:, 0])

    @torch.inference_mode()
    def clip_img(images):
        b = clip_p(images=list(images), return_tensors="pt").to(dev)
        return normalize(feat(clip.get_image_features(**b)))

    @torch.inference_mode()
    def clip_txt(texts):
        b = clip_p(text=texts, padding=True, return_tensors="pt").to(dev)
        return normalize(feat(clip.get_text_features(**b)))

    src_end = dino_cls(source[ENDPOINT])
    results = {}
    for spec in args.clips:
        label, rest = spec.split("=", 1)
        path, _, animal = rest.partition(":")
        animal = animal or "lion"
        frames, native = read_clip(path)
        if len(frames) != N:
            results[label] = {"mp4": path, "error": f"{len(frames)} frames"}
            continue
        err = (frames.astype(np.float32) - source.astype(np.float32)) / 255
        r3_mse = float(np.mean((err ** 2).mean(-1)[r3]))
        end_cos = (dino_cls(frames[ENDPOINT]) * src_end).sum(-1).cpu().numpy()
        crops = [frames[f][y0:y1, x0:x1] for f, (x0, y0, x1, y1) in enumerate(boxes)]
        tf = clip_txt([f"a photo of a {animal}", "a photo of a human"])
        sims = torch.cat([clip_img(crops[i:i + 16]) for i in range(0, N, 16)]) @ tf.T
        margin = (sims[:, 0] - sims[:, 1]).cpu().numpy()
        small = np.stack([cv2.resize(f, (256, 148), interpolation=cv2.INTER_AREA) for f in frames])
        px = torch.from_numpy(small).permute(0, 3, 1, 2).to(dev, torch.float32) / 127.5 - 1
        with torch.inference_mode():
            jumps = lp(px[:-1], px[1:]).flatten().cpu().numpy()
        k = int(np.argmax(jumps))
        # Rough generated-foreground centroid: pixels inside R2 that differ strongly from the plate.
        dx = []
        for f in range(N):
            d = np.abs(frames[f].astype(np.int16) - plate[f].astype(np.int16)).max(-1) > 45
            d &= r2[f]
            d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
            if d.sum() > 500:
                dx.append(np.where(d)[1].mean() - runner_cx[f])
        results[label] = {
            "mp4": path,
            "animal": animal,
            "native_hw": list(native),
            "resized_for_metrics": native != (H, W),
            "r3_background_mse": round(r3_mse, 6),
            "endpoint_dino_cos_min": round(float(end_cos.min()), 4),
            "endpoint_dino_cos_mean": round(float(end_cos.mean()), 4),
            "clip_margin_mid_21_28": round(float(margin[MID].mean()), 4),
            "clip_margin_curve": [round(float(m), 4) for m in margin],
            "peak_lpips_jump": round(float(jumps[k]), 4),
            "peak_lpips_frame": k + 1,
            "mean_lpips_jump": round(float(jumps.mean()), 4),
            "fg_centroid_dx_vs_runner_px_median": round(float(np.median(dx)), 1) if dx else None,
        }
    meta = {
        "r3_definition": "complement of (R2 U wide corridor) from regions.npz; MSE vs source frames, [0,1] scale",
        "r3_pct": round(100 * float(r3.mean()), 2),
        "endpoint_frames": ENDPOINT,
        "clip_crop": "per-frame bbox of R2",
        "midpoint_frames": MID,
    }
    Path(args.out).write_text(json.dumps({"meta": meta, "clips": results}, indent=2))
    for k, v in results.items():
        print(k, {kk: v.get(kk) for kk in ("r3_background_mse", "endpoint_dino_cos_min", "clip_margin_mid_21_28",
                                          "peak_lpips_jump", "peak_lpips_frame", "fg_centroid_dx_vs_runner_px_median")})


if __name__ == "__main__":
    main()

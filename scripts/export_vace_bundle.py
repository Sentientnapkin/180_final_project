#!/usr/bin/env python3
"""Export a ready-to-run Wan2.1-VACE cloud bundle from Stages 1-5.

Packages:
- input_video.mp4     original clipped frames
- vace_mask.mp4       spatiotemporal Reactive mask M_t (dilated runner + shadow zone,
                      locked M=0 on first/last anchor frames)
- stage5_prior.mp4    Stage 3+4+5 grounded prior video (for VACE SDEdit)
- alpha_xt.npy        Stage 4 geodesic morph field [T, H, W] float16
- animal_ref.png      decontaminated animal reference image
- run_vace_cloud.py   ready-to-run CUDA script for Colab / RunPod
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.stage1 import load_masks, read_video, write_video  # noqa: E402
from morph.stage2 import load_animal_rig  # noqa: E402
from morph.stage3 import load_animal_rgba  # noqa: E402
from morph.stage3.animal_asset import edge_bleed_rgba  # noqa: E402
from morph.stage4 import compute_staggered_sequence  # noqa: E402

CLOUD_RUNNER = '''#!/usr/bin/env python3
"""Run Wan2.1-VACE on this exported bundle (requires CUDA GPU >= 16GB VRAM).

Setup on Colab / RunPod:
  pip install diffusers transformers accelerate imageio[ffmpeg]
"""
import argparse, os, torch, numpy as np, imageio.v3 as iio
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=".")
    ap.add_argument("--model", default="Wan-AI/Wan2.1-VACE-1.3B-diffusers")
    ap.add_argument("--prompt", default="A realistic male lion running down a sunlit asphalt road, natural fur motion, cast ground shadow, photorealistic video")
    ap.add_argument("--mode", choices=["bridge", "sdedit"], default="bridge")
    ap.add_argument("--strength", type=float, default=0.55, help="SDEdit noise strength")
    ap.add_argument("--out", default="vace_output.mp4")
    args = ap.parse_args()

    from diffusers import WanVACEPipeline, AutoencoderKLWan
    from diffusers.utils import export_to_video

    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16).to("cuda")

    video = [Image.fromarray(f) for f in iio.imread(os.path.join(args.bundle, "input_video.mp4"))]
    mask = [Image.fromarray(f).convert("L") for f in iio.imread(os.path.join(args.bundle, "vace_mask.mp4"))]
    ref = Image.open(os.path.join(args.bundle, "animal_ref.png")).convert("RGB")

    kw = dict(video=video, mask=mask, reference_images=[ref], prompt=args.prompt,
              height=video[0].height, width=video[0].width, num_frames=len(video),
              num_inference_steps=40, guidance_scale=7.5)
    if args.mode == "sdedit":
        prior = [Image.fromarray(f) for f in iio.imread(os.path.join(args.bundle, "stage5_prior.mp4"))]
        kw["video"] = prior

    out = pipe(**kw).frames[0]
    export_to_video(out, args.out, fps=25)
    print("Saved", args.out)

if __name__ == "__main__":
    main()
'''


def build_vace_mask(
    masks: np.ndarray,
    pad_x: int = 90,
    pad_y: int = 35,
    shadow_down_px: int = 40,
    lock_head_frames: int = 10,
    lock_tail_frames: int = 10,
    anchor_mid_frame: bool = True,
) -> np.ndarray:
    """Build [T, H, W] uint8 wide box Reactive mask (removes human silhouette bias)."""
    T, H, W = masks.shape
    out = np.zeros((T, H, W), dtype=np.uint8)
    mid = T // 2

    for t in range(T):
        if t < lock_head_frames or t >= T - lock_tail_frames:
            continue
        if anchor_mid_frame and t == mid:
            # Lock midpoint frame to our Stage 5 lion anchor so VACE must bridge to it
            continue
        ys, xs = np.where(masks[t])
        if len(ys) > 0:
            x0 = max(0, int(xs.min()) - pad_x)
            x1 = min(W, int(xs.max()) + pad_x)
            y0 = max(0, int(ys.min()) - pad_y)
            y1 = min(H, int(ys.max()) + shadow_down_px)
            out[t, y0:y1, x0:x1] = 255
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--stage5-video", required=True, help="Stage 5 preview_stage5.mp4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--max-frames", type=int, default=75)
    ap.add_argument("--lock-frames", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    frames, fps = read_video(args.video, args.max_frames, args.max_side)
    T, H, W, _ = frames.shape
    masks = load_masks(os.path.join(args.stage1, "masks", "runner"))[:T]

    alpha = np.load(os.path.join(args.stage2, "alpha.npy"))[:T]
    corr = np.load(os.path.join(args.stage2, "correspondence.npz"))
    tk = corr["blended_targets"][:T]
    with open(os.path.join(args.stage2, "meta.json")) as f:
        facing = json.load(f)["facing"]
    rig = load_animal_rig(os.path.join(args.stage2, "animal_rig.json"))
    animal_rgba = load_animal_rgba(rig.image_path, flip_horizontal=(rig.facing != facing))
    animal_clean = edge_bleed_rgba(animal_rgba, bleed_px=6, alpha_thresh=80)

    # Save animal reference on neutral white background
    a = animal_clean[..., 3:4].astype(np.float32) / 255.0
    ref_rgb = np.clip(animal_clean[..., :3] * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(args.out, "animal_ref.png"), cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR))

    prior, _ = read_video(args.stage5_video, T, None)
    write_video(os.path.join(args.out, "stage5_prior.mp4"), prior, fps)

    # Embed Stage 5 lion anchor at midpoint frame of input_video so VACE bridges to it
    bridged_in = frames.copy()
    mid = T // 2
    bridged_in[mid] = prior[mid]
    write_video(os.path.join(args.out, "input_video.mp4"), bridged_in, fps)

    vace_mask = build_vace_mask(masks, lock_head_frames=args.lock_frames, lock_tail_frames=args.lock_frames)
    write_video(os.path.join(args.out, "vace_mask.mp4"), np.repeat(vace_mask[..., None], 3, axis=-1), fps)

    alpha_xt = compute_staggered_sequence(alpha, tk, (H, W))
    np.save(os.path.join(args.out, "alpha_xt.npy"), alpha_xt.astype(np.float16))

    with open(os.path.join(args.out, "run_vace_cloud.py"), "w") as f:
        f.write(CLOUD_RUNNER)

    summary = {
        "frames": T, "width": W, "height": H, "fps": fps,
        "locked_head_tail_frames": args.lock_frames,
        "vace_mask_active_frac": float((vace_mask > 0).mean()),
        "alpha_xt_shape": list(alpha_xt.shape),
    }
    with open(os.path.join(args.out, "bundle_meta.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

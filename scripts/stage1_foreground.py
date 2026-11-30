#!/usr/bin/env python3
"""Stage 1: foreground separation & clean-plate recovery.

Examples
--------
# Tripod + SAM 2, click prompts interactively on frame 0, masked-median plate:
python scripts/stage1_foreground.py --video data/run.mp4 --out outputs/stage1 \
    --seg sam2 --pick-prompts

# Same, with part masks for layered warping (keys 1-6 switch the active part):
python scripts/stage1_foreground.py --video data/run.mp4 --out outputs/stage1 --seg sam2 \
    --pick-prompts --objects head,torso,arm_near,arm_far,leg_near,leg_far

# No deep model: empty-field clip as plate, masks by background differencing:
python scripts/stage1_foreground.py --video data/run.mp4 --empty-clip data/empty.mp4 \
    --out outputs/stage1 --seg bgdiff

# Hand-held camera: homography-stabilized plate, or ProPainter for parallax:
python scripts/stage1_foreground.py --video data/run.mp4 --out outputs/stage1 --seg sam2 \
    --prompts outputs/stage1/prompts.json --plate propainter --propainter-dir third_party/ProPainter

Outputs (in --out)
------------------
masks/runner/00000.png ...   M_t (and masks/<part>/ for every prompted part)
plate/00000.png ...          B_t clean plates (plate.png too if the camera is static)
plate_holes/00000.png ...    pixels of B_t that were never observed (inpainted)
foreground/00000.png ...     RGBA cut-out of the runner
preview_masks.mp4, preview_plate.mp4, preview_side_by_side.mp4
prompts.json, meta.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.stage1 import (Prompt, SAM2VideoSegmenter, background_difference_masks,  # noqa: E402
                          estimate_homographies, foreground_rgba, is_static_camera, load_masks,
                          load_prompts, match_plate_to_frames, overlay, plate_from_empty_clip,
                          propainter_plate, read_video, save_masks, save_prompts,
                          stabilized_plate, static_plate, write_frames, write_video)
from morph.stage1.masks import dilate  # noqa: E402

PART_COLORS = [(255, 60, 60), (60, 200, 60), (60, 120, 255), (255, 200, 0), (200, 60, 255),
               (0, 220, 220), (255, 120, 0), (150, 150, 150), (255, 255, 255)]


# --------------------------------------------------------------------------- prompt picker
def pick_prompts(frame: np.ndarray, frame_idx: int, objects: list[str]) -> list[Prompt]:
    """OpenCV click UI.
    left click = positive point, right click = negative point,
    b = toggle box mode (two left clicks = corners), 1-9 = switch object,
    u = undo, enter/space/q = done, esc = abort."""
    state = {"obj": 0, "box_mode": False, "box_start": None}
    prompts = {o: Prompt(obj=o, frame=frame_idx) for o in objects}
    history = []
    disp_scale = min(1.0, 1280 / max(frame.shape[:2]))
    win = "SAM 2 prompts"

    def redraw():
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR).copy()
        for k, o in enumerate(objects):
            c = PART_COLORS[k % len(PART_COLORS)][::-1]
            p = prompts[o]
            for (x, y), l in zip(p.points, p.labels):
                cv2.circle(img, (int(x), int(y)), 6, c, -1 if l else 2)
                if not l:
                    cv2.line(img, (int(x) - 5, int(y)), (int(x) + 5, int(y)), c, 2)
            if p.box:
                x0, y0, x1, y1 = map(int, p.box)
                cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
        o = objects[state["obj"]]
        txt = f"[{state['obj'] + 1}] {o}  {'BOX' if state['box_mode'] else 'POINTS'}  " \
              f"(L=+ R=- b=box u=undo 1-9=obj enter=done)"
        cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if disp_scale < 1:
            img = cv2.resize(img, None, fx=disp_scale, fy=disp_scale)
        cv2.imshow(win, img)

    def on_mouse(ev, x, y, flags, _):
        x, y = x / disp_scale, y / disp_scale
        p = prompts[objects[state["obj"]]]
        if state["box_mode"] and ev == cv2.EVENT_LBUTTONDOWN:
            if state["box_start"] is None:
                state["box_start"] = (x, y)
            else:
                (x0, y0) = state["box_start"]
                history.append((p.obj, "box", p.box))
                p.box = [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]
                state["box_start"] = None
            redraw()
        elif not state["box_mode"] and ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            p.points.append([x, y])
            p.labels.append(1 if ev == cv2.EVENT_LBUTTONDOWN else 0)
            history.append((p.obj, "pt", None))
            redraw()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10, 32, ord("q")):
            break
        if k == 27:
            cv2.destroyAllWindows()
            raise SystemExit("aborted")
        if k == ord("b"):
            state["box_mode"] = not state["box_mode"]
            state["box_start"] = None
        elif k == ord("u") and history:
            o, kind, prev = history.pop()
            if kind == "pt":
                prompts[o].points.pop()
                prompts[o].labels.pop()
            else:
                prompts[o].box = prev
        elif ord("1") <= k <= ord("9") and k - ord("1") < len(objects):
            state["obj"] = k - ord("1")
        redraw()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    out = [p for p in prompts.values() if p.points or p.box]
    if not out:
        raise SystemExit("no prompts given")
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video file or folder of frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=960, help="resize so max(H,W) <= this (0 = off)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--step", type=int, default=1, help="temporal subsampling")

    g = ap.add_argument_group("segmentation")
    g.add_argument("--seg", choices=["sam2", "bgdiff", "masks-dir"], default="sam2")
    g.add_argument("--prompts", help="prompts.json (from a previous --pick-prompts run)")
    g.add_argument("--pick-prompts", action="store_true", help="click prompts in a window")
    g.add_argument("--prompt-frame", type=int, default=0)
    g.add_argument("--objects", default="runner",
                   help="comma-separated objects to prompt, e.g. runner or head,torso,arm_near,...")
    g.add_argument("--sam2-model", default="facebook/sam2.1-hiera-large",
                   help="HF id: facebook/sam2.1-hiera-{tiny,small,base-plus,large}")
    g.add_argument("--sam2-checkpoint")
    g.add_argument("--sam2-config")
    g.add_argument("--device")
    g.add_argument("--masks-dir", help="precomputed runner masks (with --seg masks-dir)")
    g.add_argument("--bgdiff-thresh", type=float, default=None)

    g = ap.add_argument_group("clean plate")
    g.add_argument("--plate", choices=["auto", "median", "empty", "stabilized", "propainter"],
                   default="auto")
    g.add_argument("--empty-clip", help="video of the empty scene (same camera position)")
    g.add_argument("--align-empty", action="store_true",
                   help="homography-align the empty clip to the run (tripod bumped)")
    g.add_argument("--dilate", type=int, default=10, help="mask dilation (px) before plate fitting")
    g.add_argument("--max-samples", type=int, default=120, help="frames used for the median")
    g.add_argument("--match-exposure", action="store_true",
                   help="per-frame gain-match B_t to I_t (lighting drift)")
    g.add_argument("--paste-original", action="store_true",
                   help="use real pixels outside the dilated mask in B_t")
    g.add_argument("--propainter-dir", default="third_party/ProPainter")
    g.add_argument("--fp16", action="store_true")
    g.add_argument("--no-previews", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    frames, fps = read_video(args.video, args.max_frames, args.max_side or None, args.start, args.step)
    T, H, W, _ = frames.shape
    print(f"[stage1] {T} frames {W}x{H} @ {fps:.2f} fps")

    empty = None
    if args.empty_clip:
        empty, _ = read_video(args.empty_clip, None, args.max_side or None)

    # ---- 1. segmentation -------------------------------------------------------------
    parts: dict[str, np.ndarray] = {}
    plate = None
    if args.seg == "sam2":
        if args.pick_prompts:
            prompts = pick_prompts(frames[args.prompt_frame], args.prompt_frame,
                                   [o.strip() for o in args.objects.split(",") if o.strip()])
        elif args.prompts:
            prompts = load_prompts(args.prompts)
        else:
            ap.error("--seg sam2 needs --prompts or --pick-prompts")
        save_prompts(os.path.join(args.out, "prompts.json"), prompts)
        seg = SAM2VideoSegmenter(args.sam2_model, args.sam2_checkpoint, args.sam2_config, args.device)
        print(f"[stage1] SAM 2 on {seg.device}, objects: {sorted({p.obj for p in prompts})}")
        parts = seg.segment(frames, prompts)
        masks = parts.pop("runner")
    elif args.seg == "masks-dir":
        masks = load_masks(args.masks_dir)[args.start::args.step][:T]
        if masks.shape[1:] != (H, W):
            masks = np.stack([cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                              for m in masks]).astype(bool)
    else:  # bgdiff: need a plate first (empty clip, or plain median bootstrap)
        if empty is not None:
            plate = plate_from_empty_clip(empty, (H, W), frames[0] if args.align_empty else None)
        else:
            print("[stage1] bgdiff without --empty-clip: bootstrapping with an unmasked median")
            plate = static_plate(frames, None, max_samples=args.max_samples)
        masks = background_difference_masks(frames, plate.plates, args.bgdiff_thresh)
        plate = None if args.plate not in ("auto", "empty") else plate
    print(f"[stage1] masks done ({time.time() - t0:.1f}s), mean coverage {masks.mean() * 100:.1f}%")

    # ---- 2. clean plate --------------------------------------------------------------
    method = args.plate
    Hs = None
    if method == "auto":
        if empty is not None:
            method = "empty"
        else:
            Hs, _ = estimate_homographies(frames, masks)
            method = "median" if is_static_camera(Hs, (H, W)) else "stabilized"
        print(f"[stage1] plate method: auto -> {method}")
    if plate is None or method != "empty":
        if method == "median":
            plate = static_plate(frames, masks, args.dilate, args.max_samples)
        elif method == "empty":
            if empty is None:
                ap.error("--plate empty needs --empty-clip")
            ex = dilate(masks[0], args.dilate) if args.align_empty else None
            plate = plate_from_empty_clip(empty, (H, W), frames[0] if args.align_empty else None, ex)
        elif method == "stabilized":
            plate = stabilized_plate(frames, masks, args.dilate, max_samples=args.max_samples,
                                     homographies=Hs)
        elif method == "propainter":
            plate = propainter_plate(frames, masks, args.propainter_dir, args.dilate, args.fp16)
    if args.match_exposure or args.paste_original:
        plate = match_plate_to_frames(plate, frames, masks, args.dilate,
                                      args.match_exposure, args.paste_original)
    print(f"[stage1] plate done ({time.time() - t0:.1f}s): {plate.method}")

    # ---- 3. save ---------------------------------------------------------------------
    save_masks(os.path.join(args.out, "masks", "runner"), masks)
    for name, m in parts.items():
        save_masks(os.path.join(args.out, "masks", name), m)
    B = plate.as_video(T)
    write_frames(os.path.join(args.out, "plate"), B)
    holes = plate.unobserved if plate.unobserved.ndim == 3 else \
        np.broadcast_to(plate.unobserved, (T, H, W))
    save_masks(os.path.join(args.out, "plate_holes"), holes)
    if plate.static:
        cv2.imwrite(os.path.join(args.out, "plate.png"), cv2.cvtColor(plate.plates, cv2.COLOR_RGB2BGR))
    if plate.panorama is not None:
        cv2.imwrite(os.path.join(args.out, "panorama.png"), cv2.cvtColor(plate.panorama, cv2.COLOR_RGB2BGR))
        np.save(os.path.join(args.out, "homographies.npy"), plate.homographies)
    write_frames(os.path.join(args.out, "foreground"), foreground_rgba(frames, masks))

    if not args.no_previews:
        prev = []
        for t in range(T):
            f = overlay(frames[t], masks[t])
            for k, (name, m) in enumerate(parts.items()):
                f = overlay(f, m[t], PART_COLORS[(k + 1) % len(PART_COLORS)], 0.35)
            prev.append(f)
        prev = np.stack(prev)
        write_video(os.path.join(args.out, "preview_masks.mp4"), prev, fps)
        write_video(os.path.join(args.out, "preview_plate.mp4"), B, fps)
        write_video(os.path.join(args.out, "preview_side_by_side.mp4"),
                    np.concatenate([prev, B], axis=2), fps)

    err_bg = []
    for t in range(0, T, max(1, T // 30)):
        bg = ~dilate(masks[t], args.dilate) & ~plate.holes(t)
        if bg.any():
            err_bg.append(np.abs(frames[t].astype(np.float32) - plate.frame(t))[bg].mean())
    meta = dict(video=os.path.abspath(args.video), frames=T, width=W, height=H, fps=fps,
                start=args.start, step=args.step, seg=args.seg, parts=list(parts),
                plate_method=plate.method, dilate_px=args.dilate,
                mask_coverage=float(masks.mean()), plate_unobserved_frac=float(holes.mean()),
                background_residual_mae=float(np.mean(err_bg)) if err_bg else None,
                seconds=round(time.time() - t0, 1))
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Wave 3.5 Step 1.5 (cascade P2): beach keyframes k0..k5 with Qwen-Image-Edit (diffusers 0.41).

k0 / k5 are the real source frames. k1..k4 are masked edits (QwenImageEditInpaintPipeline) of the
*clean plate* at that frame (runner removed, so no second actor can survive), with a subject-sized
mask so the creature keeps the runner's position and a plausible scale (plain QwenImageEditPipeline
re-rendered the whole beach; an R2-sized mask produced an oversized lion with a clipped head):
  k2/k3 mask = hull(placed lion footprint) dilated 14 px + a 28 px ground band (shadow / spray)
  k1/k4 mask = rounded box at --mix (default 0.5) between the runner box and the lion-footprint box, + band
  k1  50 % forward drop onto forelimbs (one body, backlit)
  k2  full galloping backlit lion          k3  same, second phase
  k4  50 % return, rearing upright
Region-3 source pixels are composited back onto every candidate with an 18 px feather outside
Region 2 (R2 itself keeps the edit).

  gen:    --seeds 0,1,2 --strengths 1.0 -> <out>/candidates/k{i}_s{seed}_st{strength}.png (+ _raw)
          and <out>/candidates_k{i}.jpg
  select: --pick 1:s0_st1.0,2:s1_st1.0,... -> <out>/k0..k5.png + <out>/keyframes_sheet.jpg + keyframes.json
Timings: 49f k=(0,13,21,28,37,48); 81f k=(0,21,37,44,61,80).
--scene road (49f only): replacement-dev-gait task + wave3_5/road_aligned/regions_road.npz (lion footprint
from the facing-matched, left-walking lion anchor); runner in a black t-shirt moving LEFT on a sunny asphalt road.
--mirror: edit the horizontally mirrored plate + mask with "to the right" prompts and mirror the result back
(Qwen-Image-Edit ignores "to the left" and draws right-facing lions/runners); the road set uses it for a left-facing subject.
--base source: use the source frame (runner visible) instead of the clean plate as the edit image. Qwen-Image-Edit
also reads the edit image as its visual reference, so the creature inherits the runner's facing and pose; the
mask still covers the whole runner (R1) and the result is blended onto the clean plate as before.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BASE = Path("/data/backups/rganapa/Sebastian/morph_runs")
SETS = {
    49: dict(task=BASE / "inputs_mirror/repo/data/study/replacement-beach-panther/task.npz",
             regions=BASE / "visual_experiments/beach_ceiling/regions.npz", idx=(0, 13, 21, 28, 37, 48)),
    81: dict(task=BASE / "visual_experiments/track_a/wave3_5/beach81/task81.npz",
             regions=BASE / "visual_experiments/track_a/wave3_5/beach81/regions81.npz", idx=(0, 21, 37, 44, 61, 80)),
}
ROAD = dict(task=BASE / "inputs_mirror/repo/data/study/replacement-dev-gait/task.npz",
            regions=BASE / "visual_experiments/track_a/wave3_5/road_aligned/regions_road.npz", idx=(0, 13, 21, 28, 37, 48))
MODEL = "models--Qwen--Qwen-Image-Edit"
KEEP = ("Keep the camera, framing, horizon, beach, sea, sky and clouds unchanged. "
        "Strongly backlit by the low coastal sun behind the subject: bright golden rim light along the "
        "outline, shaded side facing the camera, soft contact shadow on the wet sand. Photorealistic photo.")
LION = ("Inside the masked area add exactly one photorealistic adult male lion with a tan coat and a dark "
        "mane, filling the masked area, running to the right in a full dynamic gallop with an "
        "extended stride, all four legs visible, paws striking the wet sand and kicking up sand spray, "
        "golden rim light along the mane and spine. No person anywhere. ")
PROMPTS = {
    1: ("Inside the masked area add exactly one creature caught halfway through transforming from a running man "
        "in a dark blue hoodie and black shorts into a lion: his torso pitched far forward and low toward the sand, arms reaching down and "
        "turning into muscular lion forelimbs with large paws about to touch the sand, shoulders broadening "
        "into a growing golden mane, tawny fur spreading over his back and arms, hind legs still human and "
        "mid-stride, moving to the right. One head, one torso, a single body only. "),
    2: LION,
    3: LION,
    4: ("Inside the masked area add exactly one creature caught halfway through transforming from a lion back "
        "into a running man in a dark blue hoodie and black shorts, rearing up from all fours: torso rising steeply upright, lion forelimbs lifting "
        "off the sand and turning into human arms, the golden mane shrinking toward his shoulders, tawny fur "
        "fading from his back, hind legs pushing off the sand, moving to the right. One head, one torso, a "
        "single body only. "),
}
# k4 alternative (--k4-style halfface): return keyframe whose head is already half human, with sneakers, so the
# return does not have to shrink a full lion head + mane in ~6 frames (read as long red hair around f38-40).
K4_HALFFACE = ("Inside the masked area add exactly one creature caught halfway through transforming from a lion back "
               "into a running man in a dark blue hoodie and black shorts, upright running stride, side view, facing and "
               "moving to the right. The whole head is visible: a half-human, half-lion face in profile, a human face "
               "with a lion's broad muzzle and nose, tawny fur over the cheeks and brow, and a short close-cropped tawny "
               "ruff at the neck; the hood is down; no long mane and no long hair. His hands are still thick and furred. "
               "Human legs in black running sneakers mid-stride on the wet sand. One head, one torso, a single body only. ")
K4_HALFFACE_TOP_PAD = 40  # the mix-box top sits below the runner's head at f37; pad so the head is generated
NEGATIVE = ("two bodies, second person, man riding a lion, rider, person next to an animal, duplicate subject, "
            "extra limbs, extra heads, cartoon, painting, deformed anatomy, changed background, cropped, blurry")


ROAD_KEEP = ("Keep the camera, framing, asphalt road, road markings, rocky hillside, shrubs and trees unchanged. "
             "Bright midday sunlight from above, crisp contact shadow on the asphalt. Photorealistic photo.")
ROAD_LION = ("Inside the masked area add exactly one photorealistic adult male lion with a tan coat and a dark "
             "mane, filling the masked area, side view, head on the {DIR}, walking and running to the {dir} in a natural "
             "four-legged stride, all four legs visible, paws on the asphalt. No person anywhere. ")
ROAD_PROMPTS = {
    1: ("Inside the masked area add exactly one creature caught halfway through transforming from a running man "
        "in a black t-shirt and black shorts into a lion, side view, facing and moving to the {DIR}: a lion head with "
        "a growing golden mane on his shoulders, tawny fur spreading over his arms and back, hands thickening into "
        "large lion paws, torso leaning forward into a low run, legs still human and mid-stride. The whole lion head "
        "is visible. One head, one torso, a single body only. "),
    2: ROAD_LION,
    3: ROAD_LION,
    4: ("Inside the masked area add exactly one creature caught halfway through transforming from a lion back "
        "into a running man in a black t-shirt and black shorts, side view, facing and moving to the {DIR}, rising "
        "from all fours: a lion head with a full golden mane on his shoulders, tawny fur still covering his arms, "
        "large lion forepaws instead of hands lifting off the asphalt, torso lifting upright, hind legs pushing off "
        "the road. The whole lion head is visible. One head, one torso, a single body only. "),
}
FB_ROOT = BASE / "visual_experiments/frontier_r2/football/assets"
FOOTBALL = dict(task=FB_ROOT / "task.npz", regions=FB_ROOT / "regions_kf.npz", idx=(0, 10, 20, 28, 36, 48))
FB_KEEP = ("Keep the camera, framing, football field turf, yard lines, sideline, crowd and any other player unchanged. "
           "Bright afternoon sunlight from above, crisp contact shadow on the grass. Photorealistic broadcast sports photo.")
FB_HUSKY = ("Inside the masked area add exactly one photorealistic Siberian husky dog with a grey and white coat and "
            "pointed ears, side view, head on the {DIR}, sprinting to the {dir} across the green football field in a "
            "full four-legged gallop, all four legs visible, paws on the grass. No person anywhere. ")
FB_PROMPTS = {  # football: animal -> player only (k0 husky ... k4 half-face player; k5 = real frame)
    0: FB_HUSKY,
    1: FB_HUSKY,
    2: ("Inside the masked area add exactly one creature caught early in transforming from a Siberian husky into a "
        "football player, side view, facing and moving to the {DIR}: a husky head and grey and white fur, the body "
        "rising from all fours onto two legs, a purple jersey and gold football pants starting to form over the fur. "
        "One head, one torso, a single body only. "),
    3: ("Inside the masked area add exactly one creature halfway between a Siberian husky and a football player, "
        "side view, running upright to the {DIR}: a husky head with pointed ears, grey and white fur on the arms and "
        "neck, wearing a purple number 1 jersey and gold football pants, legs mid-stride. One head, one torso, a "
        "single body only. "),
    4: ("Inside the masked area add exactly one football player almost fully transformed back from a husky, side "
        "view, running to the {DIR}: purple number 1 jersey, gold pants and a gold helmet, grey husky fur still on "
        "the neck, wrists and hands, a short furry ruff under the helmet, black cleats mid-stride on the grass. The "
        "whole head is visible. One head, one torso, a single body only. "),
}
FB_MIX = {0: 1.0, 1: 1.0, 2: 0.65, 3: 0.35, 4: 0.0}  # mask box: 1 = husky footprint, 0 = carrier box
ROAD_K4_HALFFACE = ("Inside the masked area add exactly one creature caught halfway through transforming from a lion back "
                    "into a running man in a black t-shirt and black shorts, upright running stride, side view, facing and "
                    "moving to the {DIR}. The whole head is visible: a half-human, half-lion face in profile, a human face "
                    "with a lion's broad muzzle and nose, tawny fur over the cheeks and brow, and a short close-cropped "
                    "tawny ruff at the neck; no long mane and no long hair. His hands are still thick and furred. Human "
                    "legs in running shoes mid-stride on the asphalt. One head, one torso, a single body only. ")
SCENE = {"beach": (PROMPTS, KEEP), "road": (ROAD_PROMPTS, ROAD_KEEP), "football": (FB_PROMPTS, FB_KEEP)}


def load(timing, scene="beach"):
    s = {"road": ROAD, "football": FOOTBALL}.get(scene) or SETS[timing]
    with np.load(s["task"], allow_pickle=False) as t:
        src, plate = t["source"], t["clean_plate"]
    with np.load(s["regions"], allow_pickle=False) as r:
        r1, r2, lion = r["r1"].astype(bool), r["r2"].astype(bool), r["animal_alpha"] > 0.5
    return src, plate, r1, r2, lion, s["idx"]


def bbox(m):
    ys, xs = np.where(m)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)


def subject_mask(k, r1, lion, r2, mix=0.5, top_pad=0):
    """Generate mask for key k at one frame (bool HxW), always inside R2."""
    h, w = r1.shape
    kern = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))  # noqa: E731
    if k in (2, 3):
        pts = cv2.findNonZero(lion.astype(np.uint8))
        m = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
        m = cv2.dilate(m, kern(14))
        box = bbox(lion)
    else:
        box = (1 - mix) * bbox(r1) + mix * bbox(lion)
        box[3] = max(bbox(r1)[3], bbox(lion)[3])  # stay on the ground line
        if top_pad > 0:
            box[1] = max(0, min(box[1], bbox(r1)[1]) - top_pad)  # room above the runner's head (no clipped heads)
        x0, y0, x1, y1 = box.astype(int)
        m = np.zeros((h, w), np.uint8)
        rad = int(0.18 * (y1 - y0))
        cv2.rectangle(m, (x0 + rad, y0), (x1 - rad, y1), 1, -1)
        cv2.rectangle(m, (x0, y0 + rad), (x1, y1), 1, -1)
        for cx, cy in ((x0 + rad, y0 + rad), (x1 - rad, y0 + rad)):
            cv2.circle(m, (cx, cy), rad, 1, -1)
        m = cv2.dilate(m, kern(14))
    x0, _, x1, y1 = box.astype(int)
    m[max(0, y1 - 12):min(h, y1 + 28), max(0, x0 - 20):min(w, x1 + 20)] = 1
    return (m.astype(bool) & r2) | (r1 & ~r2)  # never leave runner pixels outside the mask


def composite(edit, source, r2, feather=18):
    """Put Region-3 source pixels back with an 18 px feather outside R2 (R2 keeps the edit)."""
    out = edit.astype(np.float32)
    s = source.astype(np.float32)
    dist = cv2.distanceTransform((~r2).astype(np.uint8), cv2.DIST_L2, 5)  # 0 inside R2
    w = np.clip(dist / feather, 0, 1)[..., None]
    res = np.clip(np.rint(out * (1 - w) + s * w), 0, 255).astype(np.uint8)
    far = dist >= feather
    assert np.array_equal(res[far], source[far])
    return res


def pipeline():
    import torch
    from diffusers import QwenImageEditInpaintPipeline
    snaps = Path(os.environ["HF_HOME"]) / "hub" / MODEL / "snapshots"
    path = sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime)[-1]
    pipe = QwenImageEditInpaintPipeline.from_pretrained(str(path), torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe, path.name


def run_edit(pipe, image, mask, prompt, seed, steps, strength):
    import torch
    original = torch.Tensor.prod

    def shape_prod(tensor, *a, **k):  # Qwen grid metadata hits a broken CUDA JIT kernel on this host.
        if tensor.is_cuda and tensor.dtype == torch.int64 and tensor.numel() <= 64:
            return original(tensor.cpu(), *a, **k).to(tensor.device)
        return original(tensor, *a, **k)
    torch.Tensor.prod = shape_prod
    try:
        img = pipe(image=image, mask_image=mask, strength=strength, prompt=prompt, negative_prompt=NEGATIVE, true_cfg_scale=4.0,
                   num_inference_steps=steps, generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    finally:
        torch.Tensor.prod = original
    return np.asarray(img.convert("RGB").resize((832, 480), Image.Resampling.LANCZOS))


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    return img


def cmd_gen(args):
    src, plate, r1, r2, lion, idx = load(args.timing, args.scene)
    prompts, keep = SCENE[args.scene]
    out = args.out / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    pipe, snap = pipeline()
    seeds = [int(s) for s in args.seeds.split(",")]
    keys = [int(k) for k in args.keys.split(",")]
    strengths = [float(x) for x in args.strengths.split(",")]
    for k in keys:
        f = idx[k]
        halfface = {"beach": K4_HALFFACE, "road": ROAD_K4_HALFFACE}.get(args.scene)
        prompt_k = halfface if (k == 4 and args.k4_style == "halfface" and halfface) else prompts[k]
        top_pad = args.top_pad or (K4_HALFFACE_TOP_PAD if prompt_k is halfface else 0)
        if args.scene == "football":  # rounded box between the husky footprint and the carrier, never hull
            m = subject_mask(1, r1[f], lion[f], r2[f], FB_MIX[k], top_pad)
        else:
            m = subject_mask(k, r1[f], lion[f], r2[f], args.mix, top_pad)
        show = src[f].copy()
        show[m & ~cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = (0, 255, 0)
        tiles = [label(show, f"source f{f} + mask")]
        mask = Image.fromarray(np.where(m, 255, 0).astype(np.uint8))
        soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[..., None]
        for seed in seeds:
            for st in strengths:
                text = (prompt_k + keep).replace("{DIR}", "RIGHT" if args.mirror else "LEFT") \
                    .replace("{dir}", "right" if args.mirror else "left")
                base = src[f] if args.base == "source" else plate[f]
                if args.mirror:
                    raw = run_edit(pipe, Image.fromarray(np.ascontiguousarray(base[:, ::-1])),
                                   Image.fromarray(np.ascontiguousarray(np.asarray(mask)[:, ::-1])), text, seed,
                                   args.steps, st)[:, ::-1]
                else:
                    raw = run_edit(pipe, Image.fromarray(base), mask, text, seed, args.steps, st)
                blend = np.rint(raw * soft + plate[f] * (1 - soft)).astype(np.uint8)
                comp = composite(blend, src[f], r2[f])
                tag = f"s{seed}_st{st}{args.tag}"
                Image.fromarray(raw).save(out / f"k{k}_{tag}_raw.png")
                Image.fromarray(comp).save(out / f"k{k}_{tag}.png")
                tiles.append(label(comp, f"k{k} f{f} {tag}"))
                print(json.dumps({"k": k, "frame": f, "seed": seed, "strength": st, "snapshot": snap}), flush=True)
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)], 0)
        cv2.imwrite(str(args.out / f"candidates_k{k}{args.tag}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])


def cmd_select(args):
    src, _, _, _, _, idx = load(args.timing, args.scene)
    pick = {int(p.split(":")[0]): p.split(":")[1] for p in args.pick.split(",")}
    out = args.out
    if 0 not in pick:  # football (animal -> player) picks a generated k0
        Image.fromarray(src[idx[0]]).save(out / "k0.png")
    Image.fromarray(src[idx[5]]).save(out / "k5.png")
    for k, tag in pick.items():
        shutil.copy(out / "candidates" / f"k{k}_{tag}.png", out / f"k{k}.png")
    tiles = [label(np.asarray(Image.open(out / f"k{i}.png").convert("RGB")), f"k{i}  f{idx[i]}") for i in range(6)]
    sheet = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
    cv2.imwrite(str(out / "keyframes_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    meta = {"timing": args.timing, "frames": list(idx), "picked": pick, "scene": args.scene, "editor": "Qwen/Qwen-Image-Edit (QwenImageEditInpaintPipeline, mask = R2)",
            "r3_composite": "source R3 with 18 px feather outside R2",
            "paths": {f"k{i}": str(out / f"k{i}.png") for i in range(6)}}
    (out / "keyframes.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "select"):
        p = sub.add_parser(name)
        p.add_argument("--timing", type=int, choices=(49, 81), required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--scene", choices=("beach", "road", "football"), default="beach",
                       help="road / football: 49f only (football = animal -> player, keys 0-4 generated)")
    sub.choices["gen"].add_argument("--seeds", default="0,1,2")
    sub.choices["gen"].add_argument("--keys", default="2,3,1,4")
    sub.choices["gen"].add_argument("--steps", type=int, default=40)
    sub.choices["gen"].add_argument("--strengths", default="1.0")
    sub.choices["gen"].add_argument("--mix", type=float, default=0.5,
                                    help="k1/k4 box: 0 = runner box, 1 = lion-footprint box")
    sub.choices["gen"].add_argument("--top-pad", type=int, default=0,
                                    help="k1/k4: raise the mask top to >= runner top + this many px (0 = original box)")
    sub.choices["gen"].add_argument("--base", choices=("plate", "source"), default="plate",
                                    help="edit image: clean plate (default) or the source frame (keeps runner facing)")
    sub.choices["gen"].add_argument("--mirror", action="store_true",
                                    help="edit the mirrored plate/mask and mirror back (left-facing subjects)")
    sub.choices["gen"].add_argument("--k4-style", choices=("return", "halfface"), default="return",
                                    help="halfface: k4 with a half-human face, short ruff and sneakers (K4_HALFFACE)")
    sub.choices["gen"].add_argument("--tag", default="", help="suffix for candidate names / sheets")
    sub.choices["select"].add_argument("--pick", required=True)
    args = ap.parse_args()
    if args.scene == "road" and args.timing != 49:
        ap.error("--scene road supports --timing 49 only")
    args.out.mkdir(parents=True, exist_ok=True)
    (cmd_gen if args.cmd == "gen" else cmd_select)(args)


if __name__ == "__main__":
    main()

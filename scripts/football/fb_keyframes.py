#!/usr/bin/env python3
"""Football Qwen-Image-Edit keyframes (animal -> player): k0/k1 mascot, k2/k3 hybrids, k4 near-player, k5 = real frame.

Reuses build_keyframes_qwen.py (subject_mask, composite, pipeline, run_edit; not modified) with per-shot prompts from
fb_shots.py and the shot's own assets (renders/<shot>/assets: task.npz + regions.npz with the mascot footprint).
Masks: rounded box between the mascot footprint (k0/k1) and the carrier box (k4), as the frontier's football scene.

  gen:    fb_keyframes.py gen --shot uw_hl1 --keys 0,1,2,3,4 --seeds 0,1 --bases plate,source
  select: fb_keyframes.py select --shot uw_hl1 --pick 0:plate_s0,1:plate_s1,...   -> keyframes/k0..k5.png + sheet
Needs HF_HOME pointing at the Qwen-Image-Edit cache (.cache/hf_new).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import build_keyframes_qwen as bkq  # noqa: E402
from fb_shots import KEEP, RENDERS, SHOTS, key_prompt  # noqa: E402

MIX = {0: 1.0, 1: 1.0, 2: 0.65, 3: 0.35, 4: 0.0}  # 1 = mascot footprint box, 0 = carrier box
TOP_PAD = {0: 0, 1: 0, 2: 20, 3: 30, 4: 30}
MIX_RT = {1: 0.5, 2: 1.0, 3: 1.0, 4: 0.2}  # round trip: k0/k5 are real frames, k2/k3 the animal
TOP_PAD_RT = {1: 20, 2: 0, 3: 0, 4: 40}


LIGHTNING = ("/data/backups/rganapa/Sebastian/.cache/hf_new/hub/models--lightx2v--Qwen-Image-Lightning/snapshots/"
             "d468c534b360e0754c6bf9e38ed49e1e09cd2e2a/Qwen-Image-Edit-Lightning-8steps-V1.0-bf16.safetensors")


def lightning_pipeline():
    """Qwen-Image-Edit + the lightx2v 8-step Lightning LoRA (fused), its shift-3 flow-match scheduler; run without CFG."""
    import math
    from diffusers import FlowMatchEulerDiscreteScheduler
    pipe, snap = bkq.pipeline()
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config({
        "base_image_seq_len": 256, "base_shift": math.log(3), "invert_sigmas": False, "max_image_seq_len": 8192,
        "max_shift": math.log(3), "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
        "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
        "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False})
    pipe.load_lora_weights(LIGHTNING)
    pipe.fuse_lora()
    pipe.unload_lora_weights()
    return pipe, snap + "+lightning8"


def run_edit_fast(pipe, image, mask, prompt, seed, steps, strength):
    """bkq.run_edit with true_cfg_scale 1 (Lightning is CFG-distilled)."""
    import torch
    original = torch.Tensor.prod

    def shape_prod(tensor, *a, **k):
        if tensor.is_cuda and tensor.dtype == torch.int64 and tensor.numel() <= 64:
            return original(tensor.cpu(), *a, **k).to(tensor.device)
        return original(tensor, *a, **k)
    torch.Tensor.prod = shape_prod
    try:
        img = pipe(image=image, mask_image=mask, strength=strength, prompt=prompt, negative_prompt=" ",
                   true_cfg_scale=1.0, num_inference_steps=steps,
                   generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    finally:
        torch.Tensor.prod = original
    return np.asarray(img.convert("RGB").resize((832, 480), Image.Resampling.LANCZOS))


def load(shot):
    d = RENDERS / shot / "assets"
    with np.load(d / "task.npz") as t:
        src, plate = t["source"], t["clean_plate"]
    with np.load(d / "regions.npz") as r:
        r1, r2, fp = r["r1"].astype(bool), r["r2"].astype(bool), r["animal_alpha"] > 0.5
    return src, plate, r1, r2, fp


def frame_of(s, k, n):
    """Key k's real frame: idx is in one-way role time; reverse (human -> animal) shots mirror it."""
    f = s["idx"][k]
    return n - 1 - f if s.get("reverse") else f


# frozen phase-Q keyframe recipe: (key, base, strength); 2 seeds each, tag "_p"
RECIPE = [(0, "plate", 1.0), (1, "plate", 1.0), (2, "source", 1.0), (3, "source", 0.75), (4, "source", 0.6)]


def cmd_genset(a):
    """All five keys of the frozen recipe with ONE model load (Lightning by default)."""
    from argparse import Namespace
    pipe = lightning_pipeline() if a.lightning else bkq.pipeline()
    for k, base, st in RECIPE:
        cmd_gen(Namespace(shot=a.shot, tag="_p", keys=str(k), seeds=a.seeds, bases=base, steps=a.steps,
                          strengths=str(st), lightning=a.lightning, prompt_file=None), pipe)


def pick_spec(seed):
    """select --pick string for the genset candidates of one seed."""
    return ",".join(f"{k}:{base}_p_s{seed}" + ("" if st == 1.0 else f"_st{st}") for k, base, st in RECIPE)


def cmd_gen(a, loaded=None):
    s = SHOTS[a.shot]
    src, plate, r1, r2, fp = load(a.shot)
    out = RENDERS / a.shot / "keyframes"
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    pipe, snap = loaded or (lightning_pipeline() if a.lightning else bkq.pipeline())
    edit = run_edit_fast if a.lightning else bkq.run_edit
    for k in [int(x) for x in a.keys.split(",")]:
        f = frame_of(s, k, len(src))
        mix, pad = (MIX_RT, TOP_PAD_RT) if s.get("twoway") else (MIX, TOP_PAD)
        m = bkq.subject_mask(1, r1[f], fp[f], r2[f], mix[k], pad[k])
        show = src[f].copy()
        show[m & ~cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = (0, 255, 0)
        tiles = [bkq.label(show, f"source f{f} + mask")]
        soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[..., None]
        mirror = k in s["mirror"]
        text = (Path(a.prompt_file).read_text().strip() + " " if a.prompt_file else key_prompt(a.shot, k)) + KEEP
        if mirror:
            text = text.replace("to the left", "to the right").replace("head on the left", "head on the right")
        for base_name in a.bases.split(","):
            base = src[f] if base_name == "source" else plate[f]
            for seed, st in [(int(x), float(y)) for x in a.seeds.split(",") for y in a.strengths.split(",")]:
                if mirror:
                    raw = edit(pipe, Image.fromarray(np.ascontiguousarray(base[:, ::-1])),
                                       Image.fromarray(np.ascontiguousarray(np.where(m, 255, 0).astype(np.uint8)[:, ::-1])),
                                       text, seed, a.steps, st)[:, ::-1]
                else:
                    raw = edit(pipe, Image.fromarray(base), Image.fromarray(np.where(m, 255, 0).astype(np.uint8)),
                                       text, seed, a.steps, st)
                blend = np.rint(raw * soft + plate[f] * (1 - soft)).astype(np.uint8)
                comp = bkq.composite(blend, src[f], r2[f])
                tag = f"{base_name}{a.tag}_s{seed}" + ("" if st == 1.0 else f"_st{st}")
                Image.fromarray(comp).save(out / "candidates" / f"k{k}_{tag}.png")
                tiles.append(bkq.label(comp, f"k{k} f{f} {tag}"))
                print(json.dumps({"k": k, "frame": f, "tag": tag, "snapshot": snap}), flush=True)
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)], 0)
        sheet = cv2.resize(sheet, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"candidates_k{k}{a.tag}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        (out / f"prompt_k{k}{a.tag}.txt").write_text(text + "\n")


def cmd_select(a):
    s = SHOTS[a.shot]
    src = load(a.shot)[0]
    out = RENDERS / a.shot / "keyframes"
    pick = dict(p.split(":") for p in a.pick.split(","))
    for k, tag in pick.items():
        shutil.copy(out / "candidates" / f"k{k}_{tag}.png", out / f"k{k}.png")
    Image.fromarray(src[frame_of(s, 5, len(src))]).save(out / "k5.png")
    if s.get("twoway"):
        Image.fromarray(src[s["idx"][0]]).save(out / "k0.png")
    tiles = [bkq.label(np.asarray(Image.open(out / f"k{i}.png").convert("RGB")), f"k{i} f{frame_of(s, i, len(src))}") for i in range(6)]
    sheet = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
    cv2.imwrite(str(out / "keyframes_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out / "keyframes.json").write_text(json.dumps({"shot": a.shot, "frames": list(s["idx"]), "picked": pick}, indent=1))
    print(out / "keyframes_sheet.jpg")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--shot", required=True)
    g.add_argument("--tag", default="", help="suffix for the candidates sheet")
    g.add_argument("--keys", default="0,1,2,3,4")
    g.add_argument("--seeds", default="0,1")
    g.add_argument("--bases", default="plate,source")
    g.add_argument("--steps", type=int, default=40)
    g.add_argument("--lightning", action="store_true", help="8-step Lightning LoRA, no CFG (use --steps 8)")
    g.add_argument("--prompt-file", help="override the key prompt (KEEP is appended); {view}/{kit} are not expanded")
    g.add_argument("--strengths", default="1.0", help="inpaint strength(s); <1 keeps the base frame's pose (hybrids)")
    s = sub.add_parser("select")
    s.add_argument("--shot", required=True)
    s.add_argument("--pick", required=True, help="k:tag,... e.g. 0:plate_s0,1:plate_s1,2:source_s0,3:...,4:...")
    gs = sub.add_parser("genset")
    gs.add_argument("--shot", required=True)
    gs.add_argument("--seeds", default="0,1")
    gs.add_argument("--steps", type=int, default=8)
    gs.add_argument("--lightning", type=int, default=1)
    a = ap.parse_args()
    {"gen": cmd_gen, "select": cmd_select, "genset": cmd_genset}[a.cmd](a)


if __name__ == "__main__":
    main()

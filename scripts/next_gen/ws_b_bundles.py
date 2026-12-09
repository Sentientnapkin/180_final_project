#!/usr/bin/env python3
"""Workstream B: factorial bundle variants for the native-720p rider study (Beach + Washington uwh_hl1_81w).

  ws_b_bundles.py margins --shot beach|uwh --scale 1.5 --out DIR
      Rebuild the shot's frozen recipe bundle (beach frontier_r2 hf_soft_k4t50; uwh w22 = fb_render bundle + fb_plate_fill)
      with every pixel margin (envelope padding, shadow dilation, key-lock erosion, k1 erosion, football runner
      dilation of the animal-phase envelope, plate-fill footprint margin) multiplied by --scale. --scale 1 must
      reproduce the original bundle bit-exactly (checked by `verify`). Nothing in scripts/football or morph_envelope
      is modified: the builders are imported and their pixel constants are passed in (shadow_px via a wrapper).
  ws_b_bundles.py verify --shot S --a DIR --b DIR       bit-exact comparison of two bundles
  ws_b_bundles.py match --shot S --bundle DIR --out DIR [--strength 0.35]   (GPU: Qwen-Image-Edit Lightning)
      Resolution-matched 720p lock assets for ws_b_720.py: every interior key lock of the bundle is re-rendered at
      1280x720 (Qwen inpaint of the LANCZOS-upscaled 480p key inside the dilated lock, low strength = same content,
      native 720p detail) -> keys.npz; for football also the real 720p broadcast source (source_720.npy) and the
      480p mask of locked pixels that equal the source (source_locked.npz).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for p in (SCRIPTS, SCRIPTS / "football"):
    sys.path.insert(0, str(p))

WORK = Path("/data/backups/rganapa/Sebastian")
MR = WORK / "morph_runs"
VE = MR / "visual_experiments"
BEACH_TASK = MR / "inputs_mirror/repo/data/study/replacement-beach-panther/task.npz"
BEACH_REGIONS = VE / "beach_ceiling/regions.npz"
BEACH_KEYS = VE / "frontier_r2/beach/keyframes_halfface"
BEACH_ORIG = VE / "frontier_r2/beach/bundles/hf_soft_k4t50"
UWH = "uwh_hl1_81w"
UWH_DIR = MR / "football/renders" / UWH
UWH_ORIG = UWH_DIR / "bundles/w22"

# Pixel margins of the frozen recipes, in 832x480 pixels.
BASE_MARGINS = {
    "beach": {"padding": 20, "shadow_px": 8, "key_erode": [7], "k1_erode_px": 12},
    "uwh": {"padding": 20, "shadow_px": 8, "key_erode": [7, 7, 0, 0], "k1_erode_px": 12, "runner_px": 15,
            "plate_margin": 14},
}


def scale_margins(margins, scale):
    """Multiply every pixel margin by ``scale`` and round half up. Lists are scaled element-wise; a 0 stays 0
    (0 means 'no lock' for a key erosion, so it must not become a lock). Negative margins are rejected."""
    if scale <= 0:
        raise ValueError("scale must be > 0")

    def one(v):
        if v < 0:
            raise ValueError(f"negative margin {v}")
        return 0 if v == 0 else max(1, int(np.floor(v * scale + 0.5)))
    return {k: ([one(x) for x in v] if isinstance(v, (list, tuple)) else one(v)) for k, v in margins.items()}


def margins_as_fraction(margins, actor_h_px):
    """Margins as a fraction of the actor height (both in the same pixel units)."""
    return {k: ([round(x / actor_h_px, 4) for x in v] if isinstance(v, (list, tuple)) else round(v / actor_h_px, 4))
            for k, v in margins.items()}


def _with_shadow_px(shadow_px):
    """morph_envelope.build_envelope with a non-default shadow dilation (build_bundle passes the default)."""
    import functools
    import morph_envelope as me
    orig = getattr(me.build_envelope, "_ws_b_orig", me.build_envelope)
    wrapped = functools.partial(orig, shadow_px=shadow_px)
    wrapped._ws_b_orig = orig
    me.build_envelope = wrapped


def build_beach(m, out):
    import morph_envelope as me
    _with_shadow_px(m["shadow_px"])
    erode = ",".join(str(v) for v in m["key_erode"])
    argv = ["--task", str(BEACH_TASK), "--regions", str(BEACH_REGIONS), "--out", str(out),
            "--keyframes", *[str(BEACH_KEYS / f"k{i}.png") for i in range(6)], "--key-frames", "0-4,13,21,28,37,44-48",
            "--k1-erode-px", str(m["k1_erode_px"]), "--key-top", "0.70,0.85,0.85,0.50", "--padding", str(m["padding"]),
            "--key-erode", erode]
    rc = me.main(argv)
    (out / "ws_b_cmd.json").write_text(json.dumps({"argv": argv, "margins": m}, indent=1))
    return rc


def build_uwh(m, out):
    """fb_render.cmd_bundle (reverse one-way shot, w22 argv) + fb_plate_fill (t0 28, t1 62, j3 late) into ``out``."""
    import morph_envelope as me
    import fb_render
    import fb_plate_fill
    from fb_shots import J3_PRESETS
    from morph_study_bundle import write_npz
    _with_shadow_px(m["shadow_px"])
    pre = out.parent / (out.name + "_pre")
    if pre.exists():
        shutil.rmtree(pre)
    pre.mkdir(parents=True)
    task, regions = fb_render.reversed_inputs(UWH_DIR, pre)
    lion = fb_render.lion_env_mask(regions, pre / "lion_env.npz", runner_px=m["runner_px"])
    kf = UWH_DIR / "keyframes"
    argv = ["--task", str(task), "--regions", str(regions), "--out", str(pre), "--lion-mask", lion,
            "--timing", "28,66", "--key-frames", "0,12,36,52,64,76-80",
            "--keyframes", *[str(kf / f"k{i}.png") for i in range(6)], "--facing", "left",
            "--key-erode", ",".join(str(v) for v in m["key_erode"]), "--one-way", "--k1-erode-px", str(m["k1_erode_px"]),
            "--key-top", "1,0.85,0.85,0.5", "--padding", str(m["padding"])]
    rc = me.main(argv)
    fb_render.flip_bundle(pre)
    # fb_plate_fill.main, reverse shot, --t0 28 --t1 62 --j3 late (no human clamp), margin scaled
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(pre, out)
    with np.load(UWH_DIR / "assets/task.npz") as t:
        plate = t["clean_plate"]
    with np.load(UWH_DIR / "assets/regions.npz") as r:
        foot = r["animal_alpha"]
    with np.load(out / "bundle.npz") as b:
        bd = {k: b[k] for k in b.files}
    plate, foot = plate[::-1], foot[::-1]
    bd["video"], bd["mask"] = bd["video"][::-1].copy(), bd["mask"][::-1].copy()
    stats = fb_plate_fill.fill(bd["video"], bd["mask"], plate, foot, 28, 62, m["plate_margin"])
    bd["video"], bd["mask"] = bd["video"][::-1].copy(), bd["mask"][::-1].copy()
    (out / "j3_oneway.json").write_text(json.dumps({"weights": J3_PRESETS["late"][::-1]}))
    write_npz(out / "bundle.npz", **bd)
    (out / "plate_fill.json").write_text(json.dumps({"src": pre.name, "reverse": True, "j3": "late", "t0": 28, "t1": 62,
                                                     "margin": m["plate_margin"], "plate_filled_pct": stats}))
    (out / "ws_b_cmd.json").write_text(json.dumps({"argv": argv, "margins": m, "plate_fill": [28, 62, "late"]}, indent=1))
    return rc


def cmd_margins(a):
    m = scale_margins(BASE_MARGINS[a.shot], a.scale)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rc = (build_beach if a.shot == "beach" else build_uwh)(m, out)
    print(json.dumps({"shot": a.shot, "scale": a.scale, "margins": m, "out": str(out), "rc": rc}))


def compare(a, b):
    rep = {}
    with np.load(Path(a) / "bundle.npz") as x, np.load(Path(b) / "bundle.npz") as y:
        for k in ("video", "mask"):
            d = np.abs(x[k].astype(np.int16) - y[k].astype(np.int16))
            rep[k] = {"equal": bool((d == 0).all()), "diff_px": int((d.reshape(d.shape[0], d.shape[1], d.shape[2], -1)
                                                                       .max(-1) > 0).sum())}
        rep["generate_pct"] = [round(100 * float((x["mask"] == 255).mean()), 3),
                               round(100 * float((y["mask"] == 255).mean()), 3)]
    return rep


def cmd_verify(a):
    print(json.dumps(compare(a.a, a.b)))


# ------------------------------------------------------------------------------------------------ 720p locks
def key_locks(bundle_dir, plate):
    """-> {frame: lock mask [480, 832] bool} for every interior key lock: locked pixels inside the corridor that differ
    from the clean plate (plate-fill pixels are locked too but equal the plate), on frames that also generate
    (whole-frame source groups have no generate pixels)."""
    with np.load(Path(bundle_dir) / "bundle.npz") as b:
        video, mask = b["video"], b["mask"]
    with np.load(Path(bundle_dir) / "regions.npz") as r:
        env = r["corridor"].astype(bool)
    out = {}
    for f in range(len(mask)):
        differs = np.abs(video[f].astype(np.int16) - plate[f].astype(np.int16)).max(-1) > 8
        lock = env[f] & (mask[f] == 0) & differs
        if lock.sum() >= 128 and (mask[f] == 255).any():
            out[f] = lock
    return out


def shot_plate(shot):
    with np.load(BEACH_TASK if shot == "beach" else UWH_DIR / "assets/task.npz") as t:
        return t["clean_plate"]


def _key_images(shot):
    if shot == "beach":
        return {i: BEACH_KEYS / f"k{i}.png" for i in range(6)}
    return {i: UWH_DIR / "keyframes" / f"k{i}.png" for i in range(6)}


def cmd_match(a):
    import cv2
    import torch
    from PIL import Image
    import fb_keyframes as fk
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(Path(a.bundle) / "bundle.npz") as b:
        video, mask = b["video"], b["mask"]
    locks = key_locks(a.bundle, shot_plate(a.shot))
    imgs = {i: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for i, p in _key_images(a.shot).items()}
    pipe, snap = fk.lightning_pipeline()
    W, H = 1280, 720
    frames, keys, lk, rep = [], [], [], []
    for f, lock in sorted(locks.items()):
        errs = {i: float(np.abs(im[lock].astype(np.int16) - video[f][lock].astype(np.int16)).mean())
                for i, im in imgs.items()}
        ki = min(errs, key=errs.get)
        up = cv2.resize(imgs[ki], (W, H), interpolation=cv2.INTER_LANCZOS4)
        l720 = cv2.resize(lock.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        edit = cv2.dilate(l720.astype(np.uint8), np.ones((25, 25), np.uint8))
        prompt = ("Keep this exact image: the same subject, pose, shape, colors, lighting and framing. Only restore "
                  "crisp high-resolution photographic detail: fine fur, fabric and skin texture, sharp edges.")
        orig_prod = torch.Tensor.prod

        def shape_prod(tensor, *x, **k):
            if tensor.is_cuda and tensor.dtype == torch.int64 and tensor.numel() <= 64:
                return orig_prod(tensor.cpu(), *x, **k).to(tensor.device)
            return orig_prod(tensor, *x, **k)
        torch.Tensor.prod = shape_prod
        try:
            res = pipe(image=Image.fromarray(up), mask_image=Image.fromarray(edit * 255), strength=a.strength,
                       prompt=prompt, negative_prompt=" ", true_cfg_scale=1.0, num_inference_steps=8, height=H, width=W,
                       generator=torch.Generator("cuda").manual_seed(0)).images[0]
        finally:
            torch.Tensor.prod = orig_prod
        ref = np.asarray(res.convert("RGB"))
        if ref.shape[:2] != (H, W):
            ref = cv2.resize(ref, (W, H), interpolation=cv2.INTER_LANCZOS4)
        lap = lambda im: float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.CV_32F)[l720].var())  # noqa: E731
        rep.append({"frame": f, "key": ki, "match_err_480": round(errs[ki], 2), "lock_px_720": int(l720.sum()),
                    "lapvar_upscaled": round(lap(up), 1), "lapvar_refined": round(lap(ref), 1),
                    "mean_absdiff_in_lock": round(float(np.abs(ref[l720].astype(np.int16) - up[l720]).mean()), 2)})
        print(json.dumps(rep[-1]), flush=True)
        frames.append(f)
        keys.append(ref)
        lk.append(l720)
        cv2.imwrite(str(out / f"key_f{f}_up_vs_refined.jpg"),
                    cv2.cvtColor(np.concatenate([up, ref], 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    np.savez_compressed(out / "keys.npz", frames=np.asarray(frames), keys=np.stack(keys), locks=np.stack(lk))
    if a.shot == "uwh":
        s720 = np.load(UWH_DIR / "assets/source_720.npy")
        with np.load(UWH_DIR / "assets/task.npz") as t:
            s480 = t["source"]
        eq = (np.abs(video.astype(np.int16) - s480.astype(np.int16)).max(-1) <= 2) & (mask == 0)
        np.save(out / "source_720.npy", s720)
        np.savez_compressed(out / "source_locked.npz", m=eq)
        rep.append({"source_locked_pct_of_locked": round(100 * float(eq.sum() / max((mask == 0).sum(), 1)), 2)})
    (out / "match.json").write_text(json.dumps({"bundle": str(a.bundle), "strength": a.strength, "qwen": snap,
                                                "keys": rep}, indent=1))
    print("MATCH_DONE", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("margins")
    m.add_argument("--shot", choices=("beach", "uwh"), required=True)
    m.add_argument("--scale", type=float, default=1.5)
    m.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--shot")
    v.add_argument("--a", required=True)
    v.add_argument("--b", required=True)
    k = sub.add_parser("match")
    k.add_argument("--shot", choices=("beach", "uwh"), required=True)
    k.add_argument("--bundle", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--strength", type=float, default=0.5)
    a = ap.parse_args()
    {"margins": cmd_margins, "verify": cmd_verify, "match": cmd_match}[a.cmd](a)


if __name__ == "__main__":
    main()

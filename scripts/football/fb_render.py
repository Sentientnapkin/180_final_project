#!/usr/bin/env python3
"""Football bundles + persistent-engine renders. Shots with twoway=True (81 f round trip player -> animal ->
player) use the frontier's two-way beach recipe (no --one-way, k1 erosion 12, key tops, slots 0-1 + last
endpoint anchoring, J3_RT81); the older 49 f shots use Recipe 2 mirrored for animal -> player:

bundle: morph_envelope.py --one-way (k0 mascot keyframe locked on f0-4, real frames locked on the last group,
        interior k1..k4 keyframe locks), mascot footprint from the shot's assets as the animal box.
worker: speed/anchored.py's AnchoredRenderer (imported, not modified) with a per-shot argv: bg_end latent anchoring
        on the LAST slot only (ENDPOINT_ONEWAY), J-3way weights J3_ONEWAY, football prompts.
        Presets: lx2v4 (4-step distill LoRA screening; start the worker with --lora) or full40.

  fb_render.py bundle --shot uw_hl1 --name b1 [--key-top 1,0.85,0.85,0.6] [--timing 16,44]
  fb_render.py worker --gpu 3 --jobs jobs.json [--lora]
     jobs.json: [{"shot", "bundle", "seed", "preset", "out_dir", "cs"?: 0.85}]
"""
import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "speed"))
from fb_shots import ENDPOINT_ONEWAY, ENDPOINT_RT81, J3_ONEWAY, J3_RT81, RENDERS, SHOTS, video_prompts  # noqa: E402


def cmd_bundle(a):
    import morph_envelope
    s = SHOTS[a.shot]
    d = RENDERS / a.shot
    out = d / "bundles" / a.name
    kf = d / "keyframes"
    argv = ["--task", str(d / "assets/task.npz"), "--regions", str(d / "assets/regions.npz"), "--out", str(out),
            "--lion-mask", f"{d / 'assets/regions.npz'}:animal_alpha", "--timing", a.timing or s["timing"],
            "--key-frames", a.key_frames or s["key_frames"], "--keyframes", *[str(kf / f"k{i}.png") for i in range(6)],
            "--facing", s["facing"], "--key-erode", a.key_erode]
    if not s.get("twoway"):
        argv += ["--one-way"]
    elif s.get("k1_erode_px"):
        argv += ["--k1-erode-px", str(s["k1_erode_px"])]
    key_top = a.key_top or s.get("key_top", "1,0.85,0.85,0.6")
    if key_top:
        argv += ["--key-top", key_top]
    rc = morph_envelope.main(argv)
    (out / "fb_bundle_cmd.json").write_text(json.dumps({"argv": argv}, indent=1))
    return rc


def shot_argv(shot, bundle, seed, steps, cs=0.85, weights=None):
    h, m, an, neg = video_prompts(shot)
    rt = SHOTS[shot].get("twoway")
    wfile = Path(bundle) / ("j3_rt81.json" if rt else "j3_oneway.json")
    if not wfile.exists() or weights:
        wfile.write_text(json.dumps({"weights": weights or (SHOTS[shot].get("j3", J3_RT81) if rt else J3_ONEWAY)}))
    return ["--bundle", f"{bundle}/bundle.npz", "--regions", f"{bundle}/regions.npz",
            "--task", str(RENDERS / shot / "assets/task.npz"), "--p_mode", "bg_end", "--xattn_blend", "j3",
            "--prompt_h", h, "--prompt_m", m, "--prompt_a", an, "--xattn_weights", str(wfile),
            "--animal_facing", SHOTS[shot]["facing"], "--conditioning-scale", str(cs), "--gpu", "0",
            "--width", "832", "--height", "480", "--steps", str(steps), "--no-teacache", "--cfg", "5.5",
            "--seed", str(seed), "--negative-prompt", neg, "--endpoint_weights", ENDPOINT_RT81 if rt else ENDPOINT_ONEWAY,
            "--out_mp4", "/dev/null"]


def cmd_worker(a):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    import anchored
    import engine as eng
    lora = anchored.LORA if a.lora else None
    e = eng.Engine(str(Path("/data/backups/rganapa/Sebastian/morph_runs/speed/_cache")), compile=False, lora=lora)
    r = anchored.AnchoredRenderer(e)
    print(json.dumps({"ready": True}), flush=True)
    for job in json.loads(Path(a.jobs).read_text()):
        try:
            knobs, needs_lora = anchored.PRESETS[job["preset"]]
            if needs_lora != bool(lora):
                raise RuntimeError(f"preset {job['preset']} needs lora={needs_lora}")
            opts = replace(eng.RenderOptions(), **knobs)
            args = anchored.parse_anchored(shot_argv(job["shot"], job["bundle"], job["seed"], opts.steps,
                                                     job.get("cs", 0.85), job.get("weights")))
            out = Path(job["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            _, st = r.render(args, opts, None, out / "out.mp4")
            st.update(job=job, wall=round(time.monotonic() - t0, 1))
            (out / "log.json").write_text(json.dumps(st, indent=1, default=str))
            print(json.dumps({"name": str(out), "render_sec": st["render_sec"]}), flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": job, "error": traceback.format_exc()[-600:]}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--shot", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--timing")
    b.add_argument("--key-frames")
    b.add_argument("--key-erode", default="7")
    b.add_argument("--key-top", help="default: the shot's key_top, else 1,0.85,0.85,0.6")
    w = sub.add_parser("worker")
    w.add_argument("--gpu", required=True)
    w.add_argument("--jobs", required=True)
    w.add_argument("--lora", action="store_true")
    a = ap.parse_args()
    sys.exit(cmd_bundle(a) if a.cmd == "bundle" else cmd_worker(a))


if __name__ == "__main__":
    main()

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


def lion_env_mask(regions_path, out, runner_px=15):
    """--lion-mask for the envelope: mascot footprint UNION the dilated runner silhouette, so the envelope covers the
    whole real player during the animal phase (else bg_end anchoring keeps his jersey / helmet on the animal)."""
    import cv2
    import numpy as np
    with np.load(regions_path) as r:
        fp, run = r["animal_alpha"] > 0.5, r["r1"].astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * runner_px + 1,) * 2)
    m = fp | np.stack([cv2.dilate(x.astype(np.uint8), k).astype(bool) for x in run])
    np.savez_compressed(out, m=m.astype(np.float32))
    return f"{out}:m"


def reversed_inputs(d, out):
    """Time-reversed copies of the shot's task / regions (for HUMAN -> ANIMAL shots built as one-way)."""
    import numpy as np
    paths = {}
    for name in ("task", "regions"):
        with np.load(d / f"assets/{name}.npz") as z:
            n = len(z["source"]) if name == "task" else None
            arrs = {k: z[k] for k in z.files}
        n = n or max(len(v) for v in arrs.values() if v.ndim >= 3)
        arrs = {k: (v[::-1].copy() if v.ndim >= 3 and len(v) == n else v) for k, v in arrs.items()}
        paths[name] = out / f"rev_{name}.npz"
        np.savez_compressed(paths[name], **arrs)
    return paths["task"], paths["regions"]


def flip_bundle(out):
    import numpy as np
    from morph_study_bundle import write_npz
    with np.load(out / "bundle.npz") as b:
        bd = {k: b[k] for k in b.files}
    n = len(bd["video"])
    for k in ("video", "mask"):
        bd[k] = bd[k][::-1].copy()
    write_npz(out / "bundle.npz", **bd)
    with np.load(out / "regions.npz") as r:
        rd = {k: (r[k][::-1].copy() if r[k].ndim >= 3 and len(r[k]) == n else r[k]) for k in r.files}
    write_npz(out / "regions.npz", **rd)
    for f in ("rev_task.npz", "rev_regions.npz", "lion_env.npz"):
        (out / f).unlink(missing_ok=True)


def cmd_bundle(a):
    import morph_envelope
    s = SHOTS[a.shot]
    d = RENDERS / a.shot
    out = d / "bundles" / a.name
    out.mkdir(parents=True, exist_ok=True)
    kf = d / "keyframes"
    task, regions = d / "assets/task.npz", d / "assets/regions.npz"
    if s.get("reverse"):
        task, regions = reversed_inputs(d, out)
    lion = (lion_env_mask(regions, out / "lion_env.npz") if s.get("oneway81") and not a.footprint_only
            else f"{regions}:animal_alpha")
    argv = ["--task", str(task), "--regions", str(regions), "--out", str(out),
            "--lion-mask", lion, "--timing", a.timing or s["timing"],
            "--key-frames", a.key_frames or s["key_frames"], "--keyframes", *[str(kf / f"k{i}.png") for i in range(6)],
            "--facing", s["facing"], "--key-erode", a.key_erode]
    if not s.get("twoway"):
        argv += ["--one-way"]
    if s.get("k1_erode_px"):
        argv += ["--k1-erode-px", str(s["k1_erode_px"])]
    key_top = a.key_top or s.get("key_top", "1,0.85,0.85,0.6")
    if key_top:
        argv += ["--key-top", key_top]
    rc = morph_envelope.main(argv)
    if s.get("reverse"):
        flip_bundle(out)
    (out / "fb_bundle_cmd.json").write_text(json.dumps({"argv": argv, "reverse": bool(s.get("reverse"))}, indent=1))
    return rc


def shot_argv(shot, bundle, seed, steps, cs=0.85, weights=None, size=(832, 480)):
    h, m, an, neg = video_prompts(shot)
    s = SHOTS[shot]
    rt = s.get("twoway")
    wfile = Path(bundle) / ("j3_rt81.json" if rt else "j3_oneway.json")
    w = weights or s.get("j3") or (J3_RT81 if rt else J3_ONEWAY)
    endpoint = s.get("endpoint") or (ENDPOINT_RT81 if rt else ENDPOINT_ONEWAY)
    if s.get("reverse"):  # HUMAN -> ANIMAL: the one-way schedules run backwards in time
        w, endpoint = w[::-1], ",".join(endpoint.split(",")[::-1])
    if not wfile.exists() or weights:
        wfile.write_text(json.dumps({"weights": w}))
    return ["--bundle", f"{bundle}/bundle.npz", "--regions", f"{bundle}/regions.npz",
            "--task", str(RENDERS / shot / "assets/task.npz"), "--p_mode", "bg_end", "--xattn_blend", "j3",
            "--prompt_h", h, "--prompt_m", m, "--prompt_a", an, "--xattn_weights", str(wfile),
            "--animal_facing", SHOTS[shot]["facing"], "--conditioning-scale", str(cs), "--gpu", "0",
            "--width", str(size[0]), "--height", str(size[1]), "--steps", str(steps), "--no-teacache", "--cfg", "5.5",
            "--seed", str(seed), "--negative-prompt", neg, "--endpoint_weights", endpoint,
            "--out_mp4", "/dev/null"]


def cmd_worker(a):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    import anchored
    import engine as eng
    lora = anchored.LORA if a.lora else None
    e = eng.Engine(str(Path("/data/backups/rganapa/Sebastian/morph_runs/speed/_cache")), compile=a.compile, lora=lora)
    r = anchored.AnchoredRenderer(e)
    print(json.dumps({"ready": True}), flush=True)
    for job in json.loads(Path(a.jobs).read_text()):
        try:
            knobs, needs_lora = anchored.PRESETS[job["preset"]]
            if needs_lora != bool(lora):
                raise RuntimeError(f"preset {job['preset']} needs lora={needs_lora}")
            opts = replace(eng.RenderOptions(), **knobs)
            args = anchored.parse_anchored(shot_argv(job["shot"], job["bundle"], job["seed"], opts.steps,
                                                     job.get("cs", 0.85), job.get("weights"),
                                                     tuple(job.get("size", (832, 480)))))
            out = Path(job["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            mag = json.loads(anchored.MAG_RATIOS.read_text()) if opts.cache == "magcache" else None
            _, st = r.render(args, opts, mag, out / "out.mp4")
            st.update(job=job, wall=round(time.monotonic() - t0, 1))
            (out / "log.json").write_text(json.dumps(st, indent=1, default=str))
            print(json.dumps({"name": str(out), "render_sec": st["render_sec"]}), flush=True)
        except Exception:
            traceback.print_exc()
            print(json.dumps({"job": job, "error": traceback.format_exc()[-600:]}), flush=True)


def cmd_serve(a):
    """Persistent worker: load the engine once, then render every job list dropped into QUEUE/g<gpu>/*.json
    (renamed to *.running, then *.done). Cuts the per-round model load / compile out of seed screening."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    import anchored
    import engine as eng
    lora = anchored.LORA if a.lora else None
    e = eng.Engine(str(Path("/data/backups/rganapa/Sebastian/morph_runs/speed/_cache")), compile=a.compile, lora=lora)
    r = anchored.AnchoredRenderer(e)
    q = Path(a.queue) / f"g{a.gpu}"
    q.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"ready": True, "queue": str(q)}), flush=True)
    while True:
        files = sorted(q.glob("*.json"))
        if not files:
            if (q / "STOP").exists():
                return 0
            time.sleep(2)
            continue
        run = files[0].with_suffix(".running")
        files[0].rename(run)
        for job in json.loads(run.read_text()):
            try:
                knobs, needs_lora = anchored.PRESETS[job["preset"]]
                if needs_lora != bool(lora):
                    raise RuntimeError(f"preset {job['preset']} needs lora={needs_lora}")
                opts = replace(eng.RenderOptions(), **knobs)
                args = anchored.parse_anchored(shot_argv(job["shot"], job["bundle"], job["seed"], opts.steps,
                                                         job.get("cs", 0.85), job.get("weights")))
                out = Path(job["out_dir"])
                out.mkdir(parents=True, exist_ok=True)
                mag = json.loads(anchored.MAG_RATIOS.read_text()) if opts.cache == "magcache" else None
                t0 = time.monotonic()
                _, st = r.render(args, opts, mag, out / "out.mp4")
                st.update(job=job, wall=round(time.monotonic() - t0, 1))
                (out / "log.json").write_text(json.dumps(st, indent=1, default=str))
                print(json.dumps({"name": str(out), "render_sec": st["render_sec"]}), flush=True)
            except Exception:
                traceback.print_exc()
                print(json.dumps({"job": job, "error": traceback.format_exc()[-600:]}), flush=True)
        run.rename(run.with_suffix(".done"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--shot", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--timing")
    b.add_argument("--key-frames")
    b.add_argument("--key-erode", default="7")
    b.add_argument("--footprint-only", action="store_true", help="81w: envelope from the mascot footprint only")
    b.add_argument("--key-top", help="default: the shot's key_top, else 1,0.85,0.85,0.6")
    w = sub.add_parser("worker")
    w.add_argument("--gpu", required=True)
    w.add_argument("--jobs", required=True)
    w.add_argument("--lora", action="store_true")
    w.add_argument("--compile", action="store_true", help="torch.compile (set TORCHINDUCTOR_COMPILE_THREADS=1)")
    v = sub.add_parser("serve")
    v.add_argument("--gpu", required=True)
    v.add_argument("--queue", required=True)
    v.add_argument("--lora", action="store_true")
    v.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    sys.exit({"bundle": cmd_bundle, "worker": cmd_worker, "serve": cmd_serve}[a.cmd](a))


if __name__ == "__main__":
    main()

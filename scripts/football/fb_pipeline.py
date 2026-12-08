#!/usr/bin/env python3
"""One-command football morph pipeline (phase-Q recipe, frozen at the uw b5 best):

  assets (must exist: renders/<shot>/assets/task.npz + regions.npz)
  -> keyframes: fb_keyframes.py genset (Lightning 8-step Qwen-Image-Edit, 2 seeds per key: k0/k1 animal gallop on the
     plate, k2 animal REARING, k3/k4 near-real player at strength 0.75 / 0.6)    [skipped if the candidates exist]
  -> for each keyframe seed v in --variants: select -> bundle p{v}pre (--timing 18,60) -> fb_plate_fill
     (--t0 18 --t1 52 --j3 slow) -> bundle p{v}
  -> lx2v4 + torch.compile seeds (default 12, split over the variants) in ONE worker process
  -> fb_post per run (CPU, parallel) -> one montage
  -> prints a single line: PIPELINE_DONE <shot> <montage>

  source scripts/env_gpu.sh G; $RT football/fb_pipeline.py --shot cal_hl1_81w --gpu G [--seeds 12] [--variants 0,1]
     [--preset lx2v4|full40] [--skip-keys] [--keys-only]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fb_shots import RENDERS, SHOTS  # noqa: E402

FRAMES = "8,20,28,32,36,40,44,48,52,58,66,78"


def run(cmd, log, env=None):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        rc = subprocess.call([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=HERE.parent)
    if rc:
        raise SystemExit(f"PIPELINE_FAIL {cmd[1]} rc={rc} (see {log})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shot", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--variants", default="0,1", help="keyframe seeds to build bundles from")
    ap.add_argument("--preset", default="lx2v4")
    ap.add_argument("--skip-keys", action="store_true")
    ap.add_argument("--keys-only", action="store_true")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        raise SystemExit("source scripts/env_gpu.sh <gpu> first")
    py = sys.executable
    d = RENDERS / a.shot
    log = d / "pipeline.log"
    t0 = time.monotonic()
    if not (d / "assets/task.npz").exists() or not (d / "assets/regions.npz").exists():
        raise SystemExit(f"PIPELINE_FAIL assets missing for {a.shot} (run fb_assets.py first)")
    import fb_keyframes as fk
    variants = [int(v) for v in a.variants.split(",")]
    cands = d / "keyframes/candidates"
    need = [v for v in variants for k, base, st in fk.RECIPE
            if not (cands / f"k{k}_{base}_p_s{v}{'' if st == 1.0 else f'_st{st}'}.png").exists()]
    if need and not a.skip_keys:
        env = dict(os.environ, HF_HOME="/data/backups/rganapa/Sebastian/.cache/hf_new")
        run([py, HERE / "fb_keyframes.py", "genset", "--shot", a.shot, "--seeds", a.variants], log, env)
    t_keys = time.monotonic() - t0
    if a.keys_only:
        print(f"PIPELINE_DONE {a.shot} keys-only {t_keys:.0f}s", flush=True)
        return
    s = SHOTS[a.shot]
    timing, (pf0, pf1), j3 = s.get("pipe_timing", "18,60"), s.get("pipe_pf", (18, 52)), s.get("pipe_j3", "slow")
    bundles = []
    for v in variants:
        name = f"p{v}"
        run([py, HERE / "fb_keyframes.py", "select", "--shot", a.shot, "--pick", fk.pick_spec(v)], log)
        (d / "keyframes" / f"keyframes_sheet.jpg").replace(d / "keyframes" / f"keyframes_sheet_{name}.jpg")
        run([py, HERE / "fb_render.py", "bundle", "--shot", a.shot, "--name", f"{name}pre", "--timing", timing], log)
        run([py, HERE / "fb_plate_fill.py", "--shot", a.shot, "--src", f"{name}pre", "--dst", name,
             "--t0", str(pf0), "--t1", str(pf1), "--j3", j3], log)
        bundles.append(name)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    jobs = [{"shot": a.shot, "bundle": str(d / "bundles" / bundles[i % len(bundles)]), "seed": s, "preset": a.preset,
             "cs": 0.85, "out_dir": str(d / "runs" / f"{a.preset}_{bundles[i % len(bundles)]}_s{s}")}
            for i, s in enumerate(seeds)]
    jf = d / f"jobs_pipeline_{a.preset}.json"
    jf.write_text(json.dumps(jobs, indent=1))
    t1 = time.monotonic()
    env = dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="1")
    wcmd = [py, HERE / "fb_render.py", "worker", "--gpu", a.gpu, "--jobs", jf]
    if a.preset.startswith("lx2"):
        wcmd += ["--lora", "--compile"]
    run(wcmd, log, env)
    t_render = time.monotonic() - t1
    runs = [Path(j["out_dir"]) for j in jobs if (Path(j["out_dir"]) / "out.mp4").exists()]
    cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    procs = []
    for r in runs:
        b = Path(next(j["bundle"] for j in jobs if j["out_dir"] == str(r)))
        procs.append(subprocess.Popen([py, HERE / "fb_post.py", "--shot", a.shot, "--bundle", b, "--run", r],
                                      stdout=open(r / "post.log", "w"), stderr=subprocess.STDOUT, env=cpu,
                                      cwd=HERE.parent))
    for p in procs:
        p.wait()
    mont = d / f"montage_pipeline_{a.preset}.jpg"
    run([py, HERE / "fb_montage.py", "--runs", *runs, "--bundle", d / "bundles" / bundles[0], "--out", mont,
         "--frames", FRAMES, "--tw", "110"], log, cpu)
    print(f"PIPELINE_DONE {a.shot} {mont} runs={len(runs)}/{len(jobs)} keys={t_keys:.0f}s render={t_render:.0f}s "
          f"total={time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

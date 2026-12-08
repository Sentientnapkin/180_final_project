# Football speed table: cal_hl1_81w, bundle c4, seed 27, 832x480, 81 frames

The locked final (`renders/best/cal_hl1_480p.mp4`) is lx2v4 c4 s27. The reference for speed and LPIPS is the persistent full40 render.

| # | config | diffusion only (denoise_sec, warm) | render_sec (warm) | cold-start worker wall | end-to-end cold | speedup vs persistent full40 (render / e2e) | speedup vs offload (render / e2e) | peak VRAM (torch alloc / reserved / nvidia-smi) | LPIPS vs full40 (full frame / corridor) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | offload full40 (CLI, `enable_model_cpu_offload`) | n/a (no breakdown) | 446.2 s (every CLI render is cold) | 446.2 s | **738.7 s** | 0.86x / 0.96x | 1.00x / 1.00x | 41.9 / n/a / 43.7 GB | 0.027 / 0.088 |
| 2 | persistent full40 | 376.8 s | 383.5 s | 417.4 s | **709.9 s** | 1.00x / 1.00x | 1.16x / 1.04x | 42.5 / 46.7 / 48.6 GB | 0 (reference) |
| 3 | persistent mag_cfg | 154.1 s | 160.8 s | 195.4 s | **488.5 s** | 2.39x / 1.45x | 2.78x / 1.51x | 42.5 / 46.9 / 48.9 GB | 0.043 / 0.153 |
| 4 | persistent lx2v4 + LoRA + compile | 15.9 s | 22.5 s | 84.5 s (empty compile cache); 61.0 s (warm inductor cache) | **377.7 s** | 17.1x / 1.88x | 19.9x / 1.96x | 41.9 / 45.3 / 47.1 GB | 0.097 / 0.370 |

Diffusion-only speedups vs full40 (denoise_sec): mag_cfg 2.44x, lx2v4 23.6x.

How the columns are computed:
- **Cold-start worker wall** is the whole worker process wall clock (model load + LoRA + compile + job 1) minus job 2's render_sec. Each worker ran 2 identical jobs. For the offload CLI it is the process wall clock: the CLI loads the model for every render, so cold = per-render.
- **End-to-end cold** = upstream stages (286.8 s, measured) + cold-start worker + fb_post (5.7–6.4 s, measured per config).
- **Upstream stages** were measured in the sandbox:

| stage | sec |
|---|---|
| SAM 2 tracking + clean plate (fb_assets → build_football_task) | 206.4 |
| Qwen Lightning keyframes, `genset --seeds 1` (5 keys, includes model load) | 45.4 |
| keyframes select | 1.5 |
| bundle c4pre (`--timing 28,66 --key-erode 7,7,0,0`) | 28.6 |
| plate fill (c4pre → c4, `--t0 28 --t1 62 --j3 late`) | 4.9 |
| **total** | **286.8** |

The existing logs agree:
- assets took ≤195 s (prompts.json at 13:17:14 to regions.npz at 13:20:28).
- pipeline.log reports `keys=63s` for genset with 2 seeds.
- bundle c4pre to c4 took 13:33:00 to 13:33:29 by mtime.

## Methods
- **GPUs:** NVIDIA H100 80GB HBM3, 700 W power cap. All timed GPU work ran on GPUs 1 and 2 with no other job on the same GPU:
  - offload ran on GPU 1.
  - full40, lx2v4 (twice), mag_cfg and the upstream stages ran one after another on GPU 2.
  - Other users' jobs were running on GPUs 0, 3, 4, 6 and 7 the whole time.
- **GPU 5 is excluded from timing.** It is thermally throttled: nvidia-smi shows large cumulative HW and SW thermal slowdown. lx2v4 warm on GPU 5 took 54.8 s (denoise 44.9 s) against 22.5 s on GPU 2, and the older worker_lx2v4_*_g5 logs show the same 2.5x slowdown. That run is kept as `runs/spd_lx2v4g5_*` and `logs/*_g5throttled*`. GPU 5 was used only for LPIPS and untimed checks.
- **Measured (this session):**
  - all timings come from worker `log.json` and process wall clocks.
  - upstream stages were timed in a sandbox (`stage.py`, which points fb_shots.RENDERS at `./sandbox` and runs each script via runpy with shot `cal_spd`). Nothing in renders/cal_hl1_81w was written except the `runs/spd_*` dirs.
  - post was timed with fb_post on CPU.
- **From logs:** none of the table values. Logs were used only to cross-check the upstream times.
- **The sandbox is a timing replica, not bit-exact.** Its regions differ slightly from the original (SAM 2 masks; the original r3 is empty, which suggests it was built with `--bug-rows 0`). The renders all used the real bundles/c4.
- **Peak VRAM:**
  - torch max_memory_allocated/reserved come from log.json. The offload value is the CLI's own `vram_gb`.
  - the nvidia-smi peak was sampled every 0.5 s for the process's GPU.
- **Compile caches:**
  - lx2v4 cold used fresh TORCHINDUCTOR/TRITON cache dirs. The warm-cache rerun shows that a reused cache saves about 23 s of cold start.
  - full40 and mag_cfg do not compile.
- **Offload is barely slower than full40:**
  - offload costs only 7% more than a persistent cold full40 (446 s vs 417 s).
  - `enable_model_cpu_offload` swaps whole components, so the 14B transformer stays on the GPU through the denoise loop. The extra cost is mainly loading and moving components.
  - The offload output is not pixel-identical to persistent full40: LPIPS 0.027 full frame and 0.088 in the corridor. This comes from a different code path or numerics.
- **LPIPS method:**
  - the `lpips` package (AlexNet, v0.1, spatial) from $RT.
  - each config's fb_post `final.mp4` is compared with `runs/spd_full40_2/final.mp4`, averaged over all 81 frames.
  - "corridor" averages the LPIPS map inside the c4 regions.npz `corridor` mask for each frame (every frame has a non-empty corridor).
  - The full-frame value is diluted because fb_post pastes the real source outside the corridor and on frames 0–4.
- **Determinism checks (LPIPS 0):**
  - persistent full40 job 1 vs job 2.
  - persistent full40 vs the earlier `runs/full40_c4_s27`.
  - lx2v4 vs the locked final `best/cal_hl1_480p.mp4` (0.097 / 0.370 vs full40, identical to the new lx2v4 run).
- **Outputs:**
  - `runs/spd_{full40,mag_cfg,lx2v4,lx2v4warm}_{1,2}` (out.mp4, log.json, final.mp4 for job 2).
  - `offload_full40/` (out.mp4, final.mp4).
  - logs and timing JSONs in `logs/`, scripts in this dir.
  - fresh inductor cache and sandbox npz/mp4 files were deleted.

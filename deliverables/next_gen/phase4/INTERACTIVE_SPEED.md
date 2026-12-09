# Phase 4: upstream latency + interactive re-morph (Cal, cal_hl1_81w c4 recipe, lx2v4 seed 27, 832x480, 81 f)

![cold start and re-morph timelines](fig_phase4_interactive_speed.png)

## Headline
| | before | after (measured) | notes |
|---|---|---|---|
| Cold start, video -> final.mp4 | 377.7 s (2026-12-08 table); re-measured today: **350.7 s** (GPU 2), 335.0 s (GPU 1) | **112.0 s** on 2 GPUs (GPU 2 = SAM 2 + Wan; GPU 5 = Qwen, thermally throttled); 158.5 s on 1 GPU (GPU 1, older disk bundle path) | projected about 93 s with a healthy 2nd GPU (Qwen keys 19 s instead of 38 s, measured below) |
| Upstream prep (video -> bundle) | 287 s (today 280 s GPU 2) | **61.8 s** (2 GPUs), 57.2 s (1 GPU) | clean plate 152 s -> 3.7 s |
| Re-morph: schedule change (Early / Late) | full pipeline | **32.7–33.2 s to out.mp4, 38.9–39.7 s to final.mp4** | warm models, starts from source_cache.npz |
| Re-morph: species swap (bear -> lion / wolf) | full pipeline | **86.5 / 88.9 s to out.mp4** (92.6 / 94.4 s to final.mp4) with Qwen on throttled GPU 5 | ~58 s to out.mp4 (~64 s final) projected with Qwen on a healthy GPU (keys measured 18.2–19.3 s on GPU 2) |

The 16–30 s target is **not met**. A schedule change is 33 s to the raw render, and 27.8 s of that is the warm lx2v4 render itself (VAE conditioning encode 7 s + 4-step denoise 16 s + decode 3.5 s). A species swap also needs the 5 Qwen Lightning keys (19 s warm on a healthy H100) before the render can start. See "What it would take" below.

## 1. Where the sequential 287 s upstream went (measured by timing hooks around the original functions)
The sequential reference was `run_seq.sh`, which runs the original scripts as one process per stage via `fb_fast_prep.py stage`. That wrapper only adds timing hooks and a sandbox renders dir. Sandbox shot `cal_p4s` (GPU 1) / `cal_p4s2` (GPU 2).

| stage (process) | sub-stage | sec (GPU 1) | fast path |
|---|---|---|---|
| fb_assets (184.4 s; GPU 2: 199.8 s) | SAM 2 model load | 4.2 | 4.1, concurrent with the Qwen and Wan loads |
| | SAM 2 track (81 f, 2 objects) | 9.3 | 7.8 |
| | **clean-plate median** (`local_plates`) | **151.8** | **0.7 SIFT + 3.7 plate** (48-process pool) |
| | carrier-only plate | 1.2 | inside the plate pool |
| | compressed npz writes (task / regions) | 11.4 | 1.4 cache + 1.8 assets (uncompressed) |
| | footprint + regions, preview mp4, imports | ~6 | 3.0 |
| fb_keyframes genset (45.1 s) | Qwen-Image-Edit + Lightning load | 18.6 | 19.8, from t=0, overlapped |
| | 5 key edits (8 steps, no CFG) | 19.3 | 37.8 on GPU 5 (throttled) / 18.2–19.3 on GPU 2 |
| | load assets npz (x5) + misc | 7.2 | 0 (in memory) |
| keyframes select | | 1.5 | 1.4 (keys_write) |
| fb_render bundle (28.7 s) | rev_task / rev_regions / bundle / flip npz writes + reads | 26.8 | 0 |
| | morph_envelope.build_bundle compute | 1.9 | **2.6 bundle + 1.3 plate fill, in memory** |
| fb_plate_fill (4.9 s) | fill compute 0.34, npz 2.6, copytree | 4.9 | (above) |
| fb_render worker, cold job only | Wan load 23.9 + first render with compile 32.7 + process start | 64.6 (warm render 22.1) | load 30.1 overlapped with prep; first render 42.1 (incl. 8.9 s T5 for 4 uncached prompts + compile) |
| fb_post | | 5.7 | 5.9 |
| **total** | | **335.0** (GPU 2: 350.7) | **112.0** |

Why the plate was slow: `local_plates` calls `pair_homography` for every (neighbour, frame) pair (81 x 24 = 1,944 pairs), and that function runs SIFT `detectAndCompute` on **both** frames each time, so there are about 3,900 SIFT detections for 81 frames. `fb_fast_prep` detects SIFT once per frame (same mask, same parameters) and runs the per-frame median and the carrier-only plate on a fork pool. The five keyframe frames (f16/28/44/68/80) are scheduled first, so Qwen can start at t = 17 s, before the rest of the plate is done.

## 2. fb_fast_prep.py (new; fb_pipeline / fb_render defaults unchanged)
- **Stage graph** (`GRAPH`, `topo_order`, `downstream`):
  - SAM 2 and then the Wan engine run on GPU a; Qwen runs on GPU b from t=0; the CPU pool does SIFT, plate, regions, bundle and post.
  - `downstream(["schedule"])` re-runs bundle -> plate_fill -> render -> post.
  - `downstream(["species"])` additionally re-runs footprint -> keys -> assets.
  - Cached stages and resident models are never re-run.
- **Persistent workers:**
  - Each worker is a spawned process with `CUDA_VISIBLE_DEVICES` set before torch is imported. They hold SAM 2, Qwen + Lightning (fused), and the Wan2.1-VACE lx2v4 `Engine` + `AnchoredRenderer` (wrapped, `engine.py` / `anchored.py` untouched).
  - New prompts are encoded with one T5 trip to the GPU, on the Wan GPU, while Qwen makes the keys.
  - Communication uses Pipes only: `/dev/shm` is 100% full on this host, so `multiprocessing.Queue` / `Pool` fail with ENOSPC.
- **`source_cache.npz`** (uncompressed, 0.5–0.7 s to load):
  - contents: source frames, SAM 2 runner/other, plate_all, plate_holes, carrier-only clean plate, base regions r1/r2/wide/shadow/r3, and plate stats;
  - keyed by a sha256 over the video, the prompts and the plate params, plus a version check.
  - Species footprint, keys, bundle and render are not cached.
- **`build_bundle_mem`:**
  - the same `morph_envelope.build_bundle` + `fb_plate_fill.fill` calls, in role time and in memory, writing only the final bundle.npz/regions.npz;
  - output is **bit-identical** to the disk path (fb_render bundle -> fb_plate_fill) for Early and Late: all bundle/regions arrays, metadata and j3;
  - 4.0 s vs 13.7 s for the disk path; `--disk-bundle` keeps the original path.
- **Schedules** (role time; Cal is a reverse shot):
  - `c4` = locked recipe (timing 28,66, fill 28–62, j3 late);
  - `early` = timing 34,70, fill 34–66, j3 late shifted by 1 slot;
  - `late` = timing 18,60, fill 18–52, j3 slow.
  - Keyframes are unchanged, so no Qwen call is needed.
- **Species:**
  - lion = `mountain lion` (existing box and text);
  - wolf = `grey wolf`, registered at runtime only (box 0.62 x 1.30; fb_assets / fb_shots files are not edited).

## 3. Fidelity vs the sequential pipeline
SAM 2 and Qwen are deterministic inside one process: a rerun in the same worker matches with max abs diff 0. They are **not** reproducible across processes or GPUs, even for the original pipeline. So the honest baseline is a second sequential run (seq2).

| artifact | fast vs seq, identical inputs (`fidelity`) | fast (2 GPUs) vs seq2 | **seq vs seq2 (original pipeline, run-to-run)** |
|---|---|---|---|
| plate_all / clean_plate | **max abs 0** (bit-identical) | mean abs 0.025, 1.5% px differ | mean abs 0.080, 1.5% px differ |
| regions r1/r2/wide/r3/animal_alpha | **identical** | r2 IoU 0.9996 | r2 IoU 0.9990 |
| SAM 2 runner / other | (same masks fed) | IoU 0.9958 / 0.9978 | IoU 0.9959 / **0.839** |
| keys k0–k4 (mean abs, 0–255) | worker rerun 0; vs genset 0.07–1.85 | 0.12–3.03 | 0.0009–2.05 |
| bundle video / mask | **identical** (disk and in-memory) | mean abs 0.10 / 0.11% mask px | mean abs 0.05 / 0.05% mask px |
| final.mp4 (mean abs) | – | 2.44 | 2.44 |

Every CPU stage (plate, regions, bundle, plate fill) is bit-exact. The remaining differences come from SAM 2 / Qwen GPU numerics and are the same size as the original pipeline's own run-to-run differences.

Sources: `fidelity_controlled.json`, `fidelity_fast_g25m_vs_seq2.json`, `fidelity_seq_vs_seq2.json`, `fidelity_g1.json`.

## 4. Interactive re-morph (session `rm25b`: Wan warm on GPU 2, Qwen warm on GPU 5)
Each request reloads `source_cache.npz` from disk, so the cache load is included. The numbers are wall clock from the request to out.mp4 (raw render) and to final.mp4 (fb_post composite + half-speed + sheets + strip).

| request | cache+regions | footprint | keys (Qwen) | T5 new prompts | bundle+fill | render (prep / denoise / decode) | post | **to out.mp4** | **to final.mp4** |
|---|---|---|---|---|---|---|---|---|---|
| warm-up c4 (first render after load: compile + cold T5) | 1.1 | – | – | 10.3 | 4.4 | 44.7 | 6.3 | 50.2 | 56.5 |
| **schedule Early** | 1.1 | – | – | cached | 4.2 | 27.8 (7.2 / 16.0 / 3.5) | 6.5 | **33.2** | **39.7** |
| **schedule Late** | 0.9 | – | – | cached | 4.0 | 27.8 (7.1 / 16.0 / 3.5) | 6.1 | **32.7** | **38.9** |
| **species -> lion** | 0.6 | 1.0 | 47.7 (GPU 5) | 12.0 (overlapped) | 3.9 | 31.1 (10.3 / 16.0 / 3.5) | 6.2 | **86.5** | **92.6** |
| **species -> wolf** | 0.5 | 1.0 | 51.6 (GPU 5) | 11.8 (overlapped) | 3.6 | 30.0 | 5.6 | **88.9** | **94.4** |

- **Model loads (cold, once per session):** Wan 37.2 s, Qwen 22.3 s, in parallel; the first render after a load adds compile time (warm-up row).
  - Measured, not included in the rows above.
  - Cold model + cold start = the 112 s in Section 1.
- **Healthy-GPU keys:** warm Qwen keys on GPU 2 measured 19.3 / 18.3 / 18.2 s (lion, wolf, lion; `qwen_keys_g2.json`). That gives a **projected species swap of ~58 s to out.mp4 / ~64 s to final.mp4** on two healthy GPUs. This is a projection, not a measured session.
- **Single-GPU species swap:** Qwen (~58 GB) and Wan (~47 GB peak) cannot both be resident on one 80 GB H100. On one GPU a species swap must unload one model and load the other (Qwen 19–22 s + Wan 24–37 s + recompile). This mode is implemented (`--gpus G`) but was not timed.
- **Earlier session rm25** (disk bundle, T5 not overlapped): schedule 45–50 s, species 105–118 s.
- **Disk and inductor caches:** prompt embeddings come from `engine_cache_rm25b` (fresh this session, so the bear/lion/wolf prompts were real misses). The inductor cache is the per-GPU default and was not cleared.

## What it would take to reach 16–30 s (not done)
- **Preview post:** skip half-speed, sheets and the x264 `slow` preset in a preview post (-5 s to final).
- **Cache the source-anchor latents by content:** species shots get a new task path, so the anchors are re-encoded (+3 s render prep). This needs an `anchored.py` change, which was out of bounds here.
- **Split the 5 Qwen keys across 2 Qwen GPUs** (about -9 s), or use fewer or cheaper keys for a preview.
- **Diffusion floor:** schedule changes are bounded by the warm lx2v4 render, about 27 s at 480p. 720p native lx2v4 is about 100 s (prior log), so interactive use should be 480p and promote afterwards.

## Review outputs (morph_runs/next_gen_opt/phase4_interactive/review/)
- `rm25b_sched_{c4,early,late}_s27{,_halfspeed}.mp4` and `_strip.jpg`
- `rm25b_species_{lion,wolf}_s27{,_halfspeed}.mp4` and `_strip.jpg`
- `fast_lx2v4_c4_s27*` (2-GPU cold-start output)

All are single-body player -> animal morphs. Lion and wolf keep a jersey remnant at about f36 mid-morph, the same as the bear.

## Reproduce
```
source scripts/env_gpu.sh 2; R=morph_runs/next_gen_opt/phase4_interactive
$R/run_seq.sh 2 seq2                                      # sequential reference (SH=cal_p4s2)
$RT football/fb_fast_prep.py prep --renders $R/renders --shot cal_p4 --gpus 2,5 --render --tag g25m --engine-cache $R/engine_cache_g25m
$RT football/fb_fast_prep.py remorph --renders $R/renders --shot cal_p4 --gpus 2,5 --tag rm25b --engine-cache $R/engine_cache_rm25b \
    --requests sched:c4,sched:early,sched:late,species:lion,species:wolf
$RT football/fb_fast_prep.py fidelity --renders $R/renders --shot cal_p4 --gpus 2 --out $R/fidelity_controlled.json
$RT football/fb_fast_prep.py compare --a $R/renders/cal_p4s --b $R/renders/cal_p4s2 --out $R/fidelity_seq_vs_seq2.json
$RT football/fb_fast_prep.py plot --seq $R/logs/seq2_stages.jsonl --seq-warm-render 22.57 --fast $R/renders/cal_p4/timeline_g25m.json \
    --remorph $R/renders/cal_p4/remorph_rm25b.json --gpu-b-note ", throttled" --out $R/fig_phase4_interactive_speed.png
```
Hardware: H100 80GB. GPU 5 is thermally throttled (it was the only 2nd GPU allowed once run_v0 took GPUs 0/1). GPU 1 runs were done before run_v0 started.

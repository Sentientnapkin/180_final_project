# Workstream C: constrained 480p -> 720p latent refinement

Videos and full-resolution sheets live in morph_runs/next_gen_opt/phase2_algorithms/ws_c/ (not in git).

Agent C, 2026-12-09. GPUs 4 and 6 (rendering); scoring on GPU 4. Code: `scripts/next_gen/ws_c.py`; tests: `tests/test_ws_c.py` (8 pass). 44 renders + 2 baselines, all scored and hand-checked.

## TL;DR (verdict: **Mixed**)
- **Riders: refinement 0/40 vs native 720p 3/4 (+1 hybrid).** Every refine variant keeps the accepted 480p single-body layout on both shots and both noise seeds, including the frozen seeds and seed 0. That holds for lx2v4 and full40 CFG 2.5, for sigma0 0.30, 0.45 and even 0.60, with or without projection.
  - Native 720p from noise on the same bundles: Washington s0 rider, s7 centaur-like hybrid (player torso on a husky body to f80); Texas s0 and s4 riders, with the player standing beside/behind the bull f33-45.
- **Sharpness: no measurable gain over fb_720 post.**
  - R1 Laplacian variance of the refined finals is 0.88-0.99x the fb_720 post baseline at sigma0 <= 0.45. Only lx2v4 at sigma0 0.60 reaches 1.03-1.06x on Washington.
  - Native 720p is 1.06-1.09x. The real 720p source is 1.6-1.8x.
  - HF energy follows the same order.
- **What refinement does improve visibly:**
  - It removes the speckled, crumbly feather and dissolve artifacts that the LANCZOS-upscaled 480p composite carries along the animal edges (Texas f14-46). These artifacts partly inflate the baseline's Laplacian variance.
  - Jersey lettering ("TEXAS 16") and the husky's fur edges come out cleaner.
  - LPIPS-T leg peak drops on Texas (0.28 -> 0.26-0.27) and is flat on Washington.
  - So the result looks cleaner, not more detailed.
- **The low-pass projection is nearly inert at these noise levels.**
  - It cuts low-band layout drift versus the init by only 3-7 % (e.g. Washington lx s0.45: 3.11 -> 3.00; s0.60: 3.42 -> 3.21) and costs about 1 % Laplacian variance.
  - The init latent alone already locks the layout for sigma0 <= 0.6. Projection width (latent sigma 2/3/4) makes no visible difference.
  - The projection would only matter at higher sigma0, which is the regime that could add real detail.
- **Best setting:** lx2v4, sigma0 0.45, projection LP3 (lambda 1 -> 0 over the first half).
  - It renders in about 90 s at 720p, about the same as a native 720p render, and drops no riders.
  - full40 CFG 2.5 (9 UniPC steps at sigma0 0.45, about 320 s) is slightly softer than lx2v4 and not better by eye.
  - If more detail is wanted, the next probe is **sigma0 0.6-0.7 + LP3**. It is the only cell above the baseline in sharpness and was still rider-free, but it was tested on 1 seed per shot only.

## Method
- **Init.** `best/<shot>_hl1_720p.mp4` (read-only) is exactly fb_720 post of the accepted 480p morph: LANCZOS-upscaled, composited over the real 720p broadcast outside r2|wide, with lock frames from the source and, for Texas, defenders pasted. It is VAE-encoded to z~0.
- **Renoise.** z = (1 - s0) z~0 + s0 eps, where eps is the job seed's noise (the same eps used by the projection).
- **Denoise** at 1280x720 with the shot's own VACE conditioning, exactly as in the production native-720p path: the bundle resized inside load_inputs, J3 prompts and the bg_end endpoint projector.
  - **lx2v4:** 4 Euler steps. Sigmas are uniform in unshifted time, as in the native [1, .910, .717, .024] schedule, rescaled to start at s0 (s0 0.45 -> [.45, .345, .209, .024, 0]).
  - **full40 CFG 2.5:** the tail of the 40-step flow-UniPC schedule from the sigma nearest s0 (s0 0.45 -> 9 steps from 0.467; s0 0.30 -> 6 steps).
- **Projection.** After each committed sample at sigma_k: z <- z + lambda_k * L(z~_k - z), with z~_k = (1 - sigma_k) z~0 + sigma_k eps.
  - L is a separable Gaussian low-pass over the latent H and W (sigma 2/3/4 latent px = 16/24/32 image px).
  - lambda_k = max(0, 1 - (k - 1)/ceil(N/2)), so lambda goes 1 -> 0 over the first half of the steps.
- **Output.** fb_720 post composite (`fb_720.cmd_post`), identical to the baseline's.
- **Native 720p from noise:**
  - Washington reuses WS-B `uwh_A_s7` / `uwh_A_s0` (same w22 bundle copy, same worker path).
  - Texas renders b6 lx2v4 s4/s0 at 1280x720.
  - Both get the same post composite.
- **Seeds:** frozen seed (Washington s7, Texas s4) + s0 per cell. Ablations: LP2/LP4 and s0 0.60 on the frozen seed only.

## Results (720p finals; eval bench on the credibility 720p tasks, real 720p source)
| shot | cell | n | seeds | riders (hand) | strict pass | single_body flag | LPIPS-T leg peak | R3 LPIPS | end DINO | Lap var R1 (all) | Lap var R1 (morph window) | HF energy R1 | vs post Lap var |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uw | fb_720 post (baseline) | 1 | 7 | 0/1 | 0/1 | 0/1 | 0.185 | 0.021 | 1.0 | 759.85 | 778.5 | 40.903 | 1.0 |
| uw | native 720p from noise (lx2v4) | 2 | 0,7 | 1/2 | 0/2 | 0/2 | 0.181 | 0.018 | 0.999 | 807.575 | 858.385 | 40.362 | 1.063 |
| uw | lx_s30_none | 2 | 0,7 | 0/2 | 0/2 | 0/2 | 0.182 | 0.02 | 1.0 | 738.2 | 754.93 | 38.276 | 0.972 |
| uw | lx_s30_lp3 | 2 | 0,7 | 0/2 | 0/2 | 0/2 | 0.185 | 0.02 | 1.0 | 733.255 | 750.43 | 37.996 | 0.965 |
| uw | lx_s45_none | 2 | 0,7 | 0/2 | 0/2 | 0/2 | 0.187 | 0.019 | 0.999 | 756.68 | 779.59 | 39.458 | 0.996 |
| uw | lx_s45_lp3 | 2 | 0,7 | 0/2 | 0/2 | 0/2 | 0.187 | 0.019 | 0.999 | 749.12 | 772.745 | 39.031 | 0.986 |
| uw | lx_s45_lp2 | 1 | 7 | 0/1 | 0/1 | 0/1 | 0.186 | 0.019 | 1.0 | 754.47 | 779.21 | 39.287 | 0.993 |
| uw | lx_s45_lp4 | 1 | 7 | 0/1 | 0/1 | 0/1 | 0.186 | 0.019 | 1.0 | 753.63 | 779.56 | 39.248 | 0.992 |
| uw | lx_s60_none | 1 | 7 | 0/1 | 0/1 | 0/1 | 0.189 | 0.018 | 0.999 | 802.51 | 848.0 | 41.772 | 1.056 |
| uw | lx_s60_lp3 | 1 | 7 | 0/1 | 0/1 | 0/1 | 0.192 | 0.019 | 1.0 | 781.05 | 818.33 | 40.749 | 1.028 |
| uw | f40c25_s30_none | 2 | 0,7 | 0/2 | 0/2 | 0/2 | 0.183 | 0.02 | 0.999 | 725.235 | 741.34 | 37.253 | 0.954 |
| uw | f40c25_s30_lp3 | 2 | 0,7 | 0/2 | 0/2 | 0/2 | 0.181 | 0.021 | 1.0 | 720.345 | 732.945 | 37.112 | 0.948 |
| uw | f40c25_s45_none | 2 | 0,7 | 0/2 | 0/2 | 0/2 | 0.185 | 0.019 | 0.999 | 734.37 | 751.425 | 37.749 | 0.966 |
| uw | f40c25_s45_lp3 | 2 | 0,7 | 0/2 | 0/2 | 0/2 | 0.187 | 0.02 | 0.999 | 728.16 | 744.385 | 37.466 | 0.958 |
| uw | real 720p source | 1 | -1 | - | - | - | - | - | - | 1249.34 | - | 63.514 | 1.644 |
| tex | fb_720 post (baseline) | 1 | 4 | 0/1 | 0/1 | 0/1 | 0.28 | 0.121 | 0.999 | 1081.37 | 1075.17 | 56.214 | 1.0 |
| tex | native 720p from noise (lx2v4) | 2 | 0,4 | 2/2 | 0/2 | 0/2 | 0.277 | 0.101 | 1.0 | 1177.02 | 1154.135 | 56.601 | 1.088 |
| tex | lx_s30_none | 2 | 0,4 | 0/2 | 0/2 | 0/2 | 0.267 | 0.127 | 1.0 | 967.705 | 954.78 | 47.526 | 0.895 |
| tex | lx_s30_lp3 | 2 | 0,4 | 0/2 | 0/2 | 0/2 | 0.268 | 0.126 | 0.999 | 966.005 | 954.07 | 47.41 | 0.893 |
| tex | lx_s45_none | 2 | 0,4 | 0/2 | 0/2 | 0/2 | 0.264 | 0.119 | 1.0 | 978.24 | 959.375 | 48.633 | 0.905 |
| tex | lx_s45_lp3 | 2 | 0,4 | 0/2 | 0/2 | 0/2 | 0.266 | 0.122 | 0.999 | 968.375 | 951.995 | 48.085 | 0.896 |
| tex | lx_s45_lp2 | 1 | 4 | 0/1 | 0/1 | 0/1 | 0.261 | 0.123 | 1.0 | 956.85 | 934.63 | 47.745 | 0.885 |
| tex | lx_s45_lp4 | 1 | 4 | 0/1 | 0/1 | 0/1 | 0.259 | 0.123 | 0.999 | 961.47 | 939.02 | 47.93 | 0.889 |
| tex | lx_s60_none | 1 | 4 | 0/1 | 0/1 | 0/1 | 0.26 | 0.112 | 0.999 | 994.9 | 957.21 | 49.991 | 0.92 |
| tex | lx_s60_lp3 | 1 | 4 | 0/1 | 0/1 | 0/1 | 0.26 | 0.118 | 1.0 | 970.85 | 945.41 | 48.711 | 0.898 |
| tex | f40c25_s30_none | 2 | 0,4 | 0/2 | 0/2 | 0/2 | 0.268 | 0.128 | 1.0 | 955.335 | 942.945 | 46.711 | 0.883 |
| tex | f40c25_s30_lp3 | 2 | 0,4 | 0/2 | 0/2 | 0/2 | 0.267 | 0.129 | 0.999 | 948.135 | 936.055 | 46.483 | 0.877 |
| tex | f40c25_s45_none | 2 | 0,4 | 0/2 | 0/2 | 0/2 | 0.262 | 0.123 | 0.999 | 971.08 | 956.415 | 47.498 | 0.898 |
| tex | f40c25_s45_lp3 | 2 | 0,4 | 0/2 | 0/2 | 0/2 | 0.263 | 0.127 | 1.0 | 961.18 | 950.77 | 47.052 | 0.889 |
| tex | real 720p source | 1 | -1 | - | - | - | - | - | - | 1974.66 | - | 90.867 | 1.826 |

Columns:
- Lap var / HF energy are measured on luma inside R1 (credibility regions, from the source runner mask).
- "morph window" = the requested transition frames.
- Strict pass is 0 for every football clip, as in Step 1 and WS-B: Gradual / OnTime / spill fail by construction on these shots.
- The single_body heuristic flags none, including the native riders. As in WS-B, the hand check is authoritative (`hand_check.json`).

Layout drift versus the init (`drift.json`): mean |G16(run) - G16(post)| inside the generate corridor, RGB 0-255.

| shot | s0 0.30 none / LP3 | s0 0.45 none / LP3 | s0 0.60 none / LP3 | native |
|---|---|---|---|---|
| uw (lx2v4, s7) | 2.92 / 2.87 | 3.11 / 3.00 | 3.42 / 3.21 | 8.09 (s7), 10.19 (s0) |
| tex (lx2v4, s4) | 3.16 / 3.07 | 3.40 / 3.25 | 3.69 / 3.51 | 5.73 (s4), 5.94 (s0) |

![sharpness](fig_ws_c_sharpness.png)

## Hand check
Sources: `sheets/dense_{uw,tex}.jpg` (actor-tracked crops every 3 f), `sheets/part_tex_late.jpg`, `zoom_{uw,tex}.png (deliverables copy)`.
- **All 40 refine runs:** a single body with the same crouch-into-husky (Washington) and bull-to-player (Texas) timing as the accepted 480p morph.
- **Texas inherits the baseline's flaw.** The bull-fur "hood" on the player f42-51 is present in fb_720 post. Refinement renders it more crisply, so it becomes slightly more legible at s0 >= 0.45.
- **Native 720p:** riders on Washington s0 and Texas s0/s4; Washington s7 is a centaur-like hybrid. This matches WS-B's conclusion: a native 720p grid invents a second body, while a 480p-seeded refinement does not.

## Review paths (all under this directory)
- **3-up half speed** (fb_720 post | refine lx2v4 s0.45 LP3 | native 720p):
  - `review/uw_3up_zoom_halfspeed.mp4`, `review/tex_3up_zoom_halfspeed.mp4` (actor-tracked 560 px crops)
  - `review/{uw,tex}_3up_full_halfspeed.mp4` (full frames stacked)
- **Zoom strips:** `zoom/zoom_uw.jpg` (f36-80), `zoom/zoom_tex.jpg` (f2-46). Rows: post, lx s45 none, lx s45 LP3, f40 s45 LP3, native.
- **Per run:** `runs/<shot>_<cell>_s<seed>/final.mp4` (+ `final_halfspeed.mp4` for the review picks), `out.mp4` (raw render), `log.json` (sigmas, projection trace).
- **Data:** `scores.json`, `table.{md,json}`, `drift.json`, `hand_check.json`.

## Recommendation
- Keep fb_720 post as the shipping 720p path, or swap in lx2v4 s0.45 refinement as a cheap clean-up pass (about 90 s per shot).
  - The refinement is rider-safe and removes upscale speckle, but it does not deliver native-720p detail.
- To get more detail, try sigma0 0.6-0.75 with the LP3 projection held longer (lambda over 3/4 of the steps) on 4 seeds. In that regime the projection is what should keep the layout.

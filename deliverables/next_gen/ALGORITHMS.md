# Phase 2: Algorithm upgrades (WS-C, WS-D, WS-E1, WS-E2, E3)

Each arm was compared with the frozen baseline on identical seeds. Bodies were judged by hand at dense frame stride, plus the Eval v2 metrics. Full reports:
- [ws_c/WS_C_REPORT.md](ws_c/WS_C_REPORT.md)
- [ws_d/WS_D_REPORT.md](ws_d/WS_D_REPORT.md)
- [ws_e1/WS_E1_REPORT.md](ws_e1/WS_E1_REPORT.md) (includes E3)
- [ws_e2/WS_E2_REPORT.md](ws_e2/WS_E2_REPORT.md)

| workstream | idea | verdict | key number |
|---|---|---|---|
| **C** | Promote 480p -> 720p by renoising fb_720 post and refining with lx2v4 | **Mixed, leaning Win** | Riders **0/80** refines vs native 720p **5/8** on the same seeds. Best setting is s0 0.75 without projection: Laplacian variance **1.09x** fb_720 post on Washington, 0.94x on Texas. |
| **D** | Counterfactual Early / Centered / Late schedules from one schedule->conditioning warp | **Win** on controllability (Mixed on strict pass) | Midpoint shift gain **0.96 / 1.04** on beach, 0.86 / 0.74 on Cal. Ordering monotonic. No collapse. Single body in 12/12. |
| **E1** | Dense geometric proxy -> VACE (silhouette, edge or blurred RGB) | **Mixed, leaning Win** (blur) | Single body by hand: base **2/5** -> blur **5/5**. Strict pass 3/5 -> 4/5. Timing and LPIPS-T unchanged. |
| **E2** | Actor-centric canonical stabilization | **Negative** | Carrier is 55-82 % of frame height, so the 2.2x window *shrinks* the actor (0.58x / 0.70x). The tightest fit gives 1.04x / 1.27x zoom, with HF energy 0.76x / 0.86x of full-frame and riders not reduced. |
| **E3** | Stage-4 geodesic tau -> J-3way regional wave | **Promising pilot** (1 clip) | Beach s0: smooth single-body wave, strict pass, fixes the outbound double. The s23 rider is not fixed. |

## WS-C: constrained 480p -> 720p latent refinement
- **Method.** VAE-encode `fb_720 post` of the accepted 480p morph, renoise it to sigma0, and denoise at 1280x720 with the shot's own VACE conditioning (lx2v4). An optional Gaussian low-pass latent projection (LP) can pull the result toward the init.
- **Riders.**
  - Refines: 0/40 in round 1 and 0/40 in the probe.
  - Native 720p from noise on the same seeds: Washington 3 riders + 1 hybrid out of 4; Texas 2 riders + 1 ghost + 1 late out of 4.
- **Probe result.** sigma0 0.75 without projection is the first setting above both baselines on Washington: Laplacian variance 1.09x post and 1.04x native, with a real husky face. Texas reads 0.94x, but its baseline is inflated by upscale speckle that every refine removes.
- **Projection is unnecessary.** Holding LP3 over 75 % of the steps cancels the gain (1.02x / 0.90x) and buys no structural safety.

| shot | cell | riders | Lap var vs post | low-band drift |
|---|---|---|---|---|
| uw | native 720p (4 seeds) | 3 R + 1 hybrid | 1.04 | 9.37 |
| uw | lx s0.45 LP3 (round 1 best) | 0/2 | 0.99 | 2.95 |
| uw | lx s0.75 LP3 f75 | 0/4 | 1.02 | 3.33 |
| uw | **lx s0.75 none** | **0/4** | **1.09** | 3.86 |
| tex | native 720p (4 seeds) | 2 R + 1 ghost + 1 late | 1.06 | 6.05 |
| tex | **lx s0.75 none** | **0/4** | 0.94 | 4.18 |

![WS-C sharpness](ws_c/fig_ws_c_sharpness.png)
![Washington zoom, probe](ws_c/zoom_uw_probe.png)

Next probe: sigma0 0.8-0.85, where the projection may start to matter.

## WS-D: counterfactual schedules (temporal controllability)
- **One warp re-times everything.** A single piecewise-linear warp phi re-times every time-indexed piece of the frozen recipe:
  - envelope and locks;
  - keyframe placement (keys are re-timed, not regenerated; no Qwen calls);
  - J-3way weights and endpoint anchors;
  - the Cal plate-fill window.
- **Centered is the frozen recipe bit for bit.** Its bundles are bit-identical, and the beach s0 render matches at 168 dB PSNR.
- **Measured timing follows the request.**
  - Ordering is monotonic for onset and midpoint in 4/4 clips, and for arrival in 3/4.
  - The pairwise curve L1 is 0.30-0.41, against a collapse threshold of 0.08.
  - Early and Late fail only Gradual on beach. The fixed LPIPS-T budget penalises a compressed ramp by construction, so a schedule-aware Gradual is needed.

| clip | monotonic on / mid / arr | shift gain (mid) | E_sched mean | collapse |
|---|---|---|---|---|
| beach_s0 | yes / yes / yes | 0.96 | 0.145 | no |
| beach_s1 | yes / yes / yes | 1.04 | 0.129 | no |
| cal_s15 | yes / yes / no | 0.86 | 0.280 | no |
| cal_s5 | yes / yes / yes | 0.74 | 0.289 | no |

![counterfactual schedules](ws_d/fig_counterfactual_schedules.png)
![beach strip](ws_d/strip_beach_s0.png)

## WS-E1: dense geometric proxy -> VACE (Beach, lx2v4, seeds 0,1,2,3,23)
- **The proxy.** A classical contour-landmark MLS proxy (source runner -> Qwen keys -> runner) fills the gray "generate" pixels. Masks, locks and regions are bit-identical to the frozen bundle.
- **Encodings.**
  - **blur** (Gaussian 12 px at half strength) is the winner.
  - **edge** gives 5/5 single body, but returns about 4 f early (strict pass 1/5).
  - **sil** is mixed.
- **Seed 23's double is cured by all three encodings.** Only edge makes the pop smooth, and it costs the early return.
- **No help on lx2v8.**

| arm | single body (hand) | strict pass | median peak LPIPS-T | mean timing err (f) |
|---|---|---|---|---|
| base (B5 recipe) | 2/5 | 3/5 | 0.195 | 1.1 |
| sil | 4/5 | 3/5 | 0.190 | 1.9 |
| edge | 5/5 | 1/5 | 0.219 | 3.3 |
| **blur** | **5/5** | **4/5** | 0.196 | 1.1 |
| lx2v8 | 5/5 | 1/5 | 0.241 | 1.1 |

![WS-E1](ws_e1/fig_ws_e1.png)
![s23 return](ws_e1/ws_e1_s23_return_f33-43.png)

Scorer blind spot: v1 single_body flagged 0/40 E1 clips, and structural.py flagged 2/40, both single bodies by hand. See [EVAL_V2.md](EVAL_V2.md).

## E3: geodesic tau -> J-3way wave (stretch, 1 clip)
- **Wiring.** Stage 4 skeleton tau, averaged per latent slot, offsets each token's J3 slot lookup by up to 15-25 % of the transition. The head and paws lead, and the spine lags.
- **s0.** A smooth single-body wave that removes the base outbound double. Strict pass at offsets 0.15 and 0.25. At 0.25 the hoodie stays on the lion torso for a few frames (a mild costume), so 0.15 is cleaner.
- **s23.** The rider is not fixed. Combined with edge, it is single-body but returns early.
- **Next.** Try E3 0.15 + blur on more seeds.

![E3 s0 outbound](ws_e1/ws_e3_s0_outbound_f5-17.png)

## WS-E2: actor-centric canonical stabilization (Negative)
- **The geometry rules it out.** The football carrier already spans 55-82 % of the frame height. The spec's 2.2x context window is larger than the frame, so the actor gets *smaller* on the canvas (zoom 0.58x Texas, 0.70x Washington). The tightest window that holds every edit zooms only 1.04x / 1.27x.
- **The round trip loses detail.** The canvas warp plus the inverse warp loses more detail than the zoom gains. This holds even after switching the forward warp from bilinear (v1) to LANCZOS (v2), which recovered 3-11 points.
- **Riders get no better.** c22 makes Texas worse (4/4 riders); cfit reproduces full-frame seed for seed.

| shot | arm | zoom | HF vs full | riders |
|---|---|---|---|---|
| tex | full / c22 / cfit | 1.00 / 0.58 / 1.04 | 1.00 / 0.64 / 0.76 | 2/4 / **4/4** / 2/4 |
| uwh | full / c22 / cfit | 1.00 / 0.70 / 1.27 | 1.00 / 0.64 / 0.86 | 0/4 / 1/4 / 0/4 |

![WS-E2 metrics](ws_e2/fig_ws_e2_metrics.png)

Zoom crops: [ws_e2/fig_ws_e2_zoom.png](ws_e2/fig_ws_e2_zoom.png).

## Best review videos (cluster only, `morph_runs/next_gen_opt/phase2_algorithms/`)
- **C**: `ws_c/review/{uw,tex}_3up_zoom_halfspeed_probe.mp4` (fb_720 post | refine s0.75 | native 720p)
- **D**:
  - `ws_d/ws_d_counterfactual_beach_halfspeed.mp4`
  - `ws_d/ws_d_counterfactual_football_halfspeed.mp4`
- **E1/E3**:
  - `ws_e1/ws_e1_stack_s23_halfspeed.mp4`
  - `ws_e1/ws_e1_stack_s0_halfspeed.mp4`
  - `ws_e1/ws_e3_stack_s0_halfspeed.mp4`
- **E2**: `ws_e2/review/side_{tex_s3,uwh_s0}_full_vs_canonical_halfspeed.mp4`

<!-- Copy of morph_runs/next_gen_opt/phase1_mechanisms/ws_b/WS_B_REPORT.md; relative paths (runs/, sheets/, review/) refer to that directory. -->
# Workstream B: why native 1280x720 brings riders back

Agent B, 2026-12-09. GPUs 4, 6 and 7. lx2v4 (4-step lightx2v distill LoRA, Euler, shift 5, CFG 1.0). Two shots:
- **Beach**: frontier_r2 `hf_soft_k4t50`, 49 f, round trip runner->lion->runner.
- **Washington**: `uwh_hl1_81w`, bundle w22, 81 f, player->husky.

Code is in `scripts/next_gen/ws_b_{720,bundles,latent_viz,score,report}.py` with tests in `tests/test_ws_b.py`. All outputs are in this directory.

## TL;DR
1. **The fixed-pixel hypothesis is wrong for the production path.**
   - `run_vace_anchored.load_inputs` only accepts 832x480 bundles. It resizes them to the render size: masks NEAREST, RGB LANCZOS.
   - So every dilation, erosion and envelope margin already scales 1:1 with resolution. Padding is 5.6 % of actor height at both 480p and 720p on Beach, and 6.0 % on Washington.
   - On the DiT token grid, the allowed (generate) region covers the same share of tokens at both resolutions: 25.6 vs 25.8 % on Beach, 21.8 vs 21.6 % on Washington.
   - The blank human envelope during the animal phase (the original 480p rider cause) is also the same share: 1.73 vs 1.74 actor areas on Beach.
2. **Conditioning-level fixes do not fix native 720p.** None of the following moves the Washington rider rate: margins x1.5 (B), resolution-matched locks (C), both together (D), or a resolution-matched flow shift of 7.5 (E). Washington seeds 0-3 are riders in **every** 720p cell. For a given seed, the frames are nearly identical across cells.
3. **The rider rate rises with render resolution, and the noise seed decides which runs fail.**
   - Washington riders: 832x480 **0/12**, 1040x592 **4/12**, 1152x656 1/4, 1280x720 **5/12** (seeds 0-3 and 11).
   - The failure looks the same each time. The husky is drawn as a *second* complete body beside, then under, the still-upright player from about f20-35. At 480p, the player instead crouches into a single body.
   - Beach goes the same direction with smaller effects: 0/8 solid riders at 480p, 2/8 at 720p A.
   - At a fixed resolution and seed the outcome barely depends on the conditioning, so it is decided by (seed noise, token-grid size), not by the mask geometry.
4. **Recommendation.**
   - Keep the morph generation at 832x480, the only resolution with no solid rider on any of the 12 Washington + 8 Beach seeds (1 Beach ghost double), and promote it to 720p: `fb_720 post`, or Phase 2-C constrained latent refinement that locks the 480p single-body layout early.
   - Do not invest in 720p margin or lock tuning.
   - Rider/ghost judgments need hand checks. The single-body heuristic flagged only 5 of the 31 hand-labelled riders, with 2 false positives on 57 clean runs.

## 1. What Wan2.1-VACE actually sees: zero-diffusion analysis
Files: `ws_b_latent_mask_diff.jpg` (here: ws_b_latent_mask_diff.png) (pixels vs DiT tokens, 480 vs 720, plus the token-level difference) and `ws_b_latent_metrics.json`.

Pipeline facts, verified in the code:
- **VACE mask channel.** An exact 8x8 space-to-depth: 64 channels per latent cell, so no mask information is lost at any stride. In time it is resampled with `nearest-exact` N -> (N+3)//4, so slot k carries the mask of the single pixel frame floor((k+0.5)N/T).
- **Video latents.** The inactive/reactive video latents and the bg_end anchors go through the causal VAE: slot 0 = f0, slot k = f4k-3..4k, 8 px spatial stride.
- **DiT tokens.** Patchify is 2x2, so one token = 16x16 px. That gives 52x30 tokens per slot at 480p and 80x45 at 720p.

| metric | Beach 480 | Beach 720 | Washington 480 | Washington 720 |
|---|---|---|---|---|
| actor height (px / tokens) | 358 / 22.4 | 537 / 33.6 | 336 / 21.0 | 504 / 31.5 |
| envelope padding, fraction of actor height | 0.056 | 0.056 | 0.060 | 0.060 |
| plate-fill margin, fraction of actor height | - | - | 0.042 | 0.042 |
| same margin if a bundle were built natively at 720p with the same pixels (hypothetical) | - | 0.037 | - | 0.028 |
| generate tokens, whole clip (share) | 5,191 (25.6 %) | 12,093 (25.8 %) | 7,155 (21.8 %) | 16,354 (21.6 %) |
| partly generated (boundary) tokens | 6.5 % | 7.7 % | 14.1 % | 11.5 % |
| mask edges on the 8 px VAE grid | 100 % | 28 % | 60 % | 22 % |
| key-lock tokens fully locked | 27-48 % | 38-59 % | 3-23 % | 11-34 % |
| blank envelope in the animal phase (actor areas / share of gen) | 1.73 / 33 % | 1.74 / 33 % | 0.03 / 1 % | 0.03 / 1 % |
| blank envelope in the transition (share of gen) | 38 % | 38 % | 16 % | 16 % |

Findings:
- **Margins scale.** Every margin is resolution-proportional already, because the bundle is NEAREST-upscaled. A natively built 720p bundle with the same pixel values would shrink margins to 2/3, but that path does not exist.
- **Boundary misalignment is real but harmless.**
  - At 720p the 480p bundle's 8 px-snapped edges land off the 8 px grid: 28 % / 22 % aligned instead of 100 % / 60 %.
  - Boundary tokens change by only about 1-2 points, and the mask channel is exact.
  - Locks are *cleaner* at 720p: more fully-locked tokens.
- **Single-frame key locks are weak at both resolutions (not 720p-specific).**
  - Beach f13, f21 and f37 and Washington f68 and f80 are not the frame the mask channel samples for their slot (it samples f16, f24, f39, f67, f79).
  - These locks therefore reach the DiT only through the 4-frame VAE mix of their slot. This holds equally at both resolutions.
- **Softness.**
  - At 720p every locked pixel and the bg_end human anchor are LANCZOS-upscaled 480p content. The Laplacian variance of an upscaled frame is 0.81x that of the real 720p broadcast frame.
  - Cell C replaces this, for Washington, with the real 720p source: frame-0 Laplacian variance goes 136 -> 150, the real value. The keys get a Qwen-Image-Edit Lightning 720p refinement, but at strength 0.5 that is near-identity (+3-7 % Laplacian variance, mean |diff| 1.3-1.7). Beach has no 720p original, so beach C changes only the keys.
- **Noise level.**
  - The lx2v4 sigmas are [1, .910, .717, .024].
  - At 720p, by the SD3 resolution argument (sqrt of the 2.25x pixel ratio), shift 5 acts like 480p sigmas [1, .870, .629, .016], a *less noisy* trajectory.
  - Shift 7.5 at 720p restores the 480p-equivalent schedule (cell E).

## 2. Controlled factorial (native renders, identical seeds, lx2v4, CFG 1.0)
Cells:
- **c480**: 832x480 control.
- **A**: 1280x720 with the current (copied) bundle.
- **B**: all pixel margins x1.5. Covers envelope padding, shadow dilation, key-lock erosion, k1 erosion, the football runner dilation of the animal-phase envelope, and the plate-fill footprint margin. `ws_b_bundles.py margins`; at scale 1.0 it reproduces both original bundles bit-exactly.
- **C**: resolution-matched locks (`ws_b_bundles.py match`).
- **D**: B + C.
- **E**: A with flow shift 7.5.
- **M**: 1040x592.
- **H**: 1152x656.

M and H are resolution dose-response probes. Seeds 4-7 (Beach c480/A/B) and 4-11 (Washington c480/A/M) were added for power.

Agent A's CFG study is still running. lx2v4 is CFG-free, so no CFG confirmation cell was added.

Labels come from the dense hand-check sheets `sheets/dense_<shot>_<cell>.jpg`: Beach f10-40 every 2 frames, Washington f20-65 every 3 frames. The labels are:
- **rider**: a solid second body on, over or beside the animal on >= 2 sampled frames.
- **ghost**: a semi-transparent second body (a cross-dissolve double).

Per-run notes are in `hand_check.json`. The eval bench scored the runs exactly as Step 1 did (`credibility.summarize`, strict schema, single_body, LPIPS-T, R3). 720p runs are scored on the 720p tasks from `credibility.make_task_720`: the real 720p source for Washington, the bicubic upscale for Beach.

| shot | cell | setting | n | riders (hand) | + ghost doubles | any double | strict pass | single_body flag | LPIPS-T leg peak | R3 LPIPS | end DINO |
|---|---|---|---|---|---|---|---|---|---|---|---|
| beach | c480 | 832x480 control | 8 | **0/8** | 1 | 1/8 | 1/8 | 0/8 | 0.222 | 0.040 | 0.901 |
| beach | M | 1040x592 | 4 | **0/4** | 2 | 2/4 | 2/4 | 0/4 | 0.233 | 0.037 | 0.915 |
| beach | H | 1152x656 | 4 | **0/4** | 2 | 2/4 | 1/4 | 0/4 | 0.236 | 0.035 | 0.917 |
| beach | A | 1280x720 (current) | 8 | **2/8** (s2,3) | 1 | 3/8 | 1/8 | 0/8 | 0.245 | 0.035 | 0.923 |
| beach | B | 720 + margins x1.5 | 8 | **0/8** | 3 | 3/8 | 3/8 | 0/8 | 0.221 | 0.035 | 0.923 |
| beach | C | 720 + matched locks | 4 | **2/4** (s2,3) | 0 | 2/4 | 0/4 | 0/4 | 0.235 | 0.035 | 0.924 |
| beach | D | 720 + margins x1.5 + matched locks | 4 | **0/4** | 1 | 1/4 | 2/4 | 0/4 | 0.239 | 0.035 | 0.918 |
| beach | E | 720 + flow shift 7.5 | 4 | **1/4** (s3) | 1 | 2/4 | 0/4 | 0/4 | 0.251 | 0.035 | 0.925 |
| uwh | c480 | 832x480 control | 12 | **0/12** | 0 | 0/12 | 0/12 | 0/12 | 0.178 | 0.066 | 0.990 |
| uwh | M | 1040x592 | 12 | **4/12** (s10,5,7,8) | 0 | 4/12 | 0/11 | 1/11 | 0.179 | 0.067 | 0.991 |
| uwh | H | 1152x656 | 4 | **1/4** (s1) | 0 | 1/4 | 0/4 | 2/4 | 0.185 | 0.062 | 0.992 |
| uwh | A | 1280x720 (current) | 12 | **5/12** (s0,1,11,2,3) | 0 | 5/12 | 0/12 | 0/12 | 0.180 | 0.057 | 0.993 |
| uwh | B | 720 + margins x1.5 | 4 | **4/4** (s0,1,2,3) | 0 | 4/4 | 0/4 | 2/4 | 0.188 | 0.058 | 0.993 |
| uwh | C | 720 + matched locks | 4 | **4/4** (s0,1,2,3) | 0 | 4/4 | 0/4 | 0/4 | 0.189 | 0.052 | 0.994 |
| uwh | D | 720 + margins x1.5 + matched locks | 4 | **4/4** (s0,1,2,3) | 0 | 4/4 | 0/4 | 2/4 | 0.182 | 0.053 | 0.994 |
| uwh | E | 720 + flow shift 7.5 | 4 | **4/4** (s0,1,2,3) | 0 | 4/4 | 0/4 | 0/4 | 0.185 | 0.057 | 0.993 |

Columns:
- riders = hand-labelled solid second body.
- strict pass / single_body flag = eval bench, out of the scored runs. uwh_M_s11 is unscored: its out.mp4 was written after the scorer stopped.

![factorial](fig_ws_b_factorial.png)

Reading the table:
- **Washington.**
  - Every 720p cell (A-E) has the same riders. Seeds 0-3 are riders in A, B, C, D and E, and the per-seed frames are nearly identical across cells (`sheets/uwh_s*.jpg`).
  - Over 12 seeds at 720p, s0-3 and s11 are riders and s4-10 are clean.
  - 832x480 is clean on all 12 seeds. 1040x592 is *not* clean: 4/12 riders (s5, s7, s8, s10), with a different seed set than 720p.
  - So conditioning geometry, lock sharpness and noise shift do not decide the outcome. The initial noise, on a token grid larger than 480p, does.
- **Beach.**
  - 720p (A) gives solid riders on the return (f34-38, the runner standing over the lion) on 2/8 seeds, plus a ghost double on 1/8. 480p has 0/8 riders and 1/8 ghost.
  - Matched locks (C) change nothing.
  - Margins x1.5 (B, D) turn the solid riders into ghost doubles (a runner and lion cross-dissolve), so the any-double rate does not improve (B: 3/8 ghosts).
  - Flow shift 7.5 (E) leaves 1/4 riders.
  - At 1040x592 and 1152x656 there are no solid riders but 2/4 ghost doubles.
- **Metrics.**
  - The single-body heuristic caught 5/31 hand-labelled riders, all on Washington, with 2/57 false positives. It caught none of the Beach return riders.
  - LPIPS-T, R3 and DINO barely move between cells.
  - Strict pass is 0 for every Washington cell: football fails Gradual / OnTime / spill by construction, as in Step 1.
  - The structural failure is invisible to the strict metrics. This is the same lesson as the Beach 720p audit (seed 3's double lion).

## 3. Diagnosis
- **Ruled out, by measurement or by a controlled cell:**
  - fixed-pixel margins shrinking at 720p (they do not shrink);
  - token-grid misalignment of the masks (exact 8x8 space-to-depth; locks are cleaner at 720p);
  - a bigger relative blank envelope (identical share);
  - soft (upscaled) locks and anchors (C, D);
  - the resolution-dependent noise level (E).
- **What remains is the generator's behaviour on a larger token grid:**
  - The same bundle at 1280x720 is a 75.6k-token sequence (80x45x21); at 1040x592 it is 50.5k, at 480p 32.8k.
  - The actor spans 31.5 tokens at 720p, 26 at 592p and 21 at 480p.
  - With conflicting human evidence (source lock, J3 human text) and animal evidence (keys, animal text) over the same envelope, some noise seeds settle into a layout that satisfies both by drawing **two** bodies. At 480p every seed tested fuses them into one crouching body.
  - The rate rises as soon as the grid grows past 480p (0/12 -> 4/12 -> 5/12). It is a robustness loss of the 480p-tuned recipe (keys, J3 schedule, envelope timing, the 4-step distill LoRA), not a mask bug.
- **This is consistent with earlier evidence:**
  - the full50 / CFG 5.5 Beach hero720 seeds (s1 rider, s3 double lion);
  - the football native-720p regressions;
  - so the effect is not specific to the 4-step LoRA.
- **What we cannot claim:** which internal component (spatial RoPE extent, attention dilution over more tokens, the training-resolution mix of Wan or LoRA) is responsible. That needs a full40 multi-resolution control and attention probes, which were out of budget.

## 4. Verdict
- **No.** Resolution-proportional dilation (x1.5) and resolution-matched keyframe locks do not fix native 720p.
  - Washington stays at 4/4 riders on seeds 0-3 in B, C and D.
  - On Beach they either trade solid riders for ghost doubles (B/D) or change nothing (C).
- A resolution-matched flow shift (E) does not fix it either.
- An intermediate resolution is not a safe middle ground: 1040x592 had 4/12 Washington riders.
- **The fix is to keep generation at the 480p grid the recipe was tuned on**, then promote to 720p with the existing `fb_720 post` composite or with Phase 2-C constrained latent refinement. For C, lock the 480p single-body layout through the early, high-noise steps, because a larger-grid sampler is what invents the second body.
- If native 720p is ever required, it needs seed screening with a hand or structural rider check, since about 40 % of seeds fail on Washington.

## Review paths
- **Resolution side-by-side, half speed (832x480 / 1040x592 / 1280x720):**
  - `review/uwh_s0_480_vs_592_vs_720_halfspeed.mp4` (s0: clean at 480p and 592p, rider at 720p)
  - `review/uwh_s8_480_vs_592_vs_720_halfspeed.mp4` (s8: rider at 592p only)
  - `review/beach_s3_480_vs_592_vs_720_halfspeed.mp4`
- **Per-run half-speed mp4 + strip:**
  - Washington: `runs/uwh_{c480,A,M,D,E}_s0/out_halfspeed.mp4` and `strip.jpg`.
  - Beach: `runs/beach_{c480,A,B}_s3`, `runs/beach_D_s2`.
- **Hand-check sheets:** `sheets/dense_<shot>_<cell>.jpg` (per cell, all seeds) and `sheets/<shot>_s<seed>.jpg` (per seed, all cells).
- **Data:** `scores.json` (eval bench), `hand_check.json`, `factorial.json`, `ws_b_latent_metrics.json`.

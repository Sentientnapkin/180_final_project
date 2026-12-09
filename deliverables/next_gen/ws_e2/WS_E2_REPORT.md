# WS-E2: actor-centric canonical stabilization (football Texas + Washington, lx2v4, seeds 0-3)

Agent E2 (results) + final writer (report), 2026-12-09. GPU 3. Code: `scripts/next_gen/ws_e2.py` (commit 1b032db); round-trip tests in `tests/test_ws_e2.py`. 40 renders (5 arms x 2 shots x 4 seeds), all posted to 720p, scored and hand-checked.

## Verdict: **NEGATIVE**. Do not merge.

- **The premise does not hold on these shots.** The ball carrier is already **55-82 % of the frame height** in the broadcast clips. A canonical window of 2.2x carrier height (the spec's ">= 2.2-2.5x" context rule) is therefore *bigger than the frame*, so it **shrinks** the actor instead of magnifying it: zoom **0.58x** (Texas) and **0.70x** (Washington).
- **The tightest legal window (cfit)** = the smallest smooth window that still contains every edited pixel of the frozen bundle (+6 %) and >= 1.1x carrier height. It only reaches **1.04x** (Texas) and **1.27x** (Washington) zoom, far too little to buy detail.
- **Sharpness drops below full-frame in every canonical arm.** R1 HF energy at 720p, paired vs full-frame: cfit **0.76x / 0.86x**, c22 **0.64x / 0.64x** (Texas / Washington). The resampling round trip (forward warp to the canvas + inverse warp back to 720p) costs more than the small zoom gains.
- **Riders are not reduced.** cfit reproduces the full-frame failures seed for seed (Texas 2/4, Washington 0/4). c22 is worse: Texas **4/4** riders (helmet over the bull, then a player beside it), Washington 1/4.
- The only positive is timing. c22 lowers the |midpoint error| (Texas 7.3 vs 18.8 f, Washington 12.0 vs 29.0 f), but those are c22 renders that are also blurrier and more rider-prone. The onset error on Washington is -14 f in every arm, which is a measurement floor and not a difference between arms.

## Method (summary; full detail in the `ws_e2.py` docstring)
1. **Track the carrier.** Carrier bbox per frame from the task runner mask. The centre is smoothed with a Gaussian (sigma 3 f) and the height with sigma 6 f.
2. **Canonical window.** 832:480 aspect, centred on the smoothed carrier. There are three arms:
   - **full**: the frozen full-frame recipe, followed by fb_720 post.
   - **c22**: window = 2.2x carrier height, never clamped. Off-frame area becomes preserved padding.
   - **cfit**: the tightest window as defined above, clamped inside the frame.
3. **Canonical bundle.** The frozen bundle (tex b6; uwh w22, rebuilt bit-exactly) is warped frame by frame into the canvas:
   - preserve pixels come from the real 720p source;
   - masks and regions use NEAREST;
   - RGB under the generate mask is reset to 128;
   - j3 weights, prompts and timing are unchanged.
4. **Render** with lx2v4 (CFG 1, 4 steps) at 832x480. WS-B showed that the 480p grid avoids riders.
5. **Inverse warp** (LANCZOS) into the 720p broadcast. Composite inside the frozen corridor with fb_720 post's feather-27 shadow matte, and paste the real tracked defenders back (`fb_defenders`, Texas). The post step is identical for every arm.

| arm | Texas zoom (mean / min-max) | Washington zoom | context / carrier height | padding share |
|---|---|---|---|---|
| c22 | 0.58 (0.54-0.61) | 0.70 (0.60-0.83) | 2.2 | 66 % / 53 % of canvas |
| cfit | 1.04 (1.00-1.10) | 1.27 (1.11-1.56) | 1.22 | 0 % |

## LANCZOS vs bilinear (v1 -> v2)
- **v1 problem.** v1 used a **bilinear** forward warp into the canvas. That softened the canonical conditioning below what the full-frame path receives: its own LANCZOS resize inside `load_inputs`.
- **Measured ceiling.** `resampling_ceiling.json` measures the 720p round-trip HF energy of the source itself. Texas: full 41.2, cfit 30.1, c22 15.6, against 55.6 for the real source. Washington: 23.2 / 20.5 / 11.4, against 29.8. The generator then matched that softness.
- **v2 fix.** v2 switched the forward warp to **LANCZOS** (`cv2.INTER_LANCZOS4`) and re-rendered c22 and cfit (16 jobs). This recovered 3-11 points of paired HF:
  - cfit: 0.69 -> 0.76 (Texas) and 0.77 -> 0.86 (Washington);
  - c22: 0.61 -> 0.64 and 0.60 -> 0.64.
- **Outcome.** The verdict does not change. Riders were identical between v1 and v2, seed for seed. The v1 arms stay in the table as `*lin`.

## Results (v2; `ws_e2_table.md`, 720p finals, hand check `hand_check.json`)
| shot | arm | actor zoom vs full | R1 HF energy (720p) | HF vs full (paired) | riders (eye) | onset err f | midpoint err f | E_schedule | spill_cam % | structural flag |
|---|---|---|---|---|---|---|---|---|---|---|
| tex | full | 1.00 | 33.8 | 1.00 | 2/4 | 2.0 | 18.8 | 0.421 | 25.2 | 0/4 |
| tex | c22 | 0.58 | 21.6 | 0.64 | **4/4** | 5.5 | 7.3 | 0.403 | 23.5 | 2/4 |
| tex | cfit | 1.04 | 25.8 | 0.76 | 2/4 | 1.8 | 16.3 | 0.425 | 25.2 | 0/4 |
| tex | c22lin (v1) | 0.58 | 20.5 | 0.61 | 4/4 | 5.3 | 5.5 | 0.404 | 23.5 | 1/4 |
| tex | cfitlin (v1) | 1.04 | 23.3 | 0.69 | 2/4 | 2.5 | 17.0 | 0.429 | 25.2 | 0/4 |
| uwh | full | 1.00 | 21.7 | 1.00 | 0/4 | 14.0 | 29.0 | 0.459 | 2.3 | 3/4 |
| uwh | c22 | 0.70 | 13.7 | 0.64 | 1/4 | 14.0 | 12.0 | 0.229 | 2.6 | 4/4 |
| uwh | cfit | 1.27 | 18.6 | 0.86 | 0/4 | 14.0 | 22.5 | 0.341 | 0.6 | 3/4 |
| uwh | c22lin (v1) | 0.70 | 12.9 | 0.60 | 1/4 | 14.0 | 11.3 | 0.231 | 2.6 | 4/4 |
| uwh | cfitlin (v1) | 1.27 | 16.7 | 0.77 | 0/4 | 14.0 | 21.5 | 0.351 | 0.8 | 3/4 |

Notes on the table:
- **Source HF energy** in the same region: Texas 55.6, Washington 29.8.
- **Error columns** are mean |error| over the 4 seeds; signed per-seed values are in `ws_e2_table.md`.
- **Rider labels:**
  - "Rider" means a second human body beside, behind or on the animal at the same time.
  - The Washington "costume" hybrids (a husky in a jersey or helmet, a player torso on husky legs) are single bodies, not riders. They appear in every arm.
- **Structural flags** fire on Washington in all arms, including full. They come from the husky-end false positives documented in Eval v2.

![metrics](fig_ws_e2_metrics.png)

## Why it fails
- **Shot geometry.** The speed study's context rule assumed a small actor in a wide frame. On broadcast highlight crops, the actor already fills most of the frame height. At 2.2x context there is no head-room to zoom into, and cfit's smaller zoom gains are outweighed by the resampling loss.
- **Riders are driven by the noise seed, not by framing.** This matches WS-B: at the 480p grid, the seed and recipe decide them. c22 adds riders on Texas because the actor is smaller on the canvas (fewer tokens per body), which is the opposite of what we wanted.

## Figures and review paths
- Figures (repo `deliverables/next_gen/ws_e2/`):
  - `fig_ws_e2_metrics.png` (v2);
  - `fig_ws_e2_zoom.png` (720p actor crops; rows = arms);
  - `fig_ws_e2_canvas_tex_c22.png`, `fig_ws_e2_canvas_uwh_cfit.png` (canonical canvas previews).
- Review videos (cluster, `morph_runs/next_gen_opt/phase2_algorithms/ws_e2/`):
  - `review/side_tex_s3_full_vs_canonical_halfspeed.mp4`, `review/side_uwh_s0_full_vs_canonical_halfspeed.mp4` (full | c22 | cfit, half speed);
  - `runs/<shot>_<arm>_s<seed>/{final720.mp4, final720_halfspeed.mp4, strip.jpg, out.mp4}`.
- Hand-check sheets and canvases: `sheets/riders_{tex,uwh}.jpg`, `previews/canvas_<shot>_<arm>.jpg`.
- Data:
  - `scores.json` (v2) and `scores_v1lin.json`;
  - `hand_check.json` and `hand_check_v1lin.json`;
  - `prep_summary.json` (zoom / padding);
  - `resampling_ceiling.json`;
  - `ws_e2_table.{md,json}`.

## Reproduce
```
cd scripts; $RT -m next_gen.ws_e2 prep; source env_gpu.sh G; $RT -m next_gen.ws_e2 render --gpu G > ws_e2/logs/worker.log 2>&1
$RT -m next_gen.ws_e2 post; $RT -m next_gen.ws_e2 score --device cuda; $RT -m next_gen.ws_e2 table   # + sheets / side / zoom
```

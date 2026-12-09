# Phase 1: Mechanisms (WS-A, WS-B)

Both workstreams are diagnostic. They explain *why* the recipe behaves as it does and feed the Phase 2 design. Full reports: [ws_a/WS_A_REPORT.md](ws_a/WS_A_REPORT.md), [ws_b/WS_B_REPORT.md](ws_b/WS_B_REPORT.md).

| workstream | question | verdict | key number |
|---|---|---|---|
| **A** | Why does 4-step lx2v4 (CFG-free) beat 40-step full40? | **Finding:** the distillation prior is the cause. CFG amplifies the failure but does not cause it. | Beach, any structural failure: full40 **5/5 at every CFG (1-5.5)**; lx2v4 **1/5** (mild); lx2v8 5/5 clean |
| **B** | Why does native 720p bring riders back? | **Finding:** resolution or token-grid size, not mask geometry. Conditioning fixes are **Negative**. | Washington riders: 480p **0/12**, 592p 4/12, 720p **5/12**. Margins x1.5, matched locks and shift 7.5 still give 4/4. |

## WS-A: distillation prior > CFG > step count
- **Lowering CFG on full40 changes the kind of failure, not the rate.**
  - CFG 1 gives ghosts (5/5), and CFG >= 2.5 gives crisp doubles or centaurs.
  - Peak LPIPS-T rises monotonically with CFG: 0.225 -> 0.258, against lx2v4 at 0.212.
- **Distillation is the factor.**
  - The same LoRA at 8 steps (lx2v8) is clean on 5/5 beach seeds.
  - The base model on lx2v4's own sampler (Euler, shift 5) still doubles at 12 steps (4/5) and at 40 steps (1/5, with 4/5 late returns).
- **The second body is committed early.** In the x0-hat trajectory it is visible by **sigma >= 0.91** (step 5-10 of 40) and never removed afterwards. lx2v4's very first prediction is already a single blurry animal (a mode-seeking prior).
- **Tau context-scale schedules are not a fix.** They are mixed on full40 and harmful on lx2v4 (clean seeds 4/5 -> 2/5), because a high early scale pins the source human.
- **CFG 2.5 on lx2v4** re-adds small doubles (2/5).

| beach full40 CFG | 1 | 1.5 | 2.5 | 3.5 | 5 | 5.5 | lx2v4 |
|---|---|---|---|---|---|---|---|
| double / rider / centaur | 1/5 | 2/5 | 5/5 | 3/5 | 5/5 | 5/5 | 1/5 (mild) |
| ghost / mush | 5/5 | 5/5 | 1/5 | 0/5 | 0/5 | 0/5 | 0/5 |

![CFG sweep](ws_a/fig_ws_a_cfg_sweep.png)
![x0-hat evolution, beach s0](ws_a/ws_a_denoising_evolution.png)

Cal x0-hat (rider grows with CFG): [ws_a/ws_a_denoising_evolution_cal_s0.png](ws_a/ws_a_denoising_evolution_cal_s0.png)

**Implications:**
- Keep the distilled LoRA at CFG 1.
- Use no tau schedule.
- Intervene at sigma >= 0.9, through layout or structure conditioning. WS-E1 does exactly this.

## WS-B: 720p riders come from the token grid, not the masks
- **No diffusion is needed to reject the fixed-pixel hypothesis.**
  - Bundles are NEAREST-upscaled, so every margin is resolution-proportional (padding is 5.6 % of actor height at both 480p and 720p).
  - The generate share of DiT tokens is the same at both resolutions (25.6 vs 25.8 %).
  - The VACE mask channel is an exact 8x8 space-to-depth.
- **The factorial (lx2v4, CFG 1, Beach + Washington) rules out conditioning fixes.**
  - Margins x1.5, resolution-matched locks, both together, and flow shift 7.5 do **not** move the Washington rider rate. Seeds 0-3 are riders in every 720p cell.
  - The rate rises with grid size: 0/12 -> 4/12 -> 5/12.
  - On Beach, margins x1.5 trade solid riders for ghost doubles.
- **Recommendation:** generate at 832x480 and promote to 720p afterwards (fb_720 post, or the WS-C refine). If native 720p is ever needed, it needs seed screening (about 40 % of Washington seeds fail).
- **Metric blind spot:** the v1 single-body heuristic caught 5 of 31 hand-labelled riders. This motivated structural.py in Eval v2.

| Washington cell | 480p | 592p | 720p A | B margins x1.5 | C matched locks | D B+C | E shift 7.5 |
|---|---|---|---|---|---|---|---|
| riders (hand) | **0/12** | 4/12 | **5/12** | 4/4 | 4/4 | 4/4 | 4/4 |

![factorial](ws_b/fig_ws_b_factorial.png)
![latent mask diff](ws_b/ws_b_latent_mask_diff.png)

## Review videos (cluster only, `morph_runs/next_gen_opt/phase1_mechanisms/`)
- **WS-A** (`ws_a/review/`):
  - `beach_s0_cfg1_cfg5.5_lx2v4_lx2v8_halfspeed.mp4`
  - `cal_s0_cfg1_cfg5_lx2v4_lx2v8_halfspeed.mp4`
  - `beach_s2_sampler_isolation_halfspeed.mp4`
- **WS-B** (`ws_b/review/`):
  - `uwh_s0_480_vs_592_vs_720_halfspeed.mp4`
  - `uwh_s8_480_vs_592_vs_720_halfspeed.mp4`
  - `beach_s3_480_vs_592_vs_720_halfspeed.mp4`

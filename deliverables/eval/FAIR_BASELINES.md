# Fair, matched-conditioning baselines (credibility run, Step 2)

This file supersedes `BASELINE_COMPARISON.md`. That one was a biased re-cut of the Exp 1 clips, which were picked partly as failure examples.

- **Full report:** `morph_runs/eval_framework/credibility_run/step2_fair_baselines/FAIR_BASELINE_REPORT.md`; data in `fair_baselines.json`.
- **Code:** `scripts/eval_bench/baselines/`.

## Setup

**Tasks:**
- **T1 beach:** 49 f, runner → lion → runner.
- **T2 cal:** 81 f, player → golden bear.
- **T3 tex:** 81 f, longhorn → player, with the same real-defender paste for every arm.

**Rendering:**
- Every arm renders at 832×480 on the same source window, with the same held source endpoints and the same negative prompt.
- Seeds are **exactly 0–3**, one attempt each, with no retries or screening.
- Every render is scored with `eval_bench/score.py` twice:
  - **native**;
  - **uniform R3 composite:** the bench R3 is built from the source mask only and is identical for every arm, so no method's own envelope is used.

**Pass** is the pre-registered strict conjunctive schema: Complete ∧ Return (beach only) ∧ SingleBody ∧ Gradual ∧ OnTime ∧ Preserved.

| Arm | What it is |
|---|---|
| B0 | Cross-dissolve control (deterministic alpha blend along the schedule) |
| B1 | Wan2.1-FLF2V-14B chain over the same anchor keyframes |
| B2 | Vanilla Wan2.1-VACE-14B + binary temporal locks + animal reference |
| **B3** | Vanilla VACE + **our exact intermediate keyframes**. No plate-fill / T-v2 envelope, J-3way or bg_end anchoring |
| **B4** | **Ours**, frozen recipe, full 40 steps, no LoRA |
| **B5** | **Ours**, lightx2v 4-step LoRA + torch.compile (seeds 4–15 extra, used only for the equal-time view) |
| B6 | Ditto / Lucy-Edit: not run (see the note below) |

## View 1: single sample (seeds 0–3, uniform R3 composite)

- **Pass:** strict / recalibrated schema (`CALIBRATION_AND_HUMAN_PROTOCOL.md`).
- **Conds:** mean schema conditions met, out of 6.
- **LPIPS-T:** peak in-leg value on the subject crop (lower is smoother).
- **R3 LPIPS:** background repaint, native view (lower is better).

| Task | Arm | Pass (strict / recal) | Conds | LPIPS-T crop | E_sched | R3 LPIPS (native) | Spill % (native) |
|---|---|---|---|---|---|---|---|
| beach | B0 | 0/4 / 0/4 | 5.00 | 0.180 | 0.116 | 0.019 | 0.0 |
| beach | B1 | 0/4 / 0/4 | 4.75 | 0.385 | 0.162 | 0.102 | 29.5 |
| beach | B2 | 0/4 / 0/4 | 3.25 | 0.192 | 0.504 | 0.093 | 16.5 |
| beach | **B3** | 0/4 / 0/4 | **4.00** | 0.251 | 0.166 | 0.079 | 4.9 |
| beach | **B4** | 0/4 / 0/4 | **4.50** | 0.247 | 0.150 | 0.030 | 0.3 |
| beach | **B5** | **3/4 / 3/4** | **5.75** | **0.215** | **0.144** | **0.029** | 0.1 |
| cal | B0 | 0/4 / 0/4 | 4.00 | 0.332 | 0.326 | 0.089 | 62.2 |
| cal | B1 | 0/4 / 0/4 | 3.75 | 0.466 | 0.466 | 0.324 | 82.5 |
| cal | B2 | 0/4 / 0/4 | 1.25 | 0.481 | 0.887 | 0.544 | 92.6 |
| cal | **B3** | 0/4 / 0/4 | **3.50** | 0.381 | 0.448 | 0.284 | 83.6 |
| cal | **B4** | 0/4 / 0/4 | **3.75** | 0.337 | 0.356 | **0.075** | 47.7 |
| cal | **B5** | 0/4 / 0/4 | **3.25** | **0.327** | **0.315** | 0.083 | 66.2 |
| tex | B0 | 0/4 / 0/4 | 4.00 | 0.241 | 0.430 | 0.015 | 3.4 |
| tex | B1 | 0/4 / 0/4 | 3.75 | 0.390 | 0.342 | 0.414 | 60.4 |
| tex | B2 | 0/4 / 0/4 | 2.75 | 0.342 | 0.442 | 0.601 | 91.6 |
| tex | **B3** | 0/4 / 0/4 | **3.50** | 0.272 | **0.336** | 0.396 | 91.8 |
| tex | **B4** | 0/4 / 0/4 | **3.75** | 0.262 | 0.429 | 0.142 | 79.7 |
| tex | **B5** | 0/4 / 0/4 | **4.00** | **0.252** | 0.464 | **0.135** | 83.5 |

**Task-macro pass rate (composite):** B0–B4 0.00, **B5 0.25**.

## View 2: equal N (best of 4, seeds 0–3)

Best seed = most conditions met (composite), then lowest LPIPS-T. These best seeds are the Step 2 clips in the human deck.

| Task | B0 | B1 | B2 | **B3** | **B4** | **B5** |
|---|---|---|---|---|---|---|
| beach pass@4 | 0 (SingleBody) | 0 (Gradual) | 0 (Complete, OnTime) | 0 (Gradual) | 0 (Gradual) | **1 (s0, none failed)** |
| cal pass@4 | 0 | 0 | 0 | 0 (Gradual, OnTime) | 0 (SingleBody, Gradual) | 0 (SingleBody, Gradual) |
| tex pass@4 | 0 | 0 | 0 | 0 (SingleBody, Gradual) | 0 (Gradual, OnTime) | 0 (Gradual, OnTime) |

## View 3: equal wall-clock (warm diffusion GPU-seconds)

The budget is one warm sample of the reference arm. In that budget, B5 (lx2v4, 12.7 s beach, ~22 s football) gets as many seeds as fit, capped at 16.

| Task | Reference arm (1 sample) | Budget s | B5 N in budget | B5 pass@N, strict (recal) | Reference pass |
|---|---|---|---|---|---|
| beach | B4 / B3 / B2 / B1 | 222 / 203 / 203 / 171 | 16 / 16 / 16 / 13 | 1: 7/16 pass (**8/16** recal) | 0 |
| cal | B4 / B3 / B2 / B1 | 392 / 384 / 386 / 230 | 16 / 16 / 16 / 10 | 0 (0/16) | 0 |
| tex | B4 / B3 / B2 / B1 | 381 / 388 / 379 / 230 | 16 / 16 / 16 / 10 | 0 (0/16) | 0 |

Cold start (SAM 2 + plate + keys + load + compile) is about 370 s for B5 and 430–710 s for the full-step arms.

## Ours vs B3: do our keyframes alone explain the gain?

B3 gets the same keyframes as ours, but none of our envelope / plate-fill / J-3way machinery.

- **Beach: no, the keys alone do not explain it.**
  - B3 passes 0/4 and meets 4.00/6 conditions.
  - Ours meets 4.50/6 (B4, full40) and 5.75/6 (B5, 3/4 pass).
  - B3's background repaint is 2.7× ours (R3 LPIPS 0.079 vs 0.029–0.030).
- **Cal and tex: no arm passes**, so the evidence there is partial.
  - Ours beats B3 on LPIPS-T, on background preservation (R3 LPIPS 0.08 vs 0.28 on cal; 0.14 vs 0.40 on tex), and on conditions met for tex.
  - B3 has better timing on tex (E_sched 0.336 vs 0.43–0.46).
  - The multi-body flag fires on 4/4 B5 runs on cal. The schema's SingleBody check is the weak point there.
- **What the keyframes do provide:** B3 vs B2 shows they carry most of the "morph happens at all" signal. Without them, vanilla VACE mostly never transforms (beach ŝ peak 0.05).

![Failure rate per schema condition](fig_fair_failure_modes.png)

Qualitative strips, seed shown = best of 4:
- [beach](fig_fair_qualitative_beach.jpg)
- [cal](fig_fair_qualitative_cal.jpg)
- [tex](fig_fair_qualitative_tex.jpg)

## B6 (Ditto / Lucy-Edit)

Not run, because no weights are cached offline:
- `ditto_local.safetensors` is not anywhere under `/data/backups/rganapa` or `/mnt/archive`;
- there are no Lucy-Edit weights in `.cache/hf_new` or the archive HF hub. Only the diffusers pipeline code is installed.

HF is offline and downloads were not allowed, so tuned third-party video editors remain a known gap in this comparison.

## Caveats

- **Not bit-exact:** B4 and B5 are rendered with the persistent engine (`speed/anchored.py` AnchoredRenderer), a re-implementation of the CLI pipeline.
  - Beach B4 s0 vs the original CLI render of the same seed is PSNR 26.5 dB, the same order as run-to-run noise.
  - Numbers here describe the engine renders, not the shipped finals.
- **Resolution:** all arms are 832×480. The shipped finals (cal native 720p, tex b6 s4 upscaled) are scored separately in `FOOTBALL_FINALS.md`.
- **Football:** every arm fails strict Gradual and mostly OnTime under both the strict and the recalibrated schema. On football the schema does not separate the methods, so human ratings (Part B pairwise) are the decisive test there.
- **R3 LPIPS in the composite view:** about 0.02 is the H.264 re-encode floor.
- **Upstream stage costs:** the cal measurements are reused as the estimate for every task, so beach cold start is a lower bound.
- **Sample size:** 4 seeds per arm per task. The B5 beach pass rate over 16 seeds is 7/16 (strict), which is a more stable estimate than 3/4.

# Fair baselines: Track 1 (prompt-only / naive) vs Track 2 (matched conditioning)

This file supersedes `BASELINE_COMPARISON.md`. The new top section (2026-12-10) adds the frontier / naive editors (Track 1), VBench-style external metrics and hand-checked body counts. The Step 2 matched-conditioning detail follows unchanged below it.

- **Data:** `morph_runs/eval_framework/credibility_run/frontier_baselines/`: `FRONTIER_REPORT.md`, `frontier_scores.json`, `hand_check.json` plus `hand_check_sheets/`. Step 2 data is in `step2_fair_baselines/`.
- **Code:**
  - `scripts/eval_bench/vbench_style.py` (VBench metrics);
  - `scripts/eval_bench/baselines/frontier_score.py` (Track 1 scoring, report, grids);
  - `scripts/eval_bench/score_tier2.sh` (commercial drop folder).
- **Tests:** `tests/test_vbench_style.py`.

## Verdict

- **No Track 1 editor passes a single clip.** That holds for all 72 Track 1 clips (6 arms × 3 tasks × seeds 0-3), under the strict schema, in both the Raw Output and the Post-Composited view, and under Eval v2 on football.
  - Task-macro checks met (of 6), Raw / Post-Composited:
    - Track 1: 2.08-3.25 / 2.08-3.67;
    - **ours (B5): 3.83 / 4.33.**
- **Why they fail is structural, not a tuning problem.**
  - **Lucy-Edit 1.1 and Ditto edit the whole clip from frame 0.** The subject is swapped (or left alone) for all 49/81 frames, so there is no gradual morph and no human endpoint. On beach there is no return either: a single-prompt editor cannot ask for one.
  - **On tex no Lucy / Ditto clip ever shows a longhorn.** They restyle the jerseys instead.
  - **Per-frame Qwen-Image-Edit has no temporal model.** Each wording level pops to a new identity and pose (12/12 clips).
  - **Ditto (global) adds a second animal next to an unchanged human** in 6/12 clips.
- **Matched conditioning on a newer backbone does not close the gap.** Wan2.2-VACE-Fun-A14B is our B2/B3 conditioning on the newer two-expert model. Q ran it as a backbone-upgrade check, so it is not strictly prompt-only.
  - **B2-style:** a no-op (never transforms) on 4/4 beach and 2/4 cal clips.
  - **B3-style (+ our keys):** morphs, but hands off through two bodies on 4/4 tex clips.
  - **Both:** checks met are no better than Wan2.1 B2/B3 (task-macro 2.67 / 3.25 raw vs 2.75 / 3.33).
- **The hand check corrects our own numbers too.**
  - B5 beach passes the strict schema on 3/4 seeds. By eye, s0 has a transient double (a ghosted runner beside the lion, f10-12), so **2/4 are clean passes**.
  - B5 also has rider-like or dissolve-like two-body phases on cal s2 and s3 and on tex s0 and s1: **5/12 B5 clips** in total.
  - B3 has 7/12 such clips.
  - The automatic multi-body flag missed most of these: it flags 0/4 on B5 beach and 0/4 on Ditto-global beach (where 2 clips have a second lion).
- **VBench-style metrics do not separate morphs from non-morphs.** They reward clips that change little:
  - **Background consistency.** Static whole-clip edits (Lucy, Ditto) score near or above the source footage, while every genuine transformation scores below it. VBench's background consistency is a whole-frame CLIP similarity, so the morphing subject itself lowers it.
  - **Imaging quality (MUSIQ)** is highest for the cartoon-like Ditto-global and per-frame Qwen re-renders.
  - Treat them as quality sanity checks, not as morph-success metrics.

## Arms

**Track 1** arms are listed first.

| track | arm | conditioning | seeds | render s / clip (beach / football) |
|---|---|---|---|---|
| T1 | Lucy-Edit 1.1 (decart-ai/Lucy-Edit-1.1-Dev) | source window + one edit prompt (no locks, keys, masks or reference) | 0-3 | 20 / 33 |
| T1 | Ditto (local) (QingyanBai `ditto_local.safetensors` on Wan2.1-VACE-14B) | source window as reactive VACE video, prompt only | 0-3 | 233 / 438 |
| T1 | Ditto (global) (`ditto_global.safetensors`) | same as Ditto (local) | 0-3 | 234 / 439 |
| T1 | per-frame Qwen-Image-Edit + Lightning 8-step | each frame edited independently with a ramped (5-level) prompt | 0-3 | 196 / 320 |
| T1 | Wan2.2-VACE-Fun-A14B (B2 conditioning) | Step 2 B2 conditioning (temporal locks + animal ref), newer backbone | 0-3 | 296 / 465 |
| T1 | Wan2.2-VACE-Fun-A14B + our keys (B3 conditioning) | Step 2 B3 conditioning (+ our exact keyframes) | 0-3 | 279 / 463 |

**Track 2** is B0-B5 from Step 2, described in the detail section below.

Every clip gets the same treatment as Step 2:
- fair scorer `score.py`;
- Raw Output, plus the Post-Composited view (uniform R3 built from the source mask only; tex adds the real-defender paste);
- Eval v2 camera-compensated metrics on cal and tex;
- VBench-style metrics.

## Summary (task-macro: each task weighted equally, n = 4 seeds per task)

**Rider or double** is hand-checked: clips with a rider or a second body, out of the clips checked. Every Track 1 clip is checked, plus Track 2 B3 and B5. B0, B1, B2 and B4 are not hand-checked.

| track | arm | tasks | pass rate Raw Output | pass rate Post-Composited | checks met /6 Raw Output | checks met /6 Post-Composited | rider or double (hand) |
|---|---|---|---|---|---|---|---|
| T1 | Lucy-Edit 1.1 | 3 | 0.00 | 0.00 | 2.58 | 2.75 | 0/12 |
| T1 | Ditto (local) | 3 | 0.00 | 0.00 | 2.08 | 2.08 | 3/12 |
| T1 | Ditto (global) | 3 | 0.00 | 0.00 | 2.42 | 2.33 | 6/12 |
| T1 | per-frame Qwen-Image-Edit | 3 | 0.00 | 0.00 | 3.17 | 3.17 | 2/12 |
| T1 | Wan2.2-VACE-Fun (B2 conditioning) | 3 | 0.00 | 0.00 | 2.67 | 2.75 | 4/12 |
| T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 3 | 0.00 | 0.00 | 3.25 | 3.67 | 4/12 |
| T2 | B0 cross-dissolve | 3 | 0.00 | 0.00 | 4.00 | 4.33 | not hand-checked |
| T2 | B1 FLF2V chain | 3 | 0.00 | 0.00 | 3.58 | 4.08 | not hand-checked |
| T2 | B2 vanilla VACE | 3 | 0.00 | 0.00 | 2.75 | 2.42 | not hand-checked |
| T2 | B3 VACE + our keys | 3 | 0.00 | 0.00 | 3.33 | 3.67 | 7/12 |
| T2 | **B4 Ours full40** | 3 | 0.00 | 0.00 | 3.42 | 4.00 | not hand-checked |
| T2 | **B5 Ours lx2v4** | 3 | 0.25 | 0.25 | 3.83 | 4.33 | 5/12 |

## Raw Output

- **R3 LPIPS:** background change in the source-background region (lower is better).
- **Spill %:** strict v1, with the Eval v2 camera-compensated value in brackets.
- **Temporal flicker:** VBench temporal_flickering (higher = less frame-to-frame change).
- **Timing err:** worst schedule-midpoint error in frames ("-" = never reaches the midpoint).
- **Auto multi-body flag:** the bench's automatic single-body heuristic.
- **Hand-checked bodies:** maximum simultaneous bodies; then clips with a rider or a double, out of clips checked.

| task | track | arm | n | pass (strict) | checks met /6 | Eval v2 pass / checks | R3 LPIPS (bg change) | spill % (v2 cam) | temporal flicker | timing err f | render s / clip | auto multi-body flag | hand-checked bodies (max; rider or double) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beach | T1 | Lucy-Edit 1.1 | 4 | 0/4 | 3.00 | - | 0.119 | 1.8 | 0.970 | 7.5 | 20 | 0/4 | 1; 0/4 |
| beach | T1 | Ditto (local) | 4 | 0/4 | 2.50 | - | 0.093 | 5.2 | 0.962 | 19.5 | 233 | 0/4 | 2; 2/4 |
| beach | T1 | Ditto (global) | 4 | 0/4 | 2.75 | - | 0.564 | 55.0 | 0.957 | - | 234 | 0/4 | 2; 2/4 |
| beach | T1 | per-frame Qwen-Image-Edit | 4 | 0/4 | 3.00 | - | 0.220 | 22.2 | 0.956 | 7.5 | 196 | 0/4 | 1; 0/4 |
| beach | T1 | Wan2.2-VACE-Fun (B2 conditioning) | 4 | 0/4 | 3.00 | - | 0.103 | 11.7 | 0.973 | - | 296 | 0/4 | 1; 0/4 |
| beach | T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 4 | 0/4 | 3.75 | - | 0.084 | 8.0 | 0.966 | 3.2 | 279 | 0/4 | 1; 0/4 |
| beach | T2 | B0 cross-dissolve | 4 | 0/4 | 5.00 | - | 0.019 | 0.0 | 0.971 | 3.5 | 0 | 4/4 | not hand-checked |
| beach | T2 | B1 FLF2V chain | 4 | 0/4 | 3.75 | - | 0.102 | 29.5 | 0.948 | 3.5 | 171 | 0/4 | not hand-checked |
| beach | T2 | B2 vanilla VACE | 4 | 0/4 | 2.75 | - | 0.093 | 16.5 | 0.973 | - | 204 | 0/4 | not hand-checked |
| beach | T2 | B3 VACE + our keys | 4 | 0/4 | 3.50 | - | 0.079 | 4.8 | 0.966 | 8.5 | 203 | 0/4 | 2; 2/4 |
| beach | T2 | **B4 Ours full40** | 4 | 0/4 | 4.50 | - | 0.030 | 0.3 | 0.973 | 2.5 | 227 | 0/4 | not hand-checked |
| beach | T2 | **B5 Ours lx2v4** | 4 | 3/4 | 5.75 | - | 0.029 | 0.1 | 0.975 | 1.0 | 13 | 0/4 | 2; 1/4 |
| cal | T1 | Lucy-Edit 1.1 | 4 | 0/4 | 2.75 | 0/4 / 3.75 | 0.171 | 44.4 (29.6) | 0.948 | 18.0 | 33 | 0/4 | 1; 0/4 |
| cal | T1 | Ditto (local) | 4 | 0/4 | 2.25 | 0/4 / 3.25 | 0.480 | 83.6 (69.0) | 0.929 | 27.0 | 438 | 3/4 | 2; 1/4 |
| cal | T1 | Ditto (global) | 4 | 0/4 | 2.50 | 0/4 / 3.50 | 0.698 | 86.9 (75.6) | 0.928 | 27.7 | 439 | 2/4 | 2; 4/4 |
| cal | T1 | per-frame Qwen-Image-Edit | 4 | 0/4 | 2.75 | 0/4 / 2.75 | 0.230 | 82.2 (53.5) | 0.950 | 15.2 | 320 | 1/4 | 2; 2/4 |
| cal | T1 | Wan2.2-VACE-Fun (B2 conditioning) | 4 | 0/4 | 2.50 | 0/4 / 3.50 | 0.558 | 94.1 (76.9) | 0.925 | 2.0 | 463 | 0/4 | 2; 1/4 |
| cal | T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 4 | 0/4 | 2.25 | 0/4 / 2.75 | 0.294 | 85.6 (66.6) | 0.940 | 8.0 | 458 | 3/4 | 1; 0/4 |
| cal | T2 | B0 cross-dissolve | 4 | 0/4 | 3.00 | 0/4 / 4.00 | 0.089 | 62.2 (76.1) | 0.944 | 13.0 | 0 | 0/4 | not hand-checked |
| cal | T2 | B1 FLF2V chain | 4 | 0/4 | 3.25 | 0/4 / 3.25 | 0.324 | 82.5 (65.4) | 0.937 | 9.8 | 230 | 0/4 | not hand-checked |
| cal | T2 | B2 vanilla VACE | 4 | 0/4 | 2.00 | 0/4 / 2.00 | 0.544 | 92.6 (79.0) | 0.906 | 10.5 | 390 | 3/4 | not hand-checked |
| cal | T2 | B3 VACE + our keys | 4 | 0/4 | 3.00 | 0/4 / 3.25 | 0.284 | 83.6 (60.4) | 0.936 | 7.5 | 384 | 2/4 | 2; 1/4 |
| cal | T2 | **B4 Ours full40** | 4 | 0/4 | 3.00 | 0/4 / 4.00 | 0.075 | 47.7 (14.3) | 0.943 | 6.5 | 392 | 1/4 | not hand-checked |
| cal | T2 | **B5 Ours lx2v4** | 4 | 0/4 | 2.75 | 0/4 / 3.75 | 0.083 | 66.1 (18.1) | 0.948 | 7.2 | 29 | 2/4 | 2; 2/4 |
| tex | T1 | Lucy-Edit 1.1 | 4 | 0/4 | 2.00 | 0/4 / 3.00 | 0.291 | 43.1 (13.5) | 0.915 | - | 33 | 0/4 | 1; 0/4 |
| tex | T1 | Ditto (local) | 4 | 0/4 | 1.50 | 0/4 / 2.50 | 0.323 | 49.3 (16.7) | 0.907 | - | 438 | 2/4 | 1; 0/4 |
| tex | T1 | Ditto (global) | 4 | 0/4 | 2.00 | 0/4 / 3.00 | 0.491 | 62.4 (38.4) | 0.860 | - | 439 | 0/4 | 1; 0/4 |
| tex | T1 | per-frame Qwen-Image-Edit | 4 | 0/4 | 3.75 | 0/4 / 3.75 | 0.243 | 56.4 (26.9) | 0.910 | 3.5 | 321 | 0/4 | 1; 0/4 |
| tex | T1 | Wan2.2-VACE-Fun (B2 conditioning) | 4 | 0/4 | 2.50 | 0/4 / 3.50 | 0.575 | 92.1 (35.3) | 0.910 | 18.5 | 466 | 2/4 | 2; 3/4 |
| tex | T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 4 | 0/4 | 3.75 | 0/4 / 4.75 | 0.413 | 93.8 (28.6) | 0.902 | 3.0 | 469 | 0/4 | 2; 4/4 |
| tex | T2 | B0 cross-dissolve | 4 | 0/4 | 4.00 | 0/4 / 5.00 | 0.015 | 3.4 (0.7) | 0.906 | 12.0 | 0 | 0/4 | not hand-checked |
| tex | T2 | B1 FLF2V chain | 4 | 0/4 | 3.75 | 0/4 / 3.75 | 0.414 | 60.4 (31.2) | 0.895 | 8.8 | 231 | 0/4 | not hand-checked |
| tex | T2 | B2 vanilla VACE | 4 | 0/4 | 3.50 | 0/4 / 3.75 | 0.601 | 91.6 (34.3) | 0.886 | 8.5 | 379 | 0/4 | not hand-checked |
| tex | T2 | B3 VACE + our keys | 4 | 0/4 | 3.50 | 0/4 / 4.50 | 0.396 | 91.8 (51.0) | 0.910 | 4.2 | 386 | 0/4 | 2; 4/4 |
| tex | T2 | **B4 Ours full40** | 4 | 0/4 | 2.75 | 0/4 / 3.75 | 0.142 | 79.7 (24.9) | 0.908 | 22.5 | 382 | 1/4 | not hand-checked |
| tex | T2 | **B5 Ours lx2v4** | 4 | 0/4 | 3.00 | 0/4 / 4.00 | 0.135 | 83.5 (24.6) | 0.915 | 20.5 | 23 | 0/4 | 2; 2/4 |

## Post-Composited (uniform R3)

| task | track | arm | n | pass (strict) | checks met /6 | Eval v2 pass / checks | R3 LPIPS (bg change) | spill % (v2 cam) | temporal flicker | timing err f | render s / clip | auto multi-body flag | hand-checked bodies (max; rider or double) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beach | T1 | Lucy-Edit 1.1 | 4 | 0/4 | 2.75 | - | 0.040 | 0.0 | 0.969 | 6.5 | 20 | 0/4 | 1; 0/4 |
| beach | T1 | Ditto (local) | 4 | 0/4 | 2.50 | - | 0.039 | 0.0 | 0.963 | 23.5 | 233 | 0/4 | 2; 2/4 |
| beach | T1 | Ditto (global) | 4 | 0/4 | 2.00 | - | 0.155 | 0.1 | 0.950 | 8.5 | 234 | 0/4 | 2; 2/4 |
| beach | T1 | per-frame Qwen-Image-Edit | 4 | 0/4 | 3.00 | - | 0.072 | 0.0 | 0.960 | 7.5 | 196 | 0/4 | 1; 0/4 |
| beach | T1 | Wan2.2-VACE-Fun (B2 conditioning) | 4 | 0/4 | 3.25 | - | 0.056 | 0.0 | 0.971 | - | 296 | 0/4 | 1; 0/4 |
| beach | T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 4 | 0/4 | 3.75 | - | 0.052 | 0.0 | 0.965 | 3.5 | 279 | 0/4 | 1; 0/4 |
| beach | T2 | B0 cross-dissolve | 4 | 0/4 | 5.00 | - | 0.020 | 0.0 | 0.971 | 3.5 | 0 | 4/4 | not hand-checked |
| beach | T2 | B1 FLF2V chain | 4 | 0/4 | 4.75 | - | 0.047 | 0.0 | 0.956 | 4.2 | 171 | 0/4 | not hand-checked |
| beach | T2 | B2 vanilla VACE | 4 | 0/4 | 3.25 | - | 0.038 | 0.0 | 0.972 | - | 204 | 0/4 | not hand-checked |
| beach | T2 | B3 VACE + our keys | 4 | 0/4 | 4.00 | - | 0.045 | 0.0 | 0.965 | 4.5 | 203 | 0/4 | 2; 2/4 |
| beach | T2 | **B4 Ours full40** | 4 | 0/4 | 4.50 | - | 0.021 | 0.0 | 0.973 | 2.5 | 227 | 0/4 | not hand-checked |
| beach | T2 | **B5 Ours lx2v4** | 4 | 3/4 | 5.75 | - | 0.021 | 0.0 | 0.975 | 1.0 | 13 | 0/4 | 2; 1/4 |
| cal | T1 | Lucy-Edit 1.1 | 4 | 0/4 | 2.50 | 0/4 / 3.50 | 0.036 | 0.4 (0.0) | 0.945 | 13.7 | 33 | 0/4 | 1; 0/4 |
| cal | T1 | Ditto (local) | 4 | 0/4 | 2.25 | 0/4 / 3.00 | 0.081 | 0.8 (0.0) | 0.933 | 18.5 | 438 | 3/4 | 2; 1/4 |
| cal | T1 | Ditto (global) | 4 | 0/4 | 3.00 | 0/4 / 3.50 | 0.099 | 1.0 (0.0) | 0.924 | 18.0 | 439 | 0/4 | 2; 4/4 |
| cal | T1 | per-frame Qwen-Image-Edit | 4 | 0/4 | 2.75 | 0/4 / 3.25 | 0.054 | 0.7 (0.0) | 0.943 | 15.0 | 320 | 1/4 | 2; 2/4 |
| cal | T1 | Wan2.2-VACE-Fun (B2 conditioning) | 4 | 0/4 | 2.25 | 0/4 / 2.50 | 0.074 | 0.9 (0.0) | 0.934 | 3.0 | 463 | 1/4 | 2; 1/4 |
| cal | T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 4 | 0/4 | 3.50 | 0/4 / 4.00 | 0.054 | 0.7 (0.0) | 0.939 | 9.5 | 458 | 2/4 | 1; 0/4 |
| cal | T2 | B0 cross-dissolve | 4 | 0/4 | 4.00 | 0/4 / 5.00 | 0.045 | 0.9 (0.0) | 0.943 | 8.0 | 0 | 0/4 | not hand-checked |
| cal | T2 | B1 FLF2V chain | 4 | 0/4 | 3.75 | 0/4 / 3.75 | 0.055 | 0.8 (0.0) | 0.941 | 10.5 | 230 | 1/4 | not hand-checked |
| cal | T2 | B2 vanilla VACE | 4 | 0/4 | 1.25 | 0/4 / 1.25 | 0.068 | 1.0 (0.0) | 0.933 | - | 390 | 3/4 | not hand-checked |
| cal | T2 | B3 VACE + our keys | 4 | 0/4 | 3.50 | 0/4 / 4.50 | 0.053 | 0.8 (0.0) | 0.938 | 9.5 | 384 | 2/4 | 2; 1/4 |
| cal | T2 | **B4 Ours full40** | 4 | 0/4 | 3.75 | 0/4 / 4.75 | 0.041 | 0.6 (0.0) | 0.941 | 8.0 | 392 | 2/4 | not hand-checked |
| cal | T2 | **B5 Ours lx2v4** | 4 | 0/4 | 3.25 | 0/4 / 4.25 | 0.043 | 0.7 (0.0) | 0.944 | 5.8 | 29 | 4/4 | 2; 2/4 |
| tex | T1 | Lucy-Edit 1.1 | 4 | 0/4 | 3.00 | 0/4 / 4.00 | 0.033 | 0.1 (0.0) | 0.905 | - | 33 | 0/4 | 1; 0/4 |
| tex | T1 | Ditto (local) | 4 | 0/4 | 1.50 | 0/4 / 2.50 | 0.043 | 0.1 (0.0) | 0.903 | - | 438 | 2/4 | 1; 0/4 |
| tex | T1 | Ditto (global) | 4 | 0/4 | 2.00 | 0/4 / 3.00 | 0.096 | 0.2 (0.0) | 0.881 | - | 439 | 0/4 | 1; 0/4 |
| tex | T1 | per-frame Qwen-Image-Edit | 4 | 0/4 | 3.75 | 0/4 / 4.00 | 0.041 | 0.1 (0.0) | 0.904 | 5.8 | 321 | 0/4 | 1; 0/4 |
| tex | T1 | Wan2.2-VACE-Fun (B2 conditioning) | 4 | 0/4 | 2.75 | 0/4 / 3.75 | 0.064 | 0.1 (0.0) | 0.903 | 23.3 | 466 | 1/4 | 2; 3/4 |
| tex | T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 4 | 0/4 | 3.75 | 0/4 / 4.75 | 0.050 | 0.1 (0.0) | 0.897 | 13.0 | 469 | 1/4 | 2; 4/4 |
| tex | T2 | B0 cross-dissolve | 4 | 0/4 | 4.00 | 0/4 / 5.00 | 0.013 | 0.0 (0.0) | 0.906 | 13.0 | 0 | 0/4 | not hand-checked |
| tex | T2 | B1 FLF2V chain | 4 | 0/4 | 3.75 | 0/4 / 4.25 | 0.053 | 0.1 (0.0) | 0.897 | 20.5 | 231 | 1/4 | not hand-checked |
| tex | T2 | B2 vanilla VACE | 4 | 0/4 | 2.75 | 0/4 / 3.50 | 0.067 | 0.1 (0.0) | 0.893 | 18.8 | 379 | 1/4 | not hand-checked |
| tex | T2 | B3 VACE + our keys | 4 | 0/4 | 3.50 | 0/4 / 4.50 | 0.050 | 0.1 (0.0) | 0.900 | 4.5 | 386 | 4/4 | 2; 4/4 |
| tex | T2 | **B4 Ours full40** | 4 | 0/4 | 3.75 | 0/4 / 4.75 | 0.026 | 0.0 (0.0) | 0.903 | 23.0 | 382 | 1/4 | not hand-checked |
| tex | T2 | **B5 Ours lx2v4** | 4 | 0/4 | 4.00 | 0/4 / 5.00 | 0.024 | 0.1 (0.0) | 0.908 | 22.8 | 23 | 0/4 | 2; 2/4 |

### Hand-checked bodies

Every Track 1 clip (72) plus Track 2 B3 and B5 (24) was checked by eye. The dense contact sheets show every 2nd (beach) or 3rd (football) frame, cropped to the subject (`frontier_baselines/hand_check_sheets/`). Verdicts are in `hand_check.json`.

- **Lucy-Edit 1.1:** 1 body in 12/12, but never a morph.
  - **beach:** a lion biped or lion from f0, with no runner at either end;
  - **cal:** a costume-like bear from f0;
  - **tex:** a recoloured player, with no longhorn at all.
- **Ditto (local):** a static swap from f0.
  - beach s0 and s3 put lion forequarters over the runner's shod legs (rider-like);
  - cal s3: the player ends up riding a separate bear.
- **Ditto (global):** a cartoon / sunset restyle.
  - 6/12 clips keep the human unchanged and add a separate lion or bear next to him;
  - every tex clip is human only.
- **Per-frame Qwen:** one body per frame.
  - Identity and pose pop at every wording-level boundary;
  - cal s0 and s3 show the player and a bear as two overlapping bodies (f18-24).
- **Wan2.2-VACE-Fun (B2-style):**
  - beach 4/4 and cal 2/4 never transform;
  - cal s1 leaves human legs behind the bear;
  - tex s0-s2 show a separate longhorn running beside the player (s2 rider-like).
- **Wan2.2-VACE-Fun + keys (B3-style):**
  - beach 4/4 morph through crumpled one-body hybrids;
  - cal does a hard swap at f36-39;
  - tex hands off through two bodies (4/4).
- **B3 (Step 2):** 7/12 two-body clips: beach s1 and s2 (rider-like), cal s2, and tex 4/4.
- **B5 (ours, Step 2):**
  - beach: s1 and s3 are clean; s0 has a transient double at f10-12 although it passes the strict schema;
  - cal: s0 and s1 are single-body; s2 and s3 are rider-like (f21-39);
  - tex: s0 and s1 have dissolve-like two-body handoffs; s2 and s3 show only brief ghosting.

![hand-check examples](fig_frontier_handcheck_examples.png)

## VBench-style metrics

- **Reference:** Huang et al., "VBench", CVPR 2024; pip `vbench` 0.1.5.
- **Values:** per-clip VBench `video_results`, mean over seeds, shown as Raw Output / Post-Composited.
- **Source footage row:** the real source window, as a reference point.

| task | track | arm | background consistency | motion smoothness | temporal flickering | imaging quality (MUSIQ) | subject consistency (DINO), diagnostic¹ |
|---|---|---|---|---|---|---|---|
| beach | - | source footage (reference) | 0.953 | 0.980 | 0.973 | 0.547 | 0.924 |
| beach | T1 | Lucy-Edit 1.1 | 0.947 / 0.943 | 0.979 / 0.978 | 0.970 / 0.969 | 0.445 / 0.447 | 0.905 / 0.900 |
| beach | T1 | Ditto (local) | 0.957 / 0.953 | 0.973 / 0.973 | 0.962 / 0.963 | 0.618 / 0.611 | 0.926 / 0.922 |
| beach | T1 | Ditto (global) | 0.945 / 0.919 | 0.971 / 0.964 | 0.957 / 0.950 | 0.720 / 0.713 | 0.954 / 0.934 |
| beach | T1 | per-frame Qwen-Image-Edit | 0.849 / 0.845 | 0.958 / 0.962 | 0.956 / 0.960 | 0.695 / 0.691 | 0.738 / 0.737 |
| beach | T1 | Wan2.2-VACE-Fun (B2 conditioning) | 0.938 / 0.926 | 0.985 / 0.983 | 0.973 / 0.971 | 0.608 / 0.593 | 0.909 / 0.908 |
| beach | T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 0.886 / 0.880 | 0.978 / 0.976 | 0.966 / 0.965 | 0.564 / 0.544 | 0.820 / 0.821 |
| beach | T2 | B0 cross-dissolve | 0.894 / 0.884 | 0.980 / 0.980 | 0.971 / 0.971 | 0.598 / 0.594 | 0.797 / 0.799 |
| beach | T2 | B1 FLF2V chain | 0.870 / 0.863 | 0.958 / 0.964 | 0.948 / 0.956 | 0.580 / 0.577 | 0.796 / 0.796 |
| beach | T2 | B2 vanilla VACE | 0.943 / 0.935 | 0.982 / 0.980 | 0.973 / 0.972 | 0.570 / 0.560 | 0.915 / 0.913 |
| beach | T2 | B3 VACE + our keys | 0.889 / 0.881 | 0.976 / 0.975 | 0.966 / 0.965 | 0.541 / 0.536 | 0.827 / 0.827 |
| beach | T2 | **B4 Ours full40** | 0.886 / 0.878 | 0.980 / 0.979 | 0.973 / 0.973 | 0.522 / 0.521 | 0.805 / 0.807 |
| beach | T2 | **B5 Ours lx2v4** | 0.894 / 0.889 | 0.984 / 0.983 | 0.975 / 0.975 | 0.503 / 0.500 | 0.814 / 0.815 |
| cal | - | source footage (reference) | 0.897 | 0.975 | 0.944 | 0.507 | 0.841 |
| cal | T1 | Lucy-Edit 1.1 | 0.888 / 0.891 | 0.975 / 0.976 | 0.948 / 0.945 | 0.381 / 0.393 | 0.793 / 0.807 |
| cal | T1 | Ditto (local) | 0.915 / 0.874 | 0.964 / 0.966 | 0.929 / 0.933 | 0.568 / 0.535 | 0.892 / 0.794 |
| cal | T1 | Ditto (global) | 0.890 / 0.900 | 0.966 / 0.961 | 0.928 / 0.924 | 0.660 / 0.607 | 0.862 / 0.837 |
| cal | T1 | per-frame Qwen-Image-Edit | 0.788 / 0.833 | 0.968 / 0.971 | 0.950 / 0.943 | 0.613 / 0.556 | 0.776 / 0.769 |
| cal | T1 | Wan2.2-VACE-Fun (B2 conditioning) | 0.879 / 0.848 | 0.970 / 0.969 | 0.925 / 0.934 | 0.534 / 0.544 | 0.832 / 0.805 |
| cal | T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 0.847 / 0.836 | 0.970 / 0.970 | 0.940 / 0.939 | 0.487 / 0.492 | 0.769 / 0.757 |
| cal | T2 | B0 cross-dissolve | 0.837 / 0.826 | 0.974 / 0.973 | 0.944 / 0.943 | 0.500 / 0.476 | 0.748 / 0.754 |
| cal | T2 | B1 FLF2V chain | 0.819 / 0.825 | 0.957 / 0.969 | 0.937 / 0.941 | 0.480 / 0.486 | 0.753 / 0.760 |
| cal | T2 | B2 vanilla VACE | 0.874 / 0.843 | 0.937 / 0.965 | 0.906 / 0.933 | 0.445 / 0.474 | 0.829 / 0.786 |
| cal | T2 | B3 VACE + our keys | 0.834 / 0.830 | 0.963 / 0.969 | 0.936 / 0.938 | 0.487 / 0.490 | 0.761 / 0.757 |
| cal | T2 | **B4 Ours full40** | 0.833 / 0.831 | 0.973 / 0.972 | 0.943 / 0.941 | 0.487 / 0.486 | 0.761 / 0.758 |
| cal | T2 | **B5 Ours lx2v4** | 0.813 / 0.814 | 0.977 / 0.974 | 0.948 / 0.944 | 0.460 / 0.461 | 0.748 / 0.747 |
| tex | - | source footage (reference) | 0.914 | 0.956 | 0.902 | 0.671 | 0.925 |
| tex | T1 | Lucy-Edit 1.1 | 0.925 / 0.914 | 0.964 / 0.958 | 0.915 / 0.905 | 0.485 / 0.554 | 0.927 / 0.928 |
| tex | T1 | Ditto (local) | 0.904 / 0.889 | 0.961 / 0.956 | 0.907 / 0.903 | 0.519 / 0.610 | 0.912 / 0.902 |
| tex | T1 | Ditto (global) | 0.912 / 0.910 | 0.946 / 0.945 | 0.860 / 0.881 | 0.628 / 0.662 | 0.932 / 0.931 |
| tex | T1 | per-frame Qwen-Image-Edit | 0.870 / 0.859 | 0.936 / 0.944 | 0.910 / 0.904 | 0.680 / 0.692 | 0.816 / 0.807 |
| tex | T1 | Wan2.2-VACE-Fun (B2 conditioning) | 0.867 / 0.844 | 0.957 / 0.952 | 0.910 / 0.903 | 0.502 / 0.576 | 0.828 / 0.805 |
| tex | T1 | Wan2.2-VACE-Fun + our keys (B3 conditioning) | 0.878 / 0.862 | 0.943 / 0.946 | 0.902 / 0.897 | 0.535 / 0.591 | 0.801 / 0.794 |
| tex | T2 | B0 cross-dissolve | 0.841 / 0.840 | 0.957 / 0.957 | 0.906 / 0.906 | 0.654 / 0.654 | 0.813 / 0.811 |
| tex | T2 | B1 FLF2V chain | 0.871 / 0.870 | 0.926 / 0.941 | 0.895 / 0.897 | 0.598 / 0.647 | 0.810 / 0.807 |
| tex | T2 | B2 vanilla VACE | 0.878 / 0.866 | 0.919 / 0.939 | 0.886 / 0.893 | 0.448 / 0.528 | 0.833 / 0.816 |
| tex | T2 | B3 VACE + our keys | 0.879 / 0.867 | 0.949 / 0.948 | 0.910 / 0.900 | 0.541 / 0.593 | 0.811 / 0.805 |
| tex | T2 | **B4 Ours full40** | 0.854 / 0.844 | 0.957 / 0.955 | 0.908 / 0.903 | 0.587 / 0.624 | 0.785 / 0.783 |
| tex | T2 | **B5 Ours lx2v4** | 0.869 / 0.859 | 0.964 / 0.960 | 0.915 / 0.908 | 0.600 / 0.636 | 0.794 / 0.789 |

¹ **Subject consistency (DINO ViT-B/16) is a footnoted diagnostic, not a quality score.** VBench rewards a subject that looks the same in every frame (first-frame and previous-frame cosine). A genuine morph changes the subject's identity by design, so a correct morph *should* score lower than a no-op or a static whole-clip swap:
- Ditto (global) on beach (human kept, lion added): 0.954;
- Lucy-Edit on tex (no longhorn ever): 0.927;
- our B5: 0.75-0.81.

Do not read it as higher-is-better here; it is never bolded.

**How the metrics were computed:**
- **background_consistency:** CLIP ViT-B/32, VBench transform (bicubic short side 224 + center crop), whole frame.
- **motion_smoothness:** AMT-S (VBench's checkpoint and config). Interpolate the odd frames from the even ones; score = (255 - MAE) / 255.
- **temporal_flickering:** (255 - mean adjacent-frame MAE) / 255.
- **imaging_quality:** MUSIQ-SPAQ (pyiqa arch, VBench checkpoint), 'longer' preprocessing (long side 512), / 100.
- **subject_consistency:** DINO ViT-B/16 with the same consistency formula.

VBench's own transforms, AMT builder / padder and MUSIQ arch are imported unchanged (vbench and pyiqa code from a no-deps target dir). Deviations:
1. **CLIP:** the HF port of ViT-B/32 (same weights; fp32, not the OpenAI JIT fp16).
2. **DINO:** the HF port (`facebook/dino-vitb16`, same weights as `dino_vitbase16_pretrain.pth`), with transformers' bicubic position-embedding interpolation.
3. **Frame decoding:** frames come from our cv2 decoder, not decord.
4. **aesthetic_quality is not computed.** It needs CLIP ViT-L/14 (~1.7 GB), outside the small-download budget.
5. **Not VBench's protocol:** VBench applies temporal_flickering only to static-scene prompts. Our clips have a moving subject (and on football a moving camera), so here it measures total frame-to-frame change, not flicker alone. We also evaluate our 49/81-frame task clips, not VBench's prompt suite.

## Commercial reference (Tier 2) and the Gemini Omni clip

**Drop folder:** `credibility_run/tier2_commercial/`, with a README and the source windows in `inputs/`.
- Drop `beach.mp4`, `cal.mp4` or `texas.mp4` there (e.g. a Runway Aleph 2.0 output).
- Run `scripts/eval_bench/score_tier2.sh 7 [--trim cal=0.5:5.5]`.
- The script resizes to 832×480, trims and resamples to the task window, then scores Raw Output + Post-Composited (fair scorer), Eval v2 (cal / texas) and VBench-style. It writes `TIER2_SCORES.md`.
- It was tested on a copy of Step 2 cal B5 s0. The Post-Composited scores matched Step 2 exactly; the copy was deleted afterwards.

**Gemini Omni beach reference:** `visual_experiments/track_a/wave3_5/gemini/gate81/raw81.mp4`. This is the existing billed run from 2026-12-08; no new API call was made.
- **Frame alignment:**
  - **Spatial:** it aligns with the 49-frame beach task at offset 29 (beach49 f0-48 = beach81 f29-77).
  - **Schedule: no match.** Omni starts transforming at beach81 f6, so the clip is mostly lion at beach49 f0. Complete / Return / OnTime are therefore not comparable.
- **Strict schema:** fail, 3/6 in both views (fails Gradual, OnTime, Preserved).
- **Background change:** R3 LPIPS 0.121 raw (vs 0.029 for B5), 0.044 composited.
- **Spill:** 10.0 % raw.
- **VBench-style:**

| clip | background consistency | motion smoothness | temporal flickering | imaging quality |
|---|---|---|---|---|
| Gemini Omni | 0.930 | 0.971 | 0.962 | 0.709 |
| B5 | 0.894 | 0.984 | 0.975 | 0.503 |

## Limitations

- **Single-prompt editors cannot follow the schedule.** Lucy-Edit and Ditto cannot request a return on beach, a held human endpoint, or a gradual onset. They were run as intended, so in practice Track 1 measures "can a prompt-only editor do this task at all". The answer is no.
- **Wan2.2 arms are not strictly prompt-only.** They use Step 2 B2/B3 conditioning on a newer backbone and are listed under Track 1 only because they were run with the frontier batch.
- **Ditto runs on the Wan2.1-VACE-14B weights cached here.** Our Ditto renders use 50 steps and cfg 5, without the authors' ComfyUI graph.
- **Hand checks are one rater, from contact sheets.** Track 2 B0, B1, B2 and B4 were not hand-checked.
- **Sample size is small:** 4 seeds per arm per task.
- **Football passes:** no football clip of any arm passes strict or Eval v2, so football separation still rests on the human ratings (Step 4).

Qualitative grids (Raw Output, best seed by the Step 2 rule, 7 frames across the transition):
- [beach](fig_frontier_qualitative_beach.png)
- [cal](fig_frontier_qualitative_cal.png)
- [tex](fig_frontier_qualitative_tex.png)

<!-- STEP2 DETAIL -->

# Track 2 detail: fair, matched-conditioning baselines (credibility run, Step 2)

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
| B6 | Ditto / Lucy-Edit: not run at Step 2; now Track 1 (top section) |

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
- [beach](fig_fair_qualitative_beach.png)
- [cal](fig_fair_qualitative_cal.png)
- [tex](fig_fair_qualitative_tex.png)

## B6 (Ditto / Lucy-Edit)

At Step 2 time this was not run, because no weights were cached offline and downloads were not allowed.

**Superseded (2026-12-10):** Lucy-Edit 1.1 and Ditto (local and global) have since been downloaded, rendered and scored as Track 1. See the top section of this file.

## Caveats

- **Not bit-exact:** B4 and B5 are rendered with the persistent engine (`speed/anchored.py` AnchoredRenderer), a re-implementation of the CLI pipeline.
  - Beach B4 s0 vs the original CLI render of the same seed is PSNR 26.5 dB, the same order as run-to-run noise.
  - Numbers here describe the engine renders, not the shipped finals.
- **Resolution:** all arms are 832×480. The shipped finals (cal native 720p, tex b6 s4 upscaled) are scored separately in `FOOTBALL_FINALS.md`.
- **Football:** every arm fails strict Gradual and mostly OnTime under both the strict and the recalibrated schema. On football the schema does not separate the methods, so human ratings (Part B pairwise) are the decisive test there.
- **R3 LPIPS in the composite view:** about 0.02 is the H.264 re-encode floor.
- **Upstream stage costs:** the cal measurements are reused as the estimate for every task, so beach cold start is a lower bound.
- **Sample size:** 4 seeds per arm per task. The B5 beach pass rate over 16 seeds is 7/16 (strict), which is a more stable estimate than 3/4.

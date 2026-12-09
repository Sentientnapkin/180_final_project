# Pass-schema recalibration and human rating protocol

Credibility run, Steps 3–4.
- **Status (final submission):** the human rating app is built and verified (Section 2) but human ratings were **deferred** and not collected. No human-agreement numbers are reported. The local VLM judge did run on the deck (Section 4).
- **Code:** `scripts/eval_bench/recalibrate_schema.py` (unit test `tests/test_recalibrate_schema.py`), `build_deck.py`,
  `serve_rater.py --deck`, `analyze_human_ratings.py`.
- **Outputs:** `morph_runs/eval_framework/credibility_run/step3_calibration/` and `step4_human_deck/`.

## 1. Recalibration

- **Calibration set (38 clips):**
  - the 34 labeled Exp 1 clips (29 failures across 10 modes, plus 5 genuine morphs);
  - the 4 football finals at 480p, labeled genuine.
- **Held out:** the Step 1 720p finals, the beach 720p audit and all Step 2 baseline runs. They are re-scored only after the thresholds are frozen.
- **Knobs swept,** 80,640 settings in all; every other threshold stays at its pre-registered value:

  | Knob | Range swept |
  |---|---|
  | LPIPS-T cutoff | 0.15–0.30, on the subject crop or on the full frame |
  | Timing tolerance (leg 50 % midpoint) | 4–8 f for the static 49-frame tasks; 4–16 f for the 81-frame (5 s) broadcast tasks |
  | Spill % | 5–10 on the static camera; 5–30 on the broadcast camera |
  | Single-body | 2–8 consecutive multi-body / rider frames |

- **Rule:** minimize FAR (a failure clip that passes is a false accept), then maximize TPR on the genuine morphs, then pick the setting closest to strict.

| Schema | LPIPS-T (crop) | Timing (static / broadcast) | Spill (static / broadcast) | Single-body | FAR (29 failures) | TPR (9 genuine) |
|---|---|---|---|---|---|---|
| Strict (pre-registered) | 0.20 | 4 / 4 f | 5 / 5 % | 3 f | **0 %** | 2/9 (22 %) |
| **Recalibrated (frozen)** | **0.21** | 4 / 4 f | 5 / 5 % | 3 f | **0 %** | **4/9 (44 %)** |
| Best with 1 slip (documented, not adopted) | 0.21 | 4 / 14 f | 5 / 20 % | 3 f | 1/29 (a crumple/cape clip slips) | 5/9 |

![Threshold sweep](fig_threshold_roc.png)

**Verdict:**
- **The strict thresholds were nearly right for the beach.** Moving LPIPS-T from 0.20 to 0.21 admits 2 more genuine beach morphs (peaks 0.207 and 0.208) and lets no failure through.
  - No cross-dissolve, rider, head-only or no-op clip slips at any LPIPS-T cutoff in 0.15–0.30, because other conditions (Complete, SingleBody, timing) already catch them.
  - Gradual is therefore redundant as a failure detector on this set; it only costs TPR.
- **No setting in the allowed ranges admits the four football finals.** They miss several conditions at once:
  - midpoint offset of 5–27 f from the bundle envelope;
  - spill of 15–43 % on a moving camera;
  - in-leg LPIPS-T of 0.28–0.38;
  - R3 LPIPS above 0.06 for tex and cal.
  - On the football domain the schema measures "follows the requested envelope smoothly"; the finals instead make a fast, deliberate change.
  - We report this rather than loosening thresholds until they pass.
- **Football remains a human-rating question.** Part A of the deck includes all four finals.

### Re-scores, strict vs recalibrated (held out; old numbers unchanged)

| Item | Strict | Recalibrated |
|---|---|---|
| Football finals, 480p and 720p (8 clips) | 0/8 | 0/8 |
| Beach 720p s23 (480 / 720) | fail / PASS | PASS / PASS |
| Beach 720p s0, s3, s99, s11_st40 | 0/8 | 0/8 |
| Beach 480p hero s11 (reference) | PASS | PASS |

**Step 2 fair baselines (108 renders, each scored native and uniform-R3 composite; held out):**

| Task | Arms B0–B4, seeds 0–3 (strict → recal) | B5 seeds 0–3, comp / native (strict → recal) | B5 seeds 0–15, comp / native (strict → recal) |
|---|---|---|---|
| Beach | 0/4 → 0/4 for every arm | 3/4 → 3/4 / 3/4 → 3/4 | 7/16 → **8/16** / 7/16 → **9/16** |
| Cal | 0/4 → 0/4 for every arm | 0/4 → 0/4 | 0/16 → 0/16 |
| Tex | 0/4 → 0/4 for every arm | 0/4 → 0/4 | 0/16 → 0/16 |

- **Only 3 of 216 verdicts change,** all B5 beach seeds outside the pre-registered 0–3: s4 (comp and native) and s12 (native) have peak LPIPS-T between 0.20 and 0.21.
- **No baseline arm (B0–B3) passes under either schema,** so the ranking is the same under both.
- **On football, every arm fails under both schemas.** The binding conditions are Gradual (all 72 composited cal/tex runs) and OnTime (63/72), plus SingleBody on cal. This is the same pattern as the finals.
- Per-run table: `step3_calibration/rescore_strict_vs_recalibrated.{md,json}` (`s2:` rows).

## 2. Human rating deck (Step 4)

- **Blinding:**
  - Every clip is served as `item_001…` in a fixed-seed shuffled order. `deck.json` holds only ids and task names.
  - `deck_key.json`, which maps ids to sources, is never served; requests for it return 404.
  - Media are symlinks, so no copies are made.
- **Part A, the 8-property rubric:** full speed, with a 0.5× toggle and a 9-frame strip.
  - 10 Exp 1 anchors: one per failure mode plus one genuine beach morph;
  - the 4 football finals at 720p;
  - the Step 2 best-of-4 of B1, B2, B3 and B5 on Beach and Cal.
- **Part B, pairwise:** Ours (B5) vs B3, B1 and B2 on Beach, Cal and Tex, 8 pairs × both orders.
  - Each pair falls into one of 4 swap buckets: consistent A, consistent B, tie or inconsistent.
- **Built deck:** Part A has 22 clips (10 + 4 + 8). Part B has 16 trials (8 pairs × 2 orders: beach and cal vs B3/B1/B2, tex vs B3/B1). That is 25 blinded media; tex B5/B3/B1 appear only in Part B. Step 2 clips are the uniform-R3 composites (`step4_human_deck/best_of_4.json`).
- **Budget:** about 15 min per rater. Plan for 3–5 raters.
- **Run it:**
  ```
  cd /data/backups/rganapa/Sebastian/180_final_project
  python3 scripts/eval_bench/serve_rater.py serve --port 8765 \
      --deck /data/backups/rganapa/Sebastian/morph_runs/eval_framework/credibility_run/step4_human_deck
  # laptop:  ssh -N -L 8765:localhost:8765 rganapa@wnckcaina01   then open http://localhost:8765
  # after rating:
  source scripts/env_gpu.sh 1; D=/data/backups/rganapa/Sebastian/morph_runs/eval_framework/credibility_run/step4_human_deck
  $RT scripts/eval_bench/analyze_human_ratings.py --ratings $D/ratings --out $D/agreement.json \
      --results $D/deck_metric_rows.json --vlm $D/vlm_deck.json
  ```
- **Verified:**
  - Headless HTTP smoke test: index, session, mp4 and strip return 200; `deck_key.json` returns 404; `/save` writes `ratings/rater_<id>.json`. The test file was deleted.
  - `analyze_human_ratings.py` ran end to end on two dummy raters, which were then deleted.

## 3. Human results: deferred

Human ratings were not collected for the final submission. The deck, the rater app and the analysis script are kept as they are, so a rating round can still be run later with the commands in Section 2. The placeholder results table was removed.

## 4. Local VLM judge on the deck

- **Setup:** Qwen2.5-VL-7B (local, no paid API), run on the same blinded deck items.
  - Code: `scripts/eval_bench/vlm_deck.py`. Output: `step4_human_deck/vlm_deck.json`.
  - Each clip becomes a 12-frame contact sheet of the source-only R1 crop, as in Exp 1.
- **Part B (8 pairs, each judged in both orders):** 6/8 pairs are swap-consistent; the 2 tex pairs (Ours vs B1, Ours vs B3) are inconsistent.

  | Task | Ours (B5) vs | VLM bucket |
  |---|---|---|
  | beach | B2 vanilla VACE | prefers Ours |
  | beach | B1 FLF2V | prefers B1 |
  | beach | B3 VACE + our keys | prefers B3 |
  | cal | B1 / B2 / B3 | prefers Ours (all 3) |
  | tex | B1 / B3 | inconsistent (flips with order) |

- **Part A (22 single clips, pass/fail):** 0/22 pass, including the genuine reference morphs.
  - The replies cite "hard cuts" between frames. A still-frame grid shows the change only as jumps between tiles, so the judge reads every morph as a cut.
  - These single-clip verdicts are therefore degenerate (a constant "fail") and carry no information. Do not use them as a quality signal.
- **Takeaway:** the pairwise judge gives a usable swap-checked signal on 6/8 pairs (Ours preferred in 4 of those 6). The single-clip judge does not work with contact sheets. Neither replaces human ratings.

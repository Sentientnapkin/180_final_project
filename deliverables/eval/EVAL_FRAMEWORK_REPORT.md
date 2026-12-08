# Eval framework report (Phase 4B: Tier 1 eval, Exp 1 + rater app), 2026-12-08

Code: worktree `180_final_project_eval`, branch `exp/eval-framework`, package `scripts/eval_bench/`, tests `tests/test_eval_bench.py`.

## 1. Tests and isolation
- **27/27 tests pass.** They are CPU-only and load no model weights.
  - Command: `PYTHONPATH=/data/backups/rganapa/Sebastian/.cache/pytest_shim $RT -m pytest -q -p no:cacheprovider tests/test_eval_bench.py`
  - `$RT` has no pytest, so the shim symlinks the pure-python pytest from `/mnt/archive/base-capture-20261029/.venv`. It is used read-only.
- **exp/visual-v2 / 180_final_project:** not edited, only read.
- **Football GPU jobs:** none were killed.
  - Scoring (CLIP/DINO/LPIPS, about 2.6 GB) ran on GPU 6 while it was idle.
  - The first VLM attempt on GPU 6 hit an OOM in *our* process when a football job claimed 60 GB there. No football log shows an OOM.
  - The VLM was rerun on GPU 1, which was idle. Only one GPU was used at a time.
- No paid API, no push, nothing written to /tmp.

## 2. Metric engine: the 5 required fixes over beach_wave_metrics.py
1. **Data-driven setup.** Resolution, frame count, endpoints and g_t all come from the task and the schedule (`timing.parse_schedule`; `rt:`/`h2a:`/`a2h:`/named). Nothing is hardcoded to 832×480 or to frames 21–28. The suite was run on 49f beach/road and 81f beach/football.
2. **Regions** (`regions.py`): R1/R2/R3 come only from the source subject mask, the measured directional shadow (source vs. the source-derived plate) and the ground-contact footprint. A ±10 px sweep is applied. Raw and composited outputs are both reported: endpoint DINO, LPIPS-T and R3 MSE are computed on both, with composite = R3 taken from the source.
3. **LPIPS-T** is computed full-frame and on the R1∪R2 bbox crop, with the peak per leg.
4. **Flow and motion.**
   - Farneback flow is used only for R3 stability: EPE against the source's background flow, normalised by the camera flow magnitude.
   - Foreground motion uses centroid path / direction / speed, ground-contact drift, and articulation.
   - The all-NaN `accel` now returns None instead of -1.
5. **Semantic, timing and diagnostics.**
   - Calibrated CLIP uses fixed anchors (s_src = source, s_tgt = clean reference), always reported with the raw magnitude.
   - Timing: 15/85% event errors plus a robust leg-midpoint crossing (the gate), and E_schedule.
   - CCI is reported with Σ|Δs|, duration and reversals.
   - The single-body heuristic is CC + CLIP top/bottom split and is diagnostic only. Grounding DINO is not cached; HF is offline.
   - The 4-bucket swap VLM uses local Qwen2.5-VL-7B.
   - Also added: `schema.py` (conjunctive Pass), `budget.py`, `analyze_human_ratings.py` (Krippendorff α, Fleiss κ, Cohen κ vs. metrics and vs. VLM).

## 3. Exp 1 stress test (`exp1_stress_test/`)
- **Clip set:** 34 blinded clips (`exp1_manifest.json`; the unblinded key is in `exp1_key.json`).
  - 5 synthetic controls: noop, hardcut, crossdissolve, delayed, plus an extra `frozen`.
  - 29 read-only pointers across 11 modes, covering beach 49/81, road and football uw. The football uw clips are the riders `lx2v4_b1_s0-2` and the crumple/cape clips `full40_b3_s0/s6`.
- **Outputs:** `fig1_metric_stress_matrix.png`, `EXP1_STRESS_TEST.md` (full tables), `exp1_results.json`, `vlm_pairs.json`.
- **Thresholds** are pre-registered in `schema.py`.
  - One post-hoc change: reversals were removed from the Gradual *gate*, because the spec says to report them alongside CCI. At tol 0.08 they flagged 5/5 genuine clips.
  - Timing gates on the leg-midpoint crossing, not on the noisy 15/85% events.

| metric | targets | sensitivity | FAR | FRR (genuine, n=5) |
|---|---|---|---|---|
| raw CLIP mag / s_hat peak | no_op, head_only | 0.75 | 0.25 | 0.0 |
| return (end s_hat) | persistent_animal | 1.0 | 0.0 | 0.0 |
| CCI | hard_cut, cross_dissolve | 0.375 | 0.625 | 0.0 |
| LPIPS-T bbox / full | hard_cut, cross_dissolve | 0.875 / 0.875 | 0.125 | 0.4 / 0.0 |
| reversals (not gated) | cross_dissolve | 0.0 | 1.0 | 1.0 |
| timing (midpoint ±4 f) | delayed, persistent, no_op | 0.857 | 0.143 | 0.2 |
| R3 LPIPS / R3 flow / spill | bg_repaint | 1.0 | 0.0 | 0.0 / 0.0 / 0.2 |
| endpoint DINO | bg_repaint, persistent | 1.0 | 0.0 | 0.0 |
| motion / articulation | frozen_motion | 0.0 | 1.0 | 0.0 |
| single-body heuristic | rider, crumple_cape | 0.70 (rider 7/8, crumple 0/2) | 0.30 | 0.0 |
| schema Pass (conjunctive) | all 29 failures | 1.0 | 0.0 | **0.6** |
| VLM swap-consistent | all failures | 0.14 | 0.86 | 0.0 (n=3) |

**Highlights:**
- **crossdissolve:** CLIP, CCI and reversals all miss it.
  - The synthetic crossdissolve passes every metric except the single-body heuristic, which reads the ghost overlay as a rider split.
  - The real W2A dissolves are caught only through LPIPS-T, timing and spill.
  - So cross-dissolve is effectively undetectable by semantic metrics. Human labels are needed.
- **noop:** caught 3/3 by raw CLIP magnitude, s_hat and timing. The calibrated anchors work.
- **rider:** the single-body heuristic catches 7/8. It misses the road P+Q clip. No other metric targets riders; CLIP rates riders as complete animals (s_hat ≈ 0.95).
- **head_only:** the FLF2V hoodie werelion is missed by CLIP (s_hat 0.90). It is caught only incidentally, by LPIPS-T, endpoint DINO and timing.
- **CCI and intermediate CLIP add nothing beyond raw CLIP + peak LPIPS-T** on this set: 0 extra catches and 0 extra false rejects.
- **frozen:** missed by the motion and articulation diagnostics. A sharper frozen detector is needed.
- **Schema FRR 3/5:** beach s42 and recipe 2 fail on LPIPS-T bbox (0.207 vs. 0.20, a lock-edge pop at f9). Football uw best fails on timing (−13 f) and spill (17.7%).
- **VLM:** strong first-position bias. Of 44 pairs, 20 are A/A, and 21 of 44 are inconsistent. Only the no-op clips are reliably rejected (3/3 consistent_B). Do not use it as a gate.

## 4. Rater app
- **Setup:** `python3 scripts/eval_bench/serve_rater.py setup`. This is already done: 34 clips are symlinked into `human_rater/media/`, plus strips and `session.json` with 12 pairs × 2 orders.
- **Launch:** `cd /data/backups/rganapa/Sebastian/180_final_project_eval && python3 scripts/eval_bench/serve_rater.py serve --port 8765`. It binds to 127.0.0.1.
- **Tunnel from your laptop:** `ssh -N -L 8765:localhost:8765 rganapa@wnckcaina01`, then open http://localhost:8765.
- **Features:**
  - 16 fps loop, a 0.5× toggle and a collapsible 9-frame strip.
  - 8 properties on a 1–5 scale, pass/fail, 8 tags and optional event frames.
  - Synced pairwise view with swapped orders.
- **Data and analysis:** ratings go to `human_rater/ratings/rater_<id>.json`. Then run `$RT scripts/eval_bench/analyze_human_ratings.py`.
- **Smoke test:** GET, media, 404 on non-whitelisted paths, and POST /save all passed.

## 5. Not done (out of Phase 4B scope)
- E4 benchmark scaffolding: `dataset_split.json`, `schedules.json`, `baselines_plan.json`.
- Checks of Ditto / Lucy-Edit / EasyV2V / VTG.
- Gemini native morph: `run81/morph.mp4` is 365 frames at 24 fps, so it was excluded.

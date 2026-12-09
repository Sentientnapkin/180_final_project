# Deliverables: speed findings and evaluation (for slides)
Write-ups and figures only. Videos and the full working data (36 GB) stay on the cluster under `/data/backups/rganapa/Sebastian/morph_runs/`.

## speed/
- `FINDINGS.md`: narrative of which kinds of reuse work and why. Reuse across denoising steps and parallel hardware works; reuse across frames fails because Wan packs 4 frames per latent.
- `RESULTS.md` + `speed_vs_lpips.png`: the full speedup table on the beach clip (up to 12.3× with a 4-step LoRA + parallel + compile; 5.4× near-identical).
- `phase4_preview_vs_final.md`: fast previews do not predict full-quality seed rankings (Spearman ρ ≈ 0.06, top-3 overlap 0/3).
- `football_speed_RESULTS.md`: the football shot. Diffusion is 17× faster, but cold start end-to-end is only 1.9× faster because upstream stages (SAM 2, plate, keyframes) dominate.

## eval/
- `EVAL_FRAMEWORK_REPORT.md`: the method-independent evaluation framework (metrics, regions, timing, pass schema, rater app).
- `EXP1_STRESS_TEST.md` + `fig1_metric_stress_matrix.png`: which metrics catch which failure modes, over 34 blinded clips. Only the single-body check catches riders and cross-dissolves, CLIP misses head-only morphs, and the VLM judge is position-biased.
- `BASELINE_COMPARISON.md`: early re-cut of the Exp 1 scores (biased sample). **Superseded by `FAIR_BASELINES.md`.**
- `FAIR_BASELINES.md` + `fig_fair_failure_modes.png` + `fig_fair_qualitative_{beach,cal,tex}.png`: matched-conditioning baselines B0–B5 on beach, cal and tex, seeds 0–3, in three views (single sample, best of 4, equal wall-clock).
  - Only ours (B5) passes: beach 3/4, 7/16 over 16 seeds.
  - Ours vs B3 (vanilla VACE + our keyframes): the keys alone do not explain the gain.
- `FOOTBALL_FINALS.md` + `fig_football_finals_strips.png` + `fig_beach720_audit_strip.png`: method-independent scores of the 4 football finals (0/4 strict) and the beach 720p seed audit.
- `CALIBRATION_AND_HUMAN_PROTOCOL.md` + `fig_threshold_roc.png`: pass-schema recalibration and the blinded human rating deck protocol.
  - The recalibration moves LPIPS-T from 0.20 to 0.21, keeps FAR at 0/29 and raises TPR from 2/9 to 4/9.
  - Results are re-scored under both the strict and the recalibrated schema.

## next_gen/
- `README.md`: the Next-Gen Morph Optimizations index (branch exp/next-gen-opt). Its verdict table covers WS-A to WS-E, Eval v2 and Phase 4 and ends with a merge recommendation. Details are in `MECHANISMS.md`, `ALGORITHMS.md`, `EVAL_V2.md` and `INTERACTIVE_SPEED.md`.

## reports/
- `PROGRESS_REPORT_2026-12-08.md`: the overall progress report. `GEMINI_USAGE.md`: the paid-API usage ledger.

Code: `scripts/speed/` and `scripts/eval_bench/` (merged into this branch).

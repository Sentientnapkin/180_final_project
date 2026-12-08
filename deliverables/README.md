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
- `BASELINE_COMPARISON.md`: ours vs. baselines from existing scores (baselines 0/18 pass; our final beach pipeline 2/4). Small sample; see the caveats in the file.

## reports/
- `PROGRESS_REPORT_2026-12-08.md`: the overall progress report. `GEMINI_USAGE.md`: the paid-API usage ledger.

Code: `scripts/speed/` (this branch) and `scripts/eval_bench/` (branch `exp/eval-framework`).

# Speed research findings: per-frame generation vs reuse

Task: the chained Wan2.1-VACE-14B beach morph (49 frames, 832x480, 5 segments of 17/9/9/13/13 generated frames
joined at 4 harmonized seams). The 40-step per-frame baseline takes 258 s on one GPU. Every number below
comes from `RESULTS.md` (warm persistent engine, engine load excluded). Quality is LPIPS against the
baseline, a CLIP lion-vs-human margin curve (onset/offset frame and correlation with the baseline's, used
as a morph-timing check), flow-warped flicker, seam pop, and contact sheets checked by eye.

## What works

**Reuse across denoising steps (the "per-step" axis) is nearly free.** MagCache (it skips the whole block
stack when the calibrated residual-magnitude ratio says the step changes little) and CFG truncation (drop
the unconditional pass after 50 % of steps) each lose almost nothing (LPIPS 0.025) and together give 2.2x.
The morph timing stays unchanged (onset f6-7, timing_corr 0.99). These methods reuse computation the
sampler would otherwise repeat, and they leave the content alone.

**Reuse of the sampler trajectory itself (step distillation) is the largest single gain.** The lightx2v
cfg+step-distill LoRA (trained on Wan2.1-T2V-14B) fuses into VACE-14B's main blocks and leaves the VACE
control blocks untouched. It produces the morph in 4 steps with no CFG: 28 denoiser calls instead of 480,
25 s on one GPU (10.2x). The result is a different sample (LPIPS 0.10), not a worse one. The morph starts
and ends on the same frames (f7 to f39, timing_corr 0.98), the lion is as sharp, and seams pop less
(1.56 vs 1.65). The stride is a bit less energetic (frame diff 7.2 vs 8.2), and one small artifact
appears (a floating blob near the feet at f45). 8 steps moves closer to the baseline (LPIPS 0.08) for 6.6x.

**Parallelism over the chain's independent units is exact.** Segments depend only on their anchors, and
each seam depends only on its unharmonized join. Spreading them over 3 GPUs therefore changes no pixel
beyond kernel-order noise. Stacked with MagCache, CFG truncation and torch.compile this gives 47.7 s
(5.4x, LPIPS 0.034). With the distill LoRA instead it gives **21.0 s (12.3x)**, the fastest config that
keeps the morph's timing and quality.

**Spatial reuse (crop render) saves less than its token count suggests and shifts the timing.** This
variant renders only the subject-corridor bbox + 32 px and pastes it into the plate. The crop holds 54 %
of the tokens and gives 1.84x alone, 8.1x stacked, and 14.8x with distill. A hard paste leaves a visible
step at the crop edge (3x the baseline's gradient there). A 16 px ramp removes it (1.01-1.07x). However,
the morph starts 3-5 frames later (onset f10-12, timing_corr 0.89). With less scene around the runner the
model holds the start identity longer. So crop is usable when timing is not critical, and it is not a
free win.

## What does not work: reusing frames (exp 2)

Exp 2 generates fewer frames and fills the rest by interpolation. All four forms tried change the morph.
Each one starts it at f12 instead of f7:

| variant | idea | speedup | onset | timing_corr |
|---|---|---|---|---|
| exp2_s2 | every segment at half rate (9/5/5/5/5 f), RIFE back | 1.6x | f12 | 0.80 |
| exp2_min9 | half rate, but never below 9 f (3 latents) | 1.2x | f12 | 0.86 |
| kf49 | one 49-f clip, all 6 anchors as interior keyframes | 1.3x | f12 | 0.92 |
| kf25 | one 25-f clip (half rate), anchors pinned, RIFE piecewise | 2.9x | f12 | 0.86 |

The cause is Wan's temporal VAE. It compresses 4 frames into one latent (a clip is 1 + 4n frames, i.e.
n + 1 latents), and the transformer reasons over latents, not frames. The first latent of a clip is a
single frame that is pinned to the start anchor. A 9-frame segment therefore has only 2 latents of
freedom, and a 5-frame segment has 1. When the frame count halves, the latent count halves too. The model
then has too few steps to do a gradual transformation, so it keeps the starting identity for the first
latent and morphs abruptly in the next one. exp2_s2 shows exactly this: human until f8, then a sudden
morph, and RIFE ghosting on fast limbs. Keeping at least 3 latents per segment (exp2_min9) only fixes
the segments that were already full rate. The shortened 17- and 13-frame segments still lag.

The single-pass variants test whether anchors can fix the timing instead of segment lengths. They
cannot. VACE packs its mask at latent resolution (nearest-exact over each 4-frame group), so an interior
keyframe that is not latent-aligned is a soft hint, not a constraint. The model passes through the k1/k4
anchors late (kf49: still human at f6, a sudden fall at f9, a different body at f36). At half rate
(kf25) RIFE then has to bridge large pose gaps, which blurs the lion and darkens it.

**Conclusion for the report.** In a latent video model, frame-level reuse does not save "frames". It saves
latents, and latents are the model's unit of temporal reasoning. Fewer latents means less time for the
transformation, so the timing changes and quality does not just degrade gracefully. Reuse that keeps the
latent timeline intact works well: across steps (caching, CFG truncation, distillation), and across
independent units (parallel segments and seams). Stacking those gives 12x with the morph's timing intact.

Artifacts: `<variant>/out.mp4`, `<variant>/sheet.png` (baseline / variant / |diff|), `RESULTS.md`,
`results.csv`, `speed_vs_lpips.png`. Code: `scripts/speed/{engine,run_matrix,bench_metrics,interp,sheets}.py`.

## Phase 4: speed on the current Recipe 2 and preview-then-finalize screening (2026-12-08)
**Engine path.** `scripts/speed/anchored.py` runs Recipe 2 + endpoint fix (`bundles/qwen_lock44_tops`, `--endpoint_weights 1,1,0,…,0,1`, `*_orig` prompts) with the model loaded once. Within one process, its loop is bit-identical to stock `pipe()` (latent maxdiff 0 at 40 steps). The frontier script itself is bit-reproducible across GPUs. Engine renders are not bit-reproducible across processes, though: two engine renders of seed 0 differ at 28 dB PSNR, and engine vs frontier is 31.5 dB. So the engine path is the same recipe but not byte-identical. The likely cause is that kernel selection depends on memory state with the model fully resident on the GPU (not proven).

**Speedups.** Frontier `run_r2.sh` takes 261 s/clip. Engine numbers per clip:
- full40: 208 s
- cfg_trunc: 164 s
- MagCache: 106 s
- mag_cfg: 87 s (3.0x). Every MagCache/CFG variant is within run-to-run noise (28–29 dB vs full40).
- lx2v8: 26 s; 21 s with compile
- lx2v4: 15 s; 12.5 s with compile (21x)

**Preview screening does NOT hold.** 24 seeds, lx2v4+compile previews vs 40-step finals:
- Spearman ρ, composite: +0.06
- Spearman ρ, peak adj LPIPS: −0.01
- Spearman ρ, k1 pop: +0.17
- Top-3 overlap: 0/3. Gate verdict agrees on 11/24 seeds.

lx2v4 almost always crosses k1 more smoothly (gate pass 18/24 vs 7/24), so it does not show how the 40-step render will behave. Do not use it to screen seeds for football. Not finished (scope cut): mag_cfg/lx2v8 preview tiers, the warm-start bonus, and full40/mag_cfg compile timings.
Details: `phase4/ANALYSIS.md`. Best 40-step seeds (7, 11, 0): `phase4/best_seeds/`.

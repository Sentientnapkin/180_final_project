# Speed research: per-frame baseline vs reuse (phases 1-3)

| variant | frames | lpips_mean | lpips_max | clip_gate_margin | morph_on | morph_off | timing_corr | flicker_warp_err | frame_diff_mean | seam_pop_max | seam_pop_mean | global_pop_ratio | wall_s | speedup | gpus | model_calls | full_calls | skipped_calls | full_res_equiv_calls | peak_vram_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 49 | 0.0000 | 0.0000 | 0.0588 | 7 | 38 | - | 2.32 | 8.20 | 1.65 | 1.36 | 1.62 | 257.97 | 1.00 | 1 | 480.00 | 480.00 | 0.00 | 480.00 | 51.50 |
| teacache | 49 | 0.0324 | 0.0565 | 0.0616 | 8 | 37 | 0.99 | 2.19 | 7.93 | 1.65 | 1.35 | 1.76 | 144.44 | 1.79 | 1 | 480.00 | 260.00 | 220.00 | 260.00 | 52.10 |
| magcache | 49 | 0.0252 | 0.0434 | 0.0607 | 6 | 38 | 0.99 | 2.24 | 7.89 | 1.73 | 1.39 | 1.66 | 145.04 | 1.78 | 1 | 480.00 | 270.00 | 210.00 | 270.00 | 52.30 |
| cfg_trunc | 49 | 0.0248 | 0.0392 | 0.0594 | 8 | 38 | 0.99 | 2.25 | 8.06 | 1.65 | 1.37 | 1.65 | 197.50 | 1.31 | 1 | 360.00 | 360.00 | 0.00 | 360.00 | 51.50 |
| coarse2fine | 49 | 0.1391 | 0.2101 | 0.0538 | 12 | 37 | 0.90 | 2.85 | 8.03 | 2.98 | 2.04 | 2.44 | 150.21 | 1.72 | 1 | 500.00 | 500.00 | 0.00 | 275.00 | 51.50 |
| seg_chain_reuse | 49 | 0.1471 | 0.2594 | 0.0180 | 7 | 42 | 0.58 | 2.47 | 9.66 | 3.08 | 2.38 | 3.10 | 179.06 | 1.44 | 1 | 320.00 | 320.00 | 0.00 | 320.00 | 52.20 |
| attempt_scratch | 49 | 0.0356 | 0.1042 | 0.0578 | 10 | 37 | 0.99 | 2.32 | 8.09 | 1.68 | 1.38 | 1.70 | 255.64 | 1.01 | 1 | 480.00 | 480.00 | 0.00 | 480.00 | 51.50 |
| attempt_reuse | 49 | 0.0531 | 0.0873 | 0.0435 | 9 | 35 | 0.96 | 2.78 | 9.48 | 1.43 | 1.28 | 1.56 | 150.19 | 1.72 | 1 | 280.00 | 280.00 | 0.00 | 280.00 | 51.50 |
| parallel_segments | 49 | 0.0158 | 0.0348 | 0.0596 | 7 | 38 | 1.00 | 2.32 | 8.22 | 1.65 | 1.36 | 1.63 | 105.00 | 2.46 | 5 | 480.00 | 480.00 | 0.00 | 480.00 | 51.50 |
| mag_cfg | 49 | 0.0312 | 0.0522 | 0.0609 | 6 | 38 | 0.99 | 2.24 | 7.75 | 1.71 | 1.38 | 1.74 | 119.27 | 2.16 | 1 | 360.00 | 215.00 | 145.00 | 215.00 | 52.60 |
| exp2_s2 | 49 | 0.1363 | 0.2079 | 0.0638 | 12 | 48 | 0.80 | 2.28 | 6.01 | 2.38 | 2.04 | 2.72 | 162.64 | 1.59 | 1 | 480.00 | 480.00 | 0.00 | 480.00 | 51.50 |
| baseline_compile | 49 | 0.0198 | 0.0321 | 0.0581 | 6 | 38 | 0.99 | 2.25 | 8.14 | 1.59 | 1.36 | 1.67 | 181.83 | 1.42 | 1 | 480.00 | 480.00 | 0.00 | 480.00 | 51.50 |
| baseline_sage1 | 49 | 0.0244 | 0.0555 | 0.0589 | 7 | 37 | 0.99 | 2.25 | 8.19 | 1.67 | 1.36 | 1.66 | 276.77 | 0.93 | 1 | 480.00 | 480.00 | 0.00 | 480.00 | 51.50 |
| mag_cfg_sage1 | 49 | 0.0352 | 0.0732 | 0.0608 | 7 | 38 | 0.99 | 2.23 | 7.75 | 1.80 | 1.42 | 1.71 | 125.31 | 2.06 | 1 | 360.00 | 215.00 | 145.00 | 215.00 | 52.90 |
| stack_par3 | 49 | 0.0313 | 0.0522 | 0.0612 | 6 | 38 | 0.99 | 2.25 | 7.76 | 1.71 | 1.38 | 1.72 | 71.55 | 3.61 | 3 | 360.00 | 215.00 | 145.00 | 215.00 | 52.20 |
| stack_par3_pseams | 49 | 0.0313 | 0.0521 | 0.0614 | 7 | 38 | 0.99 | 2.23 | 7.78 | 1.71 | 1.38 | 1.71 | 59.85 | 4.31 | 3 | 360.00 | 215.00 | 145.00 | 215.00 | 52.20 |
| stack_par3_pseams_compile | 49 | 0.0337 | 0.0543 | 0.0606 | 7 | 38 | 1.00 | 2.22 | 7.80 | 1.70 | 1.39 | 1.66 | 47.73 | 5.40 | 3 | 360.00 | 215.00 | 145.00 | 215.00 | 52.10 |
| stack_s2_par3 | 49 | 0.1356 | 0.2152 | 0.0645 | 12 | 48 | 0.78 | 2.30 | 5.73 | 2.52 | 2.16 | 3.03 | 44.86 | 5.75 | 3 | 360.00 | 215.00 | 145.00 | 215.00 | 52.00 |
| stack_s2_par3_compile | 49 | 0.1360 | 0.2182 | 0.0636 | 12 | 37 | 0.86 | 2.28 | 5.73 | 2.46 | 2.16 | 3.13 | 35.82 | 7.20 | 3 | 360.00 | 215.00 | 145.00 | 215.00 | 51.80 |
| lx2v4 | 49 | 0.0994 | 0.1538 | 0.0590 | 7 | 39 | 0.98 | 2.11 | 7.22 | 1.56 | 1.19 | 1.73 | 25.31 | 10.19 | 1 | 28.00 | 28.00 | 0.00 | 28.00 | 51.50 |
| lx2v8 | 49 | 0.0804 | 0.1343 | 0.0606 | 8 | 38 | 0.98 | 2.10 | 7.81 | 1.55 | 1.20 | 1.88 | 39.35 | 6.56 | 1 | 56.00 | 56.00 | 0.00 | 56.00 | 51.50 |
| lx2v4_par3_pseams_compile | 49 | 0.0996 | 0.1573 | 0.0594 | 7 | 40 | 0.98 | 2.05 | 7.20 | 1.57 | 1.21 | 1.76 | 21.05 | 12.26 | 3 | 28.00 | 28.00 | 0.00 | 28.00 | 51.50 |
| crop | 49 | 0.1352 | 0.1993 | 0.0569 | 11 | 41 | 0.89 | 2.36 | 7.66 | 1.76 | 1.27 | 1.94 | 140.27 | 1.84 | 1 | 480.00 | 480.00 | 0.00 | 258.20 | 48.60 |
| crop_stack_par3_pseams_compile | 49 | 0.1341 | 0.1985 | 0.0599 | 10 | 42 | 0.89 | 2.33 | 7.27 | 2.07 | 1.37 | 1.71 | 31.85 | 8.10 | 3 | 360.00 | 215.00 | 145.00 | 115.20 | 48.70 |
| lx2v4_crop_par3_pseams_compile | 49 | 0.1259 | 0.1947 | 0.0573 | 12 | 39 | 0.89 | 2.00 | 6.41 | 1.53 | 1.11 | 1.92 | 17.40 | 14.83 | 3 | 28.00 | 28.00 | 0.00 | 15.10 | 48.50 |
| exp2_min9 | 49 | 0.1036 | 0.2056 | 0.0577 | 12 | 37 | 0.86 | 2.25 | 7.48 | 1.59 | 1.49 | 1.95 | 207.95 | 1.24 | 1 | 480.00 | 480.00 | 0.00 | 480.00 | 51.50 |
| kf49 | 49 | 0.1477 | 0.2121 | 0.0541 | 12 | 37 | 0.92 | 2.01 | 8.98 | 2.40 | 1.74 | 2.30 | 192.58 | 1.34 | 1 | 80.00 | 80.00 | 0.00 | 80.00 | 51.60 |
| kf25 | 49 | 0.1566 | 0.2271 | 0.0474 | 12 | 39 | 0.86 | 2.22 | 7.20 | 1.81 | 1.29 | 1.85 | 89.26 | 2.89 | 1 | 80.00 | 80.00 | 0.00 | 80.00 | 51.50 |

- Baseline: `/data/backups/rganapa/Sebastian/morph_runs/speed/baseline_40step/out.mp4`; seams at frames [13, 21, 28, 37]; CLIP gate window f17-28 (full frame).
- Backends: LPIPS=lpips(alex), flow=raft, CLIP=openai/clip-vit-base-patch32@3d74acf9.
- lpips vs baseline (lower = closer); clip_gate_margin > 0 passes the gate's animal check; flicker_warp_err = flow-warped temporal error, 0-255 (lower = steadier); seam_pop ~1 = invisible join.
- morph_on / morph_off = first / last frame whose 5-frame-smoothed CLIP lion-vs-human margin is > 0; timing_corr = correlation of that smoothed curve with the baseline's (morph timing match).
- wall_s = render time with a warm persistent engine (engine load excluded); multi-GPU rows = coordinator wall from first segment dispatch to finalize (incl. per-unit overhead and mp4 writing). parallel_segments (phase 1) used 5 GPUs (0-4); phase-2 multi-GPU rows use 3 (1, 2, 4). Other jobs shared the node (GPUs 0/3/5/6/7 busy), so walls are +-5%.
- mag_cfg = MagCache 0.12 + CFG for the first 50% of steps (seams: CFG trunc only). stack_par3 = mag_cfg with segments over 3 GPUs, seams sequential on one; _pseams = the 4 seam harmonizations also in parallel (each on the unharmonized join, applied in order). exp2_s2 / stack_s2_* = exp 2 real: segments generated at ~half frame rate (4n+1 lengths 9,5,5,5,5 instead of 17,9,9,13,13) and RIFE v4.26 retimed to their span before seams.
- _compile = torch.compile(compile_repeated_blocks, fullgraph; TORCHINDUCTOR_COMPILE_THREADS=1 - the subprocess compile pool dies in the worker), one untimed warm-up of the same schedule first. _sage1 = SageAttention 1.0.6 (triton) via an SDPA patch: slower than native SDPA here; diffusers' SAGE backend needs >= 2.1.1, which has no wheel for torch 2.14/cu130.
- exp2 LPIPS ~0.14 is mostly a *different* morph, not interpolation blur: 5-frame (2-latent) segments compress the transformation (seg 0 stays human until ~f8 then morphs quickly), RIFE frames ghost on fast limbs, and a detached tail trails the runner at f44-47. Phase-1 exp2_interp (RIFE fill of a finished clip, LPIPS 0.044) is not comparable: there the kept frames were exact.
- model / full-res-equiv calls count denoiser forwards (spatial size only): the exp-2 rows make the same number of calls on ~40% fewer latent frames (11 vs 19 per chain).
- Scatter: speed_vs_lpips.png.
- Phase 3 (GPUs 1, 2, 4). lx2v4 / lx2v8 = lightx2v T2V-14B cfg+step-distill LoRA v2 rank 64 (Kijai/WanVideo_comfy@8260d429 `Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors`) fused into the VACE-14B transformer (main blocks only; the VACE blocks are untouched, as with the CausVid LoRA the formal study used), 4 / 8 steps, no CFG, flow-Euler shift 5; seams 2 / 4 steps at sigma 0.5 on the same scheduler. Timing intact (morph_on 7, timing_corr 0.98); LPIPS ~0.10 is a different sample, not a degradation: by eye the lion is as sharp, gait amplitude a little lower, one small floating blob near the feet at f45.
- crop = segments and seams rendered only inside the per-clip subject-corridor bbox + 32 px (multiple of 16; 43-62 % of the frame, 54 % of the tokens) and pasted into the plate/source-R3 background with a 16 px linear ramp. Crop-edge step vs baseline at the same pixels (sheets.py crop-edge): 1.04-1.07x on out_raw, 1.01-1.04x on out (a hard paste was 3.2x / max 10x raw, visible). Costs morph timing: onset f10-12 instead of f7 (timing_corr 0.89): the model sees less of the scene and holds the start identity longer.
- exp 2 fixes: exp2_min9 = per-segment half rate but never below 9 frames (3 latents): 17/13-frame segments -> 9, the 9-frame ones keep full rate; kf49 / kf25 = the whole timeline as one VACE clip (49 / 25 frames) with all six anchors pinned as interior keyframes, kf25 retimed anchor-to-anchor with RIFE (no seams). All three onset at f12 (timing_corr 0.86-0.92): see FINDINGS.md.
- Contact sheets (baseline / variant / |diff|, every 3rd frame): `<variant>/sheet.png`; crop-edge metrics: `<variant>/crop_edge.json`. Previous phase-2 tables: _RESULTS_phase2.md / _results_phase2.csv.

## Phase 4 (Recipe 2 + endpoint fix, engine path, seed 0, GPU-resident, warm)
| variant | s/clip | speedup vs frontier 261 s | calls (full) | PSNR vs frontier f9_s0 |
|---|---|---|---|---|
| frontier run_r2.sh (offload) | 261.4 | 1.0 | 80 | (bit-exact rerun) |
| engine full40 | ~208 | 1.26 | 80 | 31.5 (other engine run: 28.2) |
| cfg_trunc 0.5 | ~164 | 1.6 | 60 | 28.1 |
| magcache 0.12 | 105.6 | 2.5 | 80 (40) | 28.5 |
| mag_cfg | 87.4 | 3.0 | 60 (32) | 28.5 |
| lx2v8 / +compile | 26.2 / 20.8 | 10 / 12.6 | 8 | 21.7 |
| lx2v4 / +compile | 15.2 / 12.5 | 17 / 21 | 4 | 21.7 |
Preview (lx2v4) vs final rank agreement: see phase4/ANALYSIS.md (ρ composite +0.06, top-3 overlap 0/3).

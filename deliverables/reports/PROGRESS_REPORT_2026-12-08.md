# Progress report: 2026-12-08 (person-to-animal video morph, CS 180)

Branch `exp/visual-v2` was pushed to GitHub at 86297a7. Later commits are local only: 8cc2543 (rider fix), the football agents' commits through c7bfdc3, and any newer ones.
All outputs are under `/data/backups/rganapa/Sebastian/morph_runs/`.

## 1. Speed research: reusing earlier work instead of rendering from scratch
Baseline: a 40-step Wan2.1-VACE 14B render of a 49-frame chained beach clip, about 258 s with the model kept on the GPU (the old reload-and-offload script took 759 s).

| Method | Time | Speedup | LPIPS vs baseline | Verdict |
|---|---|---|---|---|
| Load the model once, no CPU offload | 258 s vs 759 s | ~2.9× | – | free |
| MagCache / TeaCache (skip near-identical steps) | ~145 s | 1.8× | 0.025–0.03 | near-identical |
| CFG on early steps only | 198 s | 1.3× | 0.025 | near-identical |
| Segments + seams in parallel on 3 GPUs + compile (stacked) | 48 s | 5.4× | 0.034 | near-identical |
| 4-step distillation LoRA (lightx2v) + parallel + compile | 21 s | 12.3× | ~0.10 (a different sample; looks equivalent) | best trade-off |
| Crop-only rendering | 17–32 s | up to 14.8× | 0.13 | morph starts 3–5 frames late |
| Frame reuse (render fewer frames, RIFE fill) | – | 1.2–2.9× | 0.10–0.16 | **fails**: Wan packs 4 frames per latent, so fewer frames shift the morph timing |
| Low-res draft / reuse earlier attempt / reuse previous segment | 150–179 s | 1.4–1.7× | 0.05–0.15 | visible artifacts |

**Phase 4:** cheap previews do NOT predict which seeds look best at full quality. Over 24 seeds, ρ ≈ 0.06 and the top-3 overlap is 0/3. Previews also pass the morph gate more often (18/24 vs 7/24) because they smooth the transition.

**Takeaway:** reuse across denoising steps and parallel hardware works. Reuse across frames does not work with this model. Fast previews work as candidate finals, but not as predictors of full-quality results.

Files: `speed/RESULTS.md`, `speed/FINDINGS.md`, `speed/speed_vs_lpips.png`, `speed/phase4/ANALYSIS.md`.

## 2. Beach clip quality (lion morph)
- **Round 1:** the snap back to the runner at f40/41 was an off-by-one in latent anchoring, not reference-image conditioning. Fixed by freeing slot 11 and pixel-locking from f44. The Gemini/Qwen mixed keyframes lost to all-Qwen. Report: `visual_experiments/frontier/REPORT.md`.
- **Round 2:**
  - The half-face return keyframe and a return-window prompt removed the "long red hair" and the barefoot return.
  - The softer k1 lock gave the smoothest outbound morph so far (seed 11).
  - Only 2 of 6 seeds pass the gate, and the seed-23 outbound pop is not fixed.
  - Review: `visual_experiments/frontier_r2/ROUND2_REVIEW.md`. Recommended 720p config: seed 11, 50 steps (not run; needs sign-off).
- The Road port was stopped by the user's scope cut.

## 3. Football highlight reel (main focus now)
**Concept:** a ~60 s college-football highlight reel. Each shot is a whole real play with one one-way morph (mascot ↔ player) inside a 5 s generated window; the rest is untouched real footage. The structure follows 8 real hype montages (build-up, black beat, plays, hero, end card). Files: `football/STYLE_NOTES.md` and `football/SCRIPT.md` (v4).

**Footage:** about 40 real highlight clips (YouTube via yt-dlp, class use only), all logged in `football/SOURCES.md`. Animatics v1–v6 (`football/animatic_v6.mp4` is the latest). Music is a placeholder that repeats a section.

**Pipeline problems found and fixed:**
1. **Wrong facing:** the uw husky faced right while the runner moved left. Fixed.
2. **"Rider":** the model invented a football player on the animal's back. Cause: the animal phase left a tall human-shaped region blank. Fix: `fb_plate_fill.py` puts the carrier-removed clean plate outside the animal footprint and opens the human envelope gradually. Riders went from 8/12 seeds to 0.
3. **Crumple and fur cape:** the animal had to go from four legs to upright in about 12 frames. Fix: a new keyframe of the animal rearing onto its hind legs, plus a slower envelope opening (f18–52).
4. **Speed:** iteration moved to the 4-step LoRA + compile (seconds per render), with a one-command pipeline per shot (`fb_pipeline.py`), Qwen-Image Lightning for keyframes, and all shots running in parallel.

**Shot status (as of ~13:40 UTC):**

| Shot | Direction | Status |
|---|---|---|
| Washington (husky) | animal → player | **Done**: `football/renders/best/uw_hl1.mp4` (rearing husky becomes Ross as one body; the change is a bit quick) |
| Texas (longhorn) | animal → player | **Done**: `best/tex_hl1.mp4`. One flaw: diving defenders vanish around f16/f36 |
| Cal (golden bear, hero) | **player → bear** after clearing the defenders (user change) | Fix rounds running. The first reversed try had two bodies. The old animal→player version is still in `best/` |
| Penn State (mountain lion) | player → animal | Fix rounds running |
| Georgia (bulldog) | – | Dropped: the carrier is ~20 px tall |
| LSU (two layers) | tiger + elephant | Bonus after the 4. Clip: Ja'Marr Chase vs Alabama (`candidates/lsu2_1`). Two single-subject renders composited per frame (`fb_layer.py`, to write) |

**Quality bar (user):** very high. Each final is the best of the fast render vs. a few plain full40 seeds, by eye. Reject riders, ghosts, capes, crumples, seam pops and background drift.

## 4. Other tracks
- **Eval framework:** brief in `eval_framework/HANDOFF.md`, worktree `180_final_project_eval` (branch `exp/eval-framework`). Stopped by the user so effort goes to football; no code yet.
- **Gemini (paid API):** all usage was in Wave 3.5 (04:20–05:48 UTC): 26 billed calls, 14 images, 27 s of video. There have been no calls since, and agents are barred from it. Ledger: `GEMINI_USAGE.md`.

## 5. Open items and decisions for the user
1. Finish the 4 shots (Cal reversed and Penn State are in progress), then the LSU bonus.
2. Choose a music track (the placeholder repeats a section).
3. 720p for the final shots: needs sign-off.
4. Push the newer commits to GitHub: needs OK.
5. Revoke the GitHub token that was pasted in chat.
6. Later, per the user's plan: the speedup study repeated on the frozen football recipe, plus the eval framework.

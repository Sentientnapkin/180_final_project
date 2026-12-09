# Phase 4: Upstream latency + interactive re-morph (summary)

**Verdict: Win on cold start (3.1x); Mixed on interactivity.** The 16-30 s re-morph target is **not met**:
- a schedule change takes 33 s;
- a species swap takes 87-89 s measured (about 58 s projected on a healthy second GPU).

Full report with the stage-by-stage profile, fidelity tables and reproduce commands: [phase4/INTERACTIVE_SPEED.md](phase4/INTERACTIVE_SPEED.md). Code: `scripts/football/fb_fast_prep.py`, tests `tests/test_fb_fast_prep.py`. The defaults of `fb_pipeline` and `fb_render` are unchanged.

Setup: Cal (cal_hl1_81w, c4 recipe), lx2v4 seed 27, 832x480, 81 f, H100.

| | before | after (measured) |
|---|---|---|
| Cold start, video -> final.mp4 | 377.7 s (old table); 350.7 s re-measured | **112.0 s** on 2 GPUs (about 93 s projected with a healthy 2nd GPU) |
| Upstream prep (video -> bundle) | 287 s (280 s today) | **61.8 s** |
| Clean plate | 151.8 s | **3.7 s** (SIFT once per frame + fork pool, instead of SIFT per pair) |
| Re-morph: schedule Early / Late | full pipeline | **33 s** to out.mp4, 39-40 s to final.mp4 |
| Re-morph: species bear -> lion / wolf | full pipeline | **87 / 89 s** (Qwen on throttled GPU 5); about 58 s projected |

![cold start and re-morph timelines](phase4/fig_phase4_interactive_speed.png)

## What changed
- **Stage graph.** SAM 2 then Wan run on GPU a, Qwen Lightning keys on GPU b from t = 0, and a CPU pool does plate, regions and bundle. Models stay resident in Pipe-based workers. `/dev/shm` is full on this host, so there is no mp.Queue or Pool.
- **`source_cache.npz`.** It holds the frames, SAM 2 masks, plates and base regions, keyed by a sha256 of the inputs, and loads in 0.5-0.7 s. A schedule change re-runs only bundle -> fill -> render -> post. A species swap also re-runs footprint -> keys.
- **In-memory bundle.** It is **bit-identical** to the disk path and takes 4 s instead of 14 s.
- **Fidelity.** Every CPU stage is bit-exact. The SAM 2 / Qwen differences between the fast and sequential paths are the same size as the original pipeline's own run-to-run noise (final.mp4 mean abs 2.44 both ways).

## Why 16-30 s is not reached
- **Render floor.** The warm lx2v4 render alone is 27.8 s (conditioning encode 7 s + 4-step denoise 16 s + decode 3.5 s).
- **Species swaps need keys.** They also need 5 Qwen keys: 19 s on a healthy H100, 48-52 s on the throttled GPU 5.
- **Remaining levers** (not done):
  - a preview post (-5 s);
  - content-keyed anchor latents, which need an `anchored.py` change (-3 s);
  - splitting keys across 2 Qwen GPUs (-9 s).
- **Stay at 480p while interactive.** Native 720p lx2v4 is about 100 s, so interactive use should stay at 480p and promote afterwards (see WS-C).

Review videos (cluster only): `morph_runs/next_gen_opt/phase4_interactive/review/rm25b_{sched_early,sched_late,species_lion,species_wolf}_s27_halfspeed.mp4`.

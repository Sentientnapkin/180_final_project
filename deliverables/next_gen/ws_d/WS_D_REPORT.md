# WS-D: counterfactual transformation schedules (temporal controllability)

**Verdict: WIN on controllability (beach strong, Cal moderate). Mixed on pass rate.** The same source, animal, seed and lx2v4 recipe were rendered under Early, Centered and Late schedules.

- **Timing moves with the request.** The measured morph midpoint follows the requested one:
  - beach shift gain 0.96 / 1.04 (seeds 0 / 1);
  - Cal shift gain 0.86 / 0.74 (seeds 15 / 5).
- **Ordering is monotonic.** Onset and midpoint ordering hold in 4/4 clips. Arrival ordering holds in 3/4: Cal s15 Centered and Late both arrive at f44.
- **No timing collapse.** The max pairwise curve L1 is 0.30–0.41, against a collapse threshold of 0.08.
- **Single body throughout, by hand check.**
  - Beach: Early and Late fail only the strict Gradual condition, because LPIPS-T peaks at 0.29–0.33 (> 0.20) when the ramp is compressed to 8 frames.
  - The structural flags on Cal f50–55 are bear-gait false positives (two_peaks), seen in the Centered render too.

## Method: one schedule → conditioning function (`scripts/next_gen/ws_d.py: schedule_conditioning`)
Every time-indexed piece of the frozen recipe is defined once, on its own canonical schedule:
- beach `hf_soft_k4t50` on `sched_sym_242`;
- Cal `c4` on `h2a:14,52`, including the time-reversed one-way build and fb_plate_fill.

For a requested schedule, all of it is re-timed by ONE piecewise-linear warp φ, which maps the landmarks (0, onset, arrival[, return onset, recovery], n−1) onto the canonical ones. The warp drives:
- envelope progress clock;
- whole-frame source locks;
- keyframe placement: round(φ⁻¹(canonical key frame));
- J-3way per-slot [h, m, a] weights;
- per-slot endpoint latent anchors;
- the m_return start slot;
- the Cal plate-fill opening window.

There are no per-schedule hand edits.

**Centered reproduces the frozen recipe exactly.**
- Its bundles (video, mask, regions) and J3 / endpoint tables are bit-identical to the frozen beach and Cal bundles (`centered_identity_check.json`).
- Rendered beach Centered s0 matches Step-2 B5 s0 at 168 dB PSNR (identical).
- Cal Centered s15 matches B5 s15 at 39.9 dB. The bundle is identical, so the gap is compile / run numerics.

**Keyframes are re-timed, not regenerated.** The keys are Qwen edits of the source frame at their canonical frame, so their pose, position and background belong to that frame. A moved key keeps its subject pixels (|key − plate| > 28, the bundle threshold). The subject is translated and scaled with the source runner box, then composited over the clean plate of the new frame. No Qwen or paid-API calls were made.

**Schedules:**
- Beach (49 f):
  - Early = `sched_early_long` (rt:5,12,37,44);
  - Centered = `sched_sym_242` (rt:5,20,29,44);
  - Late = `sched_late_fast` (rt:17,24,33,40).
- Cal (81 f, player→golden bear):
  - Early = h2a:6,30;
  - Centered = h2a:14,52;
  - Late = h2a:34,58.
- Seeds: beach 0 (primary) and 1. Cal 15 (best B5 seed) and 5.

## Requested vs measured (calibrated CLIP progress ŝ, comp view; `eval_bench/schedule_eval.py`)
| clip | schedule | spec | onset req→meas (err) | mid req→meas (err) | arrival req→meas (err) | return / recovery req→meas | max |bnd err| | E_sched | pass | single-body (v1 / struct) |
|---|---|---|---|---|---|---|---|---|---|---|
| beach_s0 | early | `sched_early_long` | 5→8 (3) | 8.5→10 (1.5) | 13→13 (0) | 37→21 (-16) / 45→42 (-3) | 16 | 0.185 | fail (5/6) | single / ok |
| beach_s0 | centered | `sched_sym_242` | 5→9 (4) | 12.5→11 (-1.5) | 21→14 (-7) | 29→24 (-5) / 45→39 (-6) | 7 | 0.142 | PASS (6/6) | single / ok |
| beach_s0 | late | `sched_late_fast` | 17→19 (2) | 20.5→21 (0.5) | 25→22 (-3) | 33→17 (-16) / 41→17 (-24) | 24 | 0.108 | fail (5/6) | single / ok |
| beach_s1 | early | `sched_early_long` | 5→8 (3) | 8.5→9 (0.5) | 13→11 (-2) | 37→40 (3) / 45→42 (-3) | 3 | 0.130 | fail (5/6) | single / ok |
| beach_s1 | centered | `sched_sym_242` | 5→10 (5) | 12.5→11 (-1.5) | 21→17 (-4) | 29→13 (-16) / 45→37 (-8) | 16 | 0.150 | PASS (6/6) | single / ok |
| beach_s1 | late | `sched_late_fast` | 17→20 (3) | 20.5→21 (0.5) | 25→22 (-3) | 33→17 (-16) / 41→17 (-24) | 24 | 0.107 | fail (5/6) | single / ok |
| cal_s15 | early | `h2a:6,30` | 6→17 (11) | 18→18 (0.0) | 31→29 (-2) | – | 11 | 0.245 | fail (5/6) | single / FLAG |
| cal_s15 | centered | `h2a:14,52` | 14→29 (15) | 33→31 (-2.0) | 53→44 (-9) | – | 15 | 0.300 | fail (5/6) | single / ok |
| cal_s15 | late | `h2a:34,58` | 34→37 (3) | 46→42 (-4.0) | 59→44 (-15) | – | 15 | 0.296 | fail (4/6) | multi / FLAG |
| cal_s5 | early | `h2a:6,30` | 6→21 (15) | 18→23 (5.0) | 31→30 (-1) | – | 15 | 0.267 | fail (3/6) | multi / ok |
| cal_s5 | centered | `h2a:14,52` | 14→29 (15) | 33→30 (-3.0) | 53→44 (-9) | – | 15 | 0.317 | fail (5/6) | single / FLAG |
| cal_s5 | late | `h2a:34,58` | 34→41 (7) | 46→44 (-2.0) | 59→56 (-3) | – | 7 | 0.283 | fail (5/6) | single / ok |

| clip | monotonic onset / mid / arrival | shift gain (mid) | mean max |bnd err| | E_sched mean | max pairwise curve L1 | collapse |
|---|---|---|---|---|---|---|
| beach_s0 | True / True / True | 0.964 | 15.67 | 0.1449 | 0.3108 | False |
| beach_s1 | True / True / True | 1.036 | 14.33 | 0.1291 | 0.2984 | False |
| cal_s15 | True / True / False | 0.857 | 13.67 | 0.2803 | 0.3746 | False |
| cal_s5 | True / True / True | 0.743 | 12.33 | 0.2888 | 0.4112 | False |

| clip | schedule | return onset req→meas (err) | recovery req→meas (err) |
|---|---|---|---|
| beach_s0 | early | 37→18 (-19) | 45→42 (-3) |
| beach_s0 | centered | 29→24 (-5) | 45→39 (-6) |
| beach_s0 | late | 33→24 (-9) | 41→38 (-3) |
| beach_s1 | early | 37→40 (3) | 45→42 (-3) |
| beach_s1 | centered | 29→27 (-2) | 45→37 (-8) |
| beach_s1 | late | 33→36 (3) | 41→39 (-2) |

The last table is a supplement. schedule_eval searches for return crossings within ±16 f of the requested return leg. With a short hold, that window starts before the animal has arrived, which gives the "−16 / −24" entries in the main table. The supplement re-searches only after the observed arrival. Beach s0 Early still dips to ŝ≈0.65 during the lion hold (CLIP noise on a visible lion; see the strip), so its return onset is unreliable. The recovery frames are the robust return measure.

## Observations
- **Beach:** the clearest controllability result.
  - Measured midpoints for seed 0 are f10 / f11 / f21, against requested 8.5 / 12.5 / 20.5.
  - Onsets are consistently 2–5 f late, the same bias as the frozen baseline.
  - Early gives a long lion hold (f12–40). Late keeps the runner human until ~f19, then a fast drop into the lion and an early return.
  - All six renders are single bodies.
- **Cal:** the bear forms in the requested order: Early ~f24, Centered ~f32–36, Late ~f40–44.
  - The Late arrival (f44 for s15, f56 for s5) runs ahead of the requested f59. The model completes the change faster than asked.
  - Cal ŝ is noisy (broadcast pan; E_schedule ≈ 0.3 for every B5 Cal seed in Step 2), so the boundary errors there are ±10 f class.
  - No Cal B5 seed passes the strict schema, Centered included. Gradual fails everywhere.
- **Schema notes:**
  - The fixed per-frame LPIPS-T Gradual threshold penalizes requested fast ramps by construction. A schedule-aware Gradual (threshold scaled by the requested ramp slope) would be needed to judge compressed schedules.
  - v1 single-body flagged Cal Early s5 and Late s15. By hand, both are single bodies: a hybrid with jersey remnants, and a bear in gait.

## Review paths (`morph_runs/next_gen_opt/phase2_algorithms/ws_d/`)
- `ws_d_counterfactual_beach.mp4` (+ `_halfspeed`, `_s1`) and `ws_d_counterfactual_football.mp4` (Cal s15; + `_halfspeed`, `_s5`): three labeled rows (Early / Centered / Late) with the requested g bar.
- `fig_counterfactual_schedules.png`, `strip_<task>_s<seed>.jpg`, `bundles/<task>_<sched>/conditioning.jpg` (envelope, locks, keys per schedule), and `ws_d_results.json`.

Reproduce: `ws_d.py check | bundles`, `ws_d_run.sh 7 render render --gpu 7 --compile`, `ws_d_run.sh 7 score score`, `ws_d.py report`. Tests: `tests/test_ws_d.py`.

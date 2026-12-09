# Football finals and beach 720p audit: method-independent scores

Credibility run, Step 1. Code: `scripts/eval_bench/credibility.py` (`finals`, `beach720`). Full tables and JSON are in
`morph_runs/eval_framework/credibility_run/step1_finals/`.

## How the numbers are made
- **Regions:** R1, R2 and R3 are rebuilt from each shot's source only: the SAM 2 runner mask plus the source-derived clean plate.
  - The ground shadow is where the source is darker than the plate near the feet.
  - The generation envelopes (`fb_plate_fill`, T-v2, `bundles/*/regions.npz`) are never read.
  - R3 sensitivity is reported with R1 ∪ R2 dilated by ±10 px.
- **Clips:** `football/renders/best/{uw,tex,psu,cal}_hl1_{480p,720p}.mp4` over the 81-frame (5 s) window.
  - uw = player→husky on `uwh_hl1_81w`.
  - tex = longhorn→player.
  - psu and cal = player→animal.
- **720p:** uw, tex and psu are `fb_720 post` (the 480p morph upscaled over the real 720p source). Cal is a native 720p render.
  - Each is scored against the real 720p source window.
- **Requested schedule:** the winning bundle's role timing, mirrored to output time for the reverse shots:
  - uw and cal `h2a:14,52`;
  - psu `h2a:20,62`;
  - tex `a2h:18,60`.
- **Strict schema:** the pre-registered `schema.py` thresholds.

## Football (480p | 720p)

| Shot | R3 LPIPS (−10/+10 px) | R3 MSE | End DINO | Spill % | ŝ peak | E_sched | midpoint err (f) | LPIPS-T crop / full, in-leg peak | CCI | R3 flow rel | centroid err (×H) | 1-body bad frames | Strict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uw | 0.020 (0.027/0.015) \| 0.021 | 2.5e-4 | 0.999 | 5.3 \| 8.0 | 1.02 | 0.37 | +27 | 0.180/0.161 \| 0.185/0.164 | 0.10 | 0.06 | 0.09 | 1 % | fail: OnTime, Preserved (spill) |
| tex | 0.098 (0.104/0.092) \| 0.121 | 3.6e-3 | 0.998 | 43 \| 45 | 1.94 | 0.48 | −23 | 0.279/0.293 \| 0.280/0.292 | 0.05 | 0.20 | 0.08 | 2 % | fail: Gradual, OnTime, Preserved |
| psu | 0.026 (0.032/0.021) \| 0.033 | 2.1e-4 | 0.999 | 15 \| 15 | 0.81 | 0.19 | −5 | 0.382/0.331 \| 0.391/0.336 | 0.06 | 0.12 | 0.12 | 0 % | fail: Gradual, OnTime, Preserved |
| cal | 0.068 (0.080/0.056) \| 0.059 | 1.4e-3 | 0.998 | 30 \| 36 | 1.21 | 0.27 | −10 | 0.320/0.359 \| 0.331/0.362 | 0.08 | 0.16 | 0.08 | 1 % | fail: Gradual, OnTime, Preserved |

The composited R3 MSE and R3 LPIPS are 0 by construction. The composited endpoint DINO is ≥ 0.998 for every shot.

![Football finals (720p strips)](fig_football_finals_strips.png)

**Reading:**
- **What holds:** the background is well preserved.
  - R3 LPIPS is ≤ 0.03 for uw and psu, and endpoint DINO is ≥ 0.998 for every shot.
  - No shot raises the single-body heuristic.
  - The upscaled 720p versions score within about 0.01 R3 LPIPS of the 480p versions.
- **Why the strict schema fails all 4 shots:**
  1. **Timing.** The morph does not follow the bundle envelope: uw is late (+27 f), and tex (−23 f) and cal (−10 f) are early.
     - Cal's fast crouch-into-bear at f20–24 is a deliberate recipe choice.
  2. **Gradualness.** The single-step change in the subject crop is too large: in-leg LPIPS-T is 0.28–0.38 for tex, psu and cal.
  3. **Spill on a moving broadcast camera.** 15–45 % of the strongly changed pixels fall outside R1 ∪ R2.
     - tex also shows a global tone drift (R3 LPIPS 0.10).
- **uw** is closest to passing: it misses only OnTime and spill (5.3 % against a 5 % limit).

## Beach 720p audit (no new renders)

`hero720_hfsoft_k4t50` seeds, schedule `sched_sym_242`. Each seed is scored twice:
- **480:** on the 832×480 bench task, comparable with Exp 1.
- **720:** native 1280×720 against the bicubic-upscaled 480p source, because the beach has no 720p original.

| Seed | LPIPS-T crop in-leg (480 \| 720) | R3 LPIPS | End DINO | Strict 480 | Strict 720 |
|---|---|---|---|---|---|
| s0 | 0.319 \| 0.325 | 0.032 | 0.898 | fail: Gradual, OnTime, Preserved | fail: Gradual, OnTime, Preserved |
| s3 | 0.244 \| 0.246 | 0.030 | 0.92 | fail: Gradual | fail: Gradual |
| **s23** | 0.2005 \| **0.198** | 0.031 | 0.91 | fail: Gradual (by 0.0005) | **PASS** |
| s99 | 0.210 \| 0.215 | 0.032 | 0.92 | fail: Gradual, OnTime | fail: Gradual, OnTime |
| s11_st40 | 0.366 \| 0.372 | 0.032 | 0.91 | fail: Gradual | fail: Gradual |
| ref: 480p hero s11 | 0.183 | 0.039 | 0.92 | PASS | n/a |

![Beach 720p audit](fig_beach720_audit_strip.png)

**Verdict:**
- **s23 is the only 720p seed that passes, and only by a hair.** Its passing margin is 0.002 at 720p, and it fails at 480p by 0.0005.
  - It also passes under the recalibrated schema (LPIPS-T 0.21).
  - By eye it still shows the hoodie on the lion at f36.
- **s3 renders two overlapping lions at f24–36,** which the single-body heuristic misses.
- **The accepted 480p hero s11 remains the cleanest beach result.**

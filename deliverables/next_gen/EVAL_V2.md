# Phase 3: Eval v2 (camera-compensated metrics, structural single-body, schedule scoring, held-out)

**Verdict: Win for camera compensation; Mixed for structural detection.**
- **Camera compensation.** It removes the football Gradual false penalty on all 8 finals and cuts spill sharply. Exp 1 FAR stays **0/29**.
- **Structural detection.** The new detector is the only bench component that sees the beach 720p seed-3 double lion, but only partly. It is too noisy to gate, so it ships as a **review flag (PASS\*)**, not a gate.

Full report: [eval_v2/EVAL_V2_REPORT.md](eval_v2/EVAL_V2_REPORT.md). Code: `scripts/eval_bench/{motion_eval,structural,schedule_eval,ingest_heldout,eval_v2,eval_v2_report}.py`. Tests: `tests/test_eval_bench_v2.py`. The v1 modules and `schema.T` thresholds are unchanged.

| question | answer |
|---|---|
| Exp 1 FAR (29 failure controls) | **0/29** in v1, v2, and v2 + structural gating |
| Exp 1 genuine morphs passing | v1 2/5 -> **v2 4/5** |
| Football finals (4 shots x 480p/720p) | Gradual false penalty removed **8/8**. Spill cut on every shot. Preserved now passes on uw. **OnTime still fails** (CLIP timing, not camera). No final passes outright. |
| Seed-3 double lion caught? | **Partly.** Flagged at **f15-24 and f34-36**. By eye the double is f15-33 plus a rider-like phase f34-37, so **f25-32 are missed**. v1 single_body missed it entirely. |
| Structural detector (12 positives / 32 negatives) | **TP 10, FP 12, FN 2** (v1: 8 / 0 / 4) |

## Camera-compensated football: before -> after
- **How it works.** Camera homography from ORB + RANSAC strictly on the eroded source R3, never on the morphing foreground. Spill v2 = output aligned to the source, 1 px tolerance, non-target movers discounted, body overhang discounted. Gradual v2 = LPIPS-T in excess of the source.
- **Finding: spill is not misregistration.** Alignment and tolerance move spill by < 3 pp. The penalty came from the animal overhanging the source R1 envelope (8-19 pp) and from real re-synthesis. Texas's remaining 23 % is genuine crowd regeneration, consistent with its R3 LPIPS fail.

| clip | spill v1 -> v2 (%) | LPIPS-T leg peak v1 -> excess | failed v1 | failed v2 |
|---|---|---|---|---|
| cal 480 / 720 | 30.4 -> **11.8** / 35.6 -> **15.5** | 0.32 -> 0.056 / 0.33 -> 0.006 | Gradual, OnTime, Preserved | OnTime, Preserved |
| psu 480 / 720 | 15.2 -> **5.6** / 15.2 -> **6.2** | 0.38 -> 0.035 / 0.39 -> 0.035 | Gradual, OnTime, Preserved | OnTime, Preserved |
| tex 480 / 720 | 43.3 -> **23.4** / 44.9 -> **25.1** | 0.28 -> 0.034 / 0.28 -> 0.032 | Gradual, OnTime, Preserved | OnTime, Preserved |
| uw 480 / 720 | 5.3 -> **0.9** / 8.0 -> **3.7** | 0.18 -> 0.034 / 0.19 -> 0.040 | OnTime, Preserved | **OnTime only** |

![football before/after](eval_v2/fig_eval_v2_football_before_after.png)

**Disclosed post-hoc choice: OVERHANG = 0.15 x subject height.** This was not set a priori.
- The a-priori 0.25 h let Exp 1 hard-cut control clip_017 pass: its second lion's forequarters were counted as overhang, giving FAR 1/29.
- 0.15 h is the largest grid value that keeps FAR 0/29.
- Curve: 0 -> FAR 0; 0.15 -> FAR 0; 0.25 -> FAR 1/29 (psu passes); 0.35 -> FAR 1/29.
- The proper fix is a species-scaled R1 envelope.

Negative side-finding: motion-compensating the LPIPS-T crop by the background homography *raises* LPIPS-T, because the crop already tracks the subject. It is kept as a diagnostic only.

## Structural single-body detector (structural.py)
- **Cues.** Per-frame cues on the hysteresis foreground: two top-profile peaks, a rider "tower", an upper-half mass split, extra legs, and v1 components. A flag needs **>= 3 consecutive frames**.

| detector | TP | FP | FN |
|---|---|---|---|
| v1 single_body.py | 8 | 0 | 4 (seed 3, clip_016, clip_028, clip_029) |
| **v2 structural.py** | **10** | 12 | 2 (clip_012 uw rider, clip_016 synthetic dissolve) |
| v1 OR structural | 11 | 12 | 1 |

- **Seed 3, the honest result.**
  - Flagged at f15-24 and f34-36 (two_peaks).
  - Missed f25-32: there the rear lioness head sits nearly flush with the back line, so its prominence (0.08-0.12) equals that of the single-lion s23.
  - No parameter setting reaches FP <= 4 without losing seed 3.
- **False positives.** Most fall on hybrid frames of genuine transitions. A silhouette cannot tell a mid-transition centaur from a rider.
- **Used as a review flag, not a gate.**
  - Gating SingleBody on structural keeps FAR 0/29 but cuts genuine passes from 4/5 to 1/5.
  - So v2 keeps v1 SingleBody, and reports a clip that passes but carries a structural run as **PASS\***. Seed 3 = `PASS* [[15,24],[34,36]]`.
  - Its v1 Gradual fail disappears under source-excess LPIPS-T, so this review flag is the only thing standing between seed 3 and a clean pass. **A human must look at every PASS\*.**
- **Post-hoc design changes (disclosed).** Hysteresis foreground, the body-sized mass-split lobes, gap bridging, and the abstain and tower cues were added after seeing data. Default parameters were never changed per clip.

![seed 3 structural](eval_v2/fig_structural_seed3.png)

**Automatic single-body detection is still unreliable in the wild.**
- **WS-E1 beach doubles.** v1 single_body flagged **0/40** of the E1 clips, and structural flagged **2/40**, both false alarms on clips that are single-body by hand. Base s0 and s1 pass strict 6/6 while showing a second body.
- **WS-B riders.** The v1 heuristic caught 5/31 hand-labelled riders.
- **WS-C.** Structural flagged one Washington refine that is a clean husky by eye.
- **Bottom line.** Hand checks at dense frame stride remain the evidence for body structure. The detectors are triage.

## schedule_eval.py (used by WS-D)
`score_counterfactual(curves, specs)` returns, per render, onset/midpoint/arrival errors and E_schedule. Across renders it returns monotonic ordering, shift gain (the slope of measured vs requested midpoint) and a timing-collapse flag.
- **Synthetic validation.** Ideal case: gain 0.95. Swapped order: -1.0. Identical curves: collapse.
- **WS-D real renders.** Gain 0.96 / 1.04 on beach and 0.86 / 0.74 on Cal, with no collapse. See [ALGORITHMS.md](ALGORITHMS.md#ws-d-counterfactual-schedules-temporal-controllability).
- **Limit.** The return-leg search window starts before arrival when the hold is short, so the recovery frame is the robust return measure.

## Held-out set (E4): locked, not yet scored
- **Frozen spec.** `heldout_spec.json` freezes every threshold, constant and model id (sha256 `ea2e6454e358f5b5...`).
- **Sources.** 5 task-ready held-out sources (replacement-panther, lsu_hl1, lsu_hl1_81w, uga_hl3, uga_hl3_81w) and 1 source-only (lsu_hl3). 8 tuning sources and 12 near-duplicates are excluded.
- **Safeguards.** `ingest_heldout check` refuses to run on any drift. `score` applies v1 + v2 with zero tuning.
- **Status: 0 clips scored.** No method output exists yet for any held-out source.

## Open limits
- **OnTime** fails on all 8 finals. It comes from the CLIP s_hat on a fixed R1 crop (noisy and lagging). A tracked-crop or keypoint progress signal is needed.
- **R1 envelope.** R1 is too small for large animals. OVERHANG only patches this.
- **Plate disagreement.** The structural foreground depends on plate/output agreement, so ghosts appear where the generator re-fills the vacated area differently (uw, cal).

# Next-Gen Morph Optimizations (branch `exp/next-gen-opt`, 2026-12-09)

These are write-ups and PNG figures only. Videos and run data stay on the cluster under `/data/backups/rganapa/Sebastian/morph_runs/next_gen_opt/`.

| doc | covers |
|---|---|
| [MECHANISMS.md](MECHANISMS.md) | WS-A (why lx2v4 beats full40), WS-B (why native 720p brings riders back) |
| [ALGORITHMS.md](ALGORITHMS.md) | WS-C 720p refine (incl. sigma0 probe), WS-D schedules, WS-E1 proxy, WS-E2 canonical, E3 wave |
| [EVAL_V2.md](EVAL_V2.md) | Phase 3: camera-compensated metrics, structural detector, schedule_eval, held-out |
| [INTERACTIVE_SPEED.md](INTERACTIVE_SPEED.md) | Phase 4: cold start and interactive re-morph |

Per-workstream reports and figures are in `ws_a/ ws_b/ ws_c/ ws_d/ ws_e1/ ws_e2/ eval_v2/ phase4/`.

## Verdicts
| workstream | verdict | key number |
|---|---|---|
| **A**: lx2v4 vs full40 | Finding | Distillation prior is the cause. full40 has a beach structural failure **5/5 at every CFG**, vs lx2v4 1/5. The second body is committed by sigma >= 0.91. |
| **B**: native 720p riders | Finding (fixes **Negative**) | Washington riders 480p **0/12** -> 720p **5/12**. Margins x1.5, matched locks and shift 7.5 all stay at 4/4. |
| **C**: 480p -> 720p refine | **Mixed, leaning Win** | lx2v4 s0 0.75, no projection: riders **0/80** refines vs native 5/8; Laplacian variance **1.09x** fb_720 post (Washington), 0.94x (Texas). |
| **D**: counterfactual schedules | **Win** (controllability) | Midpoint shift gain 0.96 / 1.04 beach, 0.86 / 0.74 Cal. Monotonic, no collapse, 12/12 single body. |
| **E1**: dense proxy -> VACE | **Mixed, leaning Win** (blur) | Single body **2/5 -> 5/5**, strict pass 3/5 -> 4/5, timing unchanged. Cures seed 23's double. |
| **E2**: canonical stabilization | **Negative** | Carrier is 55-82 % of frame height. The 2.2x window gives 0.58x / 0.70x zoom; the tightest gives 1.04x / 1.27x. HF energy 0.76x / 0.86x of full-frame. Riders not reduced. |
| **E3**: geodesic J3 wave | Promising pilot (1 clip) | Beach s0: smooth single body, pass, outbound double fixed. s23 rider not fixed. |
| **Eval v2** | **Win** (camera), **Mixed** (structural) | FAR **0/29** kept. Genuine pass 2/5 -> 4/5. Football Gradual false penalty removed 8/8. Seed-3 double flagged at f15-24 + f34-36 but **f25-32 missed**. Structural TP 10 / FP 12 / FN 2, so it is a review flag. |
| **Phase 4**: speed | **Win** (cold start), **Mixed** (interactive) | Cold start 351 -> **112 s**. Schedule re-morph **33 s**; species 87-89 s (about 58 s projected). The 16-30 s target is not met. |

**Headline answers:**
- **Is the seed-3 double lion caught now?** Only as a partial PASS\* review flag, not as a fail.
- **Do the camera-compensated metrics keep FAR at 0/29?** Yes, they rescore the 4 football finals with fewer false penalties at Exp 1 FAR 0/29. OnTime still fails, so no final passes outright.
- **Is automatic single-body detection reliable?** No. On beach doubles labelled by hand in WS-E1, v1 flagged 0/40 and structural raised 2 false alarms. Hand checks remain the authority.

## What to merge
**Merge** (into exp/visual-v2, then main):
1. **Eval v2 modules** (`scripts/eval_bench/{motion_eval,structural,schedule_eval,ingest_heldout,eval_v2*}.py` + tests):
   - `motion_eval` becomes the default scorer for football (camera-moving) shots;
   - `structural` is a **review flag (PASS\*)** only, never a gate;
   - keep the held-out manifest locked.
2. **WS-D `schedule_conditioning`** (`scripts/next_gen/ws_d.py`): one warp re-times the frozen recipe. Centered is bit-identical to the frozen recipe.
3. **`fb_fast_prep`** (`scripts/football/fb_fast_prep.py`): the fast cold start and the `source_cache.npz` re-morph path. Pipeline defaults are untouched.
4. **WS-C refine as the 720p promotion path:** lx2v4, **sigma0 0.75, no projection**, from the fb_720 post init. Keep fb_720 post as the fallback.
5. **E1 blurred-RGB proxy encoding** as an opt-in conditioning option, pending more seeds and football tests.
6. **`anchored.py` hooks** (`scale_fn` / `x0_fn`), kept **default-off**. They are byte-identical when unused.

**Do not merge:**
- **E2 canonical stabilization** (negative).
- The tau context-scale schedules, CFG > 1 on lx2v4, and 720p margin or lock tuning. Keep A and B as documented findings.
- **E3.** Keep it as an experiment until it is tested on more seeds.

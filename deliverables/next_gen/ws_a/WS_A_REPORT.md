# Workstream A: why does 4-step lx2v4 (CFG-free) beat 40-step full40?

Agent A, 2026-12-09. Branch exp/next-gen-opt. Code: `scripts/next_gen/ws_a.py` and `ws_a_run.sh`, plus default-off `scale_fn` / `x0_fn` hooks in `scripts/speed/anchored.py`. Tests: `tests/test_ws_a.py`. GPUs used: 0, 2, 3.

## Verdict

**The main mechanism is the distillation prior. CFG is a secondary amplifier. Step count and sampler are not the cause.** Tau-schedules for the context scale are not a fix.

1. **CFG alone does not explain it.** Lowering CFG on full40 (5.5 → 1.0) removes the crisp doubles, riders and centaurs, but turns them into ghosts: washed-out bodies and no coherent return. On beach, *any structural failure* by hand check is 5/5 at every CFG in {1, 1.5, 2.5, 3.5, 5, 5.5}, versus 1/5 for lx2v4 (mild, s23). The kind of failure moves with CFG:

   | beach full40 CFG | 1 | 1.5 | 2.5 | 3.5 | 5 | 5.5 | lx2v4 |
   |---|---|---|---|---|---|---|---|
   | double / rider / centaur | 1/5 | 2/5 | 5/5 | 3/5 | 5/5 | 5/5 | 1/5 (mild) |
   | ghost / mush | 5/5 | 5/5 | 1/5 | 0/5 | 0/5 | 0/5 | 0/5 |
   | no on-time return | 0/5 | 1/5 | 2/5 | 3/5 | 2/5 | 2/5 | 0/5 |

   - Higher CFG turns "both identities at half strength" into "two separate, fully sharpened bodies." CFG does over-amplify the conflicting human and animal priors, but removing it does not produce a single coherent body.
   - The temporal pop (peak LPIPS-T) rises monotonically with CFG: 0.225 / 0.211 / 0.230 / 0.241 / 0.244 / 0.258, against lx2v4 at 0.212.
   - Cal: the rider rate is flat at 2/4 for every CFG (s0 and s3). The rider gets stronger with CFG (s0: helmet head on the bear at CFG 1, a full player riding at CFG 5 and 5.5). lx2v4 has 0/4 riders (2/4 have a jersey/costume on a single bear body).
2. **Distillation is the key factor.** The same LoRA at 8 steps (lx2v8) is clean on 5/5 beach seeds and even fixes s23's outbound pop. The base model on lx2v4's own sampler (flow-Euler, shift 5) is not clean at 12 steps (eu12: 4/5 doubles, s0 is the same floating torso as full40) or at 40 steps (eu40: 1/5 doubles, 4/5 late or popped returns). So neither the step count nor the sampler/shift is the cause; the LoRA's learned (CFG-distilled, mode-seeking) prediction is.
3. **CFG still hurts on the distilled model.** lx2v4 with CFG 2.5 brings back small second lion heads or a tail on beach (2/5 doubles, 2/5 hybrids, versus 1/5 mild at CFG 1). On cal it stays single-body but is oversaturated.
4. **x0-hat trajectory: the second body is committed within the first ~12–25% of full40's steps (σ ≥ 0.91) and never removed.**
   - Beach s0, f37–39: at step 5/40 (σ 0.96) x0-hat already shows a dark full runner silhouette beside or over the lion. By step 10 (σ 0.91) it is a hooded torso floating over a lion head. From step 20 (σ 0.77) to the end it is unchanged except for texture.
   - Cal s0 (CFG 5), f26–40: at step 5 x0-hat is one superposed player+bear blob. At step 10 it splits into player-on-bear. At step 15 (σ 0.85) the rider with "25" is fully committed.
   - lx2v4's first prediction, at σ = 1.0 from pure noise, is already one blurry lion or bear: the distilled model picks a single mode at once. The base model at high noise predicts a superposition of both identities, which its many later steps (amplified by CFG) resolve into two coexisting objects.
5. **Tau-schedules (context scale 1.0 or 0.9 early → 0.5 or 0.45 late) do not fix it.** They are mixed on full40 and harmful on lx2v4.
   - Full40 beach: s0's floating torso is fixed and s2's centaur becomes a runner with a lion tail. But s1 returns early, and s3 and s23 become hooded riders on the lion. Doubles go 5/5 → 2/5, but a cleaner timing or rider failure replaces them; strict pass stays 0/5.
   - Full40 cal: doubles 2/4 → 3/4 (s2 turns into a player hugging the bear).
   - lx2v4 beach: clean seeds 4/5 → 2/5 (doubles appear at the f37 return). Strict pass drops 3/5 → 1–2/5.
   - Cause: raising the scale for early tau pins the source-human layout while the animal is being generated, so both coexist. Lowering the late scale is close to a no-op for lx2v4, because its sigmas are 1.0 / 0.91 / 0.72 / 0.024: only the last step has σ < 0.5. That schedule also changes nothing for full40 until step 31/40.

## Strict schema (fair.py scorer, uniform-R3 composite view)

The strict schema barely discriminates here. Gradual (peak LPIPS-T ≤ 0.20) fails almost everywhere, all cal runs fail, and the old `single_body` heuristic flags 0/5 beach doubles while flagging cal lx2v4 jersey-bears. The hand check (`hand_check_cfg.json`, coded from the contact sheets in `sheets/`) is the primary evidence for body structure. Strict pass rates:

| arm | beach (n=5) | cal (n=4) |
|---|---|---|
| full40 CFG 1 / 1.5 / 2.5 / 3.5 / 5 / 5.5 | 0 / 1 / 0 / 0 / 1 / 0 | 0 at every CFG |
| full40 5.5 + f_step / s_step | 0 / 0 | 0 / 0 |
| eu12 / eu40 (base, Euler shift 5) | 0 / 0 | – / 0 |
| lx2v4 | **3** | 0 |
| lx2v4 + f_step / f_soft / s_step | 1 / 1 / 2 | 0 / 0 / 0 |
| lx2v4 CFG 2.5 | 2 | 0 |
| lx2v8 | 1 (Gradual only; visually 5/5 clean) | 0 |

The full tables (pass, conditions failed, LPIPS-T, E_sched, multi-body flag, per run) are in `ws_a_tables.md`, `ws_a_summary.json` and `ws_a_rows.json`.

## Figures and reviews

- `ws_a_denoising_evolution.png`: beach s0, full40 (CFG 5.5) vs lx2v4, x0-hat at 25/50/75/100% plus final output. `ws_a_denoising_evolution_allsteps_s0.jpg` shows every 5th step. `ws_a_denoising_evolution_cal_s0.png` is cal s0, full40 CFG 5 (rider) vs lx2v4, cropped.
- `fig_ws_a_cfg_sweep.png`: strict pass / heuristic, hand-checked double / ghost / any failure vs CFG, and LPIPS-T vs CFG, for beach and cal.
- Half-speed reviews in `review/`:
  - `beach_s0_cfg1_cfg5.5_lx2v4_lx2v8_halfspeed.mp4`: the ghost (CFG 1) vs double (CFG 5.5) vs clean (LoRA).
  - `beach_s2_cfg_ladder_halfspeed.mp4`: centaur at every CFG vs clean lx2v4.
  - `beach_s2_sampler_isolation_halfspeed.mp4`: full40 / eu12 / eu40 / lx2v8.
  - `beach_s0_tau_schedules_halfspeed.mp4` and `beach_s23_full40_ftau_lx2v4_lx2v8_halfspeed.mp4`.
  - `cal_s0_cfg1_cfg5_lx2v4_lx2v8_halfspeed.mp4`: the rider grows with CFG; LoRA gives a clean bear.

## Setup and caveats

- **Arms:** exactly the Step-2 B4 (full40) and B5 (lx2v4) recipe path (`render.ours_argv` + `AnchoredRenderer`, beach `hf_soft_k4t50`, cal bundle c4, 832×480). Only CFG, the per-step VACE context scale (`SCHEDULES` in ws_a.py; base 0.85) and the preset vary. eu12 and eu40 are `EXTRA_PRESETS` (base model, `scheduler=euler`, shift 5).
- **Seeds:** beach 0, 1, 2, 3, 23; cal 0–3. 129 new renders, all scored (`fair.summarize` on `score_clip`, native and comp). Step-2 renders are reused for full40 CFG 5.5 (beach s1–3, cal s0–3).
- **Reproducibility:** the hooks are byte-identical when unused (lx2v4 s0 re-render vs Step-2 B5 s0: PSNR 138 dB). A full40 CFG 5.5 re-render of beach s0 differs from Step-2 B4 s0 at 26.6 dB, because tiny numeric differences (cached vs fresh conditioning) are amplified over 40 CFG steps. The failure type is the same.
- **Hand check:** done by one rater (Agent A) from contact sheets at frames 9–41 (beach) and 16–56 (cal). Codes: C clean, H single with costume or minor debris, D double / rider / centaur, G ghost, L late or no return.
- **Scope:** CFG 1.5 was run on beach only. Tex was not run; cal was practical.

## Implications for Phase 2

- Keep the distilled LoRA (lx2v4, or lx2v8 for more quality) as the generator, at CFG 1.
- Do not use high-early context-scale schedules.
- Fight riders where they are decided, at σ ≥ 0.9 (the first denoising evaluations): layout or structure conditioning (E1 proxies) and keyframe or envelope design. Late-stage tweaks cannot remove a second body once it is committed.

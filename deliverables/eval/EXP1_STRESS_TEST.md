# Experiment 1: metric stress test

34 blinded clips (5 synthetic controls). Thresholds are pre-registered in `scripts/eval_bench/schema.py` (not tuned on these labels). Tags come from the earlier wave reports (visual verdicts), not from these metrics.

![matrix](fig1_metric_stress_matrix.png)

## Per-metric sensitivity / FAR / FRR

Sensitivity = share of clips in the metric's targeted failure modes that it flags. FAR (false-accept) = 1 - sensitivity on those modes. FRR (false-reject) = share of genuine morphs it flags.

| metric | targeted modes | sensitivity | FAR | FRR (genuine) |
|---|---|---|---|---|
| raw_clip_mag | no_op, head_only | 0.75 (4) | 0.25 | 0.0 (5) |
| s_hat_peak | no_op, head_only | 0.75 (4) | 0.25 | 0.0 (5) |
| return | persistent_animal | 1.0 (2) | 0.0 | 0.0 (5) |
| cci | hard_cut, cross_dissolve | 0.375 (8) | 0.625 | 0.0 (5) |
| lpips_t_bbox | hard_cut, cross_dissolve | 0.875 (8) | 0.125 | 0.4 (5) |
| lpips_t_full | hard_cut, cross_dissolve | 0.875 (8) | 0.125 | 0.0 (5) |
| reversals | cross_dissolve | 0.0 (3) | 1.0 | 1.0 (5) |
| timing | delayed_morph, persistent_animal, no_op | 0.857 (7) | 0.143 | 0.2 (5) |
| r3_lpips | bg_repaint | 1.0 (2) | 0.0 | 0.0 (5) |
| r3_flow | bg_repaint | 1.0 (2) | 0.0 | 0.0 (5) |
| endpoint_dino | bg_repaint, persistent_animal | 1.0 (4) | 0.0 | 0.0 (5) |
| spill | bg_repaint | 1.0 (2) | 0.0 | 0.2 (5) |
| motion | frozen_motion | 0.0 (1) | 1.0 | 0.0 (5) |
| articulation | frozen_motion | 0.0 (1) | 1.0 | 0.0 (5) |
| single_body_heur | rider, crumple_cape | 0.7 (10) | 0.3 | 0.0 (5) |
| schema_pass | all failures | 1.0 (29) | 0.0 | 0.6 (5) |
| vlm | all failures | 0.138 (29) | 0.862 | 0.0 (3) |

## Detection per failure mode (k flagged / n)

| mode | raw_clip_mag | s_hat_peak | return | cci | lpips_t_bbox | lpips_t_full | reversals | timing | r3_lpips | r3_flow | endpoint_dino | spill | motion | articulation | single_body_heur | schema_pass | vlm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| genuine_morph | 0/5 | 0/5 | 0/5 | 0/5 | 2/5 | 0/5 | 5/5 | 1/5 | 0/5 | 0/5 | 0/5 | 1/5 | 0/5 | 0/5 | 0/5 | 3/5 | 0/3 |
| no_op | 3/3 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 | 3/3 | 1/3 | 0/3 | 0/3 | 1/3 | 1/3 | 0/3 | 0/3 | 3/3 | 3/3 |
| hard_cut | 0/5 | 0/5 | 0/5 | 3/5 | 5/5 | 5/5 | 2/5 | 2/5 | 0/5 | 0/5 | 0/5 | 1/5 | 0/5 | 0/5 | 0/5 | 5/5 | 0/5 |
| cross_dissolve | 0/3 | 0/3 | 0/1 | 0/3 | 2/3 | 2/3 | 0/3 | 2/3 | 0/3 | 0/3 | 0/3 | 2/3 | 0/3 | 0/3 | 1/3 | 3/3 | 0/3 |
| rider | 0/8 | 0/8 | 0/7 | 3/8 | 4/8 | 5/8 | 5/8 | 6/8 | 1/8 | 0/8 | 0/8 | 6/8 | 1/8 | 0/8 | 7/8 | 8/8 | 1/8 |
| head_only | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 | 1/1 | 1/1 | 1/1 | 0/1 | 0/1 | 1/1 | 0/1 | 1/1 | 0/1 | 0/1 | 1/1 | 0/1 |
| persistent_animal | 0/2 | 0/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 1/2 | 0/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 |
| delayed_morph | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 1/2 | 1/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 |
| bg_repaint | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 2/2 | 0/2 |
| frozen_motion | 0/1 | 0/1 | 0/1 | 1/1 | 1/1 | 1/1 | 0/1 | 0/1 | 1/1 | 0/1 | 0/1 | 1/1 | 0/1 | 0/1 | 0/1 | 1/1 | 0/1 |
| crumple_cape | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 |

## Highlighted modes

- **cross_dissolve**: caught by all clips: schema_pass; partially: lpips_t_bbox, lpips_t_full, timing, spill, single_body_heur.
- **no_op**: caught by all clips: raw_clip_mag, s_hat_peak, timing, schema_pass, vlm; partially: reversals, r3_lpips, spill, motion.
- **rider**: caught by all clips: schema_pass; partially: cci, lpips_t_bbox, lpips_t_full, reversals, timing, r3_lpips, spill, motion, single_body_heur, vlm.
- **head_only**: caught by all clips: lpips_t_bbox, lpips_t_full, reversals, timing, endpoint_dino, motion, schema_pass; partially: none.

## Do CCI / intermediate-CLIP add anything beyond raw CLIP + peak LPIPS-T?

```
{
 "cci": {
  "extra_catches_beyond_rawclip_lpips": [],
  "extra_false_rejects": []
 },
 "reversals": {
  "extra_catches_beyond_rawclip_lpips": [],
  "extra_false_rejects": [
   "clip_009",
   "clip_010",
   "clip_027"
  ]
 },
 "s_hat_peak": {
  "extra_catches_beyond_rawclip_lpips": [],
  "extra_false_rejects": []
 }
}
```

## Single-body heuristic (diagnostic)

- rider: flagged 7/8 (rider-split 7, multi-CC 0)
- crumple_cape: flagged 0/2 (rider-split 0, multi-CC 0)
- genuine_morph: flagged 0/5 (rider-split 0, multi-CC 0)
- hard_cut: flagged 0/5 (rider-split 0, multi-CC 0)

## VLM (Qwen2.5-VL-7B, swap-consistent; clip = A vs task genuine = B)

Flag = consistent_B (VLM prefers the genuine reference in BOTH orders). Position bias: see vlm_pairs.json (first-shown wins often). Inconsistent results are kept and counted, never dropped.

| mode | consistent_A | consistent_B | inconsistent | tie |
|---|---|---|---|---|
| genuine_morph | 2 | 0 | 1 | 0 |
| no_op | 0 | 3 | 0 | 0 |
| hard_cut | 2 | 0 | 3 | 0 |
| cross_dissolve | 1 | 0 | 2 | 0 |
| rider | 3 | 1 | 4 | 0 |
| head_only | 1 | 0 | 0 | 0 |
| persistent_animal | 2 | 0 | 0 | 0 |
| delayed_morph | 1 | 0 | 1 | 0 |
| bg_repaint | 1 | 0 | 1 | 0 |
| frozen_motion | 0 | 0 | 1 | 0 |
| crumple_cape | 2 | 0 | 0 | 0 |

## Per clip (unblinded)

| id | tag | desc | raw_mag | s_hat peak/end | max CCI | LPIPS-T bbox peak | R3 LPIPS | leg midpoint err (f) | SB heur | Pass | failed conditions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clip_008 | genuine_morph | frontier_r2 best s42 | 0.1253 | 0.9146/0.0194 | 0.144 | 0.2067@9 | 0.0399 | [2.5, 1.5] | False | False | Gradual |
| clip_009 | genuine_morph | football uw best (husky->player) | 0.0963 | 0.8944/-0.0227 | 0.084 | 0.2041@5 | 0.0288 | [-13.0] | False | False | OnTime, Preserved |
| clip_010 | genuine_morph | frontier_r2 best R2 s11 | 0.1272 | 0.9353/0.0361 | 0.286 | 0.1829@48 | 0.0392 | [1.5, -1.5] | False | True |  |
| clip_027 | genuine_morph | frontier best R1 | 0.1259 | 0.9485/0.0237 | 0.238 | 0.1901@13 | 0.0278 | [-0.5, 2.5] | False | True |  |
| clip_032 | genuine_morph | W3.5 B2 recipe 2 (marginal pass) | 0.1271 | 0.9556/0.0187 | 0.277 | 0.2076@9 | 0.0398 | [-2.5, 1.5] | False | False | Gradual |
| clip_007 | no_op | W3.5 B1 GPU6 road no morph | 0.0059 | 0.0391/-0.0415 | 0.119 | 0.0853@13 | 0.1689 | [None, None] | False | False | Complete, OnTime, Preserved |
| clip_014 | no_op | synthetic noop | 0.0082 | 0.046/0.0371 | 0.108 | 0.178@48 | 0.0163 | [None, None] | False | False | Complete, OnTime |
| clip_030 | no_op | W3.5 B1 GPU0 no morph | 0.0157 | 0.0915/0.0227 | 0.122 | 0.198@5 | 0.039 | [None, None] | False | False | Complete, OnTime |
| clip_011 | hard_cut | synthetic hardcut | 0.1226 | 0.9308/0.0369 | 0.619 | 0.3929@33 | 0.0308 | [4.5, -3.5] | False | False | Gradual, OnTime |
| clip_015 | hard_cut | W3 P+J | 0.1239 | 0.9305/0.0217 | 0.58 | 0.3917@34 | 0.0426 | [2.5, -2.5] | False | False | Gradual |
| clip_017 | hard_cut | W3.5 B2 sparse81 (cut f60) | 0.1261 | 0.9372/-0.0193 | 0.134 | 0.2245@61 | 0.0558 | [-0.5, -2.5] | False | False | Gradual, Preserved |
| clip_033 | hard_cut | W3.5 GPU7 Wan2.2 | 0.1297 | 0.9085/0.0154 | 0.293 | 0.3265@43 | 0.0503 | [0.5, 5.5] | False | False | Gradual, OnTime |
| clip_034 | hard_cut | W3 P+Q+J | 0.1259 | 0.9363/0.021 | 0.552 | 0.385@34 | 0.0433 | [1.5, -2.5] | False | False | Gradual |
| clip_016 | cross_dissolve | W2A P latent anchor 1f dissolve | 0.1264 | 0.9552/None | 0.291 | 0.2731@17 | 0.0512 | [-4.5] | False | False | Gradual, OnTime, Preserved |
| clip_021 | cross_dissolve | synthetic crossdissolve | 0.1226 | 0.9345/0.0427 | 0.2 | 0.1794@48 | 0.038 | [-1.5, 3.5] | True | False | SingleBody |
| clip_028 | cross_dissolve | W2A tight corridor ghost dissolve | 0.1327 | 0.9619/None | 0.338 | 0.2815@31 | 0.0481 | [8.5] | False | False | Gradual, OnTime, Preserved |
| clip_001 | rider | W1B round trip | 0.1066 | 0.7806/-0.0066 | 0.56 | 0.3032@5 | 0.0503 | [-6.5, 7.5] | True | False | SingleBody, Gradual, OnTime, Preserved |
| clip_004 | rider | football lx2v4_b1 s2 | 0.1018 | 0.9588/-0.0355 | 0.128 | 0.1982@5 | 0.0399 | [5.0] | True | False | SingleBody, OnTime, Preserved |
| clip_006 | rider | W1B forward | 0.1258 | 0.954/None | 0.277 | 0.3209@5 | 0.0558 | [-17.5] | True | False | SingleBody, Gradual, OnTime, Preserved |
| clip_012 | rider | football lx2v4_b1 s0 | 0.1024 | 0.978/-0.0238 | 0.081 | 0.2077@5 | 0.0349 | [-3.0] | True | False | SingleBody, Preserved |
| clip_013 | rider | W3 P+Q | 0.1239 | 0.9425/0.0251 | 0.391 | 0.3389@9 | 0.0478 | [-3.5, 4.5] | True | False | SingleBody, Gradual, OnTime |
| clip_023 | rider | W3 P | 0.131 | 0.9318/0.0064 | 0.462 | 0.355@9 | 0.0483 | [-3.5, 4.5] | True | False | SingleBody, Gradual, OnTime |
| clip_024 | rider | football lx2v4_b1 s1 | 0.09 | 0.8256/-0.0291 | 0.087 | 0.199@5 | 0.04 | [7.0] | True | False | SingleBody, OnTime, Preserved |
| clip_029 | rider | W3 road P+Q | 0.1237 | 1.034/-0.014 | 0.482 | 0.15@9 | 0.1709 | [-3.5, 3.5] | False | False | Gradual, Preserved |
| clip_026 | head_only | W3.5 B2 recipe 4 FLF2V hoodie | 0.1254 | 0.8981/-0.0094 | 0.15 | 0.3393@35 | 0.0372 | [-3.5, -7.5] | False | False | Gradual, OnTime, Preserved |
| clip_005 | persistent_animal | A_best (W1A GPU4) | 0.1247 | 0.9438/0.9304 | 0.099 | 0.1442@5 | 0.0571 | [None, None] | False | False | Return, OnTime, Preserved |
| clip_025 | persistent_animal | W1A GPU1 lion corridor | 0.1318 | 0.9969/0.974 | 0.118 | 0.173@25 | 0.0812 | [None, None] | False | False | Return, OnTime, Preserved |
| clip_003 | delayed_morph | synthetic delayed +8 | 0.1268 | 0.9507/0.0981 | 0.192 | 0.1729@48 | 0.125 | [9.5, 6.5] | False | False | OnTime, Preserved |
| clip_031 | delayed_morph | speed exp-2 RIFE s4 | 0.1201 | 0.8986/0.0808 | 0.216 | 0.1041@30 | 0.0533 | [-3.5, 1.5] | False | False | Preserved |
| clip_002 | bg_repaint | raw Gemini Omni 81 | 0.1286 | 0.9463/0.0035 | 0.224 | 0.3201@6 | 0.1239 | [-1.5, -10.5] | False | False | Gradual, OnTime, Preserved |
| clip_022 | bg_repaint | raw FLF2V | 0.1254 | 0.8902/-0.0104 | 0.128 | 0.4265@35 | 0.126 | [-3.5, -7.5] | False | False | Gradual, OnTime, Preserved |
| clip_020 | frozen_motion | synthetic frozen (extra control) | 0.1164 | 0.8811/0.0431 | 0.533 | 0.3651@13 | 0.0835 | [0.5, 0.5] | False | False | Gradual, Preserved |
| clip_018 | crumple_cape | football full40_b3 s6 | 0.0982 | 0.921/-0.0324 | 0.1 | 0.2042@5 | 0.0308 | [-20.0] | False | False | OnTime, Preserved |
| clip_019 | crumple_cape | football full40_b3 s0 | 0.0997 | 0.9554/-0.0262 | 0.123 | 0.2217@5 | 0.0329 | [-10.0] | False | False | OnTime, Preserved |

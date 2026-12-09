# WS-E1: dense geometric proxy -> VACE (Beach, lx2v4), plus E3 stretch

Agent E1, 2026-12-09. GPU 7 only. Code: `scripts/next_gen/ws_e1.py` (+ `ws_e1_run.sh`), tests `tests/test_ws_e1.py`.

## Verdict
**Mixed, leaning Win for the blurred-RGB encoding.** Filling the sparse recipe's gray "generate" pixels with a continuous classical proxy removes most second bodies. By hand at 1-frame stride, the lx2v4 baseline has single-body renders on 2/5 seeds. With the proxy it is **4/5 for sil, 5/5 for edge and 5/5 for blur**. **blur** is the only encoding that also keeps the strict pass rate (4/5 vs 3/5), the timing (mean error 1.1 f, same as the baseline) and the smoothness (median peak LPIPS-T 0.196 vs 0.195).
- **(a) sil, soft layout mask: Mixed.** 4/5 single body, 3/5 strict pass. s1 keeps a faint ghost of the runner above the lion at f36-37, and seeds s1 and s23 now jump from lion to runner in one frame (peak LPIPS-T 0.26 / 0.24).
- **(b) edge, Canny + outline: single body 5/5, but Negative on timing.** The return happens about 4 frames early on every seed (timing error 3.3 f; lion -> runner by f33-35 against a requested f37-44 leg), so strict pass is 1/5 (Gradual) and median LPIPS-T rises to 0.219. The proxy's outline pins the layout too hard.
- **(c) blur, sigma 12 px at half strength: Win.** 5/5 single body (s2 is a lion-headed runner, H), 4/5 strict pass, timing unchanged.
- **lx2v8 arms:** the frozen lx2v8 is 5/5 single body but passes only 1/5 strict, because its returns are hard cuts (Gradual fails). The proxy does not improve lx2v8: sil 4/5, edge 5/5 but early, blur 4/5 (s1 gets a lion body behind the runner).
- **Scorer blind spot (again):** v1 single_body flags 0/40 and structural.py flags 2/40, both on clips that are single-body by hand. Base s0 and s1 pass strict 6/6 while showing a second body, so the hand labels (`hand_check.json`) are the evidence.

## Seed 23 (the outbound pop)
In the baseline, s23 shows the runner riding or beside the lion at f35-37, then a mane blob beside the runner at f38-39. **All three encodings remove the second body.**
- **edge** also removes the pop: the hybrid becomes the runner smoothly over f33-37, but about 4 frames early.
- **sil and blur** leave a fast lion -> runner swap at f37 -> f38, without a double. blur s23 passes strict 6/6 (peak LPIPS-T 0.196); sil s23 fails Gradual (0.239).
- The lx2v8 control also swaps at f37 -> f38.
- **Answer:** the proxy cures the s23 double (3/3 encodings). It cures the pop as a smooth morph only with edges, and that costs an early return.

## Tables (Beach, seeds 0,1,2,3,23; comp view; base = WS-A `lx2v4_cfg1_none` = the B5 recipe, rendered on identical seeds)
| arm | single body (hand) | strict pass | heuristic multi | structural flag | median peak LPIPS-T | mean timing err |
|---|---|---|---|---|---|---|
| base | 2/5 | 3/5 | 0/5 | 0/5 | 0.195 | 1.1 |
| sil | 4/5 | 3/5 | 0/5 | 1/5 | 0.190 | 1.9 |
| edge | 5/5 | 1/5 | 0/5 | 0/5 | 0.219 | 3.3 |
| blur | 5/5 | 4/5 | 0/5 | 0/5 | 0.196 | 1.1 |
| lx2v8 | 5/5 | 1/5 | 0/5 | 0/5 | 0.241 | 1.1 |
| sil_lx2v8 | 4/5 | 2/5 | 0/5 | 0/5 | 0.204 | 1.7 |
| edge_lx2v8 | 5/5 | 0/5 | 0/5 | 1/5 | 0.218 | 3.3 |
| blur_lx2v8 | 4/5 | 2/5 | 0/5 | 0/5 | 0.202 | 1.5 |
| e3o15 | 1/2 | 1/2 | 0/2 | 0/2 | 0.190 | 1.5 |
| e3o20+edge | 2/2 | 0/2 | 0/2 | 0/2 | 0.229 | 3.0 |
| e3o25 | 1/2 | 1/2 | 0/2 | 0/2 | 0.189 | 0.5 |

Note: WS-A labeled the same baseline renders 4/5 clean from coarse-stride sheets. The 1-frame sheets used here show a runner standing beside the lion in s0 (f9-12) and a mane blob in s1 (f36-37), so the baseline is 2/5 at this stride. The lx2v8 control stays at 5/5 single body.

Per run:
| arm | seed | hand label | strict pass (n_ok/6) | failed conds | peak LPIPS-T | timing err (f) | E_sched | v1 single_body | structural |
|---|---|---|---|---|---|---|---|---|---|
| base | 0 | D (runner standing beside lion f9-12; mane blob beside runner f37-39) | PASS (6/6) | - | 0.182 | 1.5 | 0.142 | single | ok |
| base | 1 | D (mild: tan mane blob beside returning runner f36-37; hoodie ghost on lion f34-35) | PASS (6/6) | - | 0.195 | 1.5 | 0.150 | single | ok |
| base | 2 | H (translucent runner/lion hybrid f9-12) | fail (5/6) | Gradual | 0.287 | 0.5 | 0.141 | single | ok |
| base | 3 | H (hoodie on lion f10-12, f35-37) | PASS (6/6) | - | 0.195 | 0.5 | 0.142 | single | ok |
| base | 23 | D (runner on/beside lion f35-37, mane blob beside runner f38-39 = the s23 pop) | fail (5/6) | Gradual | 0.201 | 1.5 | 0.133 | single | ok |
| sil | 0 | C | PASS (6/6) | - | 0.177 | 2.5 | 0.140 | single | ok |
| sil | 1 | D (faint ghost runner arm/hood above the lion f36-37) | fail (5/6) | Gradual | 0.260 | 2.5 | 0.162 | single | ok |
| sil | 2 | H (lion tail on returning runner f37-39) | PASS (6/6) | - | 0.185 | 1.5 | 0.145 | single | FLAG |
| sil | 3 | C | PASS (6/6) | - | 0.190 | 1.5 | 0.139 | single | ok |
| sil | 23 | C | fail (5/6) | Gradual | 0.239 | 1.5 | 0.143 | single | ok |
| edge | 0 | C | fail (5/6) | Gradual | 0.239 | 3.5 | 0.185 | single | ok |
| edge | 1 | C | fail (5/6) | Gradual | 0.281 | 3.5 | 0.185 | single | ok |
| edge | 2 | C | fail (5/6) | Gradual | 0.219 | 2.5 | 0.162 | single | ok |
| edge | 3 | C | PASS (6/6) | - | 0.189 | 3.5 | 0.161 | single | ok |
| edge | 23 | C | fail (5/6) | Gradual | 0.216 | 3.5 | 0.175 | single | ok |
| blur | 0 | C | PASS (6/6) | - | 0.196 | 0.5 | 0.131 | single | ok |
| blur | 1 | C | fail (5/6) | Gradual | 0.278 | 1.5 | 0.156 | single | ok |
| blur | 2 | H (lion-head runner f37-40) | PASS (6/6) | - | 0.179 | 1.5 | 0.134 | single | ok |
| blur | 3 | C | PASS (6/6) | - | 0.191 | 0.5 | 0.139 | single | ok |
| blur | 23 | C | PASS (6/6) | - | 0.196 | 1.5 | 0.141 | single | ok |
| lx2v8 | 0 | C | PASS (6/6) | - | 0.194 | 1.5 | 0.164 | single | ok |
| lx2v8 | 1 | C | fail (5/6) | Gradual | 0.283 | 1.5 | 0.180 | single | ok |
| lx2v8 | 2 | C | fail (5/6) | Gradual | 0.288 | 0.5 | 0.153 | single | ok |
| lx2v8 | 3 | C (ghost-lion flash f36) | fail (5/6) | Gradual | 0.231 | 0.5 | 0.141 | single | ok |
| lx2v8 | 23 | C | fail (5/6) | Gradual | 0.241 | 1.5 | 0.153 | single | ok |
| sil_lx2v8 | 0 | C | PASS (6/6) | - | 0.197 | 2.5 | 0.141 | single | ok |
| sil_lx2v8 | 1 | D (faint ghost runner fragment above lion f36-37) | fail (5/6) | Gradual | 0.261 | 2.5 | 0.171 | single | ok |
| sil_lx2v8 | 2 | H (tail on runner) | PASS (6/6) | - | 0.186 | 0.5 | 0.141 | single | ok |
| sil_lx2v8 | 3 | H (hybrid mush f35-37) | fail (5/6) | Gradual | 0.204 | 1.5 | 0.147 | single | ok |
| sil_lx2v8 | 23 | C | fail (5/6) | Gradual | 0.223 | 1.5 | 0.141 | single | ok |
| edge_lx2v8 | 0 | C | fail (5/6) | Gradual | 0.209 | 2.5 | 0.154 | single | ok |
| edge_lx2v8 | 1 | C | fail (5/6) | Gradual | 0.240 | 3.5 | 0.178 | single | ok |
| edge_lx2v8 | 2 | C | fail (5/6) | Gradual | 0.223 | 3.5 | 0.185 | single | ok |
| edge_lx2v8 | 3 | C | fail (5/6) | Gradual | 0.218 | 3.5 | 0.170 | single | ok |
| edge_lx2v8 | 23 | C | fail (5/6) | Gradual | 0.209 | 3.5 | 0.178 | single | FLAG |
| blur_lx2v8 | 0 | C | fail (5/6) | Gradual | 0.202 | 1.5 | 0.148 | single | ok |
| blur_lx2v8 | 1 | D (lion body behind/beside returning runner f37-41) | PASS (6/6) | - | 0.181 | 3.5 | 0.158 | single | ok |
| blur_lx2v8 | 2 | H | fail (5/6) | Gradual | 0.203 | 1.5 | 0.154 | single | ok |
| blur_lx2v8 | 3 | C | PASS (6/6) | - | 0.192 | 0.5 | 0.140 | single | ok |
| blur_lx2v8 | 23 | C | fail (5/6) | Gradual | 0.262 | 0.5 | 0.132 | single | ok |
| e3o15 | 0 | H (lion-headed hooded runner f9-12, hoodie tint on lion torso f13-14; outbound double and return mane blob gone) | PASS (6/6) | - | 0.176 | 1.5 | 0.137 | single | ok |
| e3o15 | 23 | D (runner riding lion f36-37, as base; f38-39 blob gone) | fail (5/6) | Gradual | 0.205 | 1.5 | 0.141 | single | ok |
| e3o20+edge | 0 | C | fail (5/6) | Gradual | 0.241 | 3.5 | 0.166 | single | ok |
| e3o20+edge | 23 | H (lion tail on the returning runner f33-35) | fail (5/6) | Gradual | 0.217 | 2.5 | 0.173 | single | ok |
| e3o25 | 0 | H (hoodie on lion torso f13-16 = mild hoodie-costume phase; return single hybrid) | PASS (6/6) | - | 0.175 | 0.5 | 0.128 | single | ok |
| e3o25 | 23 | D (runner riding lion f36-37; lion tail on runner f39-41) | fail (5/6) | Gradual | 0.203 | 0.5 | 0.137 | single | ok |

## Method
- **Proxy** (`ws_e1.py proxy`, CPU, 12 s):
  - Anchors: the source runner at f4, the Qwen keys k1-k4 at f13/21/28/37, and the source runner at f44.
  - Subjects: the source side uses the live runner R1 mask at each frame, so the gait is real. Each key's subject is |key - plate| > 28, with the Qwen wet-sand reflection cut at the detected mirror line, moved along the runner box.
  - Landmarks: 96 arc-length contour landmarks per silhouette, cyclically aligned, then interpolated with a smoothstep.
  - Warp: both subjects are warped with stage3 `warp_rgba` (MLS) and alpha-blended. The silhouette is the filled interpolated contour, so there is one body by construction.
  - The proxy is crude: blobby at f8 and f32, and the lion slides during the hold.
  - Preview: `proxy_preview/proxy_sheet.jpg`, `proxy_rgb_halfspeed.mp4`.
- **Encodings** (`bundles`):
  - Only pixels with mask == 255 change. The mask, the locks and regions.npz are bit-identical to the frozen hf_soft_k4t50 bundle (asserted at build and load time).
  - sil = 128 - 88 * blur6(silhouette).
  - edge = white 2 px Canny of the proxy (pre-blur 1.5) plus the outline, on gray 128.
  - blur = 128 + 0.5 * (GaussianBlur12(proxy) - 128).
  - The renderer's 128-under-mask check is satisfied by loading the frozen bundle and then swapping in the encoded video (`install_proxy_loader`); anchored.py is untouched.
  - Previews: `proxy_preview/cond_*.mp4`, `bundles/*/conditioning.jpg`.
- **Render:** lx2v4 (CFG 1, 4 steps, Euler shift 5) and lx2v8, ~17 s / ~29 s per clip. Scoring: eval_bench strict (`sched_sym_242`) + structural.

## E3 stretch: Stage 4 geodesic -> J-3way weights (s0, plus s23)
- **Wiring:**
  - Stage 2 `estimate_human_pose` (mask heuristic; no keypoint-RCNN weights offline) -> `coco_to_canonical` -> Stage 4 `compute_skeleton_tau` per frame, averaged per latent slot on the 30x52 token grid inside the envelope corridor (`e3prep`, `proxy_preview/e3_tau.jpg`).
  - Each subject token reads the frozen J3 slot table at s' = s + off * 4.25 * (1 - 2 tau). The head and paws lead, and the spine lags, by up to off x the outbound transition (`install_e3_blend` subclasses StaticBlend in-process).
- **s0 (off 0.15 and 0.25):** a smooth, single-body wave, and it **removes the baseline's outbound double (f9-12) and the return mane blob**.
  - Both pass strict 6/6; peak LPIPS-T 0.176 / 0.175 (vs 0.182); timing error 1.5 / 0.5 f.
  - The head goes first. At 0.25 the hoodie stays on the lion torso at f13-16, a mild hoodie-costume phase but not a head swap on a human body. 0.15 is cleaner.
- **s23:** E3 alone does **not** fix the f36-37 rider (it only removes the f38-39 blob). E3 0.20 combined with the edge bundle gives a single body, but with a lion tail on the returning runner and the early return of the edge arm.
- **Status:** promising on 1 clip (s0); more seeds are needed before using it.

## Review paths (morph_runs/next_gen_opt/phase2_algorithms/ws_e1/)
- Stacks (half speed; rows base / sil / edge / blur / lx2v8): `ws_e1_stack_s23_halfspeed.mp4`, `ws_e1_stack_s0_halfspeed.mp4` (and s1, s2, s3). E3: `ws_e3_stack_s0_halfspeed.mp4`, `ws_e3_stack_s23_halfspeed.mp4`.
- Per run: `runs/<arm>_s<seed>/{out.mp4, review_halfspeed.mp4, strip.jpg, score.json}`.
- Hand-check sheets: `sheets/beach_s23_return_dense.jpg`, `sheets/beach_s0-3_outbound_dense.jpg`, `sheets/beach_s0_2_3_return_dense.jpg`, `sheets/beach_s1_return_dense.jpg`, `sheets/lx2v8_arms_return_dense.jpg`, `sheets/beach_s*_arms.jpg`, `sheets/beach_s0_e3_outbound_dense.jpg`.
- Figure `fig_ws_e1.png`; labels `hand_check.json`; numbers `ws_e1_table.md`, `ws_e1_results.json`.

## Recommendation
Use **blur-RGB proxy conditioning with lx2v4** as the E1 upgrade candidate: 5/5 single body, 4/5 strict pass, timing and smoothness unchanged. Next steps:
- Test it on more seeds and on football.
- Look at a weaker or softer edge encoding (for example only in the early steps, sigma >= 0.9, as WS-A suggests) to get the smooth s23 return without the early timing.
- Try E3 at 0.15 combined with blur.

## Reproduce
`cd scripts; source env_gpu.sh 7; $RT next_gen/ws_e1.py proxy; ... bundles; ... link; next_gen/ws_e1_run.sh 7 r render --gpu 7 [--preset lx2v8]; ... e3prep; ... render --arms e3o15,e3o25,e3o20+edge --seeds 0,23; ... score --device cuda; ... report`

PNGs in this folder: fig_ws_e1.png (single-body/pass, LPIPS-T, s23 progress), ws_e1_proxy_and_encodings.png (proxy + sil/edge/blur conditioning), ws_e1_s23_return_f33-43.png (rows base/sil/edge/blur/lx2v8), ws_e1_s0_outbound_f5-15.png (seeds 0 rows base/sil/edge/blur), ws_e3_s0_outbound_f5-17.png (base/e3o15/e3o25/edge/e3o20+edge).

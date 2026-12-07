# 2-4-2 Human → Animal → Human Running Morph

## Stage 1 — Foreground separation & clean-plate recovery

Gives you the runner masks `M_t` (plus optional part masks) and the empty background `B_t` behind the runner.

```
morph/stage1/
  video_io.py       read/write videos and frame folders (RGB uint8 [T,H,W,3])
  masks.py          dilate / clean / feather / overlay / save / load / IoU / RGBA cut-out
  segmentation.py   SAM 2 video segmenter (multi-object parts) + background-difference fallback
  stabilization.py  background-only homographies (SIFT + RANSAC), static-camera test, canvas
  clean_plate.py    masked temporal median, empty-clip plate, stabilized panorama plate,
                    per-frame exposure matching
  propainter.py     ProPainter video-inpainting wrapper (moving camera with parallax)
scripts/stage1_foreground.py   CLI driver
tests/test_stage1.py           synthetic tests (python tests/test_stage1.py)
```

### Which plate method gets used (`--plate auto`)

| Footage | Method | Notes |
|---|---|---|
| Tripod + empty-field clip (`--empty-clip`) | `empty` | Best option. Add `--align-empty` if the tripod got bumped. |
| Tripod, no empty clip | `median` | Masked median: each pixel's median is taken only over frames where the runner isn't covering it, so it still works where the runner stays put for a while. Pixels that are *never* uncovered get inpainted and flagged in `plate_holes/`. |
| Pan/tilt, roughly flat scene | `stabilized` | Lines frames up with homographies, takes the masked median on a shared panorama, then warps it back into each frame. |
| Hand-held with parallax | `propainter` (explicit) | Needs `third_party/ProPainter`. |

Add `--match-exposure` if the lighting drifts (clouds, auto-exposure).

### Setup

```bash
pip install numpy opencv-python torch
pip install "git+https://github.com/facebookresearch/sam2.git" huggingface_hub   # for --seg sam2
git clone https://github.com/sczhou/ProPainter third_party/ProPainter             # optional
pip install -r third_party/ProPainter/requirements.txt
```

### Run

```bash
# click prompts on frame 0 (L-click = +, R-click = −, b = box, 1-9 = switch part, enter = done)
python scripts/stage1_foreground.py --video data/run.mp4 --out outputs/stage1 \
    --seg sam2 --pick-prompts --objects head,torso,arm_near,arm_far,leg_near,leg_far

# re-run later with the same clicks
python scripts/stage1_foreground.py --video data/run.mp4 --out outputs/stage1 \
    --seg sam2 --prompts outputs/stage1/prompts.json

# no deep model needed: empty-field clip + background differencing
python scripts/stage1_foreground.py --video data/run.mp4 --empty-clip data/empty.mp4 \
    --out outputs/stage1 --seg bgdiff
```

Outputs: `masks/runner/`, `masks/<part>/`, `plate/` (`B_t`), `plate_holes/`, `foreground/` (RGBA),
`plate.png` / `panorama.png`, `preview_*.mp4`, `prompts.json`, `meta.json`
(`meta.json` includes `background_residual_mae`, the mean error between `B_t` and `I_t` on visible background).

Prompt coordinates refer to the resized frames (`--max-side`, default 960), so keep `--max-side` the same between runs.
Part masks are made mutually exclusive (each pixel goes to the part with the highest SAM 2 logit), which the depth-layered warping in Stage 3 relies on.

## Morph repair study CLI contracts

Run each CLI with `--help` for its flags. Normal invocations emit a single
compact JSON object. Failures return an error code and a nonzero exit status.
See the [response schema](scripts/morph_study_responses.schema.json) for
the three success payloads. A format failure sets `fmt` to 0 and leaves the
unavailable score, jump frame, and grid null.

| Entry point | Operation | Success schema |
| --- | --- | --- |
| `scripts/edit_mask.py` | Build a mask bundle from the clean source and task anchors | `edit_mask` |
| `scripts/run_vace.py` | Render with Wan2.1-VACE-14B | `render` |
| `scripts/run_flf2v.py` | Stitch two Wan2.1-FLF2V-14B passes | `render` |
| `scripts/eval_clip.py` | Check gates, calculate the ranker, and export a transition grid | `eval_clip` |

Study clips use 49 frames at 16 fps and 832×480. Frame ranges are zero-based
and inclusive. The default preserved windows are 0–5, 22–26, and 43–48.
Mask values are 0 for preserve and 255 for generate. Fill generate pixels in
the conditioning source with neutral gray (127.5 in float or 128 in uint8).
Validate these invariants when building and consuming bundles. Each edit
starts with the clean source clip and task anchors.

Scored renders use BF16, 20 steps, CFG 5.0–6.0, TeaCache, and FP32 VAE decode.
The render CLI defaults to CFG 5.5. Use 4 steps and CFG 1.0 with CausVid for
the smoke test. Route model logs to `<out_mp4>.log`. The transition
windows are 6–21 and 27–42. The evaluator exports a 768×512 JPEG with three
columns and two rows.

### Preparing and running the study

The model-backed workflow uses `requirements-study.txt` and CUDA builds of
PyTorch and torchvision that match the host.

Use `scripts/prepare_morph_task.py` to build
`data/study/<task>/task.npz` from the original clip, aligned Stage 1 part
masks and clean plates, and the corresponding animal anchor sequence and masks.
All inputs must share frame indices. Pass `--geodesic` to resample the
aligned Stage 5 result for the local baseline. Pass `--geodesic_alpha` to use
aligned Stage 4 onset fields in mask edits. The task archive stores RGB source, anchor,
and clean-plate frames, boolean part and visible-background masks, the animal
label, and the prompt. Keep a separate task ID for each holdout.

Build a default conditioning bundle with `edit_mask.py`. Bundles are lossless
NumPy archives with `video`, `mask`, and `metadata` entries.
`make_morph_keyframe_bundle.py` converts a default bundle to the VACE
keyframe-only baseline by masking the entire transition windows. Use the default
bundle for FLF2V, which conditions on frames 0, 24, and 48. Render and evaluate
with their documented CLIs. The evaluator's initial thresholds and ranker
weights are in `scripts/morph_study_eval.py`. Freeze them after dev calibration
and before opening the holdouts.

`dispatch_morph_renders.py` takes a JSON array of jobs with `mode` (`vace` or
`flf2v`), `bundle`, `out_mp4`, `seed`, and optional `smoke`. Each GPU
runs one worker. Successful renders have a receipt beside the MP4 so the
same manifest can resume incomplete jobs.

Freeze the repair skill using only runner→lion diagnostics before running
`run_morph_agent.py`. Its `--policy` executable reads one JSON request
from stdin and returns a patch or keep decision with model token usage. Images
are passed as JPEG data URLs so paths cannot reveal the arm.
The same executable and settings serve both study arms. Run
`run_morph_tournament.py` after the trajectories finish with an executable
judge and a JSON manifest containing `task`, `split`, `with_skill`,
`no_skill`, and `baseline` grid paths for each task.

The included executable `scripts/morph_policy_openai.py` uses the model
snapshot set in `MORPH_POLICY_MODEL` and reads `OPENAI_API_KEY` from the
environment. Set the same model for all paired decisions and freeze the judge
model before the tournament. API usage is recorded with each decision.

`summarize_morph_study.py` combines evaluator receipts, paired trajectories,
and tournament results into separate development and held-out tables.

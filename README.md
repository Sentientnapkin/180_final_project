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

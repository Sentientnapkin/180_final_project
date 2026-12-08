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

## Generative pipeline (`generative-morph` branch)

This approach is purely generative and skips Stages 1–5. It takes two videos, one of a person doing an action and one of an animal doing the same action, and produces one generated video. In it the person morphs into the animal part-way through the action and back into the person by the end.

```
human.mp4 ─┐                                      ┌─ animal reference frames (sharpest, VLM-chosen)
           ├─ Gemini VLM analysis (structured) ───┤
animal.mp4 ┘   appearance, gait, setting, timing  └─ timecoded prompt [0-2s] human … [9-10s] human
                                                        │
                       Gemini Omni Flash: edit human clip + animal refs ──► morph.mp4, compare.mp4
```

* **Analysis** (`gemini-3.8-flash`): each clip is uploaded and described with a JSON schema (`morph/generative/plan.py`). The human analysis also proposes the morph timing: start the morph on a lean or drop forward, morph back on a push-off.
* **Generation** (`gemini-omni-1.2-flash`, Interactions API): `--strategy edit` (default) edits the uploaded human clip, which keeps its scene, camera and motion, using up to 3 animal reference images. `--strategy reference` generates a new shot from human and animal reference images only.
* **Why not two videos straight into the generator?** Omni doesn't support reasoning over multiple input videos in one request. So the animal video goes in through the VLM's description and the reference frames.
* **Limits:** output length is 3–15 s, so the human clip is trimmed to at most 15 s (`--human-start`, `--duration`). Editing uploaded videos is unavailable in the EEA, Switzerland and the UK, and Omni may refuse inputs containing certain recognizable people.

```bash
export GEMINI_API_KEY=...
# 1. plan only (analysis calls, no generation); then read outputs/gen1/prompt.txt
python scripts/generative_morph.py run --human data/me.mp4 --animal data/wolf.mp4 --out outputs/gen1 --dry-run
# 2. generate, reusing the plan (edit prompt.txt first if you like)
python scripts/generative_morph.py run --human data/me.mp4 --animal data/wolf.mp4 --out outputs/gen1 \
    --plan outputs/gen1/plan.json --prompt-file outputs/gen1/prompt.txt
# 3. follow-up edits in the same Omni conversation
python scripts/generative_morph.py refine --from outputs/gen1 "Make the morph back to human slower."
```

Timeline overrides: `--morph-in 2 --full-animal 3.5 --morph-out 7 --full-human 9`. Tests: `python tests/test_generative.py` (offline; uses a fake client).

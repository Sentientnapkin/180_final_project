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

* **Analysis** (`gemini-3.8-flash`): each clip is uploaded and described with a JSON schema (`morph/generative/plan.py`): appearance, setting, camera, which way the subject faces, morph timing, and the best animal frames (one animal, doing the person's action). Animal frames are mirrored automatically when the animal faces the other way.
* **Anatomy plan** (`morph/generative/anatomy.py`): a second call writes the species-specific transformation:
  * human → animal joint correspondences (arms → forelegs, heel lifting into the hock, tail growing from the base of the spine...);
  * what the body looks like at 25 / 50 / 75 %;
  * how the running stride hands off to the animal's gait, and how it rises back onto two legs.
* **`--strategy keyframes` (default)** (`morph/generative/keyframes.py`):
  1. **Keyframes:** an image model (`gemini-nano-banana-2.1`) makes one image per stage: human → 33 % → 67 % → animal → animal → 67 % → 33 % → human (`--stages`, e.g. `25,50,75` for slower and smoother).
  2. **Chained:** each keyframe advances the previous one a small step (fur, torn clothing, face and proportions carry over). It's posed and sized like the real frame at that moment, so it follows the person's stride and the camera's zoom. Each returning hybrid copies the forward hybrid of the same percentage.
  3. **Segments:** each pair of neighbouring keyframes becomes one Omni first-image → last-image interpolation (≥ 3 s). Its prompt asks for an even change across the whole segment (no hold-then-pop).
  4. **Stitch:** the segments go between the real footage before and after. The end anchors are real frames, so the joins match.
  5. **Review first:** `--stop-after keyframes` lets you check `keyframes/sheet.jpg` (top row morph-in, bottom row morph-back) before paying for video. To redo one keyframe, delete it and re-run with `--reuse-keyframes`. Keyframes after it in the chain should be deleted too.
* **`--strategy edit`**: one Omni pass edits the whole uploaded clip (≤ 15 s), guided by the animal frames and a timecoded prompt that includes the anatomy plan. It's cheaper but gives less control, and transitions tend to come out as pasted heads or cross-fades. `--strategy reference` generates the whole shot from reference images.
* **Framing**: the generators only output 16:9 or 9:16, so the human clip is center-cropped to that first (`--fit crop`). Otherwise keyframes get reframed and the joins don't line up.
* **Why not two videos straight into the generator?** Omni doesn't support reasoning over multiple input videos in one request. So the animal video goes in through the VLM's description and the reference frames.
* **Limits:**
  * Omni segments are 3–10 s each (interpolation) or 3–15 s (edit).
  * Editing uploaded videos is unavailable in the EEA, Switzerland and the UK.
  * Omni may refuse inputs containing certain recognizable people.

```bash
export GEMINI_API_KEY=...
# keyframes: make and review the hybrid keyframes, then generate the transitions from them
python scripts/generative_morph.py run --human data/me.mp4 --animal data/wolf.mp4 --out outputs/kf --stop-after keyframes
python scripts/generative_morph.py run --human data/me.mp4 --animal data/wolf.mp4 --out outputs/kf \
    --plan outputs/kf/plan.json --reuse-keyframes          # add --reuse-segments to resume
# single-pass edit strategy:
# 1. plan only (analysis calls, no generation); then read outputs/gen1/prompt.txt
python scripts/generative_morph.py run --strategy edit --human data/me.mp4 --animal data/wolf.mp4 --out outputs/gen1 --dry-run
# 2. generate, reusing the plan (edit prompt.txt first if you like)
python scripts/generative_morph.py run --strategy edit --human data/me.mp4 --animal data/wolf.mp4 --out outputs/gen1 \
    --plan outputs/gen1/plan.json --prompt-file outputs/gen1/prompt.txt
# 3. follow-up edits in the same Omni conversation
python scripts/generative_morph.py refine --from outputs/gen1 "Make the morph back to human slower."
```

Timeline overrides: `--morph-in 2 --full-animal 3.5 --morph-out 7 --full-human 9`. Tests: `python tests/test_generative.py` (offline; uses a fake client).

### Metrics (`metrics.json`, `metrics.csv` in every output folder)

Every `run`/`refine` adds an entry to `metrics.json` (earlier runs on the same folder are kept). `metrics.csv` has one row per step across all runs. Both are saved after every step, so a crash keeps what was recorded.

* **Per step:**
  * wall time, status (`ok`, `error` with message, `reused`, `loaded_plan`), model, token usage (input / output / thinking / cached), bytes, interaction id;
  * keyframes: target %, source frame time, input image count, prompt length;
  * segments: generation vs download time, requested vs actual duration, fps, resolution;
  * uploads: upload time vs server processing time.
* **Summary:** totals and means per stage, tokens per model, number of API calls, images and seconds of video generated.
* **Quality heuristics** (grayscale, relative; use them to compare runs, not as absolute truth):
  * `keyframes.step_mad`: how different each keyframe is from the previous one. Even steps mean even stages; a value near 0 means two stages collapsed into one.
  * per segment:
    * `endpoint_first_mad` / `endpoint_last_mad`: whether the clip really starts and ends on its keyframes (≈1–2 = anchored);
    * `progress_late_frac`: share of the change in the last third (≈0.33 even, ≈1 hold-then-pop);
    * `progress_linearity_err`, `max_progress_jump`, `pop_ratio`: other measures of uneven or sudden change.
  * `joins`: change across each stitch boundary vs nearby frames (`spike_ratio` ≈1 = invisible).

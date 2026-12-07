# Cross-species video morphing study handoff

## Read this first

- **Current visual pick:** the development runner morphs into a left-facing lion with visible paw lifts and plants. The 11-frame walking reference looks more natural than the five-frame version, but the return to the runner still snaps at frame 30. [Render](/mnt/archive/morph-study-180-project/replacement/dev/gait-round/gait11_preserved.mp4) · [Half-speed before and after](/mnt/archive/morph-study-180-project/replacement/dev/gait-round/gait11_comparison_half_speed.mp4) · [Numbered frames](/mnt/archive/morph-study-180-project/replacement/dev/gait-round/comparison.jpg).
- **Study status:** all five replacement tasks and all 15 baseline evaluations are available. The original blue-anchor development pilot finished both agent arms, with zero gate-eligible results. The formal replacement study has partial paired trajectories. Its agent jobs failed in Qwen's CUDA image path, and the summary job timed out. There is no complete paired effect estimate, final tournament, or 720p promotion.
- **Checkout:** `/data/backups/rganapa/Sebastian/180_final_project`. The initial study code was pushed to `main` as `39bad6b` (`Add cross-species morph study pipeline`) in [Sentientnapkin/180_final_project](https://github.com/Sentientnapkin/180_final_project). Later code changes and this handoff are local.
- **Keep the data with the handoff if changing machines.** Task archives under `data/study/` are ignored by Git. Media, diagnostics and experiment scripts are under `/mnt/archive/morph-study-180-project/replacement/`. A Git clone alone will not contain them.

## Study design and rules

The course handoff asks whether a compact domain skill improves a constrained visual repair agent on cross-species morphing. The five arms are local geodesic, keyframe-only Wan2.1 VACE 14B, stitched Wan2.1 FLF2V 14B, VACE agent without the skill, and VACE agent with the skill. The lion development task is the only source of skill advice. The panther and wolf tasks and two new excerpts form the replacement transfer set.

- Scored format is 49 frames at 16 fps, 832×480. Endpoints are frames 0–5 and 43–48. Default animal lock is 22–26. Frame numbers are zero-based.
- VACE conditioning uses 0 for preserved pixels and 255 for generation. RGB at generated pixels is set to 128. A mask or prompt experiment starts from the clean task arrays and renders afresh.
- Scored Wan configuration is 20 steps, BF16 diffusion, CFG 5.5 in these runs, TeaCache, and FP32 VAE. The CausVid four-step LoRA run was a smoke check. Stitched FLF2V renders two 25-frame pieces from endpoint and midpoint anchors and drops the duplicate midpoint.
- Both agent arms get the same wrapper and tool help, with the skill text appended in one arm. The three-turn protocol starts with the default mask, permits a localized patch in turn 2, and allows refinement or keeping a prior result in turn 3. The agent sees a six-frame grid only when format and midpoint gates pass. Keep `skills/morph_repair/SKILL.md` frozen during transfer evaluation.
- The evaluator checks format, endpoint identity and all-frame background preservation, midpoint animal identity, and adjacent perceptual jumps. Thresholds are background MSE < 0.004, minimum endpoint DINO cosine > 0.90, midpoint animal-minus-human CLIP margin > 0.01, and maximum adjacent LPIPS jump < 0.28. The scalar also includes the direction of semantic change and flow stability. The tournament uses blinded swaps and grades double limbs, detached appendages and seam halos.
- [VideoControlNet](https://github.com/ZhihaoHu/VideoControlNet) was requested as a benchmark. The linked repository was checked earlier and did not contain runnable code. VACE and FLF2V are the implemented modern baselines.
- Original course instructions are in [the attachment](</data/backups/rganapa/Sebastian/.codex/attachments/8ade4dad-146d-4099-9894-33d6db5f3d93/Pasted text.txt>). The replacement asset choices below limit what can be concluded about transfer.

## Data and completed preparation

| Task ID used for scoring | Source | Target |
| --- | --- | --- |
| `replacement-dev-clean` | First supplied runner video, 3–6 s | Generated tan lion cutout, clean rebuilt midpoint |
| `replacement-panther-aligned` | Same dev runner frames | Generated panther cutout, approximate rig |
| `replacement-wolf-aligned` | Same dev runner frames | Generated wolf cutout, approximate rig |
| `replacement-beach-panther` | Second supplied runner video, 6–9 s | Generated panther cutout, approximate rig |
| `replacement-beach-wolf` | First supplied runner video, 10–13 s, separate interval from dev | Generated wolf cutout, approximate rig |

The beach-wolf task ID was kept after the original 9–12 s excerpt from the second attachment failed because the runner left the frame. The final beach-wolf task uses the first video and does not depict the beach source. Two transfer tasks reuse the exact dev footage and one reuses the same recording, so the replacement set is not four independent source videos.

Both supplied runner MP4s were recovered and archived as `replacement/dev/runner_original_attachment.mp4` and `runner2_original_attachment.mp4`. The supplied lion and panther PNG paths pointed at a Mac workspace and were inaccessible on this host. The generated transparent animals are local replacements. The lion reference and its rig are in `replacement/dev/assets/`. The panther and wolf cutouts and rigs are in `replacement/holdout-assets/`.

Completed stages include SAM 2 segmentation of the runner and body parts, stabilized clean plate reconstruction, KLT tracking and heuristic pose, manual animal rigs, MLS warping, and staggered geodesic alpha and composites. Baseline task archives contain aligned RGB source, anchor and clean plate, background and part masks, prompt, animal label, and geodesic alpha where available. The initial development preparation was 75 frames at 25 fps before study resampling. See [task provenance](/mnt/archive/morph-study-180-project/replacement/study_provenance.json).

Dev task history is `replacement-dev` (original blue-anchor pilot) → `replacement-dev-aligned` (corrected plate) → `replacement-dev-color` (quick RGB channel repair, fringe remained) → `replacement-dev-clean` (rebuilt tan cutout) → `replacement-dev-gait` (moving left-facing live footage). The gait task is an exploratory development revision. The formal replacement comparison is keyed to `replacement-dev-clean`.

## Benchmark results available now

Raw baseline scores. The four digits give format, endpoint, midpoint and cut gates in that order. Scores remain useful for diagnostics when a gate fails, but a failed result is ineligible for the formal ranking.

| Replacement task | Geodesic | Keyframe VACE | Stitched FLF2V |
| --- | ---: | ---: | ---: |
| Clean dev lion | 0.716 (1011) | 0.766 (1011) | 0.587 (1010) |
| Panther on dev runner | 0.685 (1001) | 0.751 (1011) | 0.574 (1010) |
| Wolf on dev runner | 0.779 (1011) | 0.675 (1011) | 0.589 (1010) |
| Panther on second attachment | 0.667 (1111) | 0.572 (1111) | 0.472 (1010) |
| Wolf on additional first-attachment excerpt | 0.755 (1011) | 0.810 (1011) | 0.697 (1010) |

Receipts and diagnostics are in `replacement/dev/clean-round/eval/` and `replacement/transfer-round/{panther,wolf,beach-panther,beach-wolf}/eval/`. Every baseline shown above has a saved evaluation receipt. The source clip, task ID and preservation treatment matter when comparing scores.

### Endpoint failure and preservation experiment

The endpoint gate combines endpoint DINO identity with background MSE over the whole clip. The original plate was misregistered on this moving-camera clip. Even the untouched source had MSE 0.0050 against it. The raw with-skill turn 2 output had MSE 0.00563 against the corrected visible source background. Task preparation now copies observed source pixels into the plate outside a dilated human/animal foreground union. The benchmark threshold is unchanged.

VACE's black mask conditions the model but does not hard-copy its decoded pixels. The experimental `scripts/preserve_morph_background.py` restores source endpoint frames and feathers the observed source background onto the output. Keep raw and preserved scores identifiable. In the first preservation experiment, MSE fell to 0.00015 and all gates passed, although the runner stayed human through the transition and switched abruptly to a lion. The automatic gates alone are insufficient.

### Clean-anchor mask and prompt experiments

The blue lion was already present in the midpoint anchor. The original generated cutout and Stage 3 foreground were tan. Swapping color channels in the anchor left a fringe. The clean round rebuilt the anchor from the original RGBA cutout with premultiplied alpha.

| Clean dev candidate | Raw score | Preserved score | Visual result |
| --- | ---: | ---: | --- |
| Keyframe VACE | 0.766 | 0.754 | Recognizable four-legged lion for longer, sharper return |
| Wide mask VACE, original prompt | 0.782 | 0.774 | More distributed transition, hybrid lion head and human legs, lion faces right |
| Keyframe VACE, explicit transformation prompt | 0.659 | 0.746 | Large red artifact near frame 36 |
| Wide mask VACE, explicit transformation prompt | 0.666 | 0.695 | Red artifact absent in sampled frames, hybrid legs remain |
| Stitched FLF2V | 0.587 | 0.683 | Lower score than wide-mask or keyframe VACE under matched preservation |

The wide mask used dilation 100 on frames 6–42. With the same preservation treatment, the largest single CLIP margin step represented 28% and 35% of total change through the two transitions, versus 56% and 67% for keyframe VACE. Less concentration indicates a more distributed semantic change. It does not measure plausible anatomy.

[Clean-round numbered frame strip](/mnt/archive/morph-study-180-project/replacement/dev/clean-round/comparison.jpg) · [Transition metric curves](/mnt/archive/morph-study-180-project/replacement/dev/clean-round/transition_metrics.png) · [Diagnostics table](/mnt/archive/morph-study-180-project/replacement/dev/clean-round/comparison.json).

### Facing direction and live gait

The user liked the previous morph but flagged the backwards-facing lion and missing gait. Source frames show the runner faces screen-left. The heuristic Stage 2 output originally said right, and the old anchor repeated one lion pose. The latest round segmented a real left-facing lion from 49–52 s of Bernard Dupont's [Kruger lion footage](https://commons.wikimedia.org/wiki/File:Lion_(Panthera_leo)_walking_on_the_road.webm), [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The excerpt was segmented with SAM 2, scaled uniformly, repositioned and composited onto the road with a soft contact shadow. Preserve attribution and the license with derivative assets.

| Candidate, preservation applied | Score | Max LPIPS jump | Visual finding |
| --- | ---: | ---: | --- |
| Prior wide mask, rescored on gait task | 0.774 | 0.165 at 22 | Good semantic ramp, wrong direction, repeated pose |
| Five live walking frames, lock 22–26 | 0.711 | 0.196 at 27 | Correct direction and visible step, hard return |
| Eleven live walking frames, lock 19–29 | 0.727 | 0.206 at 30 | Most natural stride of these renders, still snaps on return |

All three pass the automated gates. The eleven-frame version is preferred for the user's current visual priority. It is an exploratory setting with a longer midpoint lock than the formal contract. The separate left-facing geodesic rerun scored 0.776, failed the endpoint gate, and still had a small, floating-looking lion in the grid. [Gait input provenance](/mnt/archive/morph-study-180-project/replacement/dev/gait-round/gait_provenance.json).

## Paired study progress and blockers

| Formal replacement task | No-skill status | With-skill status |
| --- | --- | --- |
| Clean dev | Turn 1 saved, 0.692 | No saved turn |
| Panther on dev runner | All 3 turns saved, best raw scalar 0.605 | Turns 1–2 saved, best raw scalar 0.511 |
| Wolf on dev runner | All 3 turns saved, best raw scalar 0.762 | Turns 1–2 saved, best raw scalar 0.757 |
| Panther on second attachment | Turn 1 saved, 0.525 | No saved turn |
| Wolf on extra first-attachment excerpt | Turn 1 saved, 0.520 | No saved turn |

None of these saved arms has a gate-eligible best result. The old blue-anchor dev pilot completed three turns in each arm (no-skill scores 0.530/0.555/0.555, with-skill 0.523/0.530/0.523). All failed endpoint and cut. Those trajectories are separate from the clean pilot and should not be pooled.

The runner now resumes saved turns, converts two-integer frame ranges to CLI strings, validates patch values and requests a corrected response if needed. It pins the policy GPU for new runs and counts retries in the token usage of successful turns. Older completed turns may omit retry tokens. Early runtime failures came from launching the policy with the wrong Python. More recently the background services failed with Qwen's image path raising `CUDA driver error: invalid argument` at `image_grid_thw.prod(-1)`, with `image cannot be NULL` in the driver log. A direct image-policy call using the study runtime and archive cache on GPU 6 executed successfully. The same cache environment added to the transfer services did not clear their failures. Reproduce with an actual saved policy request in a direct shell before relaunching the full set.

Saved state is in `dev/clean-round/agents/`, `dev/agents_retry/` and `transfer-round/<name>/agents/`. Each arm has its own `trajectory.json`, turn clips, evaluation JSONs, and `agent.log`. Failed jobs are `morph-clean-dev`, `morph-transfer-panther`, `morph-transfer-wolf`, `morph-beach-panther-run`, `morph-transfer-beach-wolf`, and `morph-replacement-summary`. The last wrote an incomplete-task list and had no full report to assemble.

## How to resume on the original host

Run from the checkout root. The archive runtime has Diffusers 0.41, CUDA PyTorch, transformers, SAM 2 and the cached Wan, CLIP, DINOv2 and Qwen models. Pin each GPU job to a distinct free device. The validation runtime is the archive venv, not system Python or the OpenCV-only environment. Keep temp and cache writes off the full root filesystem.

```bash
# Per-GPU env: CUDA_VISIBLE_DEVICES, RT, HF_HOME (offline), and a private
# TMPDIR / CUDA_CACHE_PATH / TRITON_CACHE_DIR under $WORK_ROOT/.cache/gpu_<id>.
# Source once per job; never share TMPDIR or Triton caches across GPUs.
source scripts/env_gpu.sh 6
replacement="$ARCHIVE_ROOT/replacement"

# Example. Reuse the output directory to resume the existing trajectory.
# --gpu is the physical id (scripts re-set CUDA_VISIBLE_DEVICES), so match env_gpu.sh.
"$RT" scripts/run_morph_agent.py \
  --task replacement-panther-aligned --gpu 6 --seed 0 \
  --out_dir "$replacement/transfer-round/panther/agents" \
  --policy scripts/morph_policy_local.py --skill skills/morph_repair/SKILL.md
```

Use a new output directory for any changed task, seed or policy prompt. `run_morph_agent.py` writes `run_manifest.json` (task, seed, skill SHA-256, steps, teacache) in each output directory and refuses to resume on a mismatch or into a directory with outputs but no manifest. Reuse an existing raw baseline clip and its matching evaluation rather than starting a new render simply to restore the summary. Existing archive helpers are `replacement/finish_transfer.sh`, `replacement/dev/clean-round/finish_dev.sh`, and `replacement/finalize_replacement.py`. Read them before reuse because their wait logic and paths refer to this host. The gait helpers are in `replacement/dev/gait-round/`: `build_gait.py`, `render_gait.sh`, and `compare_gait.py`.

Key tracked entry points are `scripts/prepare_morph_task.py`, `edit_mask.py`, `make_morph_keyframe_bundle.py`, `run_vace.py`, `run_flf2v.py`, `eval_clip.py`, `run_morph_agent.py`, `run_morph_tournament.py`, `run_morph_study.py`, and `summarize_morph_study.py`. Later local changes include aligned plate preparation, runner resume and policy validation, the experimental preservation script, and Stage 2's `--human-facing left` override plus saving the rig with Stage 2 outputs. Three CLI contract tests passed via `python -m unittest discover -s tests -p test_morph_study_contract.py`. The initial Stage 3 test run had two pre-existing failures reproduced on the original checkout.

## Next experiments and remaining deliverables

1. **Visual refinement:** keep the left-facing live gait and focus on frames 29–34. Test a short return bridge from clean inputs using the same seed, lighting and background preservation as the 11-frame candidate. Compare silhouette continuity, paw contact and return-to-runner timing against the previous wide mask and both gait candidates. Use numbered crops and half-speed video as well as LPIPS and CLIP diagnostics. Watch for scale drift, sliding paws, and the sudden switch between quadruped and upright poses.
2. **Finish the formal study:** resolve the policy CUDA issue, resume the five clean replacement tasks, verify completed turns and token accounting, and assemble the 15 existing baseline evaluations with the paired trajectories. Keep exploratory gait/prompt results out of the paired skill effect estimate.
3. **Report and promotion:** run the blinded tournament only on tasks with eligible results from both arms. Preserve the exclusion list and report dev and transfer separately. A 720p promotion should be a true rerender of a selected finalist at 1280×720. No promotion or final course submission has been produced.

# Dynamic Animal Transformations

**A UC Berkeley CS 180 research project on controlled person-to-animal video morphing**

[Project website](https://sentientnapkin.github.io/180_final_project/website/) · [Beach showcase](#beach-showcase) · [Football reel](#football-reel) · [All videos](#video-gallery) · [Benchmark](deliverables/eval/FAIR_BASELINES.md) · [Research reports](deliverables/README.md)

## Beach showcase

https://github.com/user-attachments/assets/aa3f435d-b15b-4fad-85c7-2e3267531339

The runner’s head changes first and the body follows. This is clip 01 from the beach review, upscaled from 480p to 720p. [720p MP4](website/media/video/beach/beach_staggered_s0_720p.mp4) · [Other finalists](#beach-finalists) · [Evaluation](deliverables/next_gen/ws_e1/WS_E1_REPORT.md#e3-stretch-stage-4-geodesic---j-3way-weights-s0-plus-s23)

## Overview

Can a runner turn into a lion over several frames, keep moving as a single body, and return to human form while the original beach scene stays in place? We study this problem on existing beach and football footage. The project includes a classical morphing pipeline, a controlled video diffusion pipeline, and an evaluation protocol for checking when the transformation happens and what stays intact around it.

The football reel tests the forward transformation on ball carriers in broadcast footage, where camera motion and other players make background preservation harder. The linked clips are existing experiment outputs.

## Method

1. **Isolate the subject.** Track the person, define a spatial region for the transformation, and build a clean plate behind the subject.
2. **Specify the transition.** Use keyframes to define the endpoints and intermediate poses. A time-varying mask sets where and when the edit can expand from the human silhouette toward the animal.
3. **Render and composite.** Chain anchored Wan2.1-VACE segments, harmonize overlaps, and composite the edited region back into the source footage. The [classical pipeline](docs/CLASSICAL_STAGES_AND_STUDY.md) studies the same problem with landmark warping, texture transfer, and flow-guided propagation.

[Algorithm details](deliverables/next_gen/ALGORITHMS.md) · [Failure analysis and fixes](deliverables/next_gen/MECHANISMS.md)

## Results

### Morph quality

Filling the space vacated by the runner with the clean plate reduced rider artifacts from 8 of 12 seeds to 0 of 12 in one earlier ablation. The broader benchmark still found ghosting and two-body handoffs.

The benchmark covers the beach round trip and two football clips. Its checks cover endpoint identity, transition timing, single-body continuity, and preservation outside the edit region. Manual inspection catches failures that the automatic checks miss. The separate [blinded rating protocol](deliverables/eval/CALIBRATION_AND_HUMAN_PROTOCOL.md) was built, with rater data collection deferred.

| Experiment | Observation |
| --- | --- |
| Beach round trip, distilled pipeline (B5) | 3 of 4 seeds passed the automatic checks. Review found a ghosted runner in one of those passes, leaving 2 of 4 clean passes. |
| Football, distilled pipeline (B5) | Both tested clips showed two-body or dissolve artifacts in 2 of 4 seeds each. |
| Editor benchmark | 0 of 72 Track 1 outputs passed the strict schema across six settings, three tasks, and four seeds. This track includes Lucy-Edit 1.1, Ditto, per-frame Qwen, and newer Wan2.2-VACE-Fun runs with matched conditioning. |

The [benchmark report](deliverables/eval/FAIR_BASELINES.md) records the conditioning per arm, raw and post-composited scores, and visual findings. The [earlier baseline study](deliverables/eval/BASELINE_COMPARISON.md) covers FLF2V and VACE configurations. The [study handoff](docs/MORPH_STUDY_HANDOFF.md#study-design-and-rules) documents the VideoControlNet implementation check and the separate, incomplete paired study of the agent skill.

### Render speed

On one 49-frame, 832 × 480 beach sequence, the warm 40-step reference took 258 seconds on one GPU. Parallel configurations below used three GPUs. LPIPS measures perceptual distance from the reference render.

| Configuration | Render time | Speedup | LPIPS |
| --- | ---: | ---: | ---: |
| 40-step reference | 258 s | 1.0× | Reference |
| MagCache, early CFG, parallel segments, and compile | 47.7 s | 5.4× | 0.034 |
| 4-step lightx2v, parallel segments, and compile | 21.0 s | 12.3× | 0.10 |

![Existing beach benchmark plot of render speedup and LPIPS relative to the 40-step reference](deliverables/speed/speed_vs_lpips.png)

For the measured Cal football shot, the distilled renderer was 17.1× faster after warmup and 1.88× faster end to end from a cold start. In a separate 24-seed study, the 4-step preview and 40-step render rankings had Spearman ρ ≈ 0.06. Faster rendering made iteration cheaper, but preview rankings were unreliable for choosing seeds for a 40-step final.

[Speed experiments](deliverables/speed/FINDINGS.md) · [Football timings](deliverables/speed/football_speed_RESULTS.md) · [Preview vs. final](deliverables/speed/phase4_preview_vs_final.md)

## Video gallery

### Beach finalists

<details>
<summary>480p alternatives</summary>

**Blurred motion guide, seed 3**

https://github.com/user-attachments/assets/06144e45-ed6b-4f98-a6f4-7fe3760a9090

A round trip with a more extended lion stride. It passed all six checks and stayed single-bodied in frame-by-frame review.

**Stronger staggered timing, seed 0**

https://github.com/user-attachments/assets/16677cef-e7b2-4f8c-98c3-6566ca40630a

The head leads the transition, and the hoodie remains visible on the lion for a few frames.

**Blurred motion guide, seed 0**

https://github.com/user-attachments/assets/386534e0-be45-47cd-a4fb-47f7dcc923bc

Another single-body round trip that passed all six checks.

</details>

<details>
<summary>Native 720p alternatives</summary>

**Wider edit region, seed 6**

https://github.com/user-attachments/assets/ecdf22b1-1076-4204-b408-62c93f1d1936

Passed the strict checks and showed a single body in visual review.

**Wider edit region with matched locks, seed 1**

https://github.com/user-attachments/assets/aa0261c5-950a-4b4e-9f19-ecb8ab49f25a

A second native 720p pass that showed a single body in visual review.

**Round 2 seed 23, native 720p**

https://github.com/user-attachments/assets/820550d8-f683-49e5-bfb8-bdae2c0c090c

It narrowly passed the earlier 720p audit, with a hoodie still visible on the lion.

</details>

<details>
<summary>Earlier finalists</summary>

**Wave 4A, B seed 11**

https://github.com/user-attachments/assets/a603d872-3f5f-43f6-94d0-a1e91644acb0

Visible progression in both directions, with a brief smear as the runner returns.

**Wave 4A, A seed 0**

https://github.com/user-attachments/assets/80025a74-493a-4b97-95d1-0411cc9af049

A longer forward transition with the head changing before the legs finish.

**Frontier Round 1, return seed 42**

https://github.com/user-attachments/assets/f99cf040-0b1e-4fd3-b530-acb1154a250f

The strongest return in that round’s paired review.

**Frontier Round 1, outbound seed 0**

https://github.com/user-attachments/assets/54e6ded8-05f6-47da-ade3-6d793876dd23

The strongest forward transition in that round’s paired review.

**Round 2 seed 11, 480p**

https://github.com/user-attachments/assets/ae581276-9625-465a-99d4-995950330cf4

The lion’s tail lingers briefly on the return.

**Wave 4 seed 1, 480p**

https://github.com/user-attachments/assets/b11b16e6-e339-4bd8-b393-45ed3ea0ff67

The highest-ranked eligible 480p Wave 4 render. The forward transition briefly smears and the return is abrupt.

**Wave 4 seed 3, native 720p**

https://github.com/user-attachments/assets/d8eb682b-1047-4181-b371-b2753cec430e

The earlier showcase with visible paw motion, an overlapping runner on entry, and an abrupt return.

**Wave 4 half-speed comparison**

https://github.com/user-attachments/assets/e34c0f17-a207-4715-b64c-795f64727c53

The Wave 4 seed 1 and seed 3 clips side by side.

</details>

<details>
<summary>Lion gait studies</summary>

**Sparse-anchor lion**

https://github.com/user-attachments/assets/93a73719-84ec-48d9-806b-9cb89ce4d778

Lion-only reference with clear paw contact and wet-sand reflections.

**Backlit lion**

https://github.com/user-attachments/assets/5157b48a-f304-4fcb-9354-2df66bbc14e1

Lion-only lighting alternative with a more defined mane.

</details>

### Football reel

https://github.com/user-attachments/assets/c3117831-7ec6-4cf6-b0da-b9b4de023955

<details>
<summary>Play the four individual shots</summary>

**Cal · player to golden bear**

https://github.com/user-attachments/assets/81d43035-3ff1-4f84-a6e0-768517c19fce

**Penn State · player to mountain lion**

https://github.com/user-attachments/assets/d464e50e-a3a8-45f5-9b37-dbafa9c88905

**Texas · longhorn to player**

https://github.com/user-attachments/assets/4da8c55a-b355-4e9d-baae-43c15853253a

**Washington · player to husky**

https://github.com/user-attachments/assets/e671b100-cdd4-49d1-b699-d66291db3e08

</details>

### Classical pipeline

<details>
<summary>Play all 13 classical clips</summary>

**Part 1 · Synthetic rendering comparison**

https://github.com/user-attachments/assets/30c98963-6dc7-4042-b91e-a9045e208ea4

**Part 2 · Head-turn rendering comparison**

https://github.com/user-attachments/assets/4180206f-6939-4bbb-bc7f-ac00ace3ea48

**Part 3 · Man to wolf, full head**

https://github.com/user-attachments/assets/6be07384-9ec4-4a41-b310-3c3bdf5e7b62

**Part 3 · Woman to lion, full head**

https://github.com/user-attachments/assets/2ee98653-c74a-4b3c-b731-b6357ede6ef8

**Part 4 · Full rendering vs. frame reuse**

https://github.com/user-attachments/assets/84fe2841-4d11-48a4-9853-248d4ee5414e

**Part 5 · Man to wolf, version 2**

https://github.com/user-attachments/assets/b64c3d07-ff1d-47db-a003-1dbbc3f4345e

**Part 5 · Woman to lion, version 2**

https://github.com/user-attachments/assets/0c9082b8-f98f-4efe-9de3-c86268b57b68

**Part 5 · Walk to wolf, version 2**

https://github.com/user-attachments/assets/90995ee6-73ff-40b8-b774-835a2fcf0e6b

**Part 5 · Jogger to wolf, version 2**

https://github.com/user-attachments/assets/41b8a6d2-27fb-404f-a71c-912692b052bb

**Part 6 · Jogging clip propagation comparison**

https://github.com/user-attachments/assets/e9a851af-07a3-4e0a-84c7-9fd7400fc5cd

**Part 6 · Man to wolf, version 3**

https://github.com/user-attachments/assets/01f30d41-371c-4157-85e0-9aa8e64d92db

**Part 6 · Woman to lion, version 3**

https://github.com/user-attachments/assets/adae53b3-fb67-4793-9ec7-a1e76f155851

**Part 6 · Walk to wolf, version 3**

https://github.com/user-attachments/assets/f5df9def-b5b0-4885-9fdc-09e7bc298138

</details>


## Explore and reproduce

Serve the existing project website locally and open [localhost:8000](http://localhost:8000).

```bash
python3 -m http.server 8000 --directory website
```

The classical tools use [requirements.txt](requirements.txt). The diffusion and evaluation tools also use [requirements-study.txt](requirements-study.txt), cached model weights, and prepared assets. On the study cluster, [env_gpu.sh](scripts/env_gpu.sh) selects the GPU and pinned runtime.

```bash
source scripts/env_gpu.sh 0
"$RT" scripts/football/fb_pipeline.py --help
"$RT" scripts/speed/run_matrix.py --help
"$RT" scripts/eval_bench/score.py --help
```

| Directory | Contents |
| --- | --- |
| [morph/](morph/) | Classical segmentation, tracking, warping, and compositing |
| [scripts/football/](scripts/football/) | Shot preparation, plate fill, staged rendering, and 720p compositing |
| [scripts/eval_bench/](scripts/eval_bench/) | Baselines, scoring, and blinded human rating tools |
| [scripts/speed/](scripts/speed/) | Persistent rendering and speed experiments |
| [deliverables/](deliverables/) | Reports, benchmark tables, and figures |
| [website/](website/) | Project walkthrough and selected media |

## Data and credits

The repository includes selected clips, reports, and figures. The available research backup requires access to the [private Hugging Face bucket](https://huggingface.co/buckets/SentientNapkin/cs180-morph-project-backup). See the [project credits](website/index.html#credits) for footage sources, usage terms, and prior work.

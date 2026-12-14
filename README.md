# Dynamic Animal Transformations

**A UC Berkeley CS 180 research project on controlled person-to-animal video morphing**

[Project website](https://sentientnapkin.github.io/180_final_project/website/) · [Beach showcase](#beach-showcase) · [Football reel](website/media/video/football/football_reel.mp4) · [Benchmark](deliverables/eval/FAIR_BASELINES.md) · [Research reports](deliverables/README.md)

## Beach showcase

https://github.com/user-attachments/assets/d8eb682b-1047-4181-b371-b2753cec430e

The native 720p clip follows a runner through a human → lion → human sequence. The lion has visible paw motion, and the identity changes still read as cuts. [Original MP4](website/media/video/beach/beach_hero_720p.mp4) · [Half-speed comparison](website/media/video/beach/beach_480_vs_720.mp4)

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

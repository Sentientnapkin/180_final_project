# Person → Animal Video Morph (CS 180 final project)

Turn a person in a real video into an animal (and back) with a temporally controlled, single-body transformation, while
keeping the rest of the footage untouched. We then study how to make it **faster by reusing earlier work** instead of
generating from scratch, and how to **evaluate** morphs with metrics that don't share our method's blind spots.

**Results for slides:** see [`deliverables/README.md`](deliverables/README.md) (speed findings, evaluation, progress report).

**Project webpage:** [`website/index.html`](website/index.html) walks through every stage, from the proposal to the final results, with videos.

## Repository layout

| Path | What it is |
|---|---|
| `morph/stage1..5`, `scripts/stage*_*.py` | Classical pipeline (segmentation + clean plate, tracking, warping, compositing). Docs: [`docs/CLASSICAL_STAGES_AND_STUDY.md`](docs/CLASSICAL_STAGES_AND_STUDY.md) |
| `scripts/*.py` (top level) | Diffusion morph pipeline on Wan2.1-VACE 14B: task/region builders, Qwen-Image-Edit keyframes (`build_keyframes_qwen.py`), envelope masks (`morph_envelope.py`), latent anchoring (`latent_anchoring.py`), anchored renders (`run_vace_anchored.py`, `run_chained_morph.py`), background preservation, the True Morph Gate (`true_morph_gate.py`) and the pairwise VLM ranker (`pairwise_vlm_rank.py`) |
| `scripts/football/` | Football highlight reel: real game plays where the ball carrier morphs into the team's mascot. One-command pipeline `fb_pipeline.py`; anti-rider plate fill `fb_plate_fill.py`; 720p compositing `fb_720.py`; two-subject layering `fb_layer.py` |
| `scripts/speed/` | Speed research: persistent engine, reuse matrix (step caching, CFG truncation, distillation LoRA, parallel segments, compile, frame reuse) and benchmarks |
| `scripts/eval_bench/` | Method-independent evaluation: fixed R1/R2/R3 regions, calibrated CLIP trajectory, timing/schedule error, single-body heuristic, 4-bucket swap VLM, conjunctive pass schema, Exp 1 stress test, blinded human rater app |
| `tests/` | Unit tests (`python tests/test_<name>.py`; no pytest required) |
| `deliverables/` | Curated write-ups and figures (no videos) |
| `website/` | Project webpage: the whole process from proposal to results, with videos and GIFs. Open `website/index.html` |
| `docs/` | Older stage docs and the morph-study handoff |
| `skills/` | Agent skill notes |

Experiment outputs (videos, bundles, tensors; ~36 GB) live outside the repo in `morph_runs/` on the cluster.

## Main findings (details in `deliverables/`)

- **Quality:**
  - The return "snap" was a latent-anchoring off-by-one.
  - "Riders" (a second body on the animal) came from leaving a blank human-shaped region during the animal phase; filling it with the clean plate removed them (8/12 → 0/12 seeds).
  - Crumpling was fixed with an intermediate rearing or crouching keyframe and a slower envelope.
  - Player → animal transitions were the most reliable.
- **Speed:**
  - Up to 12.3× faster renders (4-step lightx2v LoRA + parallel segments + `torch.compile`); 5.4× with near-identical output (MagCache + early-only CFG + parallel + compile).
  - Reusing work across *denoising steps* works; reusing it across *frames* fails, because Wan packs 4 frames per latent.
  - On a football shot, diffusion is 17× faster, but cold start end-to-end is only 1.9× faster (upstream SAM 2, plate and keyframe stages dominate).
  - Fast previews don't predict which seeds are best at full quality (Spearman ρ ≈ 0.06), but they often make better finals than the 40-step renders.
- **Evaluation:**
  - Only the single-body heuristic catches riders and cross-dissolves.
  - CLIP rates riders as full animals and misses head-only morphs.
  - The VLM judge is position-biased and should not be a gate.
  - In existing outputs, 0/18 baseline clips pass vs. 2/4 for our final beach pipeline (small sample).

## Runtime

GPU jobs use the pinned runtime: `source scripts/env_gpu.sh <gpu_id>` then `$RT <script>` (sets per-GPU caches, offline HF cache).
Requirements: `requirements.txt` (classical), `requirements-study.txt` (diffusion study).

Examples:
```bash
source scripts/env_gpu.sh 0
$RT scripts/football/fb_pipeline.py --shot cal_hl1_81w --gpu 0 --seeds 12      # one football shot end to end
$RT scripts/speed/run_matrix.py --help                                          # speed reuse matrix
$RT scripts/eval_bench/score.py --help                                          # score a clip with the eval bench
python3 scripts/eval_bench/serve_rater.py serve --port 8765                     # blinded human rating app
```

No paid APIs are required. (One early experiment used the Gemini API; see `deliverables/reports/GEMINI_USAGE.md`.)

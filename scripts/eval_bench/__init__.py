"""Independent morph evaluation framework (exp/eval-framework).

Modules: common (I/O, model loading), tasks (task resolution: football shots, beach, road), regions (fixed
source-only R1/R2/R3), timing (requested schedules, VAE slots, event errors), metrics (CLIP trajectory, CCI,
LPIPS-T, fidelity, motion), single_body (rider / multi-body heuristic, diagnostic), schema (conjunctive pass),
vlm_eval (local Qwen2.5-VL swap-consistent pairwise), budget (latency / GPU-seconds accounting).
CLI: score_clip.py.
"""

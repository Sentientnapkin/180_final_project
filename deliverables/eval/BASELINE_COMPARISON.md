# Ours vs. baselines (re-cut of the Exp 1 scores; no new renders)

Same beach/road person→lion task. Pass = Complete ∧ Return ∧ SingleBody ∧ Gradual ∧ OnTime ∧ Preserved (eval_bench schema).

| Method family | Clips | Pass | Most common failures |
|---|---|---|---|
| Gemini Omni (API, generative) | 1 | 0/1 | Gradual (1), OnTime (1), Preserved (1) |
| VACE + keyframe/corridor (Wave 3/3.5) | 8 | 0/8 | Gradual (6), OnTime (4), Preserved (3) |
| VACE + latent anchoring (Wave 2) | 2 | 0/2 | Gradual (2), OnTime (2), Preserved (2) |
| Vanilla VACE + reference (Wave 1) | 4 | 0/4 | OnTime (4), Preserved (4), SingleBody (2) |
| Wan FLF2V (first/last frame) | 2 | 0/2 | Gradual (2), OnTime (2), Preserved (2) |
| Wan2.2 VACE (vanilla) | 1 | 0/1 | Gradual (1), OnTime (1) |
| OURS: final beach pipeline | 4 | 2/4 | Gradual (2) |
| OURS: football (early uw) | 1 | 0/1 | OnTime (1), Preserved (1) |

**Caveats:**
- The baseline clips are earlier pipeline stages and off-the-shelf modes (FLF2V, vanilla VACE, Wan2.2, Gemini Omni), not tuned third-party editors (Ditto, Lucy-Edit).
- The sample is small (2–9 clips per family), and the clips were picked partly as failure examples for Exp 1, so baseline pass rates are biased low.
- The pass rule is strict: it also fails some genuine morphs on LPIPS-T/timing thresholds.
- No human ratings yet.

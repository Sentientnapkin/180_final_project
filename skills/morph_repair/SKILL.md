# Cross-Species Transition Repair

Use the evaluator gates and transition grid to choose one localized mask edit at a time.

1. Preserve the 49-frame source and anchor windows. Keep frames 0–5, 22–26, and 43–48 locked.
2. Mask the complete human silhouette during the transition, including hands, feet, trailing limbs, and cast shadow. A narrow body-only mask leaves a duplicate runner beside the animal.
3. Use `--region all` for a detached or overlapping human silhouette. Use a body-part region only when the grid shows a single localized appendage.
4. Expand the mask across the failing transition window with a small dilation. Keep the midpoint animal lock intact.
5. Render from the original task bundle for every turn. Compare gates and `s_quant` with the best prior turn.
6. Keep the higher-ranked result that passes all gates. If an edit lowers `s_quant` or breaks a gate, keep the previous best.

Return one patch with an inclusive `frame_range`, `region`, optional `dilate_px`, and a short rationale.

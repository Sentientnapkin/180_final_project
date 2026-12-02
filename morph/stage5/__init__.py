"""Stage 5: lighting-matched compositing, shadow transfer & light-wrap."""

from .composite import (
    apply_ground_shadow,
    apply_light_wrap,
    extract_shadow_ratio,
    ground_and_composite,
    match_defocus_and_grain,
    transfer_bilateral_lighting,
)

__all__ = [
    "apply_ground_shadow",
    "apply_light_wrap",
    "extract_shadow_ratio",
    "ground_and_composite",
    "match_defocus_and_grain",
    "transfer_bilateral_lighting",
]

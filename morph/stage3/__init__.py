"""Stage 3: layered depth ordering and MLS / TPS inverse warping."""

from .bone_fit import split_animal_bones, warp_animal_bone_fit
from .layers import (
    DEPTH_LAYERS,
    composite_layers_over,
    load_animal_rgba,
    morph_frame_layered,
    split_animal_layers,
    split_human_layers,
)
from .warp import (
    mls_rigid_grid,
    tps_grid,
    warp_field_jacobian_det,
    warp_rgba,
)

__all__ = [
    "DEPTH_LAYERS",
    "composite_layers_over",
    "load_animal_rgba",
    "mls_rigid_grid",
    "morph_frame_layered",
    "split_animal_bones",
    "split_animal_layers",
    "split_human_layers",
    "tps_grid",
    "warp_animal_bone_fit",
    "warp_field_jacobian_det",
    "warp_rgba",
]

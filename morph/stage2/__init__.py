"""Stage 2: dense motion tracking, pose estimation & cross-species correspondence."""

from .correspondence import (
    CANONICAL_KEYPOINTS,
    SKELETON_EDGES,
    AnimalRig,
    load_animal_rig,
    map_human_to_animal,
    save_animal_rig,
)
from .phase import compute_phase_curve, posture_metrics
from .pose import (
    COCO_KEYPOINTS,
    HumanPoseSequence,
    estimate_human_pose,
    smooth_pose_sequence,
)
from .tracking import DenseTracks, track_dense_points

__all__ = [
    "CANONICAL_KEYPOINTS",
    "COCO_KEYPOINTS",
    "SKELETON_EDGES",
    "AnimalRig",
    "DenseTracks",
    "HumanPoseSequence",
    "compute_phase_curve",
    "estimate_human_pose",
    "load_animal_rig",
    "map_human_to_animal",
    "posture_metrics",
    "save_animal_rig",
    "smooth_pose_sequence",
    "track_dense_points",
]

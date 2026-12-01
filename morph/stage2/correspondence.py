"""Cross-species canonical skeleton & human -> quadruped kinematic mapping."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .pose import COCO_KEYPOINTS

# 19 canonical cross-species keypoints shared between human runner & quadruped animal
CANONICAL_KEYPOINTS = [
    "nose",           # 0
    "eye",            # 1
    "ear",            # 2
    "jaw",            # 3
    "neck",           # 4
    "shoulder_near",  # 5
    "shoulder_far",   # 6
    "mid_spine",      # 7
    "pelvis",         # 8
    "elbow_near",     # 9  (animal fore-elbow near)
    "wrist_near",     # 10 (animal fore-paw near)
    "elbow_far",      # 11 (animal fore-elbow far)
    "wrist_far",      # 12 (animal fore-paw far)
    "hip_near",       # 13
    "knee_near",      # 14 (animal hind-knee/hock near)
    "ankle_near",     # 15 (animal hind-paw near)
    "hip_far",        # 16
    "knee_far",       # 17 (animal hind-knee/hock far)
    "ankle_far",      # 18 (animal hind-paw far)
]

_IDX = {name: i for i, name in enumerate(CANONICAL_KEYPOINTS)}
_COCO = {name: i for i, name in enumerate(COCO_KEYPOINTS)}

SKELETON_EDGES = [
    ("nose", "eye"),
    ("eye", "ear"),
    ("nose", "jaw"),
    ("jaw", "neck"),
    ("neck", "shoulder_near"),
    ("neck", "shoulder_far"),
    ("neck", "mid_spine"),
    ("mid_spine", "pelvis"),
    ("shoulder_near", "elbow_near"),
    ("elbow_near", "wrist_near"),
    ("shoulder_far", "elbow_far"),
    ("elbow_far", "wrist_far"),
    ("pelvis", "hip_near"),
    ("pelvis", "hip_far"),
    ("hip_near", "knee_near"),
    ("knee_near", "ankle_near"),
    ("hip_far", "knee_far"),
    ("knee_far", "ankle_far"),
]

# Limb chains: (root_joint, mid_joint, end_joint)
_LIMB_CHAINS = [
    ("shoulder_near", "elbow_near", "wrist_near"),
    ("shoulder_far", "elbow_far", "wrist_far"),
    ("hip_near", "knee_near", "ankle_near"),
    ("hip_far", "knee_far", "ankle_far"),
]


@dataclass
class AnimalRig:
    """Annotated 2D quadruped rig on a single animal reference image."""

    image_path: str
    facing: str  # "left" or "right"
    image_size: tuple[int, int]  # (W, H)
    keypoints: dict[str, list[float]]  # canonical_name -> [x, y]

    def as_array(self) -> np.ndarray:
        """Return [K, 2] float32 array in CANONICAL_KEYPOINTS order."""
        arr = np.zeros((len(CANONICAL_KEYPOINTS), 2), dtype=np.float32)
        for i, name in enumerate(CANONICAL_KEYPOINTS):
            if name in self.keypoints:
                arr[i] = self.keypoints[name]
        return arr


def save_animal_rig(path: str, rig: AnimalRig) -> None:
    with open(path, "w") as f:
        json.dump(
            {
                "image_path": rig.image_path,
                "facing": rig.facing,
                "image_size": list(rig.image_size),
                "keypoints": rig.keypoints,
            },
            f,
            indent=2,
        )


def load_animal_rig(path: str) -> AnimalRig:
    with open(path) as f:
        d = json.load(f)
    return AnimalRig(
        image_path=d["image_path"],
        facing=d["facing"],
        image_size=tuple(d["image_size"]),
        keypoints=d["keypoints"],
    )


def infer_facing(coco_kpts: np.ndarray) -> str:
    """Infer whether the runner faces 'left' or 'right' from nose vs hips."""
    nose_x = np.median(coco_kpts[:, _COCO["nose"], 0])
    hip_x = np.median(
        0.5 * (coco_kpts[:, _COCO["left_hip"], 0] + coco_kpts[:, _COCO["right_hip"], 0])
    )
    return "left" if nose_x < hip_x else "right"


def coco_to_canonical(coco_kpts: np.ndarray, facing: str = "auto") -> tuple[np.ndarray, str]:
    """Convert COCO-17 [T, 17, 2] -> canonical [T, 19, 2] + resolved facing."""
    if facing == "auto":
        facing = infer_facing(coco_kpts)

    # In side profile facing left, camera sees the left side as "near"
    near = "left" if facing == "left" else "right"
    far = "right" if facing == "left" else "left"

    T = coco_kpts.shape[0]
    out = np.zeros((T, len(CANONICAL_KEYPOINTS), 2), dtype=np.float32)

    nose = coco_kpts[:, _COCO["nose"]]
    eye = coco_kpts[:, _COCO[f"{near}_eye"]]
    ear = coco_kpts[:, _COCO[f"{near}_ear"]]
    sh_n = coco_kpts[:, _COCO[f"{near}_shoulder"]]
    sh_f = coco_kpts[:, _COCO[f"{far}_shoulder"]]
    hip_n = coco_kpts[:, _COCO[f"{near}_hip"]]
    hip_f = coco_kpts[:, _COCO[f"{far}_hip"]]

    neck = 0.5 * (sh_n + sh_f)
    pelvis = 0.5 * (hip_n + hip_f)
    mid_spine = 0.5 * (neck + pelvis)
    jaw = 0.5 * (nose + neck)

    out[:, _IDX["nose"]] = nose
    out[:, _IDX["eye"]] = eye
    out[:, _IDX["ear"]] = ear
    out[:, _IDX["jaw"]] = jaw
    out[:, _IDX["neck"]] = neck
    out[:, _IDX["shoulder_near"]] = sh_n
    out[:, _IDX["shoulder_far"]] = sh_f
    out[:, _IDX["mid_spine"]] = mid_spine
    out[:, _IDX["pelvis"]] = pelvis
    out[:, _IDX["elbow_near"]] = coco_kpts[:, _COCO[f"{near}_elbow"]]
    out[:, _IDX["wrist_near"]] = coco_kpts[:, _COCO[f"{near}_wrist"]]
    out[:, _IDX["elbow_far"]] = coco_kpts[:, _COCO[f"{far}_elbow"]]
    out[:, _IDX["wrist_far"]] = coco_kpts[:, _COCO[f"{far}_wrist"]]
    out[:, _IDX["hip_near"]] = hip_n
    out[:, _IDX["knee_near"]] = coco_kpts[:, _COCO[f"{near}_knee"]]
    out[:, _IDX["ankle_near"]] = coco_kpts[:, _COCO[f"{near}_ankle"]]
    out[:, _IDX["hip_far"]] = hip_f
    out[:, _IDX["knee_far"]] = coco_kpts[:, _COCO[f"{far}_knee"]]
    out[:, _IDX["ankle_far"]] = coco_kpts[:, _COCO[f"{far}_ankle"]]
    return out, facing


def _bone_len(pts: np.ndarray, a: str, b: str) -> np.ndarray:
    return np.linalg.norm(pts[..., _IDX[a], :] - pts[..., _IDX[b], :], axis=-1)


def map_human_to_animal(
    human_canon: np.ndarray,
    animal_rig: AnimalRig,
    alpha: np.ndarray,
    human_facing: str = "left",
    motion_gain: float = 0.65,
) -> dict[str, np.ndarray]:
    """Map human canonical poses [T, 19, 2] to animal-retargeted targets [T, 19, 2].

    1. Mirrors animal rig horizontally if animal_rig.facing != human_facing.
    2. Scales animal rig to match the human's median torso length (neck <-> pelvis),
       anchored at the human's pelvis / ground contact.
    3. Transfers relative limb swing (normalized by human limb length -> scaled by
       animal limb length) so the quadruped strides in sync with the runner without
       leaking upright human proportions.
    4. Blends human_canon -> animal_driven using phase curve alpha(t).
    """
    T, K, _ = human_canon.shape
    a_ref = animal_rig.as_array().copy()
    if animal_rig.facing != human_facing:
        W = float(animal_rig.image_size[0])
        a_ref[:, 0] = W - a_ref[:, 0]

    # Reference torso lengths
    h_torso = _bone_len(human_canon, "neck", "pelvis")
    h_torso_med = float(np.median(h_torso[h_torso > 1e-3])) if (h_torso > 1e-3).any() else 100.0
    a_torso = float(np.linalg.norm(a_ref[_IDX["neck"]] - a_ref[_IDX["pelvis"]]))
    scale = (h_torso_med * 1.15) / max(a_torso, 1e-3)

    # Center animal rig at its pelvis and scale
    a_pelvis = a_ref[_IDX["pelvis"]].copy()
    a_scaled = (a_ref - a_pelvis) * scale  # [K, 2] relative to pelvis

    # Compute mean human limb vectors (relative to root) to extract zero-mean swing deltas
    animal_driven = np.zeros((T, K, 2), dtype=np.float32)
    h_pelvis = human_canon[:, _IDX["pelvis"]]  # [T, 2]

    # Ground-aware vertical anchor: keep animal paws near human's lowest foot y
    h_foot_y = np.maximum(human_canon[:, _IDX["ankle_near"], 1], human_canon[:, _IDX["ankle_far"], 1])
    a_paw_y_rel = max(a_scaled[_IDX["ankle_near"], 1], a_scaled[_IDX["ankle_far"], 1])
    # Blend between pelvis-centered and ground-anchored y
    anchor = h_pelvis.copy()
    anchor[:, 1] = 0.5 * h_pelvis[:, 1] + 0.5 * (h_foot_y - a_paw_y_rel)

    for t in range(T):
        animal_driven[t] = anchor[t] + a_scaled

    # Transfer limb swing deltas (species-normalized)
    for root, mid, end in _LIMB_CHAINS:
        ri, mi, ei = _IDX[root], _IDX[mid], _IDX[end]
        h_u = human_canon[:, mi] - human_canon[:, ri]
        h_l = human_canon[:, ei] - human_canon[:, mi]
        h_u_mean = np.median(h_u, axis=0)
        h_l_mean = np.median(h_l, axis=0)

        h_len = max(float(np.median(np.linalg.norm(h_u, axis=-1) + np.linalg.norm(h_l, axis=-1))), 1.0)
        a_u_len = float(np.linalg.norm(a_scaled[mi] - a_scaled[ri]))
        a_l_len = float(np.linalg.norm(a_scaled[ei] - a_scaled[mi]))
        a_len = max(a_u_len + a_l_len, 1.0)
        ratio = (a_len / h_len) * motion_gain

        du = (h_u - h_u_mean) * ratio
        dl = (h_l - h_l_mean) * ratio
        animal_driven[:, mi] += du * 0.6
        animal_driven[:, ei] += (du + dl)

    a_col = alpha.reshape(T, 1, 1)
    blended = (1.0 - a_col) * human_canon + a_col * animal_driven
    return {
        "human_canonical": human_canon.astype(np.float32),
        "animal_driven": animal_driven.astype(np.float32),
        "blended_targets": blended.astype(np.float32),
        "scale": np.array([scale], dtype=np.float32),
    }

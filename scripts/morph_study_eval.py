"""Format, endpoint, semantic and temporal metrics for the morph study."""

import cv2
import numpy as np

from morph_study_contract import (
    ENDPOINT_LOCKS, FPS, FRAMES, GRID_LAYOUT, GRID_SIZE, HEIGHT, MID_LOCK, TRANSITIONS, WIDTH,
)

# Initial study-wide thresholds. Validate and freeze them on the dev clip.
BACKGROUND_MSE_LIMIT = 0.004
ENDPOINT_COSINE_FLOOR = 0.90
MIDPOINT_MARGIN_FLOOR = 0.01
LPIPS_JUMP_LIMIT = 0.28
MOTION_FLOOR = 0.25


def read_study_clip(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        if abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > 0.01:
            return None
        while len(frames) <= FRAMES:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (HEIGHT, WIDTH, 3):
                return None
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return np.stack(frames) if len(frames) == FRAMES else None


def write_grid(frames, path):
    columns, rows = GRID_LAYOUT
    width, height = GRID_SIZE
    tile_width, tile_height = width // columns, height // rows
    used_height = round(tile_width * HEIGHT / WIDTH)
    pad_y = (tile_height - used_height) // 2
    grid = np.zeros((height, width, 3), dtype=np.uint8)
    indices = np.concatenate([np.linspace(a, b, columns, dtype=int) for a, b in TRANSITIONS])
    for n, frame in enumerate(indices):
        x = (n % columns) * tile_width
        y = (n // columns) * tile_height + pad_y
        tile = cv2.resize(frames[frame], (tile_width, used_height), interpolation=cv2.INTER_AREA)
        grid[y:y + used_height, x:x + tile_width] = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), grid):
        raise OSError(f"could not write grid at {path}")


def score(frames, task, device, diagnostics=None):
    import lpips
    from scipy.stats import spearmanr
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    source, plate, background = (task[k] for k in ("source", "clean_plate", "background"))
    if source.shape != frames.shape or plate.shape != frames.shape:
        raise ValueError("unaligned task video")
    if background.shape != frames.shape[:-1] or background.dtype != np.bool_ or not np.any(background):
        raise ValueError("invalid background mask")
    animal = task["animal"].item()
    endpoint = [i for a, b in ENDPOINT_LOCKS for i in range(a, b + 1)]

    def embeddings(images, encode):
        return torch.cat([encode(images[i:i + 8]) for i in range(0, len(images), 8)])

    with torch.inference_mode():
        dino_id = "facebook/dinov2-base"
        dino_revision = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
        dino_processor = AutoImageProcessor.from_pretrained(dino_id, revision=dino_revision)
        dino = AutoModel.from_pretrained(dino_id, revision=dino_revision).to(device).eval()

        def dino_features(images):
            batch = dino_processor(images=list(images), return_tensors="pt").to(device)
            return normalize(dino(**batch).last_hidden_state[:, 0])

        ref = embeddings(source[endpoint], dino_features)
        actual = embeddings(frames[endpoint], dino_features)
        endpoint_similarities = (ref * actual).sum(dim=-1).cpu().numpy()
        end_similarity = float(endpoint_similarities.min())
        bg_error = (frames[background].astype(np.float32) - plate[background]) / 255
        background_mse = float(np.mean(bg_error ** 2))
        end = end_similarity > ENDPOINT_COSINE_FLOOR and background_mse < BACKGROUND_MSE_LIMIT

        clip_id = "openai/clip-vit-base-patch32"
        clip_revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
        clip_processor = CLIPProcessor.from_pretrained(clip_id, revision=clip_revision)
        clip = CLIPModel.from_pretrained(clip_id, revision=clip_revision).to(device).eval()

        def feature_tensor(output):
            return output if isinstance(output, torch.Tensor) else output.pooler_output

        text = clip_processor(
            text=[f"a photo of a {animal}", "a photo of a human"], padding=True, return_tensors="pt",
        ).to(device)
        text_features = normalize(feature_tensor(clip.get_text_features(**text)))

        def clip_features(images):
            batch = clip_processor(images=list(images), return_tensors="pt").to(device)
            return normalize(feature_tensor(clip.get_image_features(**batch)))

        similarities = embeddings(frames, clip_features) @ text_features.T
        margin = (similarities[:, 0] - similarities[:, 1]).cpu().numpy()
        mid_margin = float(margin[MID_LOCK[0]:MID_LOCK[1] + 1].mean())

        lpips_model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        small = np.stack([cv2.resize(f, (256, 148), interpolation=cv2.INTER_AREA) for f in frames])
        pixels = torch.from_numpy(small).permute(0, 3, 1, 2).to(device, torch.float32) / 127.5 - 1
        jumps = torch.cat([
            lpips_model(pixels[i:i + 8], pixels[i + 1:i + 9]).flatten()
            for i in range(0, FRAMES - 1, 8)
        ]).cpu().numpy()
        transition_indices = np.concatenate([np.arange(a, b + 2) for a, b in TRANSITIONS])
        max_jump_f = int(transition_indices[np.argmax(jumps[transition_indices - 1])])

    def directed_rho(a, b, direction):
        region = margin[a:b + 1]
        if np.ptp(region) < 1e-8:
            return 0.0
        return direction * float(spearmanr(np.arange(len(region)), region).statistic)

    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in small]
    y, x = np.mgrid[:small.shape[1], :small.shape[2]].astype(np.float32)
    motion = []
    consistency = []
    for t in transition_indices:
        forward = cv2.calcOpticalFlowFarneback(gray[t - 1], gray[t], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        backward = cv2.calcOpticalFlowFarneback(gray[t], gray[t - 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        warped = cv2.remap(backward, x + forward[..., 0], y + forward[..., 1], cv2.INTER_LINEAR)
        motion.append(np.quantile(np.linalg.norm(forward, axis=-1), 0.9))
        consistency.append(np.quantile(np.linalg.norm(forward + warped, axis=-1), 0.9))

    correlations = [directed_rho(*TRANSITIONS[0], 1), directed_rho(*TRANSITIONS[1], -1)]
    ramp = (1 + np.mean(correlations)) / 2
    mean_motion = float(np.mean(motion))
    mean_inconsistency = float(np.mean(consistency))
    mean_jump = float(np.mean(jumps[transition_indices - 1]))
    max_jump = float(jumps[max_jump_f - 1])
    stability = (
        min(1.0, mean_motion / MOTION_FLOOR)
        * np.exp(-mean_inconsistency - 3 * mean_jump)
    )
    semantic = (1 + np.tanh(10 * mid_margin)) / 2
    if diagnostics is not None:
        diagnostics.update(
            background_mse=background_mse,
            endpoint_cosine_min=end_similarity,
            endpoint_cosines=dict(zip(endpoint, endpoint_similarities.tolist())),
            midpoint_margin=mid_margin,
            semantic_margins=margin.tolist(),
            max_jump_f=max_jump_f,
            max_lpips_jump=max_jump,
            adjacent_lpips=dict(zip(transition_indices.tolist(), jumps[transition_indices - 1].tolist())),
            mean_lpips_jump=mean_jump,
            mean_motion=mean_motion,
            mean_flow_inconsistency=mean_inconsistency,
            directed_rho=correlations,
            ranker_terms={"ramp": float(ramp), "stability": float(stability), "semantic": float(semantic)},
            thresholds={
                "background_mse_limit": BACKGROUND_MSE_LIMIT,
                "endpoint_cosine_floor": ENDPOINT_COSINE_FLOOR,
                "midpoint_margin_floor": MIDPOINT_MARGIN_FLOOR,
                "lpips_jump_limit": LPIPS_JUMP_LIMIT,
                "motion_floor": MOTION_FLOOR,
            },
        )
    return {
        "gates": {
            "fmt": 1,
            "end": int(end),
            "mid": int(mid_margin > MIDPOINT_MARGIN_FLOOR),
            "cut": int(max_jump < LPIPS_JUMP_LIMIT),
        },
        "max_jump_f": max_jump_f,
        "s_quant": round(float(0.4 * ramp + 0.3 * stability + 0.3 * semantic), 6),
    }

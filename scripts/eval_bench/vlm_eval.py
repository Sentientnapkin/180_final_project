"""Local Qwen2.5-VL-7B swap-consistent pairwise comparison (no paid API).

Every pair is asked twice, (A,B) and (B,A). Buckets (never drop inconsistent results):
  consistent_A  : A preferred in both orders     consistent_B : B preferred in both orders
  tie           : both orders say tie            inconsistent : anything else (position bias / disagreement)
VLM labels are stored separately from human labels; agreement (kappa / Spearman) is computed in
analyze_human_ratings.py once human labels exist.
"""
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .common import crop

BUCKETS = ("consistent_A", "consistent_B", "inconsistent", "tie")
JUDGE = ("You are a strict video-effects judge. Each image is a contact sheet (left-to-right, top-to-bottom, in time) "
         "of a clip where a {subject} should progressively transform into a {animal} as ONE continuous body and "
         "follow the requested timing. Penalise: no transformation, hard cuts, cross-dissolves / ghosting, a person "
         "riding or standing beside the animal, head-only costume changes, background repainting, frozen motion. "
         "Reply with JSON only: {{\"choice\": \"A\"|\"B\"|\"tie\", \"reason\": \"...\"}}.")


def bucket(first, second):
    """first: verdict when the pair is shown (A,B) in {A,B,tie}; second: verdict for the swapped order (B,A),
    expressed in the swapped labels (so 'A' there means the original B)."""
    unswap = {"A": "B", "B": "A", "tie": "tie"}.get(second, "tie")
    if first == "tie" and unswap == "tie":
        return "tie"
    if first == unswap == "A":
        return "consistent_A"
    if first == unswap == "B":
        return "consistent_B"
    return "inconsistent"


def bucket_counts(buckets):
    return {b: sum(x == b for x in buckets) for b in BUCKETS}


def contact_sheet(frames, boxes, n=12, cols=4, tile=224):
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    tiles = [cv2.resize(crop(frames[i], boxes[i]), (tile, tile), interpolation=cv2.INTER_AREA) for i in idx]
    rows = [np.concatenate(tiles[r * cols:(r + 1) * cols], 1) for r in range(n // cols)]
    return np.concatenate(rows, 0)


class Judge:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from morph_policy_local import MODEL, REVISION  # noqa: E402
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": torch.device(device)}).eval()

    def ask(self, sheet_a, sheet_b, subject, animal):
        from morph_policy_local import JPEG_PREFIX, messages_for, parse_decision
        imgs = []
        for s in (sheet_a, sheet_b):
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(s, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            imgs.append(JPEG_PREFIX + base64.b64encode(buf.tobytes()).decode("ascii"))
        req = {"system": JUDGE.format(subject=subject, animal=animal) + " The first image is A, the second is B.",
               "images": imgs, "task": "Which clip, A or B, is the better single-body gradual transformation?"}
        inputs = self.proc.apply_chat_template(messages_for(req), tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=False, max_new_tokens=128)
        text = self.proc.batch_decode(out[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0]
        try:
            c = str(parse_decision(text).get("choice", "tie")).strip()
        except Exception:  # noqa: BLE001 - unparsed reply counts as tie, raw text kept
            c = "tie"
        c = {"a": "A", "b": "B"}.get(c.lower(), "tie")
        return c, text

    def compare(self, sa, sb, subject, animal):
        v1, t1 = self.ask(sa, sb, subject, animal)
        v2, t2 = self.ask(sb, sa, subject, animal)
        return {"first": v1, "second_swapped": v2, "bucket": bucket(v1, v2), "raw": [t1[:300], t2[:300]]}


def dump(path, rows):
    Path(path).write_text(json.dumps(rows, indent=1))

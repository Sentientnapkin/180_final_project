#!/usr/bin/env python3
"""Swap-consistent blinded pairwise ranking of morph clips with the local Qwen2.5-VL policy model.

Each clip becomes a chronological contact sheet (16 frames, cropped to the union corridor box of the
regions file, fixed crop). For every unordered pair the judge sees the two sheets as "A" and "B" with no
labels, once in each order. A win counts only if the same clip is chosen in both orders; anything else
(including ties) is a split. Clips are ranked by consistent wins (then by fewer consistent losses).
The model is loaded once (scripts/morph_policy_local.py: MODEL, REVISION, messages_for, parse_decision).

  pairwise_vlm_rank.py --regions R.npz --out DIR label=clip.mp4 ...   [--prompt-subject "..."]
Writes DIR/sheets/<label>.jpg, DIR/votes.jsonl (every call), DIR/ranking.json and prints a Markdown table.
Run under scripts/env_gpu.sh (HF_HOME = archive hf cache, which holds Qwen/Qwen2.5-VL-7B-Instruct).
"""
import argparse
import base64
import itertools
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from morph_policy_local import JPEG_PREFIX, MODEL, REVISION, messages_for, parse_decision  # noqa: E402

JUDGE = (
    "You compare two contact sheets, A and B. Each is a chronological 4x4 grid (read each row left to right, "
    "rows top to bottom) of the same camera shot, cropped around the subject: {subject}. The intended effect is "
    "that ONE runner gradually transforms into ONE lion and then gradually transforms back into the same runner. "
    "Prefer the sheet with: exactly one body in every tile (no rider, no second person or animal, no detached "
    "limbs, blobs, smears or ghosts); a gradual, progressive anatomical transformation spread over many tiles "
    "rather than a sudden swap or cross-fade; a convincing photorealistic lion in the middle with no shoes or "
    "clothing on the animal; and a clean, equally gradual return to the runner. Judge only what is visible. "
    "First list the visible defects of sheet A, then those of sheet B, then decide. Reply with one JSON object "
    'only, with the keys "A_defects", "B_defects" (short strings) and "choice" (exactly "A", "B" or "tie").'
)
LAYOUT_NOTE = {"two": "Sheet A is the first image and sheet B the second image.",
               "stacked": "Both sheets are in one image: sheet A is the upper half (labelled A) and sheet B the "
                          "lower half (labelled B)."}


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return np.stack(frames)


def sheet(frames, box, n=16, cols=4, tile_w=224, span=None):
    x0, y0, x1, y1 = box
    a, b = span if span else (0, len(frames) - 1)
    ids = np.rint(np.linspace(a, b, n)).astype(int)
    tile_h = int(round(tile_w * (y1 - y0) / (x1 - x0)))
    rows = []
    for r in range(n // cols):
        rows.append(np.concatenate([cv2.resize(frames[i, y0:y1, x0:x1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                                    for i in ids[r * cols:(r + 1) * cols]], 1))
    return np.concatenate(rows, 0)


def labelled(img, text):
    bar = np.full((34, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return np.concatenate([bar, img], 0)


def jpeg_url(img):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return JPEG_PREFIX + base64.b64encode(buf.tobytes()).decode("ascii")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regions", required=True, help="regions.npz with r2/wide (+corridor) for the crop box")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subject", default="a runner on a road or beach")
    ap.add_argument("--seed", type=int, default=0, help="shuffles pair order / first position")
    ap.add_argument("--layout", choices=("two", "stacked"), default="stacked",
                    help="two images (A, B) or one image with A above B, each labelled")
    ap.add_argument("--frames", help="frame span a:b for the 16-tile sheet (default: whole clip), e.g. 30:45 "
                    "for a dense view of the return leg")
    ap.add_argument("--max-pairs", type=int, default=0, help="debug: stop after N pairs")
    ap.add_argument("clips", nargs="+", help="label=clip.mp4")
    args = ap.parse_args()
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    with np.load(args.regions, allow_pickle=False) as r:
        m = r["corridor"] if "corridor" in r.files else (r["r2"] | r["wide"])
    ys, xs = np.where(m.any(0))
    h, w = m.shape[1:]
    box = (max(0, xs.min() - 16), max(0, ys.min() - 16), min(w, xs.max() + 17), min(h, ys.max() + 17))
    (args.out / "sheets").mkdir(parents=True, exist_ok=True)
    labels, images, raw = [], {}, {}
    for spec in args.clips:
        label, _, path = spec.partition("=")
        img = sheet(read_frames(path), box, span=[int(x) for x in args.frames.split(":")] if args.frames else None)
        p = args.out / "sheets" / f"{label}.jpg"
        cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        images[label] = JPEG_PREFIX + base64.b64encode(p.read_bytes()).decode("ascii")
        raw[label] = img
        labels.append(label)

    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": torch.device("cuda", 0)}).eval()

    def ask(a, b):
        if args.layout == "two":
            imgs = [images[a], images[b]]
        else:
            imgs = [jpeg_url(np.concatenate([labelled(raw[a], "A"), labelled(raw[b], "B")], 0))]
        req = {"system": JUDGE.format(subject=args.subject) + " " + LAYOUT_NOTE[args.layout], "images": imgs,
               "task": "Which sheet, A or B, shows the better single-body progressive runner-lion-runner morph?"}
        inputs = processor.apply_chat_template(messages_for(req), tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=256)
        text = processor.batch_decode(out[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0]
        try:
            d = parse_decision(text)
        except Exception:  # noqa: BLE001 - malformed reply counts as a tie
            d = {"choice": "tie", "reason": f"unparsed: {text[:120]}"}
        c = str(d.get("choice", "tie")).strip().upper()
        return {"A": a, "B": b}.get(c, "tie"), {k: d.get(k) for k in ("A_defects", "B_defects")}

    rng = random.Random(args.seed)
    pairs = list(itertools.combinations(labels, 2))
    rng.shuffle(pairs)
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    wins = {x: 0 for x in labels}
    losses = {x: 0 for x in labels}
    first_pos = 0
    with open(args.out / "votes.jsonl", "w") as log:
        for x, y in pairs:
            if rng.random() < 0.5:
                x, y = y, x
            v1, r1 = ask(x, y)
            v2, r2 = ask(y, x)
            first_pos += (v1 == x) + (v2 == y)
            winner = v1 if v1 == v2 and v1 != "tie" else None
            if winner:
                wins[winner] += 1
                losses[y if winner == x else x] += 1
            log.write(json.dumps({"pair": [x, y], "order1": {"A": x, "B": y, "vote": v1, "reason": r1},
                                  "order2": {"A": y, "B": x, "vote": v2, "reason": r2},
                                  "consistent_winner": winner}) + "\n")
            log.flush()
    ranking = sorted(labels, key=lambda k: (-wins[k], losses[k], k))
    calls = 2 * len(pairs)
    result = {"model": f"{MODEL}@{REVISION}", "layout": args.layout, "frames": args.frames or "all", "pairs": len(pairs), "calls": calls,
              "first_position_vote_rate": round(first_pos / max(calls, 1), 3),
              "ranking": [{"label": k, "consistent_wins": wins[k], "consistent_losses": losses[k],
                           "splits": sum(k in pr for pr in pairs) - wins[k] - losses[k]} for k in ranking]}
    (args.out / "ranking.json").write_text(json.dumps(result, indent=2) + "\n")
    print("| rank | run | consistent wins | consistent losses | split/tie |\n|---|---|---|---|---|")
    for i, e in enumerate(result["ranking"], 1):
        print(f"| {i} | {e['label']} | {e['consistent_wins']} | {e['consistent_losses']} | {e['splits']} |")
    print(f"\nfirst-position vote rate {result['first_position_vote_rate']} over {calls} calls")


if __name__ == "__main__":
    main()

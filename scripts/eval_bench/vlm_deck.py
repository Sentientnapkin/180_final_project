"""Local Qwen2.5-VL judge on the credibility-run human deck (no paid API) -> vlm_deck.json.

Part B: every deck pair is judged in both orders with vlm_eval.Judge.compare (swap-consistent buckets), in the
{"pairs": [{A, B, bucket, ...}]} format analyze_human_ratings.py reads via --vlm.
Part A: every rubric clip gets one single-clip verdict (pass / fail), stored under "clips" so
analyze_human_ratings.py can report kappa(human majority pass, VLM pass).

Contact sheets use the same fixed source-only R1 crops as Exp 1, built from each item's task; clips are resized to
the task resolution first (720p finals -> 480p task grid).

Run with:  source scripts/env_gpu.sh <gpu>; cd scripts; $RT -m eval_bench.vlm_deck --deck <step4_human_deck>
"""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from .common import MORPH_RUNS, read_clip

FB = MORPH_RUNS / "football/renders"
BEACH = MORPH_RUNS / "inputs_mirror/repo/data/study/replacement-beach-panther/task.npz"
# (src, task) -> (task npz, animal, subject)
TASK_OF = {
    ("exp1", "beach49"): (BEACH, "lion", "running person"),
    ("exp1", "uw"): (FB / "uw_hl1_81w/assets/task.npz", "husky", "football player"),
    ("step2", "beach"): (BEACH, "lion", "running person"),
    ("step2", "cal"): (FB / "cal_hl1_81w/assets/task.npz", "golden bear", "football player"),
    ("step2", "tex"): (FB / "tex_hl1_81w/assets/task.npz", "longhorn", "football player"),
    ("football_final", "uw"): (FB / "uwh_hl1_81w/assets/task.npz", "husky", "football player"),
    ("football_final", "tex"): (FB / "tex_hl1_81w/assets/task.npz", "longhorn", "football player"),
    ("football_final", "psu"): (FB / "psu_hl1_81w/assets/task.npz", "mountain lion", "football player"),
    ("football_final", "cal"): (FB / "cal_hl1_81w/assets/task.npz", "golden bear", "football player"),
}
SINGLE = ("You are a strict video-effects judge. The image is a contact sheet (left-to-right, top-to-bottom, in time) "
          "of a clip where a {subject} and a {animal} should transform into each other as ONE continuous body, "
          "gradually rather than as a cut. Fail it for: no transformation, hard cuts, cross-dissolves / ghosting, "
          "two bodies at once (a person riding or standing beside the animal), head-only costume changes, "
          "background repainting, frozen motion. Reply with JSON only: {{\"pass\": true|false, \"reason\": \"...\"}}.")


def ask_single(judge, sheet, subject, animal):
    from morph_policy_local import JPEG_PREFIX, messages_for, parse_decision
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    req = {"system": SINGLE.format(subject=subject, animal=animal),
           "images": [JPEG_PREFIX + base64.b64encode(buf.tobytes()).decode("ascii")],
           "task": "Is this a convincing single-body gradual transformation?"}
    inputs = judge.proc.apply_chat_template(messages_for(req), tokenize=True, add_generation_prompt=True,
                                            return_dict=True, return_tensors="pt").to(judge.model.device)
    with judge.torch.inference_mode():
        out = judge.model.generate(**inputs, do_sample=False, max_new_tokens=128)
    text = judge.proc.batch_decode(out[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0]
    try:
        v = parse_decision(text).get("pass")
        v = v if isinstance(v, bool) else str(v).strip().lower() == "true"
    except Exception:  # noqa: BLE001 - unparsed reply counts as fail, raw text kept
        v = None
    return v, text[:300]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deck", required=True)
    p.add_argument("--out", default=None, help="default <deck>/vlm_deck.json")
    a = p.parse_args()
    from .metrics import fg_boxes
    from .regions import build_regions, load_task
    from .vlm_eval import Judge, bucket_counts, contact_sheet
    deck_dir = Path(a.deck)
    deck = json.loads((deck_dir / "deck.json").read_text())
    key = json.loads((deck_dir / "deck_key.json").read_text())  # paths/tasks only; never written to the output
    need = {c["id"] for c in deck["clips"]} | {i for pr in deck["pairs"] for i in pr["pair"].split("|")}
    boxes, size = {}, {}
    for t in {TASK_OF[(key[i]["src"], key[i]["task"])][0] for i in need}:
        src, person, plate, _ = load_task(t)
        boxes[t] = fg_boxes(build_regions(src, person, plate)[0], "r1")
        size[t] = (src.shape[2], src.shape[1])
    sheets, meta = {}, {}
    for i in sorted(need):
        task, animal, subject = TASK_OF[(key[i]["src"], key[i]["task"])]
        fr, _ = read_clip(key[i]["path"], size=size[task])
        n = len(boxes[task])
        idx = np.round(np.linspace(0, len(fr) - 1, n)).astype(int)
        sheets[i] = contact_sheet(fr[idx], boxes[task])
        meta[i] = (animal, subject)
    judge = Judge()
    rows = []
    for pr in sorted({x["pair"] for x in deck["pairs"]}):
        ia, ib = pr.split("|")
        animal, subject = meta[ia]
        res = judge.compare(sheets[ia], sheets[ib], subject, animal)
        rows.append({"A": ia, "B": ib, "rater_pair": True, **res})
        print(ia, "vs", ib, res["bucket"], flush=True)
    clips = {}
    for c in deck["clips"]:
        animal, subject = meta[c["id"]]
        v, raw = ask_single(judge, sheets[c["id"]], subject, animal)
        clips[c["id"]] = {"pass": v, "raw": raw}
        print(c["id"], "pass", v, flush=True)
    out = Path(a.out) if a.out else deck_dir / "vlm_deck.json"
    out.write_text(json.dumps({"pairs": rows, "counts": bucket_counts([x["bucket"] for x in rows]), "clips": clips,
                               "note": "Qwen2.5-VL-7B local; VLM labels kept separate from human labels; "
                                       "pairs judged in both orders (swap-consistent buckets)"}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()

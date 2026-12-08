#!/usr/bin/env python3
"""Purely generative 2-4-2 morph with Gemini.

  1. A Gemini VLM watches both clips and returns structured descriptions + morph timing.
  2. Sharp reference frames are pulled from the animal clip (and the human clip).
  3. A timecoded prompt is written: human -> morph -> animal -> morph back -> human.
  4. Gemini Omni Flash generates the video, either by editing the human clip
     (--strategy edit, default) or from reference images alone (--strategy reference).

Examples
--------
# plan only (cheap: analysis calls, no video generation); inspect prompt.txt first
python scripts/generative_morph.py run --human data/me_running.mp4 --animal data/wolf.mp4 \
    --out outputs/gen1 --dry-run

# generate, reusing the plan from the dry run (edit prompt.txt by hand if you like)
python scripts/generative_morph.py run --human data/me_running.mp4 --animal data/wolf.mp4 \
    --out outputs/gen1 --plan outputs/gen1/plan.json --prompt-file outputs/gen1/prompt.txt

# follow-up edit of the last result, in the same Omni conversation
python scripts/generative_morph.py refine --from outputs/gen1 \
    "Make the morph back into the human more gradual and keep the shirt blue."
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.generative import gemini  # noqa: E402
from morph.generative.media import (extract_frames, pick_sharp_times, probe,  # noqa: E402
                                    side_by_side, trim_video)
from morph.generative.plan import MorphPlan, make_timeline  # noqa: E402
from morph.generative.prompts import build_edit_prompt, build_reference_prompt  # noqa: E402


def cmd_run(args):
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)  # noqa: E731

    # ---- 1. prepare clips --------------------------------------------------------------
    hinfo = probe(args.human)
    avail = hinfo.duration - args.human_start
    dur = int(min(args.duration or avail, gemini.MAX_GEN_SECONDS, avail))
    if dur < 3:
        sys.exit(f"human clip must have >= 3 s after --human-start (has {avail:.1f} s)")
    human_clip = trim_video(args.human, os.path.join(args.out, "human_clip.mp4"),
                            args.human_start, dur)
    ainfo = probe(args.animal)
    animal_clip = trim_video(args.animal, os.path.join(args.out, "animal_clip.mp4"),
                             args.animal_start, min(ainfo.duration - args.animal_start, 60))
    adur = probe(animal_clip).duration
    log(f"human clip {dur}s from {args.human_start}s; animal clip {adur:.1f}s")

    client = gemini.make_client()
    human_file = None

    # ---- 2. analysis -------------------------------------------------------------------
    if args.plan:
        with open(args.plan) as f:
            plan = MorphPlan.model_validate(json.load(f)["analysis"])
        log(f"loaded plan from {args.plan}")
    else:
        log(f"uploading clips for analysis ({args.analysis_model})")
        human_file = gemini.upload_and_wait(client, human_clip)
        animal_file = gemini.upload_and_wait(client, animal_clip)
        plan = MorphPlan(
            human=gemini.analyze_human(client, human_file, dur, args.analysis_model, args.notes_human),
            animal=gemini.analyze_animal(client, animal_file, adur, args.analysis_model, args.notes_animal))
        log(f"human: {plan.human.action} | animal: {plan.animal.species}")

    tl = make_timeline(dur, plan.human, dict(morph_in=args.morph_in, full_animal=args.full_animal,
                                             morph_out=args.morph_out, full_human=args.full_human))
    log(f"timeline: {tl.as_dict()}")

    # ---- 3. reference frames -----------------------------------------------------------
    refs_dir = os.path.join(args.out, "refs")
    n = min(args.n_refs, gemini.MAX_REF_IMAGES_PER_SUBJECT)
    a_times = pick_sharp_times(animal_clip, n, plan.animal.reference_times_s)
    animal_refs = extract_frames(animal_clip, a_times, refs_dir, "animal")
    human_refs = []
    if args.strategy == "reference":
        h_times = pick_sharp_times(human_clip, n, plan.human.reference_times_s)
        human_refs = extract_frames(human_clip, h_times, refs_dir, "human")

    # ---- 4. prompt ---------------------------------------------------------------------
    if args.prompt_file:
        with open(args.prompt_file) as f:
            prompt = f.read().strip()
    else:
        build = build_edit_prompt if args.strategy == "edit" else build_reference_prompt
        prompt = build(plan.human, plan.animal, tl, extra=args.extra_prompt)
    with open(os.path.join(args.out, "prompt.txt"), "w") as f:
        f.write(prompt + "\n")
    aspect = hinfo.aspect_ratio if args.aspect == "auto" else args.aspect
    settings = dict(strategy=args.strategy, duration=dur, aspect_ratio=aspect,
                    resolution=args.resolution, model=args.model, task=args.task,
                    analysis_model=args.analysis_model, human=os.path.abspath(args.human),
                    animal=os.path.abspath(args.animal), human_start=args.human_start)
    with open(os.path.join(args.out, "plan.json"), "w") as f:
        json.dump(dict(analysis=plan.model_dump(), timeline=tl.as_dict(), settings=settings,
                       animal_refs=animal_refs, human_refs=human_refs), f, indent=2)
    print("\n----- prompt -----\n" + prompt + "\n------------------\n")
    if args.dry_run:
        log(f"dry run: wrote {args.out}/plan.json and prompt.txt (no video generated)")
        return

    # ---- 5. generate -------------------------------------------------------------------
    if args.strategy == "edit":
        if human_file is None:
            human_file = gemini.upload_and_wait(client, human_clip)
        parts = gemini.build_edit_input(human_file, animal_refs, prompt)
    else:
        parts = gemini.build_reference_input(human_refs, animal_refs, prompt)
    log(f"generating with {args.model} ({args.strategy}, {dur}s, {aspect}, {args.resolution})")
    inter = gemini.generate_video(client, parts, dur, aspect, args.resolution, args.task,
                                  model=args.model)
    out_mp4 = gemini.save_output_video(client, inter, os.path.join(args.out, "morph.mp4"))
    log(f"saved {out_mp4}")
    side_by_side(human_clip, out_mp4, os.path.join(args.out, "compare.mp4"))
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(dict(interactions=[dict(id=inter.id, video=out_mp4, instruction=None)],
                       settings=settings), f, indent=2)
    log(f"done: {out_mp4} (compare.mp4 = input | output)")


def cmd_refine(args):
    path = os.path.join(args.src, "result.json")
    with open(path) as f:
        result = json.load(f)
    s, last = result["settings"], result["interactions"][-1]
    client = gemini.make_client()
    print(f"refining interaction {last['id']}: {args.instruction!r}")
    inter = gemini.generate_video(client, args.instruction, s["duration"], s["aspect_ratio"],
                                  s["resolution"], previous_interaction_id=last["id"],
                                  model=s["model"])
    k = len(result["interactions"])
    out_mp4 = gemini.save_output_video(client, inter, os.path.join(args.src, f"morph_refine{k}.mp4"))
    result["interactions"].append(dict(id=inter.id, video=out_mp4, instruction=args.instruction))
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved {out_mp4}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="analyze both clips, build the prompt, generate")
    r.add_argument("--human", required=True, help="video of a person doing the action")
    r.add_argument("--animal", required=True, help="video of the animal doing the action")
    r.add_argument("--out", required=True)
    r.add_argument("--strategy", choices=["edit", "reference"], default="edit",
                   help="edit = transform the uploaded human clip (keeps its motion/scene); "
                        "reference = generate a new shot from reference images")
    r.add_argument("--human-start", type=float, default=0.0, help="start of the human window (s)")
    r.add_argument("--duration", type=int, default=None, help="output length, 3-15 s")
    r.add_argument("--animal-start", type=float, default=0.0)
    r.add_argument("--resolution", choices=["360p", "720p", "1080p", "4k"], default="720p")
    r.add_argument("--aspect", choices=["auto", "16:9", "9:16"], default="auto")
    r.add_argument("--n-refs", type=int, default=3, help="reference frames per subject (<= 3)")
    r.add_argument("--analysis-model", default=gemini.ANALYSIS_MODEL)
    r.add_argument("--model", default=gemini.GENERATION_MODEL)
    r.add_argument("--task", choices=["edit", "reference_to_video", "image_to_video"], default=None,
                   help="force Omni's task mode (the docs recommend leaving this unset)")
    for k in ("morph-in", "full-animal", "morph-out", "full-human"):
        r.add_argument(f"--{k}", type=float, default=None, help=f"override timeline {k} (s)")
    r.add_argument("--notes-human", default="", help="hints for the human analysis")
    r.add_argument("--notes-animal", default="", help="hints for the animal analysis")
    r.add_argument("--extra-prompt", default="", help="appended to the generated prompt")
    r.add_argument("--plan", help="reuse plan.json from an earlier run (skips analysis)")
    r.add_argument("--prompt-file", help="use this prompt verbatim instead of building one")
    r.add_argument("--dry-run", action="store_true", help="analyze + write prompt, don't generate")
    r.set_defaults(fn=cmd_run)

    f = sub.add_parser("refine", help="follow-up edit of the latest generated video")
    f.add_argument("--from", dest="src", required=True, help="output dir of a previous run")
    f.add_argument("instruction")
    f.set_defaults(fn=cmd_refine)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

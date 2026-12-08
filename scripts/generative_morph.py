#!/usr/bin/env python3
"""Purely generative 2-4-2 morph with Gemini.

  1. A Gemini VLM watches both clips and returns structured descriptions + morph timing.
  2. Sharp reference frames are pulled from the animal clip (and the human clip).
  3. A timecoded prompt is written: human -> morph -> animal -> morph back -> human.
  4. A Gemini model writes an anatomical morph plan (joint correspondences, 25/50/75 % stages,
     how the stride hands off to the animal's gait).
  5. Gemini Omni Flash generates the video:
     --strategy keyframes (default): an image model turns real frames of the human clip into
         50 % hybrid and full-animal keyframes; each transition is generated as its own
         first-frame -> last-frame interpolation; real footage is kept before/after.
     --strategy edit: one pass editing the whole human clip (cheaper, less control).
     --strategy reference: one pass from reference images only.

Examples
--------
# plan only (cheap: analysis calls, no video generation); inspect prompt.txt first
python scripts/generative_morph.py run --human data/me_running.mp4 --animal data/wolf.mp4 \
    --out outputs/gen1 --dry-run

# keyframes strategy: make + review the hybrid keyframes, then generate the video from them
python scripts/generative_morph.py run --human data/me_running.mp4 --animal data/wolf.mp4 \
    --out outputs/kf --stop-after keyframes          # look at outputs/kf/keyframes/sheet.jpg
python scripts/generative_morph.py run --human data/me_running.mp4 --animal data/wolf.mp4 \
    --out outputs/kf --plan outputs/kf/plan.json --reuse-keyframes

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
from morph.generative import keyframes as kf  # noqa: E402
from morph.generative.anatomy import ANATOMY_VERSION, MorphAnatomy, plan_anatomy  # noqa: E402
from morph.generative.metrics import (Metrics, join_quality, keyframe_step_mad,  # noqa: E402
                                      segment_quality, usage_dict, video_stats)
from morph.generative.media import (extract_frames, max_timecode, pick_sharp_times,  # noqa: E402
                                    probe, side_by_side, trim_video)
from morph.generative.plan import MorphPlan, make_timeline  # noqa: E402
from morph.generative.prompts import build_edit_prompt, build_reference_prompt  # noqa: E402


def cmd_run(args):
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)  # noqa: E731
    M = Metrics(args.out, "run", {k: v for k, v in vars(args).items() if k != "fn"})
    try:
        _run(args, log, M)
    finally:
        M.print_summary(log)
        log(f"metrics: {os.path.join(args.out, 'metrics.json')} and metrics.csv")


def _run(args, log, M: Metrics):
    # ---- 1. prepare clips --------------------------------------------------------------
    hinfo = probe(args.human)
    avail = hinfo.duration - args.human_start
    # keyframes mode never uploads the human clip to Omni, so it isn't bound by the 15 s limit
    cap = 60 if args.strategy == "keyframes" else gemini.MAX_GEN_SECONDS
    dur = int(min(args.duration or avail, cap, avail))
    if dur < 3:
        sys.exit(f"human clip must have >= 3 s after --human-start (has {avail:.1f} s)")
    aspect = hinfo.aspect_ratio if args.aspect == "auto" else args.aspect
    with M.step("prepare_human", source=f"{hinfo.width}x{hinfo.height}",
                source_seconds=round(hinfo.duration, 3)) as rec:
        human_clip = trim_video(args.human, os.path.join(args.out, "human_clip.mp4"),
                                args.human_start, dur,
                                crop_aspect=None if args.fit == "none" else aspect)
        hc = probe(human_clip)
        rec.update(output=f"{hc.width}x{hc.height}", seconds_out=round(hc.duration, 3))
    if args.fit == "none" and abs(hc.width / hc.height - (16 / 9 if aspect == "16:9" else 9 / 16)) > 0.02:
        log(f"warning: clip is {hc.width}x{hc.height}, generators output {aspect}; framing will not match")
    ainfo = probe(args.animal)
    with M.step("prepare_animal", source=f"{ainfo.width}x{ainfo.height}",
                source_seconds=round(ainfo.duration, 3)) as rec:
        animal_clip = trim_video(args.animal, os.path.join(args.out, "animal_clip.mp4"),
                                 args.animal_start, min(ainfo.duration - args.animal_start, 60))
        adur = probe(animal_clip).duration
        rec["seconds_out"] = round(adur, 3)
    log(f"human clip {dur}s from {args.human_start}s; animal clip {adur:.1f}s")

    client = gemini.make_client()
    human_file = None

    # ---- 2. analysis -------------------------------------------------------------------
    anat = None
    if args.plan:
        with open(args.plan) as f:
            saved = json.load(f)
        plan = MorphPlan.model_validate(saved["analysis"])
        if saved.get("anatomy"):
            if saved.get("anatomy_version", 1) < ANATOMY_VERSION:
                log("saved anatomy plan predates the current anatomy rules (e.g. clothing): re-planning")
            else:
                anat = MorphAnatomy.model_validate(saved["anatomy"])
        log(f"loaded plan from {args.plan}")
        M.skipped("analysis", "human+animal", reason="loaded_plan", plan=args.plan)
    else:
        log(f"uploading clips for analysis ({args.analysis_model})")
        with M.step("upload", "human_clip") as rec:
            human_file = gemini.upload_and_wait(client, human_clip, rec=rec)
        with M.step("upload", "animal_clip") as rec:
            animal_file = gemini.upload_and_wait(client, animal_clip, rec=rec)
        with M.step("analysis", "human") as rec:
            human = gemini.analyze_human(client, human_file, dur, args.analysis_model,
                                         args.notes_human, rec=rec)
        with M.step("analysis", "animal") as rec:
            animal = gemini.analyze_animal(client, animal_file, adur, args.analysis_model,
                                           args.notes_animal, human_action=human.action, rec=rec)
        plan = MorphPlan(human=human, animal=animal)
        log(f"human: {plan.human.action} (facing {plan.human.facing}) | "
            f"animal: {plan.animal.species} (facing {plan.animal.facing})")
    if args.plan and abs(plan_duration(args.plan) - dur) > 0.5:
        sys.exit(f"{args.plan} was made for a {plan_duration(args.plan)}s clip but the human clip is "
                 f"now {dur}s (did the video or --duration change?). Re-run with --dry-run.")

    stages = [int(x) for x in args.stages.split(",") if x.strip()] if args.stages else []
    want = stages if args.strategy == "keyframes" and stages else [25, 50, 75]
    if anat is not None and not anat.covers(want):
        log(f"saved anatomy plan has stages {[st.percent for st in anat.stages]}, need {want}: re-planning")
        anat = None
    if anat is None and not args.no_anatomy:
        log("planning morph anatomy")
        with M.step("anatomy", ",".join(map(str, want))) as rec:
            anat = plan_anatomy(client, plan.human, plan.animal, args.analysis_model, want, rec=rec)
        for st in anat.stages:
            log(f"  {st.percent}%: {st.description}")
    elif anat is not None:
        M.skipped("anatomy", ",".join(map(str, want)), reason="loaded_plan")

    tl = make_timeline(dur, plan.human, dict(morph_in=args.morph_in, full_animal=args.full_animal,
                                             morph_out=args.morph_out, full_human=args.full_human),
                       min_transition=args.min_transition)
    log(f"timeline: {tl.as_dict()}")
    M.run["timeline"] = tl.as_dict()

    # ---- 3. reference frames -----------------------------------------------------------
    refs_dir = os.path.join(args.out, "refs")
    n = min(args.n_refs, gemini.MAX_REF_IMAGES_PER_SUBJECT)
    with M.step("reference_frames") as rec:
        if args.animal_times:
            a_times = [float(x) for x in args.animal_times.split(",")][:n]
            log(f"using animal reference times {a_times}")
        else:
            a_times = pick_sharp_times(animal_clip, n, plan.animal.reference_times_s)
        if args.mirror_animal == "auto":
            known = {plan.human.facing, plan.animal.facing} <= {"left", "right"}
            mirror = known and plan.human.facing != plan.animal.facing
        else:
            mirror = args.mirror_animal == "yes"
        if mirror:
            log(f"mirroring animal reference frames (animal faces {plan.animal.facing}, "
                f"person faces {plan.human.facing})")
        if os.path.isdir(refs_dir):
            for old in os.listdir(refs_dir):
                os.remove(os.path.join(refs_dir, old))
        animal_refs = extract_frames(animal_clip, a_times, refs_dir, "animal", mirror=mirror)
        human_refs = []
        if args.strategy == "reference":
            h_times = pick_sharp_times(human_clip, n, plan.human.reference_times_s)
            human_refs = extract_frames(human_clip, h_times, refs_dir, "human")
        rec.update(animal_times=a_times, mirrored=mirror, count=len(animal_refs) + len(human_refs))

    # ---- 4. prompt ---------------------------------------------------------------------
    keys, segs = [], []
    if args.strategy == "keyframes":
        if anat is None:
            sys.exit("--strategy keyframes needs the anatomy plan (drop --no-anatomy)")
        keys = kf.schedule(tl, stages)
        segs = kf.plan_segments(keys, plan.human, plan.animal, anat, args.segment_seconds)
        prompt = "\n\n".join(f"### {sg.start} -> {sg.end} ({sg.seconds}s)\n{sg.prompt}" for sg in segs)
    elif args.prompt_file:
        with open(args.prompt_file) as f:
            prompt = f.read().strip()
        end = max_timecode(prompt)
        if end is not None and abs(end - dur) > 0.5:
            sys.exit(f"{args.prompt_file} has timecodes up to {end:g}s but the clip is {dur}s; "
                     "fix the timecodes or re-run with --dry-run.")
    else:
        build = build_edit_prompt if args.strategy == "edit" else build_reference_prompt
        prompt = build(plan.human, plan.animal, tl, extra=args.extra_prompt, anat=anat)
    with open(os.path.join(args.out, "prompt.txt"), "w") as f:
        f.write(prompt + "\n")
    settings = dict(strategy=args.strategy, duration=dur, aspect_ratio=aspect,
                    resolution=args.resolution, model=args.model, task=args.task,
                    analysis_model=args.analysis_model, image_model=args.image_model,
                    human=os.path.abspath(args.human), animal=os.path.abspath(args.animal),
                    human_start=args.human_start, stages=stages)
    M.run["settings"] = settings
    with open(os.path.join(args.out, "plan.json"), "w") as f:
        json.dump(dict(analysis=plan.model_dump(), anatomy=anat.model_dump() if anat else None,
                       anatomy_version=ANATOMY_VERSION, timeline=tl.as_dict(), settings=settings,
                       animal_refs=animal_refs, human_refs=human_refs,
                       keyframes=[vars(k) for k in keys]), f, indent=2)
    print("\n----- prompt -----\n" + prompt + "\n------------------\n")
    if args.dry_run or args.stop_after == "plan":
        log(f"dry run: wrote {args.out}/plan.json and prompt.txt (no video generated)")
        return

    # ---- 5. generate -------------------------------------------------------------------
    if args.strategy == "keyframes":
        run_keyframes(args, client, log, M, keys, segs, plan, anat, human_clip, animal_refs,
                      aspect, settings, dur)
        return
    if args.strategy == "edit":
        if human_file is None:
            with M.step("upload", "human_clip") as rec:
                human_file = gemini.upload_and_wait(client, human_clip, rec=rec)
        parts = gemini.build_edit_input(human_file, animal_refs, prompt)
    else:
        parts = gemini.build_reference_input(human_refs, animal_refs, prompt)
    log(f"generating with {args.model} ({args.strategy}, {dur}s, {aspect}, {args.resolution})")
    out_mp4 = os.path.join(args.out, "morph.mp4")
    with M.step("generate_video", args.strategy, model=args.model, requested_seconds=dur,
                resolution=args.resolution, prompt_chars=len(prompt)) as rec:
        t = time.perf_counter()
        inter = gemini.generate_video(client, parts, dur, aspect, args.resolution, args.task,
                                      model=args.model)
        rec.update(generate_s=round(time.perf_counter() - t, 3), interaction_id=inter.id,
                   usage=usage_dict(inter))
        # record the interaction before downloading, so a failed download can be retried with `fetch`
        result = dict(interactions=[_record(inter, out_mp4, None)], settings=settings)
        _write_result(args.out, result)
        log(f"generated interaction {inter.id}; downloading")
        t = time.perf_counter()
        gemini.save_output_video(client, inter, out_mp4, rec=rec)
        rec["download_s"] = round(time.perf_counter() - t, 3)
        rec.update({f"out_{k}": v for k, v in video_stats(out_mp4).items()})
    with M.step("compare_video"):
        side_by_side(human_clip, out_mp4, os.path.join(args.out, "compare.mp4"))
    log(f"done: {out_mp4} (compare.mp4 = input | output)")


def run_keyframes(args, client, log, M: Metrics, keys, segs, plan, anat, human_clip, animal_refs,
                  aspect, settings, dur):
    kdir = os.path.join(args.out, "keyframes")
    log(f"keyframes ({args.image_model}) at {[k.time for k in keys]}s")
    keys = kf.make_keyframes(client, keys, human_clip, animal_refs, plan.human, plan.animal,
                             anat, kdir, aspect, args.image_model, reuse=args.reuse_keyframes,
                             log=log, metrics=M)
    with M.step("contact_sheet"):
        sheet = kf.contact_sheet(keys, os.path.join(kdir, "sheet.jpg"))
    steps = keyframe_step_mad([k.path for k in keys])
    M.quality("keyframes", "step_mad", values=dict(zip([f"{a.name}->{b.name}" for a, b in zip(keys, keys[1:])], steps)),
              note="mean abs gray difference between neighbouring keyframes (lower = smaller steps)")
    log(f"keyframe sheet: {sheet}")
    if args.stop_after == "keyframes":
        log("stopping after keyframes; check them, replace any image by hand if needed, then "
            "re-run with --plan .../plan.json --reuse-keyframes")
        return

    total = sum(sg.seconds for sg in segs)
    log(f"generating {len(segs)} segments, {total}s of video in total")
    seg_dir = os.path.join(args.out, "segments")
    os.makedirs(seg_dir, exist_ok=True)
    by_name = {k.name: k for k in keys}
    result = dict(segments=[], settings=settings)
    for i, sg in enumerate(segs):
        dst = os.path.join(seg_dir, f"{i:02d}_{sg.start}__{sg.end}.mp4")
        if args.reuse_segments and os.path.exists(dst):
            sg.video = dst
            log(f"  reusing {os.path.basename(dst)}")
            M.skipped("segment", f"{sg.start}->{sg.end}", requested_seconds=sg.seconds)
            M.quality("segment", f"{sg.start}->{sg.end}",
                      **segment_quality(dst, by_name[sg.start].path, by_name[sg.end].path))
        else:
            log(f"  segment {i + 1}/{len(segs)}: {sg.start} -> {sg.end} ({sg.seconds}s)")
            kf.generate_segment(client, sg, by_name[sg.start], by_name[sg.end], dst, aspect,
                                args.resolution, args.model, metrics=M,
                                max_attempts=args.segment_attempts, log=log)
            last, q = M.run["steps"][-1], M.run["quality"][-1]
            log(f"    {last['seconds']:.1f}s (generate {last.get('generate_s', 0):.1f}s, "
                f"download {last.get('download_s', 0):.1f}s); pop_ratio {q.get('pop_ratio')}"
                + (f" (best of {q['attempts']}: {q['attempt_pops']})" if q.get("attempts", 1) > 1 else ""))
        result["segments"].append(sg.as_dict())
        _write_result(args.out, result)   # progress survives a crash; use --reuse-segments

    w, h = (1280, 720) if aspect == "16:9" else (720, 1280)
    boundaries: list[float] = []
    with M.step("stitch") as rec:
        out_mp4 = kf.stitch(human_clip, keys, segs, os.path.join(args.out, "morph.mp4"), (w, h),
                            clip_duration=dur, boundaries=boundaries)
        rec.update({f"out_{k}": v for k, v in video_stats(out_mp4).items()})
    M.quality("joins", "stitch", joins=join_quality(out_mp4, boundaries, 24),
              note="spike_ratio = change across the join / median nearby change (~1 = invisible)")
    log(f"done: {out_mp4}")


def _record(inter, video: str, instruction: str | None) -> dict:
    ov = getattr(inter, "output_video", None)
    return dict(id=inter.id, video=video, instruction=instruction,
                uri=getattr(ov, "uri", None))


def _write_result(out_dir: str, result: dict) -> None:
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)


def plan_duration(plan_path: str) -> float:
    with open(plan_path) as f:
        return float(json.load(f)["timeline"]["duration"])


def cmd_fetch(args):
    """Re-download a generated video by Files API name or by interaction id."""
    client = gemini.make_client()
    dst = args.dst
    if args.file:
        name = args.file if args.file.startswith("files/") else gemini.file_name_from_uri(args.file)
        data = client.files.download(file=name)
        with open(dst, "wb") as f:
            f.write(data)
    else:
        gemini.save_output_video(client, client.interactions.get(args.interaction), dst)
    print(f"saved {dst}")


def cmd_refine(args):
    path = os.path.join(args.src, "result.json")
    with open(path) as f:
        result = json.load(f)
    s, last = result["settings"], result["interactions"][-1]
    client = gemini.make_client()
    M = Metrics(args.src, "refine", dict(instruction=args.instruction, previous=last["id"]))
    print(f"refining interaction {last['id']}: {args.instruction!r}")
    k = len(result["interactions"])
    out_mp4 = os.path.join(args.src, f"morph_refine{k}.mp4")
    with M.step("refine", f"refine{k}", model=s["model"], requested_seconds=s["duration"]) as rec:
        t = time.perf_counter()
        inter = gemini.generate_video(client, args.instruction, s["duration"], s["aspect_ratio"],
                                      s["resolution"], previous_interaction_id=last["id"],
                                      model=s["model"])
        rec.update(generate_s=round(time.perf_counter() - t, 3), interaction_id=inter.id,
                   usage=usage_dict(inter))
        result["interactions"].append(_record(inter, out_mp4, args.instruction))
        _write_result(args.src, result)
        gemini.save_output_video(client, inter, out_mp4, rec=rec)
    M.print_summary()
    print(f"saved {out_mp4}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="analyze both clips, build the prompt, generate")
    r.add_argument("--human", required=True, help="video of a person doing the action")
    r.add_argument("--animal", required=True, help="video of the animal doing the action")
    r.add_argument("--out", required=True)
    r.add_argument("--strategy", choices=["keyframes", "edit", "reference"], default="keyframes",
                   help="keyframes = hybrid keyframe images + one interpolation per transition "
                        "(best anatomy); edit = one pass over the uploaded human clip; "
                        "reference = one pass from reference images only")
    r.add_argument("--stages", default=",".join(str(p) for p in kf.DEFAULT_STAGES),
                   help="hybrid keyframe percentages in each transition, e.g. 33,67 (default), "
                        "25,50,75 (slower, smoother), 50, or '' for human/animal only. Each stage "
                        "adds one >= 3 s segment per transition")
    r.add_argument("--image-model", default=kf.IMAGE_MODEL)
    r.add_argument("--segment-seconds", default="auto",
                   help="length of each generated transition segment, 3-10 or 'auto'")
    r.add_argument("--stop-after", choices=["plan", "keyframes"], default=None)
    r.add_argument("--reuse-keyframes", action="store_true",
                   help="keep existing keyframes/kN_*.png (e.g. after reviewing or hand-editing)")
    r.add_argument("--segment-attempts", type=int, default=3,
                   help="regenerate a segment that contains a jump cut, up to this many tries "
                        "in total, keeping the smoothest (1 = no retries)")
    r.add_argument("--reuse-segments", action="store_true",
                   help="keep already generated segments/*.mp4 (resume after a failure)")
    r.add_argument("--no-anatomy", action="store_true", help="skip the anatomy plan (edit/reference)")
    r.add_argument("--min-transition", type=float, default=2.5,
                   help="minimum length of each morph (s); short ones read as a cut or cross-fade")
    r.add_argument("--human-start", type=float, default=0.0, help="start of the human window (s)")
    r.add_argument("--duration", type=int, default=None, help="output length, 3-15 s")
    r.add_argument("--animal-start", type=float, default=0.0)
    r.add_argument("--resolution", choices=["360p", "720p", "1080p", "4k"], default="720p")
    r.add_argument("--aspect", choices=["auto", "16:9", "9:16"], default="auto")
    r.add_argument("--fit", choices=["crop", "none"], default="crop",
                   help="center-crop the human clip to the output aspect (16:9 / 9:16)")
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
    r.add_argument("--animal-times", help="comma-separated seconds for animal reference frames, "
                   "e.g. 7.7,11.7,21.2 (overrides the VLM's choice; relative to --animal-start)")
    r.add_argument("--mirror-animal", choices=["auto", "yes", "no"], default="auto",
                   help="mirror animal reference frames left-right (auto: when it faces the "
                        "other way from the person)")
    r.add_argument("--plan", help="reuse plan.json from an earlier run (skips analysis)")
    r.add_argument("--prompt-file", help="use this prompt verbatim instead of building one")
    r.add_argument("--dry-run", action="store_true", help="analyze + write prompt, don't generate")
    r.set_defaults(fn=cmd_run)

    f = sub.add_parser("refine", help="follow-up edit of the latest generated video")
    f.add_argument("--from", dest="src", required=True, help="output dir of a previous run")
    f.add_argument("instruction")
    f.set_defaults(fn=cmd_refine)

    g = sub.add_parser("fetch", help="re-download a generated video (after a failed download)")
    src = g.add_mutually_exclusive_group(required=True)
    src.add_argument("--interaction", help="interaction id (see result.json)")
    src.add_argument("--file", help="Files API name (files/abc123) or URI")
    g.add_argument("dst", help="output .mp4 path")
    g.set_defaults(fn=cmd_fetch)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

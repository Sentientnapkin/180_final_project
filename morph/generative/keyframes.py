"""Keyframe-anchored morph ("--strategy keyframes").

Instead of asking the video model to invent the whole transformation in one pass:

  1. Pick anchor times in the real human clip from the timeline.
  2. Make a keyframe image at each anchor (default stages 0, 33, 67, 100 % and back). The image
     model builds them as a chain: each keyframe advances the previous one a small step (so fur,
     face and proportions carry over), posed like the real frame at that moment; each
     returning hybrid copies the forward hybrid of the same percentage. You can inspect (or
     hand-replace) them before any video is generated.
  3. Generate every transition as its own short Omni interpolation (first image -> last image),
     with a prompt describing only that part of the anatomy change.
  4. Stitch: real footage [0, first anchor] + generated segments + real footage [last anchor, end].
     The first/last anchors ARE real frames, so the joins to the real footage line up.
"""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass

from . import gemini
from .anatomy import MorphAnatomy
from .plan import AnimalAnalysis, HumanAnalysis, Timeline
from .metrics import Metrics, segment_quality, usage_dict, video_stats
from .prompts import CLOTHES, STYLE, _a, _clean

IMAGE_MODEL = "gemini-nano-banana-2.1"


@dataclass
class Keyframe:
    name: str
    time: float        # time in the human clip whose frame (pose/position) this keyframe follows
    percent: int       # 0 = human, 100 = animal
    path: str = ""     # the keyframe image
    src: str = ""      # the real clip frame it was made from
    returning: bool = False   # part of the animal -> human transition

    @property
    def real(self) -> bool:
        return self.percent == 0


DEFAULT_STAGES = (33, 67)


def schedule(tl: Timeline, stages=DEFAULT_STAGES) -> list[Keyframe]:
    """Keyframes for human -> stages... -> animal, animal -> ...stages -> human.

    Anchor times are spread evenly over each transition window of the timeline, so every
    keyframe follows the real frame (stride phase, position) at a matching moment.
    """
    stages = sorted(int(p) for p in stages if 0 < int(p) < 100)
    fwd = [0, *stages, 100]
    keys = []
    for p in fwd:
        t = tl.morph_in + (tl.full_animal - tl.morph_in) * p / 100
        keys.append(Keyframe(f"k{len(keys):02d}_{'human' if p == 0 else 'animal' if p == 100 else f'in{p}'}",
                             round(t, 3), p))
    for p in reversed(fwd):
        t = tl.morph_out + (tl.full_human - tl.morph_out) * (100 - p) / 100
        keys.append(Keyframe(f"k{len(keys):02d}_{'human' if p == 0 else 'animal' if p == 100 else f'out{p}'}",
                             round(t, 3), p, returning=True))
    return keys


# --------------------------------------------------------------------------- images
def generate_image(client, prompt: str, images: list[str], dst: str, aspect_ratio: str = "16:9",
                   image_size: str = "1K", model: str = IMAGE_MODEL, rec: dict | None = None) -> str:
    inter = client.interactions.create(
        model=model, input=[gemini.text_part(prompt), *[gemini.image_part(p) for p in images]],
        response_format={"type": "image", "aspect_ratio": aspect_ratio, "image_size": image_size})
    if rec is not None:
        rec.update(model=model, usage=usage_dict(inter), interaction_id=getattr(inter, "id", None),
                   input_images=len(images), prompt_chars=len(prompt))
    out = getattr(inter, "output_image", None)
    if out is None or not getattr(out, "data", None):
        raise RuntimeError(f"no image returned for {os.path.basename(dst)} "
                           f"(status={getattr(inter, 'status', None)}, "
                           f"text={getattr(inter, 'output_text', None)!r})")
    with open(dst, "wb") as f:
        f.write(base64.b64decode(out.data))
    if rec is not None:
        rec["bytes"] = os.path.getsize(dst)
    return dst


def match_size(path: str, like: str) -> str:
    """Resize a generated image to the exact pixel size of its source frame."""
    import cv2
    im, ref = cv2.imread(path), cv2.imread(like)
    if im.shape[:2] != ref.shape[:2]:
        h, w = ref.shape[:2]
        if abs(im.shape[1] / im.shape[0] - w / h) > 0.02:
            raise RuntimeError(f"{os.path.basename(path)} came back {im.shape[1]}x{im.shape[0]}, "
                               f"not the {w}x{h} framing of its source frame")
        cv2.imwrite(path, cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA))
    return path


KEEP = ("Keep the background, horizon line, lighting direction, colour grade, camera angle and "
        "framing of image 1 exactly. Photorealistic photograph, not illustration. Exactly one "
        "creature in the frame.")

POSE = ("Image 1 is the real video frame at this moment: place the creature where the person is in "
        "image 1, touching or gripping the same things (the same ground line, or the same bar or "
        "branch), continuing the phase of the person's movement, each limb continuing from its "
        "human counterpart (arm to foreleg or arm, leg to hind leg). SCALE comes from image 1, not image 2: the camera may have zoomed or "
        "moved since image 2, so size the creature to match how large the person appears in "
        "image 1 relative to the background, allowing for any change of posture.")


def forward_step_prompt(h: HumanAnalysis, a: AnimalAnalysis, anat: MorphAnatomy, pct: int,
                        prev_pct: int) -> str:
    """Advance the previous keyframe (image 2) one step toward the animal."""
    h, a = _clean(h, a)
    prev = "the person, not yet transformed" if prev_pct == 0 else f"the person {prev_pct}% transformed into {_a(a.species)}"
    if pct == 100:
        goal = (f"Finish the transformation: show the same creature as a complete {a.species} "
                f"(coat, markings and proportions as in the remaining reference images), moving as "
                f"{_a(a.species)} does for this action: {a.gait}. No human feature remains.")
    else:
        goal = (f"Advance it one small, even step to {pct}% transformed: {anat.stage(pct)} "
                f"Anatomical correspondence: {anat.mapping_text()}. Avoid: {'; '.join(anat.avoid)}.")
        face = (f"MOST IMPORTANT: every region, the head and face included, is only about {pct}% "
                f"transformed. The face is a {pct}% blend of the person's face and the "
                f"{a.species}'s ({'still clearly the person, with only the first animal features' if pct < 50 else 'more animal than person, but the person still recognisable'}). "
                f"NOT a complete {a.species} head on a human or hybrid body. ")
        return (f"{face}Image 2 shows {prev}. {goal} Continuity with image 2 is essential: keep "
                f"everything already established there (the same fur colour, pattern and "
                f"coverage, the same face and body proportions) and only push it further; "
                f"nothing that has already changed reverts. {CLOTHES} {POSE} {KEEP}")
    return (f"Image 2 shows {prev}. {goal} Continuity with image 2 is essential: keep everything "
            f"already established there (the same fur colour, pattern and coverage, the same "
            f"face and body proportions) and only push it further; nothing that has already "
            f"changed reverts. {CLOTHES} {POSE} {KEEP}")


def return_step_prompt(h: HumanAnalysis, a: AnimalAnalysis, anat: MorphAnatomy, pct: int,
                       prev_pct: int, template: Keyframe | None) -> str:
    """Step back toward the human, matching the forward keyframe at the same percentage."""
    h, a = _clean(h, a)
    if pct == 100:
        return (f"Image 2 is the {a.species} a few seconds earlier. Show the same individual "
                f"animal (identical coat, markings and proportions), moving as "
                f"{_a(a.species)} does for this action: {a.gait}. {POSE} {KEEP}")
    return (f"Image 2 shows the creature a moment ago, {prev_pct}% {a.species}. It is now "
            f"transforming back into the person ({h.subject_appearance}). Image 3 shows exactly "
            f"what this creature looked like at {pct}% during its forward transformation: match "
            f"image 3's appearance precisely (the same face, fur coverage and proportions). Stage "
            f"description: {anat.stage(pct)} It is one coherent creature, every limb attached and "
            f"bearing weight or gripping. {CLOTHES} {POSE} {KEEP}")


def make_keyframes(client, keys: list[Keyframe], human_clip: str, animal_refs: list[str],
                   h: HumanAnalysis, a: AnimalAnalysis, anat: MorphAnatomy, out_dir: str,
                   aspect_ratio: str, model: str = IMAGE_MODEL, reuse: bool = False,
                   log=print, metrics: Metrics | None = None) -> list[Keyframe]:
    """Generate keyframes as a chain, each one a small step from the previous one.

    Forward: human -> s1 -> s2 -> animal, each made from (real frame for pose, previous keyframe
    for appearance, animal refs). Return: the second animal from the first; each returning
    hybrid copies the forward hybrid of the same percentage, in the new pose.
    """
    from .media import extract_frames
    metrics = metrics or Metrics(None)
    os.makedirs(out_dir, exist_ok=True)
    real_dir = os.path.join(out_dir, "source_frames")
    with metrics.step("source_frames", f"{len(keys)} frames"):
        for k in keys:
            k.src = extract_frames(human_clip, [k.time], real_dir, k.name, max_side=1280)[0]
            if k.real:
                k.path = os.path.join(out_dir, f"{k.name}.jpg")
                shutil.copyfile(k.src, k.path)

    def existing(k):
        for ext in (".png", ".jpg", ".jpeg"):
            p = os.path.join(out_dir, k.name + ext)
            if os.path.exists(p):
                return p
        return None

    forward = {k.percent: k for k in keys if not k.returning}
    prev = keys[0]
    for k in keys[1:]:
        if k.real:                      # the final real human frame
            prev = k
            continue
        if reuse and existing(k):
            k.path = existing(k)
            log(f"  reusing {os.path.basename(k.path)}")
            metrics.skipped("keyframe", k.name, percent=k.percent, returning=k.returning)
            prev = k
            continue
        if not k.returning:
            prompt = forward_step_prompt(h, a, anat, k.percent, prev.percent)
            images = [k.src, prev.path, *animal_refs[:2]]
        else:
            template = forward.get(k.percent)
            prompt = return_step_prompt(h, a, anat, k.percent, prev.percent, template)
            images = [k.src, prev.path] + ([template.path] if k.percent < 100 else animal_refs[:1])
        log(f"  generating {k.name} ({k.percent}%{' returning' if k.returning else ''})")
        with metrics.step("keyframe", k.name, percent=k.percent, returning=k.returning,
                          source_time_s=k.time) as rec:
            k.path = match_size(generate_image(client, prompt, images,
                                               os.path.join(out_dir, f"{k.name}.png"),
                                               aspect_ratio, model=model, rec=rec), k.src)
        log(f"    {rec['seconds']:.1f}s")
        prev = k
    return keys


# --------------------------------------------------------------------------- segments
PACING = ("The change progresses steadily and evenly across the entire shot: it is already "
          "visibly under way in the first second and still continuing in the last, never holding "
          "still and then jumping at the end. Any change in the subject's size follows the "
          "camera's zoom smoothly; the body never suddenly grows or shrinks.")


def mid_motion(h: HumanAnalysis) -> str:
    """Tie the change to the movement itself, so it never happens while the subject is still."""
    act = h.action.lower()
    if any(w in act for w in ("swing", "brachiat", "monkey bar", "hang")):
        how = ("in the middle of a swing: it lets go of one bar, swings through the arc and "
               "catches the next one while its body changes, and the biggest changes happen as "
               "the body sweeps through the bottom of the swing. It never hangs still from a bar "
               "while transforming")
    elif any(w in act for w in ("run", "sprint", "jog", "gallop")):
        how = "mid-stride, with the change happening as the limbs swing through each step"
    else:
        how = f"in the middle of the movement ({h.action}), never pausing to transform"
    return f"The transformation happens during the motion, {how}."


def _state(k: Keyframe, a: AnimalAnalysis, anat: MorphAnatomy, which: str) -> str:
    if k.percent == 0:
        return f"the {which} image: the person, fully human"
    if k.percent == 100:
        return f"the {which} image: fully the {a.species}"
    return f"the {which} image: {k.percent}% transformed ({anat.stage(k.percent)})"


def segment_prompt(k0: Keyframe, k1: Keyframe, seconds: int, h: HumanAnalysis, a: AnimalAnalysis,
                   anat: MorphAnatomy) -> str:
    h, a = _clean(h, a)
    sp = a.species
    head = (f"A continuous {seconds}-second shot that starts exactly on the first image and ends "
            f"exactly on the second image. Camera: {h.camera}. If the two images are seen from "
            f"different camera positions, the camera glides smoothly and continuously from the "
            f"first viewpoint to the second over the whole shot, in one unbroken take. The subject keeps moving "
            f"{h.direction_of_motion}, doing the same action ({h.action}) at a steady pace the whole "
            f"time, and never stops or turns.")
    if k0.percent == k1.percent == 100:
        body = (f"The subject is the {sp} throughout ({a.appearance}), moving the way "
                f"{_a(sp)} does: {a.gait}. Same individual animal in both images.")
        return f"{head} {body} {STYLE}"
    back = k1.percent < k0.percent
    lo, hi = sorted((k0.percent, k1.percent))
    between = [s.description for s in sorted(anat.stages, key=lambda s: s.percent, reverse=back)
               if lo < s.percent < hi]
    via = f" On the way it passes through: {' Then: '.join(between)}" if between else ""
    crosses_posture = lo < 50 <= hi
    gait = (f" Motion hand-off: {anat.gait_return if back else anat.gait_handoff}" if crosses_posture
            or lo == 0 or hi == 100 else "")
    body = (f"Over the shot the body physically transforms {'back ' if back else ''}mid-motion from "
            f"{_state(k0, a, anat, 'first')} into {_state(k1, a, anat, 'second')}.{via} "
            f"{'In reverse, joint by joint' if back else 'Joint by joint'}: {anat.mapping_text()}."
            f"{gait}")
    return f"{head} {body} {mid_motion(h)} {PACING} {STYLE}"


def segment_seconds(k0: Keyframe, k1: Keyframe, mode: str | int) -> int:
    """Omni interpolation allows 3-10 s. 'auto' = closest to the real time between anchors."""
    if mode != "auto":
        return int(mode)
    return int(min(10, max(3, round(k1.time - k0.time))))


@dataclass
class Segment:
    start: str
    end: str
    seconds: int
    prompt: str
    video: str = ""
    interaction_id: str = ""

    def as_dict(self):
        return asdict(self)


def plan_segments(keys: list[Keyframe], h, a, anat, mode="auto") -> list[Segment]:
    segs = []
    for k0, k1 in zip(keys, keys[1:]):
        s = segment_seconds(k0, k1, mode)
        segs.append(Segment(k0.name, k1.name, s, segment_prompt(k0, k1, s, h, a, anat)))
    return segs


POP_LIMIT = 5.0   # pop_ratio above this is almost always a jump cut (normal motion is ~1-3)


def _generate_once(client, seg: Segment, k0: Keyframe, k1: Keyframe, dst: str, aspect_ratio: str,
                   resolution: str, model: str, metrics: Metrics, attempt: int) -> dict:
    parts = [gemini.image_part(k0.path), gemini.image_part(k1.path), gemini.text_part(seg.prompt)]
    with metrics.step("segment", f"{seg.start}->{seg.end}", model=model, attempt=attempt,
                      requested_seconds=seg.seconds, resolution=resolution,
                      prompt_chars=len(seg.prompt)) as rec:
        t = time.perf_counter()
        inter = gemini.generate_video(client, parts, seg.seconds, aspect_ratio, resolution, model=model)
        rec.update(generate_s=round(time.perf_counter() - t, 3), interaction_id=inter.id,
                   usage=usage_dict(inter))
        seg.interaction_id = inter.id
        t = time.perf_counter()
        gemini.save_output_video(client, inter, dst, rec=rec)
        rec["download_s"] = round(time.perf_counter() - t, 3)
        st = video_stats(dst)
        rec.update(actual_seconds=st["duration_s"], fps=st["fps"], width=st["width"],
                   height=st["height"], bytes=st["bytes"])
    try:
        return segment_quality(dst, k0.path, k1.path)
    except Exception as e:  # noqa: BLE001 - quality stats must never break a paid run
        return dict(error=repr(e))


def generate_segment(client, seg: Segment, k0: Keyframe, k1: Keyframe, dst: str, aspect_ratio: str,
                     resolution: str, model: str = gemini.GENERATION_MODEL,
                     metrics: Metrics | None = None, max_attempts: int = 1,
                     pop_limit: float = POP_LIMIT, log=print) -> Segment:
    """Generate one transition. With max_attempts > 1, a result containing a jump cut
    (pop_ratio > pop_limit) is regenerated, and the attempt with the smallest pop is kept."""
    metrics = metrics or Metrics(None)
    base, ext = os.path.splitext(dst)
    tries: list[tuple[float, str, dict]] = []
    for attempt in range(1, max_attempts + 1):
        out = dst if max_attempts == 1 else f"{base}.try{attempt}{ext}"
        try:
            q = _generate_once(client, seg, k0, k1, out, aspect_ratio, resolution, model, metrics,
                               attempt)
        except Exception as e:  # noqa: BLE001
            # the safety filter is not deterministic: a blocked request can pass on a retry
            if "safety" not in str(e).lower() or attempt == max_attempts:
                raise
            log(f"    blocked by the safety filter; retrying")
            continue
        pop = q.get("pop_ratio", 0.0)
        tries.append((pop, out, q))
        if pop <= pop_limit:
            break
        if attempt < max_attempts:
            log(f"    jump cut detected (pop_ratio {pop:.1f} at {q.get('pop_at_s')}s); retrying")
    pop, best, q = min(tries, key=lambda x: x[0])
    if best != dst:
        shutil.copyfile(best, dst)
    metrics.quality("segment", f"{seg.start}->{seg.end}", attempts=len(tries),
                    attempt_pops=[round(p, 2) for p, _, _ in tries], **q)
    seg.video = dst
    return seg


# --------------------------------------------------------------------------- stitching
def _norm(src: str, dst: str, w: int, h: int, fps: int, start: float = 0.0,
          duration: float | None = None, drop_first_frame: bool = False):
    ss = start + (1.0 / fps if drop_first_frame else 0.0)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{ss:.4f}", "-i", src]
    if duration is not None:
        cmd += ["-t", f"{duration:.4f}"]
    cmd += ["-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},setsar=1",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", dst]
    subprocess.run(cmd, check=True)


def stitch(human_clip: str, keys: list[Keyframe], segs: list[Segment], dst: str,
           size: tuple[int, int], fps: int = 24, clip_duration: float | None = None,
           boundaries: list | None = None) -> str:
    """real [0, first anchor) + segments (each minus its duplicated first frame) + real (last anchor, end]."""
    w, h = size
    with tempfile.TemporaryDirectory() as tmp:
        pieces = []
        if keys[0].time > 1.0 / fps:
            p = os.path.join(tmp, "00_head.mp4")
            _norm(human_clip, p, w, h, fps, 0.0, keys[0].time)
            pieces.append(p)
        for i, s in enumerate(segs):
            p = os.path.join(tmp, f"{i + 1:02d}_seg.mp4")
            _norm(s.video, p, w, h, fps, drop_first_frame=True)
            pieces.append(p)
        tail_start = keys[-1].time
        if clip_duration is None or clip_duration - tail_start > 2.0 / fps:
            p = os.path.join(tmp, "99_tail.mp4")
            _norm(human_clip, p, w, h, fps, tail_start, drop_first_frame=True)
            pieces.append(p)
        if boundaries is not None:          # output times where one piece meets the next
            t = 0.0
            for p in pieces[:-1]:
                t += video_stats(p)["duration_s"] or 0.0
                boundaries.append(round(t, 4))
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{p}'\n" for p in pieces)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-c", "copy", dst], check=True)
    return dst


def contact_sheet(keys: list[Keyframe], dst: str, height: int = 240) -> str:
    """Keyframes side by side (forward / return rows) for quick review."""
    import cv2
    import numpy as np
    tiles = []
    for k in keys:
        im = cv2.imread(k.path)
        im = cv2.resize(im, (int(im.shape[1] * height / im.shape[0]), height))
        cv2.putText(im, f"{k.name} {k.percent}%", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(im, f"{k.name} {k.percent}%", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        tiles.append(im)
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    # forward transition on the first row, return transition on the second
    per_row = len(tiles) // 2 if len(tiles) % 2 == 0 and len(tiles) > 4 else len(tiles)
    rows = [np.hstack(tiles[i:i + per_row] + [np.zeros_like(tiles[0])] * (per_row - len(tiles[i:i + per_row])))
            for i in range(0, len(tiles), per_row)]
    cv2.imwrite(dst, np.vstack(rows))
    return dst

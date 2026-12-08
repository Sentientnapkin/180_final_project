"""Keyframe-anchored morph ("--strategy keyframes").

Instead of asking the video model to invent the whole transformation in one pass:

  1. Pick anchor times in the real human clip from the timeline.
  2. Make a keyframe image at each anchor: the real frame (0 %), or that real frame edited by an
     image model into the 50 % hybrid / the fully transformed animal, in the person's exact
     position, scale and stride phase. You can inspect (or hand-replace) these before any video
     is generated.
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
from dataclasses import asdict, dataclass

from . import gemini
from .anatomy import MorphAnatomy
from .plan import AnimalAnalysis, HumanAnalysis, Timeline
from .prompts import STYLE, _a, _clean

IMAGE_MODEL = "gemini-nano-banana-2.1"


@dataclass
class Keyframe:
    name: str
    time: float        # time in the human clip whose frame (pose/position) this keyframe follows
    percent: int       # 0 = human, 100 = animal
    path: str = ""     # the keyframe image
    src: str = ""      # the real clip frame it was made from

    @property
    def real(self) -> bool:
        return self.percent == 0


def schedule(tl: Timeline, n: int = 6) -> list[Keyframe]:
    """Anchor keyframes on the timeline. n=6 adds 50 % hybrids; n=4 uses only human/animal."""
    if n == 4:
        spec = [("k0_human", tl.morph_in, 0), ("k1_animal", tl.full_animal, 100),
                ("k2_animal", tl.morph_out, 100), ("k3_human", tl.full_human, 0)]
    elif n == 6:
        spec = [("k0_human", tl.morph_in, 0),
                ("k1_hybrid50", (tl.morph_in + tl.full_animal) / 2, 50),
                ("k2_animal", tl.full_animal, 100), ("k3_animal", tl.morph_out, 100),
                ("k4_hybrid50", (tl.morph_out + tl.full_human) / 2, 50),
                ("k5_human", tl.full_human, 0)]
    else:
        raise ValueError("n must be 4 or 6")
    return [Keyframe(nm, round(t, 3), p) for nm, t, p in spec]


# --------------------------------------------------------------------------- images
def generate_image(client, prompt: str, images: list[str], dst: str, aspect_ratio: str = "16:9",
                   image_size: str = "1K", model: str = IMAGE_MODEL) -> str:
    inter = client.interactions.create(
        model=model, input=[gemini.text_part(prompt), *[gemini.image_part(p) for p in images]],
        response_format={"type": "image", "aspect_ratio": aspect_ratio, "image_size": image_size})
    out = getattr(inter, "output_image", None)
    if out is None or not getattr(out, "data", None):
        raise RuntimeError(f"no image returned for {os.path.basename(dst)} "
                           f"(status={getattr(inter, 'status', None)}, "
                           f"text={getattr(inter, 'output_text', None)!r})")
    with open(dst, "wb") as f:
        f.write(base64.b64decode(out.data))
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


KEEP = ("Keep everything else from image 1 exactly: background, horizon line, lighting direction, "
        "colour grade, camera angle, framing and motion blur. Photorealistic photograph, not "
        "illustration. Exactly one creature in the frame.")


def animal_keyframe_prompt(h: HumanAnalysis, a: AnimalAnalysis, anat: MorphAnatomy,
                           identity_from_keyframe: bool) -> str:
    h, a = _clean(h, a)
    who = ("the same individual animal as image 2 (identical mane, coat and markings); the "
           "remaining images are extra references for it" if identity_from_keyframe else
           f"the {a.species} shown in the other images (match its coat, mane and markings)")
    return (f"Image 1 is a frame from a video of a person who {h.action}. Show the moment after "
            f"they have fully transformed: replace the person with {who}. Place it exactly "
            f"where the person is, at a matching scale, its feet on the same ground line, "
            f"facing and moving {h.direction_of_motion}, mid-stride in a {a.gait}. Its legs "
            f"continue the stride phase of the person's legs and arms: the person's forward "
            f"arm becomes the forward foreleg, the person's forward leg the forward hind leg. "
            f"{KEEP}")


def hybrid_keyframe_prompt(h: HumanAnalysis, a: AnimalAnalysis, anat: MorphAnatomy, pct: int,
                           returning: bool) -> str:
    h, a = _clean(h, a)
    direction = ("transforming back from the animal into the person" if returning
                 else "transforming from the person into the animal")
    avoid = "; ".join(anat.avoid)
    return (f"Image 1 is a frame from a video of a person ({h.subject_appearance}) who "
            f"{h.action}. Image 2 shows the same moment with the person fully turned into "
            f"{_a(a.species)}; the other images are references of that {a.species}. Edit image "
            f"1 to show the person {direction}, exactly {pct}% of the way: {anat.stage(pct)} "
            f"Anatomical correspondence: {anat.mapping_text()}. It is ONE coherent creature in "
            f"mid-stride, every limb attached and bearing weight. Every region is about {pct}% "
            f"transformed, the head and face included: a {pct}% blend of the person's face and "
            f"the {a.species}'s (partly formed muzzle, the person's eyes and brow still "
            f"recognisable, ears partway up the skull, mane only beginning), NOT a complete "
            f"{a.species} head on a hybrid body. Keep the person's position, "
            f"scale and stride phase from image 1 and the colours of the person's clothing "
            f"fading into the {a.species}'s coat. Avoid: {avoid}. {KEEP}")


def make_keyframes(client, keys: list[Keyframe], human_clip: str, animal_refs: list[str],
                   h: HumanAnalysis, a: AnimalAnalysis, anat: MorphAnatomy, out_dir: str,
                   aspect_ratio: str, model: str = IMAGE_MODEL, reuse: bool = False,
                   log=print) -> list[Keyframe]:
    """Fill in keyframe images. Real frames first, then animals, then hybrids (which need the
    animal keyframe of the same transition as their target)."""
    from .media import extract_frames
    os.makedirs(out_dir, exist_ok=True)
    real_dir = os.path.join(out_dir, "source_frames")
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

    first_animal = None
    for k in [k for k in keys if k.percent == 100]:
        if reuse and existing(k):
            k.path = existing(k)
            log(f"  reusing {os.path.basename(k.path)}")
        else:
            refs = animal_refs if first_animal is None else [first_animal.path, *animal_refs[:2]]
            log(f"  generating {k.name} (animal)")
            k.path = match_size(generate_image(
                client, animal_keyframe_prompt(h, a, anat, first_animal is not None),
                [k.src, *refs], os.path.join(out_dir, f"{k.name}.png"), aspect_ratio,
                model=model), k.src)
        first_animal = first_animal or k

    for i, k in enumerate(keys):
        if not 0 < k.percent < 100:
            continue
        if reuse and existing(k):
            k.path = existing(k)
            log(f"  reusing {os.path.basename(k.path)}")
            continue
        returning = any(kk.percent == 100 for kk in keys[:i])
        # the animal keyframe of this transition: the next one going in, the previous coming back
        target = (next(kk for kk in reversed(keys[:i]) if kk.percent == 100) if returning
                  else next(kk for kk in keys[i:] if kk.percent == 100))
        log(f"  generating {k.name} ({k.percent}% {'back to human' if returning else 'to animal'})")
        k.path = match_size(generate_image(
            client, hybrid_keyframe_prompt(h, a, anat, k.percent, returning),
            [k.src, target.path, *animal_refs[:2]], os.path.join(out_dir, f"{k.name}.png"),
            aspect_ratio, model=model), k.src)
    return keys


# --------------------------------------------------------------------------- segments
def segment_prompt(k0: Keyframe, k1: Keyframe, seconds: int, h: HumanAnalysis, a: AnimalAnalysis,
                   anat: MorphAnatomy) -> str:
    h, a = _clean(h, a)
    p0, p1 = k0.percent, k1.percent
    sp = a.species
    head = (f"A continuous {seconds}-second shot that starts exactly on the first image and ends "
            f"exactly on the second image. Camera: {h.camera}. The subject keeps moving "
            f"{h.direction_of_motion} at a steady running pace the whole time and never stops "
            f"or turns.")
    if p0 == p1 == 100:
        body = (f"The subject is the {sp} throughout ({a.appearance}), running the way "
                f"{_a(sp)} does: {a.gait}. Same individual animal in both images.")
    elif p1 > p0:  # toward the animal
        stages = [s for s in (25, 50, 75) if p0 < s < p1]
        path = " Then: ".join(anat.stage(s) for s in stages)
        end = f"fully the {sp} of the second image" if p1 == 100 else f"the {p1}% hybrid of the second image"
        start = "fully human" if p0 == 0 else f"the {p0}% hybrid of the first image"
        body = (f"Over the shot the body physically transforms, mid-stride, from {start} into "
                f"{end}. {path} Joint by joint: {anat.mapping_text()}. Stride hand-off: "
                f"{anat.gait_handoff}")
    else:          # back toward the human
        stages = [s for s in (75, 50, 25) if p1 < s < p0]
        path = " Then: ".join(anat.stage(s) for s in stages)
        end = "the original person of the second image, fully human" if p1 == 0 else \
            f"the {p1}% hybrid of the second image"
        start = f"the {sp}" if p0 == 100 else f"the {p0}% hybrid of the first image"
        body = (f"Over the shot the body physically transforms back, mid-stride, from {start} "
                f"into {end}, reversing the transformation. {path} Joint by joint, in reverse: "
                f"{anat.mapping_text()}. Rising: {anat.gait_return}")
    return f"{head} {body} {STYLE}"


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


def generate_segment(client, seg: Segment, k0: Keyframe, k1: Keyframe, dst: str, aspect_ratio: str,
                     resolution: str, model: str = gemini.GENERATION_MODEL) -> Segment:
    parts = [gemini.image_part(k0.path), gemini.image_part(k1.path), gemini.text_part(seg.prompt)]
    inter = gemini.generate_video(client, parts, seg.seconds, aspect_ratio, resolution, model=model)
    seg.interaction_id = inter.id
    gemini.save_output_video(client, inter, dst)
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
           size: tuple[int, int], fps: int = 24, clip_duration: float | None = None) -> str:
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
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{p}'\n" for p in pieces)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-c", "copy", dst], check=True)
    return dst


def contact_sheet(keys: list[Keyframe], dst: str, height: int = 240) -> str:
    """Keyframes side by side (in two rows if there are 6) for quick review."""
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
    per_row = 3 if len(tiles) > 4 else len(tiles)
    rows = [np.hstack(tiles[i:i + per_row] + [np.zeros_like(tiles[0])] * (per_row - len(tiles[i:i + per_row])))
            for i in range(0, len(tiles), per_row)]
    cv2.imwrite(dst, np.vstack(rows))
    return dst

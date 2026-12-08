"""Prompt construction for Gemini Omni Flash.

Omni reads timecodes like "[2-5s]" in the prompt, so the morph schedule is written as
one timecoded instruction per phase. The transformation order follows the staggered,
per-part idea from the design doc: head features first, then hands/limbs, then torso.
"""
from __future__ import annotations

from .plan import AnimalAnalysis, HumanAnalysis, Timeline

STAGGER = ("the change starts at the head (ears, snout, eyes and fur appearing first), "
           "spreads down the arms as the hands become front paws, then the legs reshape into "
           "hind legs and the torso and back stretch and grow fur last")

CLOTHES = ("Clothing gets no special treatment: the person transforms straight into the animal. "
           "Any part of the body that has transformed shows only the animal's own natural fur "
           "colour and texture: no fabric, no fabric colour or pattern carried into the fur, no "
           "hood, seams, logos or shoes there; parts that have not transformed yet still look "
           "like the person as filmed. No tearing, ripping, shredding, bursting, stretching, "
           "hanging, flapping or falling fabric, and no scraps of clothing on the creature.")

STYLE = ("One continuous, photorealistic, unbroken take. The camera only moves smoothly and "
         "continuously, like the original's, and the subject's whole body stays in frame the "
         "whole time. The transformation is a physical, continuous change of shape and texture, "
         "like real skin and bone reshaping: there is only ever ONE body on screen. No "
         "cross-dissolve, no fade, no ghosted or semi-transparent figure, no double exposure, no "
         "flicker, no extra limbs, no second animal or person appearing. No jumps in time: "
         "every frame follows smoothly from the previous one, with no sudden change of pose, "
         "position, body or camera angle. " + CLOTHES)


def _s(x: float) -> str:
    return f"{x:g}"


def _c(text: str) -> str:
    """Clean a VLM-provided phrase for mid-sentence use (no trailing period)."""
    return text.strip().rstrip(".;, ")


def _clean(h: HumanAnalysis, a: AnimalAnalysis):
    h = h.model_copy(update={k: _c(getattr(h, k)) for k in
                             ("action", "subject_appearance", "setting", "camera", "direction_of_motion")})
    a = a.model_copy(update={k: _c(getattr(a, k)) for k in
                             ("species", "appearance", "gait", "action", "direction_of_motion")})
    return h, a


def _a(word: str) -> str:
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


def _phases(tl: Timeline, h: HumanAnalysis, a: AnimalAnalysis, stagger: str,
            anat=None) -> list[str]:
    sp = a.species
    if anat is not None:
        return [
            f"[0-{_s(tl.morph_in)}s] The person {h.action}, exactly as in the original.",
            f"[{_s(tl.morph_in)}-{_s(tl.full_animal)}s] Without pausing the motion, the body "
            f"physically transforms into the {sp} from the reference images. At about a quarter "
            f"of the way: {anat.stage(25)} Halfway: {anat.stage(50)} Three quarters: "
            f"{anat.stage(75)} Joint by joint: {anat.mapping_text()}. Motion hand-off: "
            f"{anat.gait_handoff}",
            f"[{_s(tl.full_animal)}-{_s(tl.morph_out)}s] The subject is now entirely the {sp} "
            f"({a.appearance}), {h.direction_of_motion}, facing the same way and keeping the "
            f"same speed as the person, moving the way {_a(sp)} does: {a.gait}.",
            f"[{_s(tl.morph_out)}-{_s(tl.full_human)}s] Still in motion, the body transforms "
            f"back through the same stages in reverse ({anat.stage(75)} then {anat.stage(50)} "
            f"then {anat.stage(25)}) into the same person. Hand-back: {anat.gait_return}",
            f"[{_s(tl.full_human)}-{_s(tl.duration)}s] The original person, identical in "
            f"appearance and clothing to the start, finishes the action.",
        ]
    return [
        f"[0-{_s(tl.morph_in)}s] The person {h.action}, exactly as in the original.",
        f"[{_s(tl.morph_in)}-{_s(tl.full_animal)}s] Without pausing the motion, the person "
        f"smoothly morphs into the {sp} from the reference images: {stagger}. Their posture "
        f"and movement shift to the {sp}'s way of doing the action as the motion continues.",
        f"[{_s(tl.full_animal)}-{_s(tl.morph_out)}s] The subject is now entirely the {sp} "
        f"({a.appearance}), {h.direction_of_motion}, facing the same way and keeping the "
        f"same speed as the person, moving the way {_a(sp)} does: {a.gait}.",
        f"[{_s(tl.morph_out)}-{_s(tl.full_human)}s] Still in motion, the {sp} smoothly morphs "
        f"back into the same person, reversing the transformation: the torso and legs return "
        f"first, the animal's forelimbs become human arms and hands as the posture returns to the person's, and the head "
        f"changes back last.",
        f"[{_s(tl.full_human)}-{_s(tl.duration)}s] The original person, identical in "
        f"appearance and clothing to the start, finishes the action.",
    ]


def build_edit_prompt(h: HumanAnalysis, a: AnimalAnalysis, tl: Timeline,
                      stagger: str = STAGGER, extra: str = "", anat=None) -> str:
    """Prompt for editing the uploaded human video, with animal reference images."""
    h, a = _clean(h, a)
    lines = [
        f"Edit this video of a person ({h.subject_appearance}) who {h.action}. Transform "
        f"only the person; keep the camera ({h.camera}), the background ({h.setting}), the "
        f"lighting, the framing, and the timing and direction of the motion "
        f"({h.direction_of_motion}) the same as the original.",
        "The attached images show the animal to use; match its appearance exactly (but not "
        "its background, pose or speed).",
        *_phases(tl, h, a, stagger, anat),
        STYLE,
        "Keep everything else the same.",
    ]
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def build_reference_prompt(h: HumanAnalysis, a: AnimalAnalysis, tl: Timeline,
                           stagger: str = STAGGER, extra: str = "", anat=None) -> str:
    """Prompt for generating from scratch with human + animal reference images."""
    h, a = _clean(h, a)
    lines = [
        f"Create a video of the person from the first set of reference images "
        f"({h.subject_appearance}). They {h.action}, moving {h.direction_of_motion}, "
        f"in {h.setting}. Camera: {h.camera}.",
        f"The animal is the {a.species} from the second set of reference images; match its "
        f"appearance exactly.",
        *_phases(tl, h, a, stagger, anat),
        STYLE,
    ]
    if extra:
        lines.append(extra)
    return "\n".join(lines)

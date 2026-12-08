"""Structured outputs from the VLM analysis and the morph timeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from typing import Literal

from pydantic import BaseModel, Field

Facing = Literal["left", "right", "unclear"]
FACING_DESC = ("which side of the frame the subject faces / moves toward for most of the clip: "
               "'left', 'right', or 'unclear' (e.g. moving toward or away from the camera)")


class Phase(BaseModel):
    start_s: float
    end_s: float
    description: str


class HumanAnalysis(BaseModel):
    """What Gemini reports about the human clip."""
    action: str = Field(description="short verb phrase for the action, e.g. 'sprints left to right across a grass field'")
    subject_appearance: str = Field(description="the person's build, clothing, hair, colours; no identity guesses")
    setting: str = Field(description="location, background, lighting, weather")
    camera: str = Field(description="framing, angle, camera motion (static, panning, tracking...)")
    direction_of_motion: str = Field(description="e.g. 'left to right, in profile'")
    facing: Facing = Field(default="unclear", description=FACING_DESC)
    phases: list[Phase] = Field(description="the action broken into consecutive phases with timestamps")
    morph_in_start_s: float = Field(description="best moment to START morphing into the animal, ideally a high-motion moment (e.g. a lean or drop forward)")
    full_animal_s: float = Field(description="when the subject should be fully animal")
    morph_out_start_s: float = Field(description="when to start morphing back into the human, ideally a push-off / rising moment")
    full_human_s: float = Field(description="when the subject should be fully human again")
    reference_times_s: list[float] = Field(description="2-3 timestamps where the person is fully visible, sharp and well lit")


class AnimalAnalysis(BaseModel):
    """What Gemini reports about the animal clip."""
    species: str = Field(description="common name, e.g. 'grey wolf'")
    appearance: str = Field(description="coat colour/pattern, markings, build, ears, tail, eyes")
    gait: str = Field(description="how it moves while doing the action: gait name, leg order, spine flex, head carriage")
    action: str = Field(description="what the animal is doing")
    direction_of_motion: str
    facing: Facing = Field(default="unclear", description=FACING_DESC + ", during the reference timestamps")
    reference_times_s: list[float] = Field(description="2-3 timestamps where exactly one animal is visible, whole body, sharp, side-on, ideally doing the same action as the person")


class MorphPlan(BaseModel):
    human: HumanAnalysis
    animal: AnimalAnalysis


@dataclass
class Timeline:
    """Morph schedule (seconds) for a clip of length `duration`.

      [0, morph_in)               human
      [morph_in, full_animal)     human -> animal
      [full_animal, morph_out)    animal
      [morph_out, full_human)     animal -> human
      [full_human, duration]      human
    """
    duration: float
    morph_in: float
    full_animal: float
    morph_out: float
    full_human: float

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_FRACTIONS = (0.2, 0.38, 0.62, 0.82)


def _widen(a: float, b: float, length: float, lo: float, hi: float) -> tuple[float, float]:
    """Grow [a, b] symmetrically to at least `length`, staying inside [lo, hi]."""
    if b - a >= length:
        return a, b
    c = (a + b) / 2
    a, b = c - length / 2, c + length / 2
    if a < lo:
        a, b = lo, lo + length
    if b > hi:
        a, b = hi - length, hi
    return max(a, lo), min(b, hi)


def make_timeline(duration: float, human: HumanAnalysis | None = None,
                  overrides: dict | None = None, min_gap: float = 0.5,
                  min_transition: float = 0.0) -> Timeline:
    """Timeline from the VLM's suggestions (if sane), defaults otherwise, then user overrides.
    Enforces 0 <= morph_in < full_animal < morph_out < full_human <= duration."""
    d = duration
    keys = ("morph_in", "full_animal", "morph_out", "full_human")
    vals = [f * d for f in DEFAULT_FRACTIONS]
    if human is not None:
        sug = [human.morph_in_start_s, human.full_animal_s, human.morph_out_start_s, human.full_human_s]
        if all(0 <= s <= d for s in sug) and all(b - a >= min_gap for a, b in zip(sug, sug[1:])):
            vals = sug
    for i, k in enumerate(keys):
        if overrides and overrides.get(k) is not None:
            vals[i] = float(overrides[k])
    vals = [min(max(v, 0.0), d) for v in vals]
    if min_transition:
        # long transitions read as anatomy changing; ~1 s ones read as a cut or a cross-fade.
        # Keep >= min_gap of pure human at each end and >= min_gap of pure animal in the middle.
        mid = (vals[1] + vals[2]) / 2
        vals[0], vals[1] = _widen(vals[0], vals[1], min_transition, min_gap, mid - min_gap / 2)
        vals[2], vals[3] = _widen(vals[2], vals[3], min_transition, mid + min_gap / 2, d - min_gap)
    if any(b - a < min_gap * 0.5 for a, b in zip(vals, vals[1:])):
        raise ValueError(f"timeline must be increasing with gaps >= {min_gap * 0.5:.2f}s: "
                         f"{dict(zip(keys, vals))}")
    return Timeline(d, *[round(v, 2) for v in vals])

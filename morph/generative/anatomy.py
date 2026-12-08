"""Anatomically grounded morph plan.

A VLM writes a species-specific plan for HOW a human body becomes the animal's body:
which human structure becomes which animal structure, what the hybrid looks like at
25 / 50 / 75 %, and how the human's stride hands off to the animal's gait (and back).
These descriptions drive both the hybrid keyframe images and the video prompts.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .plan import AnimalAnalysis, HumanAnalysis

# bump when the instructions change in a way that makes saved plans stale
# (v2: no clothing effects; clothes turn into fur with the skin)
ANATOMY_VERSION = 5   # v3: natural fur colour; v4: action-agnostic; v5: family-friendly wording


class PartMapping(BaseModel):
    human_part: str = Field(description="e.g. 'arms (shoulder, elbow, wrist, hand)'")
    animal_part: str = Field(description="e.g. 'forelegs (scapula, elbow, carpus, forepaw)'")
    how_it_changes: str = Field(description="the physical change, joint by joint, keeping it attached and load-bearing")


class Stage(BaseModel):
    percent: int = Field(description="how far human -> animal, in percent")
    description: str = Field(description="what the whole body looks like at this point, head to tail, "
                                         "including posture, which limbs bear weight or grip, proportions, skin/fur coverage")


class MorphAnatomy(BaseModel):
    part_mapping: list[PartMapping]
    stages: list[Stage] = Field(description="one entry per requested percentage, in increasing order")
    gait_handoff: str = Field(description="how the human's movement cycle (stride, swing...) continues into the animal's "
                                          "way of moving without a pause: posture, which limbs move together")
    gait_return: str = Field(description="how the animal's movement turns back into the person's, mid-motion")
    avoid: list[str] = Field(description="anatomical mistakes to avoid")

    def stage(self, pct: int) -> str:
        return min(self.stages, key=lambda s: abs(s.percent - pct)).description

    def covers(self, percents, tol: int = 4) -> bool:
        return all(any(abs(s.percent - p) <= tol for s in self.stages) for p in percents)

    def mapping_text(self) -> str:
        return "; ".join(f"{m.human_part} -> {m.animal_part}: {m.how_it_changes.rstrip('.')}"
                         for m in self.part_mapping)


ANATOMY_INSTRUCTIONS = """You are a creature-effects supervisor and comparative anatomist. Plan a \
believable on-screen physical transformation of a person into a {species} and back, while they keep doing the action.

Person: {person}. They {action}, moving {direction}. Camera: {camera}.
Animal: {species}: {appearance}. Its gait for this action: {gait}.

Requirements:
- Map structures to their true anatomical counterparts (homologies). Every limb stays attached \
and keeps bearing weight or grip at every moment; no limb appears from nowhere or disappears.
- Account for the real differences: human proportions and posture vs the {species}'s posture, \
limb lengths (arm/leg ratio), hands and feet (e.g. digitigrade paws, or long hooked fingers \
and grasping feet), shoulder blade position, ribcage depth, spine orientation, neck, skull and muzzle shape, \
tail (if any, grown from the base of the spine), skin/fur/feathers.
- Proportions change gradually and evenly; describe the body at exactly these stages: {percents} \
percent, so an artist could draw each one and consecutive stages are small, believable steps. Every \
region (head and face included) progresses together; mid-way it reads as one coherent hybrid \
creature mid-stride, never a human with a complete animal head, never two overlapping bodies. If the \
{species}'s posture for this action differs from the person's (e.g. upright to four legs), say at \
which stage it changes and make that change gradual.
- Clothing: no clothing effects at all. Do not tear, rip, shred, burst, stretch or drop the \
clothes, and do not mention fabric in the stages. Treat the clothes as part of the person's \
surface: in each region, clothes and skin together turn straight into the {species}'s own natural \
fur (its real colour, never the clothing's colour or pattern) at the same rate as the rest of that \
region. The transformation goes straight from person to animal.
- The motion never stops: describe how the person's movement cycle hands off into the animal's \
way of doing the same action (which limbs move together, what they hold or push off) and, for the \
return, how it hands back to the person's.
- Write it as a family-friendly creature-effects brief (the video model rejects anything that \
reads as harmful): no gore, pain, cracking bones or distress; no medical, intimate or sexual body \
terms (say hips and backside region, never pelvis, buttocks, groin or chest/breasts); and never \
describe the person's skin, skin tone or ethnicity changing. Instead say the {species}'s own fur, \
face and markings grow in over that region.
- Be concrete and visual, not poetic. Keep each field under 90 words."""


def plan_anatomy(client, human: HumanAnalysis, animal: AnimalAnalysis, model: str,
                 percents=(25, 50, 75), rec: dict | None = None) -> MorphAnatomy:
    from .gemini import _structured
    text = ANATOMY_INSTRUCTIONS.format(
        species=animal.species, person=human.subject_appearance, action=human.action,
        direction=human.direction_of_motion, camera=human.camera,
        appearance=animal.appearance, gait=animal.gait,
        percents=", ".join(str(int(p)) for p in percents))
    return _structured(client, model, [text], MorphAnatomy, rec)

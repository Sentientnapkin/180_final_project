"""Purely generative 2-4-2 morph.

Two input videos (a human and an animal doing the same action) -> one generated video in
which the human morphs into the animal part-way through the action and back again.

  analyze (Gemini VLM)  ->  plan + timeline  ->  prompt  ->  generate (Gemini Omni Flash)
"""
from .media import probe, trim_video, extract_frames, pick_sharp_times, side_by_side
from .plan import HumanAnalysis, AnimalAnalysis, MorphPlan, Timeline, make_timeline
from .prompts import build_edit_prompt, build_reference_prompt

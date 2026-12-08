"""Gemini API calls: video analysis (VLM) and video generation (Gemini Omni Flash).

Pass `client` explicitly (a `google.genai.Client`) so tests can substitute a fake one.
"""
from __future__ import annotations

import base64
import time

from .plan import AnimalAnalysis, HumanAnalysis

ANALYSIS_MODEL = "gemini-3.8-flash"
GENERATION_MODEL = "gemini-omni-1.2-flash"
MAX_REF_IMAGES_PER_SUBJECT = 3      # Omni: up to 3 reference images per character
MAX_GEN_SECONDS = 15                # Omni: 3-15 s outputs and edit inputs


def make_client():
    from google import genai
    return genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY


def _state(f) -> str:
    s = getattr(f, "state", None)
    return str(getattr(s, "name", s) or "")


def upload_and_wait(client, path: str, timeout: float = 600, poll: float = 2.0):
    """Upload via the Files API and wait until it is ACTIVE (videos are processed first)."""
    f = client.files.upload(file=path)
    t0 = time.time()
    while _state(f) == "PROCESSING":
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{path} still processing after {timeout}s")
        time.sleep(poll)
        f = client.files.get(name=f.name)
    if _state(f) == "FAILED":
        raise RuntimeError(f"file processing failed for {path}")
    return f


# --------------------------------------------------------------------------- analysis
HUMAN_INSTRUCTIONS = """You are helping plan a visual-effects shot. This {dur:.2f}-second video shows a \
person doing an action. In a generated version of this shot the person will morph into a \
four-legged animal part-way through the action and back into the person before the end.

Describe the person, setting and camera precisely so the shot can be reproduced, break the \
action into timestamped phases, and choose the morph timing. Good moments to start the morph \
are high-motion moments where the body leans or drops forward; good moments to morph back are \
push-off or rising moments. Leave the subject fully human for roughly the first and last 15-20% \
of the clip. All timestamps are seconds from the start of this clip, between 0 and {dur:.2f}. \
Do not guess who the person is."""

ANIMAL_INSTRUCTIONS = """This {dur:.2f}-second video shows an animal. A person will morph into \
this exact animal in a generated video, so describe its appearance in enough detail to \
reproduce it (coat colour and pattern, markings, build, ears, tail, eyes) and describe how it \
moves (gait, leg order, spine flex, head carriage). Pick timestamps (seconds, between 0 and \
{dur:.2f}) where the whole animal is visible, sharp and ideally seen from the side."""


def _structured(client, model: str, parts: list, schema):
    from google.genai import types
    resp = client.models.generate_content(
        model=model, contents=parts,
        config=types.GenerateContentConfig(response_mime_type="application/json",
                                           response_schema=schema))
    parsed = getattr(resp, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    return schema.model_validate_json(resp.text)


def analyze_human(client, video_file, duration: float, model: str = ANALYSIS_MODEL,
                  notes: str = "") -> HumanAnalysis:
    text = HUMAN_INSTRUCTIONS.format(dur=duration) + (f"\nExtra notes: {notes}" if notes else "")
    return _structured(client, model, [video_file, text], HumanAnalysis)


def analyze_animal(client, video_file, duration: float, model: str = ANALYSIS_MODEL,
                   notes: str = "") -> AnimalAnalysis:
    text = ANIMAL_INSTRUCTIONS.format(dur=duration) + (f"\nExtra notes: {notes}" if notes else "")
    return _structured(client, model, [video_file, text], AnimalAnalysis)


# --------------------------------------------------------------------------- generation
def image_part(path: str) -> dict:
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return {"type": "image", "data": data, "mime_type": "image/jpeg"}


def video_part(uploaded) -> dict:
    return {"type": "video", "uri": uploaded.uri, "mime_type": "video/mp4"}


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def build_edit_input(video_file, animal_refs: list[str], prompt: str) -> list[dict]:
    return [video_part(video_file),
            text_part("Reference images of the animal:"),
            *[image_part(p) for p in animal_refs[:MAX_REF_IMAGES_PER_SUBJECT]],
            text_part(prompt)]


def build_reference_input(human_refs: list[str], animal_refs: list[str], prompt: str) -> list[dict]:
    return [text_part("Reference images of the person:"),
            *[image_part(p) for p in human_refs[:MAX_REF_IMAGES_PER_SUBJECT]],
            text_part("Reference images of the animal:"),
            *[image_part(p) for p in animal_refs[:MAX_REF_IMAGES_PER_SUBJECT]],
            text_part(prompt)]


def generate_video(client, parts: list | str, duration: int, aspect_ratio: str = "16:9",
                   resolution: str = "720p", task: str | None = None,
                   previous_interaction_id: str | None = None,
                   model: str = GENERATION_MODEL):
    """One Omni call. Returns the Interaction (save the video with `save_output_video`)."""
    if not 3 <= duration <= MAX_GEN_SECONDS:
        raise ValueError(f"Omni generates 3-{MAX_GEN_SECONDS} s videos, got {duration}")
    body = dict(model=model, input=parts,
                response_format={"type": "video", "duration": f"{int(duration)}s",
                                 "aspect_ratio": aspect_ratio, "resolution": resolution,
                                 "delivery": "uri"})
    if task:
        body["generation_config"] = {"video_config": {"task": task}}
    if previous_interaction_id:
        body["previous_interaction_id"] = previous_interaction_id
    return client.interactions.create(**body)


def save_output_video(client, interaction, dst: str, timeout: float = 600, poll: float = 3.0) -> str:
    """Write the interaction's video to `dst` (handles URI and inline base64 delivery)."""
    ov = getattr(interaction, "output_video", None)
    if ov is None:
        errs = getattr(interaction, "errors", None)
        status = getattr(interaction, "status", None)
        text = getattr(interaction, "output_text", None)
        raise RuntimeError(f"no video returned (status={status}, errors={errs}, text={text!r})")
    if getattr(ov, "uri", None):
        name = "files/" + ov.uri.rstrip("/").split("/")[-1]
        t0 = time.time()
        while True:
            f = client.files.get(name=name)
            st = _state(f)
            if st == "ACTIVE":
                break
            if st == "FAILED":
                raise RuntimeError(f"generated file {name} failed")
            if time.time() - t0 > timeout:
                raise TimeoutError(f"generated file {name} not ready after {timeout}s")
            time.sleep(poll)
        data = client.files.download(file=ov.uri)
        if data is not None:
            with open(dst, "wb") as fh:
                fh.write(data)
        return dst
    if getattr(ov, "data", None):
        with open(dst, "wb") as fh:
            fh.write(base64.b64decode(ov.data))
        return dst
    raise RuntimeError("output_video has neither uri nor data")

"""Offline tests for the generative pipeline (no API calls; uses a fake Gemini client).

Run:  python tests/test_generative.py
"""
import base64
import os
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morph.generative import gemini  # noqa: E402
from morph.generative.media import extract_frames, pick_sharp_times, probe, trim_video  # noqa: E402
from morph.generative.plan import AnimalAnalysis, HumanAnalysis, make_timeline  # noqa: E402
from morph.generative.prompts import build_edit_prompt, build_reference_prompt  # noqa: E402

HUMAN = HumanAnalysis(
    action="sprints left to right across a grass field", subject_appearance="slim, red t-shirt",
    setting="park, overcast", camera="static, side-on", direction_of_motion="left to right",
    phases=[], morph_in_start_s=2.0, full_animal_s=4.0, morph_out_start_s=7.0, full_human_s=9.0,
    reference_times_s=[1.0, 5.0])
ANIMAL = AnimalAnalysis(species="grey wolf", appearance="grey coat, pale belly",
                        gait="bounding gallop", action="runs", direction_of_motion="left to right",
                        reference_times_s=[0.5, 1.5, 2.5])


def _make_video(path, seconds=4, fps=10, blur_every=0):
    W, H = 160, 120
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    rng = np.random.default_rng(0)
    for i in range(seconds * fps):
        f = (rng.random((H, W, 3)) * 255).astype(np.uint8)
        if blur_every and i % blur_every:
            f = cv2.GaussianBlur(f, (15, 15), 5)
        vw.write(f)
    vw.release()


def test_timeline_uses_vlm_suggestion():
    tl = make_timeline(10, HUMAN)
    assert (tl.morph_in, tl.full_animal, tl.morph_out, tl.full_human) == (2, 4, 7, 9)


def test_timeline_rejects_bad_suggestion_and_applies_overrides():
    bad = HUMAN.model_copy(update=dict(full_animal_s=1.0))     # not increasing
    tl = make_timeline(10, bad)
    assert tl.morph_in == 2.0 and tl.full_human == 8.2           # fell back to defaults
    tl = make_timeline(10, HUMAN, {"morph_out": 6.5})
    assert tl.morph_out == 6.5
    try:
        make_timeline(10, HUMAN, {"morph_out": 3.0})
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_prompts_have_all_timecodes():
    tl = make_timeline(10, HUMAN)
    for p in (build_edit_prompt(HUMAN, ANIMAL, tl), build_reference_prompt(HUMAN, ANIMAL, tl)):
        for tc in ("[0-2s]", "[2-4s]", "[4-7s]", "[7-9s]", "[9-10s]"):
            assert tc in p, (tc, p)
        assert "grey wolf" in p and "cross-dissolve" in p


def test_media_trim_and_sharp_refs():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "a.mp4")
        _make_video(src, seconds=4, blur_every=2)   # every other frame blurred
        clip = trim_video(src, os.path.join(d, "clip.mp4"), 1.0, 2.0)
        assert abs(probe(clip).duration - 2.0) < 0.25
        times = pick_sharp_times(src, 2, [1.0, 2.0], window=0.1, samples_per_window=3)
        paths = extract_frames(src, times, d, "animal")
        assert len(paths) == 2 and all(os.path.exists(p) for p in paths)


class FakeClient:
    """Records calls; mimics files / models / interactions just enough."""
    def __init__(self):
        self.calls = []
        video_b64 = base64.b64encode(b"fake-mp4").decode()
        self.files = SimpleNamespace(
            upload=lambda file: SimpleNamespace(name="files/abc", uri="https://x/files/abc",
                                                state=SimpleNamespace(name="ACTIVE")),
            get=lambda name: SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE")),
            download=lambda file: b"fake-mp4-from-uri")
        self.interactions = SimpleNamespace(create=self._create)
        self._video_b64 = video_b64

    def _create(self, **body):
        self.calls.append(body)
        return SimpleNamespace(id="int-1", output_video=SimpleNamespace(uri="https://x/files/out1",
                                                                         data=None))


def test_generation_request_shape_and_save():
    with tempfile.TemporaryDirectory() as d:
        ref = os.path.join(d, "r.jpg")
        cv2.imwrite(ref, np.zeros((8, 8, 3), np.uint8))
        c = FakeClient()
        vid = c.files.upload(file="x.mp4")
        parts = gemini.build_edit_input(vid, [ref] * 5, "PROMPT")
        assert parts[0] == {"type": "video", "uri": vid.uri, "mime_type": "video/mp4"}
        assert sum(p["type"] == "image" for p in parts) == 3      # capped at 3 per subject
        assert parts[-1] == {"type": "text", "text": "PROMPT"}
        inter = gemini.generate_video(c, parts, 10, "16:9", "720p")
        body = c.calls[0]
        assert body["model"] == gemini.GENERATION_MODEL
        assert body["response_format"] == {"type": "video", "duration": "10s",
                                           "aspect_ratio": "16:9", "resolution": "720p",
                                           "delivery": "uri"}
        assert "generation_config" not in body
        out = gemini.save_output_video(c, inter, os.path.join(d, "o.mp4"))
        assert open(out, "rb").read() == b"fake-mp4-from-uri"
        # inline delivery fallback
        inline = SimpleNamespace(output_video=SimpleNamespace(uri=None, data=c._video_b64))
        gemini.save_output_video(c, inline, os.path.join(d, "i.mp4"))
        assert open(os.path.join(d, "i.mp4"), "rb").read() == b"fake-mp4"
        try:
            gemini.generate_video(c, parts, 20)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_file_name_from_uri_variants():
    f = gemini.file_name_from_uri
    assert f("https://generativelanguage.googleapis.com/v1beta/files/0ty6np28z18a") == "files/0ty6np28z18a"
    assert f("https://generativelanguage.googleapis.com/v1beta/files/0ty6np28z18a:download?alt=media") \
        == "files/0ty6np28z18a"
    assert f("https://x/download/v1beta/files/ab-c_1?alt=media&key=k") == "files/ab-c_1"
    assert f("gs://bucket/out.mp4") is None


def test_save_falls_back_to_interaction_get():
    """Files API lookup blows up (as in the real failure) -> re-fetch interaction inline."""
    c = FakeClient()

    def broken_get(name):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")
    c.files.get = broken_get
    inline = base64.b64encode(b"from-interaction-get").decode()
    c.interactions.get = lambda iid: SimpleNamespace(
        id=iid, output_video=SimpleNamespace(uri=None, data=inline))
    inter = SimpleNamespace(id="int-9", output_video=SimpleNamespace(
        uri="https://x/v1beta/files/out9:download?alt=media", data=None))
    with tempfile.TemporaryDirectory() as d:
        out = gemini.save_output_video(c, inter, os.path.join(d, "o.mp4"))
        assert open(out, "rb").read() == b"from-interaction-get"


def test_max_timecode_and_mirror():
    from morph.generative.media import max_timecode
    assert max_timecode("[0-2.6s] a\n[9.6-12s] b") == 12.0
    assert max_timecode("no codes") is None
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "a.mp4")
        _make_video(src, seconds=1)
        a = cv2.imread(extract_frames(src, [0.5], d, "n")[0])
        b = cv2.imread(extract_frames(src, [0.5], d, "m", mirror=True)[0])
        assert np.abs(a[:, ::-1].astype(int) - b.astype(int)).mean() < 6   # JPEG noise only


def test_prompt_mentions_direction_and_single_body():
    p = build_edit_prompt(HUMAN, ANIMAL, make_timeline(10, HUMAN))
    assert "left to right, facing the same way" in p and "ONE body" in p


def test_old_plans_without_facing_still_load():
    d = HUMAN.model_dump()
    d.pop("facing")
    assert HumanAnalysis.model_validate(d).facing == "unclear"


from morph.generative import keyframes as kf  # noqa: E402
from morph.generative.anatomy import MorphAnatomy, PartMapping, Stage  # noqa: E402

ANAT = MorphAnatomy(
    part_mapping=[PartMapping(human_part="arms", animal_part="forelegs", how_it_changes="lengthen"),
                  PartMapping(human_part="feet", animal_part="hind paws", how_it_changes="heel lifts into hock")],
    stages=[Stage(percent=25, description="S25."), Stage(percent=50, description="S50."),
            Stage(percent=75, description="S75.")],
    gait_handoff="HANDOFF.", gait_return="RETURN.", avoid=["extra limbs"])


def test_min_transition_widens_short_morphs():
    short = HUMAN.model_copy(update=dict(morph_in_start_s=2.0, full_animal_s=3.2,
                                         morph_out_start_s=6.0, full_human_s=7.2))
    tl = make_timeline(11, short, min_transition=2.5)
    assert tl.full_animal - tl.morph_in >= 2.49 and tl.full_human - tl.morph_out >= 2.49
    assert 0 < tl.morph_in < tl.full_animal < tl.morph_out < tl.full_human < 11


def test_schedule_and_segment_prompts():
    tl = make_timeline(10, HUMAN)
    keys = kf.schedule(tl, 6)
    assert [k.percent for k in keys] == [0, 50, 100, 100, 50, 0]
    assert [k.time for k in keys] == [2.0, 3.0, 4.0, 7.0, 8.0, 9.0]
    segs = kf.plan_segments(keys, HUMAN, ANIMAL, ANAT)
    assert len(segs) == 5 and all(3 <= s.seconds <= 10 for s in segs)
    p_in1, p_in2, p_lion, p_out1, p_out2 = (s.prompt for s in segs)
    assert "S25." in p_in1 and "S50." not in p_in1 and "HANDOFF." in p_in1
    assert "S75." in p_in2 and "S25." not in p_in2
    assert "grey wolf throughout" in p_lion and "S50." not in p_lion
    assert "S75." in p_out1 and "RETURN." in p_out1 and "back" in p_out1
    assert "S25." in p_out2 and "fully human" in p_out2
    assert kf.segment_seconds(keys[2], keys[3], "auto") == 3
    assert len(kf.schedule(tl, 4)) == 4


def test_make_keyframes_order_and_inputs():
    """Animals are generated before hybrids, and each hybrid gets its own transition's animal."""
    with tempfile.TemporaryDirectory() as d:
        clip = os.path.join(d, "h.mp4")
        _make_video(clip, seconds=10)
        ref = os.path.join(d, "ref.jpg")
        cv2.imwrite(ref, np.zeros((8, 8, 3), np.uint8))
        _, png = cv2.imencode(".png", np.zeros((12, 16, 3), np.uint8))   # same 4:3 as the clip
        calls = []

        def create(**body):
            calls.append(body)
            return SimpleNamespace(output_image=SimpleNamespace(data=base64.b64encode(png.tobytes()).decode()))
        client = SimpleNamespace(interactions=SimpleNamespace(create=create))
        keys = kf.make_keyframes(client, kf.schedule(make_timeline(10, HUMAN), 6), clip, [ref],
                                 HUMAN, ANIMAL, ANAT, os.path.join(d, "kf"), "16:9", log=lambda m: None)
        assert all(os.path.exists(k.path) for k in keys)
        assert len(calls) == 4                                   # 2 animals + 2 hybrids
        prompts = [c["input"][0]["text"] for c in calls]
        assert "fully transformed" in prompts[0] and "same individual animal" in prompts[1]
        assert "50% of the way" in prompts[2] and "from the person into" in prompts[2]
        assert "back from the animal" in prompts[3]
        assert calls[0]["response_format"]["type"] == "image"
        # each hybrid's 2nd image is the animal keyframe of its own transition
        by = {k.name: k for k in keys}
        img = lambda c, i: base64.b64decode(c["input"][1 + i]["data"])  # noqa: E731
        assert img(calls[2], 1) == open(by["k2_animal"].path, "rb").read()
        assert img(calls[3], 1) == open(by["k3_animal"].path, "rb").read()
        kf.contact_sheet(keys, os.path.join(d, "sheet.jpg"))
        assert cv2.imread(by["k2_animal"].path).shape[:2] == (120, 160)   # resized to source


def test_trim_crops_wide_clip_to_16_9():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "wide.mp4")
        vw = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 594))
        for _ in range(10):
            vw.write(np.zeros((594, 1280, 3), np.uint8))
        vw.release()
        out = trim_video(src, os.path.join(d, "c.mp4"), crop_aspect="16:9")
        i = probe(out)
        assert abs(i.width / i.height - 16 / 9) < 0.01, (i.width, i.height)


def test_stitch_lengths():
    with tempfile.TemporaryDirectory() as d:
        clip = os.path.join(d, "h.mp4")
        _make_video(clip, seconds=10, fps=24)
        keys = kf.schedule(make_timeline(10, HUMAN), 4)          # anchors 2, 4, 7, 9 s
        segs = []
        for i in range(3):
            v = os.path.join(d, f"s{i}.mp4")
            _make_video(v, seconds=3, fps=24)
            segs.append(kf.Segment("a", "b", 3, "", video=v))
        out = kf.stitch(clip, keys, segs, os.path.join(d, "out.mp4"), (320, 180), 24, 10)
        info = probe(out)
        # 2 s head + 3 x (3 s - 1 frame) + (1 s tail - 1 frame)
        expected = 2 + 3 * (3 - 1 / 24) + (1 - 1 / 24)
        assert abs(info.duration - expected) < 0.15, info.duration
        assert (info.width, info.height) == (320, 180)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)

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
    tl = make_timeline(10, HUMAN)                       # 2, 4, 7, 9
    keys = kf.schedule(tl, (33, 67))
    assert [k.percent for k in keys] == [0, 33, 67, 100, 100, 67, 33, 0]
    assert [k.returning for k in keys] == [False] * 4 + [True] * 4
    assert keys[0].time == 2.0 and keys[3].time == 4.0 and keys[4].time == 7.0 and keys[7].time == 9.0
    assert all(a.time <= b.time for a, b in zip(keys, keys[1:]))
    assert len({k.name for k in keys}) == 8
    segs = kf.plan_segments(keys, HUMAN, ANIMAL, ANAT)
    assert len(segs) == 7 and all(3 <= s.seconds <= 10 for s in segs)
    p = [s.prompt for s in segs]
    assert "fully human" in p[0] and "33% transformed" in p[0] and "HANDOFF." in p[0]
    assert "67% transformed" in p[1] and "steadily and evenly" in p[1]
    assert "grey wolf throughout" in p[3] and "steadily" not in p[3]
    assert "back" in p[4] and "RETURN." in p[5] and "fully human" in p[6]
    four = kf.schedule(tl, ())
    assert [k.percent for k in four] == [0, 100, 100, 0]
    p0 = kf.plan_segments(four, HUMAN, ANIMAL, ANAT)[0].prompt
    assert "S25." in p0 and "S50." in p0 and "S75." in p0      # passes through every stage


def test_make_keyframes_chain():
    """Each keyframe is a step from the previous one; returning hybrids copy the forward ones."""
    with tempfile.TemporaryDirectory() as d:
        clip = os.path.join(d, "h.mp4")
        _make_video(clip, seconds=10)
        ref = os.path.join(d, "ref.jpg")
        cv2.imwrite(ref, np.zeros((8, 8, 3), np.uint8))
        calls = []

        def create(**body):
            calls.append(body)
            # each output is distinct so we can trace which keyframe was fed where
            im = np.full((12, 16, 3), len(calls) * 20, np.uint8)
            return SimpleNamespace(output_image=SimpleNamespace(
                data=base64.b64encode(cv2.imencode(".png", im)[1].tobytes()).decode()))
        client = SimpleNamespace(interactions=SimpleNamespace(create=create))
        keys = kf.make_keyframes(client, kf.schedule(make_timeline(10, HUMAN), (33, 67)), clip,
                                 [ref], HUMAN, ANIMAL, ANAT, os.path.join(d, "kf"), "16:9",
                                 log=lambda m: None)
        assert all(os.path.exists(k.path) for k in keys)
        assert len(calls) == 6                                   # 33, 67, 100, 100, 67, 33
        txt = [c["input"][0]["text"] for c in calls]
        assert "not yet transformed" in txt[0] and "33% transformed" in txt[0]
        assert "33% transformed into" in txt[1] and "67%" in txt[1]
        assert "complete grey wolf" in txt[2]
        assert "same individual" in txt[3]
        assert "transforming back" in txt[4] and "at 67%" in txt[4]
        assert "at 33%" in txt[5]
        by = {k.name: k for k in keys}
        img = lambda i, j: base64.b64decode(calls[i]["input"][1 + j]["data"])  # noqa: E731
        raw = lambda name: open(by[name].path, "rb").read()  # noqa: E731
        # image 2 is always the previous keyframe in the chain
        chain = [k.name for k in keys]
        for i in range(6):
            assert img(i, 1) == raw(chain[i]), i
        # returning hybrids get the forward hybrid of the same percentage as image 3
        assert img(4, 2) == raw("k02_in67") and img(5, 2) == raw("k01_in33")
        assert cv2.imread(by["k03_animal"].path).shape[:2] == (120, 160)   # resized to source
        kf.contact_sheet(keys, os.path.join(d, "sheet.jpg"))


def test_stitch_lengths():
    with tempfile.TemporaryDirectory() as d:
        clip = os.path.join(d, "h.mp4")
        _make_video(clip, seconds=10, fps=24)
        keys = kf.schedule(make_timeline(10, HUMAN), ())         # anchors 2, 4, 7, 9 s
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


def test_metrics_recorder():
    import json as _json
    from morph.generative.metrics import Metrics
    with tempfile.TemporaryDirectory() as d:
        m = Metrics(d, "run", {"x": 1})
        with m.step("keyframe", "k1", model="img") as rec:
            rec["usage"] = {"total_input_tokens": 10, "total_output_tokens": 5}
        with m.step("keyframe", "k2", model="img") as rec:
            rec["usage"] = {"total_input_tokens": 1, "total_output_tokens": 1}
        m.skipped("keyframe", "k3")
        try:
            with m.step("segment", "a->b", model="omni", requested_seconds=3):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        with m.step("segment", "b->c", model="omni", requested_seconds=4):
            pass
        s = m._summary()
        assert s["by_stage"]["keyframe"] == dict(count=3, ok=2, errors=0, reused=1,
                                                 seconds=s["by_stage"]["keyframe"]["seconds"],
                                                 mean_seconds=s["by_stage"]["keyframe"]["mean_seconds"])
        assert s["by_stage"]["segment"]["errors"] == 1
        assert s["tokens_by_model"]["img"] == {"total_input_tokens": 11, "total_output_tokens": 6}
        assert s["generated_video_seconds"] == 4 and s["images_generated"] == 2
        data = _json.load(open(os.path.join(d, "metrics.json")))
        assert data["runs"][0]["steps"][3]["error"].startswith("RuntimeError")
        # a second run on the same folder appends rather than overwrites
        m2 = Metrics(d, "run")
        with m2.step("stitch"):
            pass
        assert len(_json.load(open(os.path.join(d, "metrics.json")))["runs"]) == 2
        rows = open(os.path.join(d, "metrics.csv")).read().strip().splitlines()
        assert len(rows) == 1 + 6 and "input_tokens" in rows[0]


def _ramp_video(path, n, progress, size=(160, 90)):
    """Frames blending image A -> image B by progress[i] (0..1)."""
    # smooth gradient (survives the metric's downscale + blur, unlike pixel noise)
    a = np.repeat(np.tile(np.linspace(0, 255, size[0]), (size[1], 1))[..., None], 3, axis=2).astype(np.uint8)
    b = 255 - a
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24, size)
    for i in range(n):
        p = progress(i / (n - 1))
        vw.write((a * (1 - p) + b * p).astype(np.uint8))
    vw.release()
    return a, b


def test_segment_quality_detects_hold_then_pop():
    from morph.generative.metrics import segment_quality
    with tempfile.TemporaryDirectory() as d:
        a, b = _ramp_video(os.path.join(d, "even.mp4"), 72, lambda t: t)
        _ramp_video(os.path.join(d, "pop.mp4"), 72, lambda t: 0.0 if t < 0.8 else (t - 0.8) / 0.2)
        cv2.imwrite(os.path.join(d, "a.png"), a)
        cv2.imwrite(os.path.join(d, "b.png"), b)
        even = segment_quality(os.path.join(d, "even.mp4"), os.path.join(d, "a.png"), os.path.join(d, "b.png"))
        pop = segment_quality(os.path.join(d, "pop.mp4"), os.path.join(d, "a.png"), os.path.join(d, "b.png"))
        assert even["progress_late_frac"] < 0.45 and pop["progress_late_frac"] > 0.9, (even, pop)
        assert pop["progress_linearity_err"] > even["progress_linearity_err"] + 0.2
        assert pop["pop_ratio"] > even["pop_ratio"]
        assert even["endpoint_first_mad"] < 5 and even["endpoint_last_mad"] < 5


def test_join_quality_flags_jump():
    from morph.generative.metrics import join_quality
    with tempfile.TemporaryDirectory() as d:
        # smooth ramp for 2 s, then a hard jump at exactly 1 s
        # frame 24 (t = 24/47) is the first frame after the jump -> join between frames 23 and 24
        _ramp_video(os.path.join(d, "j.mp4"), 48,
                    lambda t: t * 0.3 + (0.5 if t >= 24 / 47 - 1e-9 else 0))
        j = join_quality(os.path.join(d, "j.mp4"), [1.0, 1.5], 24)
        assert j[0]["spike_ratio"] > 5 and j[1]["spike_ratio"] < 2, j


def test_no_clothing_effects_in_prompts():
    tl = make_timeline(10, HUMAN)
    keys = kf.schedule(tl, (33, 67))
    texts = [s.prompt for s in kf.plan_segments(keys, HUMAN, ANIMAL, ANAT)]
    texts += [kf.forward_step_prompt(HUMAN, ANIMAL, ANAT, 33, 0),
              kf.return_step_prompt(HUMAN, ANIMAL, ANAT, 33, 67, keys[1]),
              build_edit_prompt(HUMAN, ANIMAL, tl, anat=ANAT)]
    for t in texts:
        low = t.lower()
        assert "no tearing" in low and "torn" not in low and "tears in" not in low, t
    from morph.generative.anatomy import ANATOMY_INSTRUCTIONS, ANATOMY_VERSION
    assert ANATOMY_VERSION >= 2 and "no clothing effects" in ANATOMY_INSTRUCTIONS.lower()


def test_transitions_happen_mid_motion():
    from morph.generative.keyframes import mid_motion
    swing = HUMAN.model_copy(update=dict(action="swings hand-over-hand across monkey bars"))
    assert "middle of a swing" in mid_motion(swing)
    run = HUMAN.model_copy(update=dict(action="runs along a path"))
    assert "mid-stride" in mid_motion(run)
    other = HUMAN.model_copy(update=dict(action="climbs a rope"))
    assert "climbs a rope" in mid_motion(other)


def test_segment_retries_jump_cuts_and_keeps_smoothest():
    import tempfile
    from morph.generative import keyframes as kf
    from morph.generative.metrics import Metrics
    pops = iter([12.0, 3.0, 9.0])
    calls = []

    def fake_once(client, seg, k0, k1, out, aspect, res, model, metrics, attempt):
        calls.append(out)
        with open(out, "w") as f:
            f.write(f"attempt {attempt}")
        return dict(pop_ratio=next(pops), pop_at_s=1.0)

    real, kf._generate_once = kf._generate_once, fake_once
    try:
        with tempfile.TemporaryDirectory() as d:
            m = Metrics(None)
            seg = kf.Segment(start="a", end="b", seconds=3, prompt="p")
            k = kf.Keyframe(name="a", time=0, percent=0, path="x")
            dst = os.path.join(d, "s.mp4")
            kf.generate_segment(None, seg, k, k, dst, "16:9", "720p", metrics=m,
                                max_attempts=3, log=lambda *_: None)
            assert len(calls) == 2                      # stopped once a clean take arrived
            assert open(dst).read() == "attempt 2"
            assert m.run["quality"][-1]["attempt_pops"] == [12.0, 3.0]
    finally:
        kf._generate_once = real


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

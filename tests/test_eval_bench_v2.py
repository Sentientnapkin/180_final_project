"""CPU-only tests for Eval v2 (motion_eval, structural, schedule_eval, ingest_heldout). No model weights."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_bench import ingest_heldout as IH, motion_eval as ME, schedule_eval as SE, structural as ST  # noqa: E402


# ------------------------------------------------------------------ helpers
def textured(h=240, w=416, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(60):  # corners / blobs for the feature detector
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (x, y), int(rng.integers(3, 10)), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def pan_zoom(img, dx, dy, s):
    h, w = img.shape[:2]
    H = np.array([[s, 0, dx + (1 - s) * w / 2], [0, s, dy + (1 - s) * h / 2], [0, 0, 1]], float)
    return cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_REFLECT), H


# ------------------------------------------------------------------ motion_eval
def test_homography_recovery_on_background_only():
    big = textured(320, 560)
    a = big[40:280, 72:488].copy()
    b, H_true = pan_zoom(a, 7.0, -4.0, 1.03)
    # a "morphing foreground" blob that moves differently: excluded by the mask, so it cannot bias H
    fgm = np.zeros(a.shape[:2], bool)
    fgm[80:180, 160:260] = True
    a2, b2 = a.copy(), b.copy()
    a2[fgm] = 255
    b2[np.roll(fgm, 30, axis=1)] = 0
    r3 = ~ME.morph(fgm | np.roll(fgm, 30, axis=1), 6)
    ga, gb = cv2.cvtColor(a2, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b2, cv2.COLOR_RGB2GRAY)
    m = r3.astype(np.uint8) * 255
    H, k = ME.homography(ga, gb, m, m)
    assert k >= 20
    h, w = a.shape[:2]
    pts = np.float32([[20, 20], [w - 20, 20], [w - 20, h - 20], [20, h - 20], [w / 2, h / 2]]).reshape(-1, 1, 2)
    err = np.linalg.norm(cv2.perspectiveTransform(pts, H) - cv2.perspectiveTransform(pts, H_true), axis=-1)
    assert err.max() < 1.5, err


def test_camera_track_and_compensated_spill_static_scene_under_pan():
    """A pure camera pan of an unchanged scene: v1-style diff vs a mis-registered copy is large, camera-compensated
    spill (align + 1 px tolerance) is ~0; a real repaint outside the permitted region stays."""
    big = textured(300, 520, seed=3)
    n = 4
    src = np.stack([big[30:270, 40 + 4 * t:456 + 4 * t] for t in range(n)])
    allowed = np.zeros(src.shape[:3], bool)
    allowed[:, 90:160, 170:240] = True
    r3 = ~allowed
    cam = ME.camera_track(src, r3)
    assert np.allclose(cam["disp_px"], 4.0, atol=0.6)
    # output = source shifted by 2 px (registration drift, not a repaint)
    out = np.stack([big[30:270, 42 + 4 * t:458 + 4 * t] for t in range(n)])
    out_al, info = ME.align_out_to_src(out, src, r3)
    assert 1.0 < info["align_disp_px_mean"] < 3.0
    person = allowed.copy()
    nt = np.zeros_like(allowed)
    sp = ME.spill_cam(out_al, src, allowed, nt, height=70)
    assert sp["spill_cam_pct_max"] < 5.0
    # real repaint in R3, far from the body: must be counted
    rep = out_al.copy()
    rep[:, 10:60, 10:120] = 255 - rep[:, 10:60, 10:120]
    rep[:, 100:150, 180:230] = 0  # in-region change (denominator)
    sp2 = ME.spill_cam(rep, src, allowed, nt, height=70)
    assert sp2["spill_cam_pct_max"] > 30.0
    assert person.any()


def test_tolerant_absdiff_ignores_one_px_shift():
    img = textured(60, 80, seed=5)
    sh = np.roll(img, 1, axis=1)
    raw = np.abs(img.astype(int) - sh.astype(int)).max(-1)
    tol = ME.tolerant_absdiff(img, sh, 1)
    assert tol[:, 2:-2].mean() < 0.25 * raw[:, 2:-2].mean()


def test_nontarget_mask_marks_independent_mover():
    big = textured(260, 460, seed=7)
    n = 5
    src = np.stack([big[10:250, 20 + 3 * t:436 + 3 * t].copy() for t in range(n)])
    for t in range(n):  # another player crossing (independent of the camera)
        cv2.rectangle(src[t], (40 + 12 * t, 150), (70 + 12 * t, 220), (250, 250, 250), -1)
    person = np.zeros(src.shape[:3], bool)
    person[:, 60:140, 250:290] = True
    cam = ME.camera_track(src, ~ME.morph(person, 8))
    nt = ME.nontarget_mask(src, cam, person, height=80)
    assert nt[2, 185, 60:90].mean() > 0.5
    assert not nt[2][person[2]].any()


# ------------------------------------------------------------------ structural
def quad(h=200, w=320, heads=1, legs=4, rider=False, x0=60):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (x0, 80), (x0 + 160, 130), 1, -1)  # torso
    for i in range(legs):
        lx = x0 + 5 + i * (150 // max(legs - 1, 1))
        cv2.rectangle(m, (lx, 130), (lx + 8, 185), 1, -1)
    cv2.circle(m, (x0 + 170, 70), 22, 1, -1)  # head at the front
    if heads == 2:
        cv2.circle(m, (x0 - 5, 68), 20, 1, -1)  # second head at the back
    if rider:
        cv2.rectangle(m, (x0 + 60, 25), (x0 + 85, 80), 1, -1)
        cv2.circle(m, (x0 + 72, 18), 10, 1, -1)
    return m.astype(bool)


def human(h=200, w=320, x0=140):
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (x0, 30), 14, 1, -1)
    cv2.rectangle(m, (x0 - 14, 44), (x0 + 14, 110), 1, -1)
    cv2.line(m, (x0 - 6, 110), (x0 - 30, 185), 1, 9)  # striding legs
    cv2.line(m, (x0 + 6, 110), (x0 + 30, 185), 1, 9)
    return m.astype(bool)


def test_structural_single_bodies_pass():
    for m in (quad(), human()):
        f = ST.frame_features(m, height=170)
        assert not f["two_peaks"] and not f["mass_split"] and not f["multi_body"] and not f["extra_legs"], f
    stack = np.stack([quad(x0=50 + t) for t in range(8)])
    assert not ST.detect(stack, 170)["flag"]


def test_structural_abstains_on_repainted_region():
    allowed = np.zeros((8, 200, 320), bool)
    allowed[:, 20:190, 30:300] = True
    blob = allowed.copy()  # fg = the whole permitted region (background re-rendered): not a body
    blob[:, 20:60, 30:120] = False
    blob[:, 20:60, 200:300] = False
    r = ST.detect(blob, 170, allowed=allowed)
    assert not r["flag"] and r["abstain_frames"] == list(range(8))


def test_structural_two_heads_and_rider_split():
    f2 = ST.frame_features(quad(heads=2), height=170)
    assert f2["two_peaks"]
    fr = ST.frame_features(quad(rider=True), height=170)
    assert fr["two_peaks"] and fr["tower"]
    assert not ST.frame_features(quad(), height=170)["tower"]
    fl = ST.frame_features(quad(legs=7), height=170)
    assert fl["extra_legs"]


def test_structural_side_by_side_bodies_and_persistence():
    m = human(x0=90) | human(x0=230)
    f = ST.frame_features(m, height=170)
    assert f["multi_body"] or f["mass_split"]
    n = 10
    stack = np.stack([quad() for _ in range(n)])
    stack[4:6] = np.stack([quad(heads=2)] * 2)  # 2-frame blip: below MIN_RUN, ignored
    r = ST.detect(stack, 170)
    assert not r["flag"]
    stack[4:8] = np.stack([quad(heads=2)] * 4)  # 4 consecutive frames: flagged, frames located
    r = ST.detect(stack, 170)
    assert r["flag"] and r["bad_runs"] == [(4, 7)] and "two_peaks" in r["fired"]


def test_peaks_with_prominence():
    y = np.array([0, 5, 2, 2, 8, 1, 0], float)
    pk = dict(ST.peaks_with_prominence(y))
    assert pk[4] == pytest.approx(8.0) and pk[1] == pytest.approx(3.0)


def test_clean_mask_cuts_reflection():
    m = np.zeros((100, 100), bool)
    m[20:60, 30:70] = True
    m[62:90, 30:70] = True  # mirrored reflection below the ground line
    c = ST.clean_mask(m, foot_y=59, height=40)
    assert c[:60].sum() > 0 and c[65:].sum() == 0


# ------------------------------------------------------------------ schedule_eval
SPECS = ["h2a:6,22", "h2a:16,32", "h2a:26,42"]  # Early / Centered / Late


def test_schedule_ordering_good_model():
    curves = [SE.synthetic_curve(s, 49, lag=1, noise=0.03, seed=i) for i, s in enumerate(SPECS)]
    r = SE.score_counterfactual(curves, SPECS, ["early", "centered", "late"])
    assert r["order"] == ["early", "centered", "late"]
    assert r["monotonic"] and r["monotonic_mid"] and not r["timing_collapse"]
    assert 0.8 < r["shift_gain"] < 1.2
    assert r["mean_abs_boundary_error"] <= 4


def test_schedule_timing_collapse_detected():
    one = SE.synthetic_curve("h2a:16,32", 49, noise=0.02, seed=0)
    curves = [one + 0.01 * i for i in range(3)]  # the model renders the same timing for every request
    r = SE.score_counterfactual(curves, SPECS)
    assert r["timing_collapse"] and not r["monotonic"]
    assert abs(r["shift_gain"]) < 0.2


def test_schedule_order_swap_not_monotonic():
    curves = [SE.synthetic_curve(SPECS[2], 49), SE.synthetic_curve(SPECS[1], 49), SE.synthetic_curve(SPECS[0], 49)]
    r = SE.score_counterfactual(curves, SPECS)
    assert not r["monotonic"] and r["shift_gain"] < 0


def test_schedule_never_reaches_is_not_monotonic():
    curves = [SE.synthetic_curve(s, 49, amp=0.3) for s in SPECS]
    r = SE.score_counterfactual(curves, SPECS)
    assert not r["monotonic"]


def test_schedule_rejects_bad_input():
    with pytest.raises(ValueError):
        SE.score_counterfactual([np.zeros(49)], ["h2a:6,22"])
    with pytest.raises(ValueError):
        SE.score_counterfactual([np.zeros(49), np.zeros(40)], SPECS[:2])


# ------------------------------------------------------------------ held-out manifest
def test_heldout_manifest_validation(tmp_path):
    frozen = IH.frozen_hyperparameters()
    spec = {"version": 1, "frozen": frozen, "frozen_sha256": IH.digest(frozen),
            "tuning_sources": [{"id": "beach49", "fingerprint": "aaaa"}],
            "heldout": [{"id": "lsu_hl1", "fingerprint": "bbbb", "task": "x/task.npz", "status": "task_ready"}]}
    IH.validate_spec(spec)  # ok
    bad = json.loads(json.dumps(spec))
    bad["heldout"][0]["fingerprint"] = "aaaa"  # leak: held-out shares a tuning source
    with pytest.raises(ValueError, match="overlap"):
        IH.validate_spec(bad)
    drift = json.loads(json.dumps(spec))
    drift["frozen"]["schema_T"]["spill_pct"] = 7.0
    with pytest.raises(ValueError, match="frozen"):
        IH.validate_spec(drift)
    man = {"clips": [{"id": "c1", "heldout_id": "lsu_hl1", "path": "a.mp4", "schedule": "h2a:14,52",
                      "animal": "tiger", "refs": ["k0.png@80"]}]}
    IH.validate_manifest(man, spec)
    man["clips"][0]["heldout_id"] = "beach49"
    with pytest.raises(ValueError):
        IH.validate_manifest(man, spec)
    man["clips"][0].update(heldout_id="lsu_hl1", schedule="zz:1")
    with pytest.raises(ValueError):
        IH.validate_manifest(man, spec)

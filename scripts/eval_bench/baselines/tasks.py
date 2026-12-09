"""Matched-conditioning task specs for the fair baseline benchmark (credibility run, Step 2).

Every arm of a task sees the SAME source window, the same human-endpoint source locks, the same keyframe images at
the same output frames (arms that use keys), the same prompt text / negative and the same seeds 0-3. Scoring uses
the same bench task, schedule and CLIP reference as Agent E's Step 1 finals (eval_bench/credibility.py), so the
numbers are comparable with the football finals table.

Keyframes are the frozen recipes' own images, verified against the bundles' locked pixels (mean |diff| <= 2 on the
locked non-background pixels, except tex k1: 6.8, because plate_fill rewrote that frame's surround):
  beach  frontier_r2 hf_soft_k4t50 <- keyframes_halfface/k0..k5 (k0 / k5 = source f0 / f48)
  cal    c4 (keyseed 1)            <- keyframes/k0..k5 (picked *_p_s1); built time-reversed, here in output time
  tex    b6                        <- keyframes/candidates k0_plate_s0, k1_plate_s0, k2_source_q_s0,
                                      k3_source_q_s0_st0.75, k4_source_s1_st0.6 (+ k5 = source f80)
"""
from pathlib import Path

WORK = Path("/data/backups/rganapa/Sebastian")
MR = WORK / "morph_runs"
OUT = MR / "eval_framework/credibility_run/step2_fair_baselines"
FB = MR / "football/renders"
FR2 = MR / "visual_experiments/frontier_r2"
FCFG = MR / "visual_experiments/frontier/cfg"
SEEDS = (0, 1, 2, 3)
EXTRA_B5_SEEDS = tuple(range(4, 16))  # equal-wall-clock view only
ARMS = ("B0", "B1", "B2", "B3", "B4", "B5")
ARM_NAMES = {
    "B0": "cross-dissolve control", "B1": "FLF2V chain over the same keys", "B2": "vanilla VACE + temporal locks + ref",
    "B3": "vanilla VACE + our keyframes", "B4": "Ours full40", "B5": "Ours lx2v4+compile",
}


def _txt(p):
    return Path(p).read_text().strip("\n")


def _fb_prompts(shot):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "football"))
    from fb_shots import video_prompts
    return video_prompts(shot)


def _beach():
    kd = FR2 / "beach/keyframes_halfface"
    return dict(
        name="beach", n=49, animal="lion", direction="runner->lion->runner",
        task=MR / "inputs_mirror/repo/data/study/replacement-beach-panther/task.npz",
        schedule="sched_sym_242", score_refs=[str(MR / "visual_experiments/beach_ceiling/ref_lion_white.png")],
        b2_ref=MR / "visual_experiments/beach_ceiling/ref_lion_white.png",
        human_lock=list(range(0, 5)) + list(range(44, 49)),
        keys={13: kd / "k1.png", 21: kd / "k2.png", 28: kd / "k3.png", 37: kd / "k4.png"},
        flf_anchors=[(0, None), (13, kd / "k1.png"), (21, kd / "k2.png"), (28, kd / "k3.png"), (37, kd / "k4.png"),
                     (48, None)],  # None = the source frame
        animal_key=(21, kd / "k2.png"),
        prompt=lambda: _txt(FCFG / "prompt_m_orig.txt"), negative=lambda: _txt(FR2 / "cfg/neg_hair.txt"),
        flf_segments=None,  # run_chained_morph's beach segment guidance
        defenders=False)


def _cal():
    kd = FB / "cal_hl1_81w/keyframes"
    return dict(
        name="cal", n=81, animal="golden bear", direction="player->golden bear", shot="cal_hl1_81w",
        bundle=FB / "cal_hl1_81w/bundles/c4",
        task=FB / "cal_hl1_81w/assets/task.npz", schedule="h2a:14,52",
        score_refs=[f"{kd / 'k0.png'}@80"], b2_ref=None,
        human_lock=list(range(0, 5)),
        keys={16: kd / "k4.png", 28: kd / "k3.png", 44: kd / "k2.png", 68: kd / "k1.png", 80: kd / "k0.png"},
        flf_anchors=[(0, None), (16, kd / "k4.png"), (28, kd / "k3.png"), (44, kd / "k2.png"), (68, kd / "k1.png"),
                     (80, kd / "k0.png")],
        animal_key=(80, kd / "k0.png"),
        prompt=lambda: _fb_prompts("cal_hl1_81w")[1], negative=lambda: _fb_prompts("cal_hl1_81w")[3],
        flf_segments="h2a", defenders=False)


def _tex():
    kd = FB / "tex_hl1_81w/keyframes"
    c = kd / "candidates"
    return dict(
        name="tex", n=81, animal="longhorn", direction="longhorn->player", shot="tex_hl1_81w",
        bundle=FB / "tex_hl1_81w/bundles/b6",
        task=FB / "tex_hl1_81w/assets/task.npz", schedule="a2h:18,60",
        score_refs=[f"{kd / 'k0.png'}@0"], b2_ref=None,
        human_lock=list(range(76, 81)),
        keys={0: c / "k0_plate_s0.png", 16: c / "k1_plate_s0.png", 36: c / "k2_source_q_s0.png",
              48: c / "k3_source_q_s0_st0.75.png", 60: c / "k4_source_s1_st0.6.png"},
        flf_anchors=[(0, c / "k0_plate_s0.png"), (16, c / "k1_plate_s0.png"), (36, c / "k2_source_q_s0.png"),
                     (48, c / "k3_source_q_s0_st0.75.png"), (60, c / "k4_source_s1_st0.6.png"), (80, None)],
        animal_key=(0, c / "k0_plate_s0.png"),
        prompt=lambda: _fb_prompts("tex_hl1_81w")[1], negative=lambda: _fb_prompts("tex_hl1_81w")[3],
        flf_segments="a2h", defenders=True)


TASKS = {"beach": _beach(), "cal": _cal(), "tex": _tex()}


def flf_segment_guidance(t):
    """5 per-segment FLF2V prompt suffixes (beach: run_chained_morph's own)."""
    if t["flf_segments"] is None:
        return None
    a = t["animal"]
    if t["flf_segments"] == "h2a":
        return [f"The single football player begins transforming into a {a} while running.",
                f"The single partly transformed body grows {a} fur and drops lower.",
                f"The single body becomes mostly {a}, one continuous body, nobody on its back.",
                f"The single {a} body completes the change into a galloping {a}.",
                f"The same single {a} keeps galloping at full speed."]
    return [f"The same single {a} gallops at full speed.",
            f"The single {a} begins rising onto two legs, its fur receding.",
            "The single partly transformed body becomes mostly a football player, one continuous body.",
            "The body completes the change into one single football player.",
            "The same single football player keeps running with the ball."]


def run_dir(task, arm, seed):
    return OUT / task / f"{arm}_s{seed}"

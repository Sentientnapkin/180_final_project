"""Per-shot football morph config: mascot, kit, keyframe frames / views, lock groups and J-3way prompts."""
from pathlib import Path

ROOT = Path("/data/backups/rganapa/Sebastian/morph_runs/football")
RENDERS = ROOT / "renders"

ANIMAL_TEXT = {  # (long description for edits, short noun, fur words)
    "husky": ("a photorealistic Siberian husky dog with a thick grey and white coat, pointed ears and a curled bushy tail",
              "husky", "grey and white"),
    "golden bear": ("a photorealistic golden-brown grizzly bear with thick fur and a heavy muscular build",
                    "grizzly bear", "golden-brown"),
    "tiger": ("a photorealistic Bengal tiger with bright orange fur and bold black stripes", "tiger", "orange striped"),
    "longhorn": ("a photorealistic Texas longhorn steer with a burnt-orange and white hide and very long, wide, curved "
                 "horns", "longhorn steer", "burnt-orange"),
    "mountain lion": ("a photorealistic mountain lion (cougar) with a plain tawny coat and a long tail",
                      "mountain lion", "tawny"),
    "bulldog": ("a photorealistic stocky white and brindle English bulldog with a wrinkled face and muscular chest",
                "bulldog", "white and brindle"),
}

# views: per key k0..k4 a phrase for the subject's orientation; "mirror" keys are edited on the h-flipped frame
SHOTS = {
    "uw_hl1": dict(
        animal="husky", team="Washington",
        kit="a purple number 1 jersey, gold football pants and a gold helmet",
        idx=(0, 10, 20, 28, 36, 48), key_frames="0-4,10,20,28,36,44-48", timing="16,44",
        views={0: "side view, head on the right, sprinting to the right", 1: "side view, head on the right, sprinting to the right",
               2: "three-quarter view, running to the right and turning toward the camera",
               3: "three-quarter front view, running toward the camera", 4: "front view, running toward the camera"},
        mirror=(), scene="a sunny college football field with green turf, white yard lines and a purple sideline wall",
        facing="right"),
    "cal_hl1": dict(
        animal="golden bear", team="Cal",
        kit="a navy blue number 15 jersey with gold trim, navy football pants and a gold helmet",
        idx=(0, 10, 20, 28, 36, 48), key_frames="0-4,10,20,28,36,44-48", timing="16,44",
        views={k: "side view, head on the right, running to the right" for k in range(5)},
        mirror=(), scene="a sunny college football field with green turf, white yard lines and a gold end zone",
        facing="right"),
}

KEEP = ("Keep the camera, framing, football field turf, yard lines, sideline, crowd and any other player unchanged. "
        "Bright afternoon sunlight, crisp contact shadow on the grass. Photorealistic broadcast sports photo.")


def key_prompt(shot, k):
    s = SHOTS[shot]
    if s.get("twoway"):
        return key_prompt_rt(shot, k)
    desc, short, fur = ANIMAL_TEXT[s["animal"]]
    view = s["views"][k]
    if k in (0, 1):
        return (f"Inside the masked area add exactly one {desc}, {view} across the green football field in a full "
                f"four-legged gallop, all four legs visible, paws on the grass. Only the animal: no person, no helmet, "
                f"no jersey. ")
    if k == 2 and s.get("oneway81") and s.get("reverse"):
        return (f"Inside the masked area add {desc}, {view}, coming down from its hind legs onto all fours: its body "
                f"tilted, its front paws reaching for the grass, mid-stride. Only the animal: one single animal body, "
                f"no person, no helmet, no jersey, no rider. ")
    if k == 2 and s.get("oneway81"):
        return (f"Inside the masked area add {desc}, {view}, REARING UP onto its hind legs: its body "
                f"tilted upright, its back paws on the grass and its front paws lifted off the ground, its head up. "
                f"Only the animal: one single animal body, no person, no helmet, no jersey, no rider. ")
    if k == 3 and s.get("oneway81"):
        return (f"Inside the masked area add exactly one football player, {view}, upright on two legs mid-stride: "
                f"{s['kit']}, the whole head and helmet visible with a human face, a short thick {fur} {short} fur "
                f"ruff around his neck and collar, {fur} fur covering his forearms and hands. Not a {short} head: a "
                f"human face. One head, one torso, a single body only. ")
    if k == 2:
        return (f"Inside the masked area add exactly one creature caught early in transforming from a {short} into a "
                f"football player, {view}: a {short} head and {fur} fur, the body rising from all fours onto two legs, "
                f"{s['kit']} starting to form over the fur. One head, one torso, a single body only. ")
    if k == 3:
        return (f"Inside the masked area add exactly one creature halfway between a {short} and a football player, "
                f"{view}, upright on two legs mid-stride: a {short} head, {fur} fur on the arms and neck, wearing "
                f"{s['kit']}. One head, one torso, a single body only. ")
    return (f"Inside the masked area add exactly one football player still finishing his transformation from a "
            f"{short}, {view}: {s['kit']}, thick {fur} {short} fur still covering his neck, forearms and hands, "
            f"furry {short} ears poking out from the helmet, cleats mid-stride on the grass. The whole head and "
            f"helmet are visible. One head, one torso, a single body only. ")


def video_prompts(shot):
    """-> prompt_h, prompt_m, prompt_a, negative for the J-3way render."""
    s = SHOTS[shot]
    if s.get("twoway"):
        return video_prompts_rt(shot)
    desc, short, fur = ANIMAL_TEXT[s["animal"]]
    cam = f"Broadcast sports camera panning to follow the play on {s['scene']}, natural motion blur."
    h = (f"One single figure only: a {s['team']} football player in {s['kit']} carries the ball, running at full "
         f"speed. {cam}")
    move = ("dropping from two legs onto a four-legged gallop" if s.get("reverse")
            else "rising from a four-legged gallop onto two legs")
    m = (f"One single body only, mid-transformation: the same running {short} {move}, its {fur} fur receding and its "
         f"shoulders, arms and legs lengthening into one football player in {s['kit']}, one continuous body in one "
         f"place, nobody on its back, no second figure, its tail shrinking away into the body. {cam}")
    a = (f"One single animal only: {desc} sprints in a natural four-legged gallop, paws pounding the turf. {cam}")
    neg = ("two bodies, second animal, person riding an animal, rider, duplicate head, detached limbs, transparent "
           "ghost, fur cape, trailing fur, tail on a person, animal lying on the ground, pasted cutout, sideways sliding paws, cartoon, mascot costume, extra players, long red hair, "
           "flowing hair, wig")
    return h, m, a, neg


# 13 latent slots (49 f): slot 0 = f0, slot s = frames 4s-3..4s. Animal through f16, ramp to player by f44.
J3_ONEWAY = [[0, 0, 1]] * 5 + [[0, 0.3, 0.7], [0.05, 0.55, 0.4], [0.15, 0.6, 0.25], [0.35, 0.55, 0.1],
                                [0.6, 0.4, 0.0], [0.8, 0.2, 0.0], [0.95, 0.05, 0.0], [1, 0, 0]]
ENDPOINT_ONEWAY = "0,0,0,0,0,0,0,0,0,0,0,0,1"  # latent-anchor only the last slot (f45-48) to the real frames


# ---------------- round trip (player -> animal -> player, 81 f), the frontier's two-way beach recipe -------------
# 21 latent slots (slot s = f4s-3..4s). Real player f0-4, outbound morph ~f5-28, animal ~f29-48, return ~f49-72,
# player f73-80 (pixel-locked to the real frames from f76 in fb_post). Smooth w_m ramps (frontier j3_k1smooth style).
J3_RT81 = [[1, 0, 0], [1, 0, 0], [0.8, 0.2, 0], [0.55, 0.4, 0.05], [0.3, 0.55, 0.15], [0.15, 0.55, 0.3],
           [0.05, 0.4, 0.55], [0, 0.2, 0.8], [0, 0.05, 0.95], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0.1, 0.9],
           [0, 0.3, 0.7], [0.05, 0.5, 0.45], [0.15, 0.6, 0.25], [0.35, 0.55, 0.1], [0.6, 0.4, 0], [0.85, 0.15, 0],
           [1, 0, 0], [1, 0, 0]]
J3_RT81_LATE = [[1, 0, 0]] * 4 + [[0.8, 0.2, 0], [0.55, 0.4, 0.05], [0.3, 0.55, 0.15], [0.15, 0.55, 0.3],
                                  [0.05, 0.4, 0.55], [0, 0.15, 0.85], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0.15, 0.85],
                                  [0, 0.35, 0.65], [0.1, 0.55, 0.35], [0.3, 0.55, 0.15], [0.6, 0.4, 0], [0.85, 0.15, 0],
                                  [1, 0, 0], [1, 0, 0]]  # morph starts ~f13 (late break-out)
ENDPOINT_RT81 = ",".join(["1", "1"] + ["0"] * 18 + ["1"])  # slot-11-style fix scaled to 81 f: slots 0-1 + last only
RT81 = dict(twoway=True, idx=(0, 16, 32, 44, 60, 80), key_frames="0-4,16,32,44,60,76-80", timing="4,30,46,72",
            key_top="0.70,0.85,0.85,0.75", k1_erode_px=12)


def rt_shot(animal, team, kit, view, scene, facing, **kw):
    return {**RT81, "animal": animal, "team": team, "kit": kit, "views": {k: view for k in range(5)}, "mirror": (),
            "scene": scene, "facing": facing, **kw}


UW81_VIEWS = {1: "three-quarter view, running to the right", 2: "side view, head on the right, running to the right",
              3: "three-quarter front view, running toward the camera",
              4: "three-quarter rear view, running to the right away from the camera"}
SHOTS.update({
    "uw_hl1_81": rt_shot("husky", "Washington", "a purple number 1 jersey, gold football pants and a gold helmet",
                         "side view, head on the right, running to the right",
                         "a sunny college football field with green turf, white yard lines and a purple sideline wall",
                         "right"),
    "cal_hl1_81": rt_shot("golden bear", "Cal",
                          "a navy blue number 15 jersey with gold trim, navy football pants and a gold helmet",
                          "side view, head on the right, running to the right",
                          "a sunny college football field with green turf, white yard lines and a gold end zone",
                          "right", idx=(0, 24, 36, 48, 62, 80), key_frames="0-4,24,36,48,62,76-80",
                          timing="12,34,50,72", j3=J3_RT81_LATE),  # carrier in a pile until ~f12
    "lsu_hl1_81": rt_shot("tiger", "LSU", "a white number 8 jersey with gold trim, gold football pants and a gold helmet",
                          "side view, head on the right, running to the right",
                          "a college football field at night under stadium lights, green turf and a crimson end zone",
                          "right"),
    "psu_hl1_81": rt_shot("mountain lion", "Penn State",
                          "a white number 23 jersey with navy numbers, white football pants and a white helmet",
                          "side view, head on the right, running to the right along the sideline",
                          "a college football field with green turf, white yard lines and a sideline crowd", "right"),
    "uga_hl3_81": rt_shot("bulldog", "Georgia",
                          "a red number 19 jersey, white football pants and a red helmet with a black G",
                          "three-quarter rear view, running to the right away from the camera",
                          "a college football field with green turf, white yard lines and a red and white end zone",
                          "right"),
})


def key_prompt_rt(shot, k):
    s = SHOTS[shot]
    desc, short, fur = ANIMAL_TEXT[s["animal"]]
    view = s["views"][k]
    if k in (2, 3):
        return (f"Inside the masked area add exactly one {desc}, {view} across the green football field in a full "
                f"four-legged gallop, all four legs visible, paws on the grass. Only the animal: no person, no helmet, "
                f"no jersey. ")
    if k == 1:
        return (f"Inside the masked area add exactly one football player caught early in transforming into a {short}, "
                f"{view}: {s['kit']}, his torso pitching forward and low toward the grass, {fur} fur spreading over his "
                f"arms and neck, hands thickening into large {short} paws, a {short} muzzle pushing out from the "
                f"helmet, legs still human mid-stride. One head, one torso, a single body only. ")
    return (f"Inside the masked area add exactly one football player almost fully transformed back from a {short}, "
            f"{view}, upright running stride: {s['kit']}, the whole head and helmet visible, a half-human face with "
            f"a {short}'s muzzle and nose, short {fur} fur on the cheeks, neck and forearms, his hands still thick "
            f"and furred, cleats mid-stride on the grass. No long hair. One head, one torso, a single body only. ")


def video_prompts_rt(shot):
    s = SHOTS[shot]
    desc, short, fur = ANIMAL_TEXT[s["animal"]]
    cam = f"Broadcast sports camera panning to follow the play on {s['scene']}, natural motion blur."
    h = (f"One single figure only: a {s['team']} football player in {s['kit']} carries the ball, running at full "
         f"speed. {cam}")
    m = (f"One single creature only, visibly part {short}: a {short} muzzle and {fur} fur on a football player's "
         f"body in {s['kit']}, thick furred forearms and paws, the body shifting between an upright run and a low "
         f"four-legged gallop at full speed. {cam}")
    a = (f"One single animal only: {desc} sprints in a natural four-legged gallop, paws pounding the turf. {cam}")
    neg = ("two bodies, second animal, person riding an animal, rider, man next to an animal, duplicate head, "
           "detached limbs, transparent ghost, pasted cutout, sideways sliding paws, cartoon, mascot costume, "
           "extra players, long red hair, flowing hair, wig")
    return h, m, a, neg

SHOTS["uw_hl1_81"]["views"] = {0: UW81_VIEWS[1], **UW81_VIEWS}


# ---------------- one-way 81 f windows (<id>_81w): the user's final plan ----------------------------------------
# ANIMAL -> HUMAN: animal keyframe locked on f0-4, animal through ~f28, transition ~f30-62, real frames f76-80 locked
# (the play continues as real footage after the window). reverse=True (psu): HUMAN -> ANIMAL, the same one-way
# bundle built on the time-reversed task and flipped back (real f0-4 locked, animal at the end = the TD).
# Keys k0..k5 are in one-way ROLE order (k0 animal ... k5 real); `idx` / `key_frames` are in forward time for
# animal -> human and are mirrored (f -> n-1-f) by fb_render / fb_keyframes for reverse shots.
J3_OW81 = ([[0, 0, 1]] * 7 + [[0, 0.15, 0.85], [0, 0.35, 0.65], [0.05, 0.5, 0.45], [0.15, 0.6, 0.25],
                               [0.3, 0.55, 0.15], [0.5, 0.45, 0.05], [0.7, 0.3, 0], [0.85, 0.15, 0], [0.95, 0.05, 0]]
           + [[1, 0, 0]] * 5)
# slower, earlier ramp to match fb_plate_fill --t0 18 --t1 52 (animal f0-16, transition f17-60, player from f61)
J3_OW81_SLOW = ([[0, 0, 1]] * 5 + [[0, 0.1, 0.9], [0, 0.25, 0.75], [0, 0.4, 0.6], [0.05, 0.5, 0.45], [0.1, 0.6, 0.3],
                                    [0.2, 0.6, 0.2], [0.35, 0.55, 0.1], [0.5, 0.45, 0.05], [0.65, 0.35, 0],
                                    [0.8, 0.2, 0], [0.9, 0.1, 0]] + [[1, 0, 0]] * 5)
# animal held longer (role f0-28), ramp role f29-68: cal H2A (bear fully formed before the score)
J3_OW81_LATE = ([[0, 0, 1]] * 7 + [[0, 0.1, 0.9], [0, 0.25, 0.75], [0, 0.4, 0.6], [0.05, 0.5, 0.45], [0.1, 0.6, 0.3],
                                    [0.2, 0.6, 0.2], [0.35, 0.55, 0.1], [0.55, 0.45, 0], [0.75, 0.25, 0], [0.9, 0.1, 0]]
                + [[1, 0, 0]] * 4)
J3_PRESETS = {"ow81": J3_OW81, "slow": J3_OW81_SLOW, "late": J3_OW81_LATE}
ENDPOINT_OW81 = ",".join(["0"] * 20 + ["1"])  # one-way fix scaled to 21 slots: anchor only the real (last) slot
OW81 = dict(oneway81=True, idx=(0, 16, 36, 48, 60, 80), key_frames="0-4,16,36,48,60,76-80", timing="30,62",
            key_top="1,0.85,0.85,0.5", k1_erode_px=12, j3=J3_OW81, endpoint=ENDPOINT_OW81)  # beach R2 winners


def ow_shot(animal, team, kit, views, scene, facing, **kw):
    v = views if isinstance(views, dict) else {k: views for k in range(5)}
    return {**OW81, "animal": animal, "team": team, "kit": kit, "views": v, "mirror": (), "scene": scene,
            "facing": facing, **kw}


SIDE_R = "side view, head on the right, running to the right"
SIDE_L = "side view, head on the left, running to the left"
SHOTS.update({
    "uw_hl1_81w": ow_shot("husky", "Washington", "a purple number 1 jersey, gold football pants and a gold helmet",
                          SIDE_L, "a sunny college football field with green turf, white yard lines and a purple "
                          "sideline wall", "left"),
    "cal_hl1_81w": ow_shot("golden bear", "Cal",
                           "a navy blue number 15 jersey with gold trim, navy football pants and a gold helmet", SIDE_R,
                           "a sunny college football field with green turf, white yard lines and a gold end zone",
                           "right"),
    "lsu_hl1_81w": ow_shot("tiger", "LSU", "a white number 8 jersey with gold trim, gold football pants and a gold helmet",
                           SIDE_R, "a college football field at night under stadium lights, green turf and a crimson "
                           "end zone", "right"),
    "uga_hl3_81w": ow_shot("bulldog", "Georgia", "a red number 19 jersey, white football pants and a red helmet with a "
                           "black G", "three-quarter rear view, running to the right away from the camera",
                           "a college football field with green turf, white yard lines and a red and white end zone",
                           "right"),
    "tex_hl1_81w": ow_shot("longhorn", "Texas", "a white number 16 jersey with burnt-orange numbers, white football "
                           "pants and a white helmet", "three-quarter front view, running toward the camera",
                           "an indoor stadium college football field with green turf and a packed crowd", "left"),
    "psu_hl1_81w": ow_shot("mountain lion", "Penn State",
                           "a white number 23 jersey with navy numbers, white football pants and a white helmet",
                           SIDE_R + " along the sideline", "a college football field with green turf, white yard "
                           "lines and a sideline crowd", "right", reverse=True),
})


def oneway_like(shot):
    s = SHOTS[shot]
    return s.get("oneway81") or not s.get("twoway")

# phase Q (uw round 2): rearing key earlier (f32) and the near-real key later (f52) -> a 20-frame transition
SPREAD = dict(idx=(0, 16, 32, 52, 64, 80), key_frames="0-4,16,32,52,64,76-80")
# SHOTS["uw_hl1_81w"].update(SPREAD)  # tried as uw b6: worse (early, blurry, trailing husky) -> b5 layout kept

# psu (reversed): the k0 lion lock is empty on the 2nd reversed frame (camera move) -> lock k0 on the last frame only
SHOTS["psu_hl1_81w"]["key_frames"] = "0,16,36,48,60,76-80"
# cal (user, 2026-12-08): HUMAN -> ANIMAL. Window 45.6875-50.6875 s ends at the play's end (before the f79 wipe):
# real player through the pile (f0-14), morph f14-52, golden bear gallops into the end zone (score ~f58-63).
# Role time (reversed): animal r0-28, transition r28-66. Pipeline overrides: pipe_timing / pipe_pf / pipe_j3.
SHOTS["cal_hl1_81w"].update(reverse=True, idx=(0, 12, 36, 52, 64, 80), key_frames="0,12,36,52,64,76-80",
                            pipe_timing="28,66", pipe_pf=(28, 62), pipe_j3="late")
# uw A1 (user, 2026-12-08): PLAYER -> HUSKY on a later window 51.6875-56.75 s (candidates/uwh_hl1_81w.mp4): the runner
# breaks #97's tackle (f0-10), turns up the sideline and drops into the husky, which gallops away from the camera.
_REAR_L = "three-quarter rear view, running to the left away from the camera"
SHOTS["uwh_hl1_81w"] = ow_shot("husky", "Washington", "a purple number 1 jersey, gold football pants and a gold helmet",
                               {0: _REAR_L, 1: _REAR_L, 2: "rear side view, head on the left, running to the left",
                                3: SIDE_L, 4: SIDE_L},
                               "a sunny college football field with green turf, white yard lines and a sideline crowd",
                               "left", reverse=True, idx=(0, 12, 36, 52, 64, 80), key_frames="0,12,36,52,64,76-80", mirror=(0, 1, 2),
                               pipe_timing="28,66", pipe_pf=(28, 62), pipe_j3="late")

import fb_shots_lsu  # noqa: E402,F401  (LSU two-subject sub-shots lsu2_A / lsu2_B)

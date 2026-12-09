#!/usr/bin/env python3
"""E4 held-out evaluation: audit local sources never used to tune the bench, lock the frozen hyperparameters, and
score unseen clips with ZERO tuning.

  ingest_heldout audit   fingerprint every local task source -> tuning vs held-out sets -> heldout_spec.json
  ingest_heldout check   validate heldout_spec.json against the CURRENT code (any threshold drift = refuse)
  ingest_heldout score --manifest m.json   score held-out clips (v1 score_clip + Eval v2 camera / structural)
                                            with the locked parameters -> phase3_eval_v2/heldout_scores/

Manifest format: {"clips": [{"id", "heldout_id" (from the spec), "path" (mp4), "schedule" (timing.py spec),
"animal", "refs" (list, "path" or "path@k")}]}.
A source's fingerprint = md5 of frame 0 of the task's source subsampled 8x (stable across copies, distinct across
windows of the same video). "Tuning" = every task used by Exp 1, the credibility finals, the beach 720p audit, the
fair baselines and the Step 3 recalibration.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import MORPH_RUNS

SPEC = MORPH_RUNS / "next_gen_opt/phase3_eval_v2/heldout_spec.json"
STUDY = MORPH_RUNS / "inputs_mirror/repo/data/study"
FBR = MORPH_RUNS / "football/renders"
TUNING_TASKS = {  # id -> task npz used somewhere in bench design / thresholds / validation
    "beach49": STUDY / "replacement-beach-panther/task.npz",
    "road": STUDY / "replacement-dev/task.npz",
    "beach81": MORPH_RUNS / "visual_experiments/track_a/wave3_5/beach81/task81.npz",
    "uw_hl1_81w": FBR / "uw_hl1_81w/assets/task.npz",
    "uwh_hl1_81w": FBR / "uwh_hl1_81w/assets/task.npz",
    "tex_hl1_81w": FBR / "tex_hl1_81w/assets/task.npz",
    "psu_hl1_81w": FBR / "psu_hl1_81w/assets/task.npz",
    "cal_hl1_81w": FBR / "cal_hl1_81w/assets/task.npz",
}
# same-scene near-duplicates of tuning sources (other window / crop / alignment of a tuning video): never held out
NEAR_DUP = {"replacement-dev-aligned", "replacement-dev-clean", "replacement-dev-color", "replacement-dev-gait",
            "replacement-beach-wolf", "uw_hl1", "uw_hl1_81", "cal_hl1", "cal_hl1_81", "cal_hl1_81w_A2H", "psu_hl1",
            "tex_hl1_81"}
VALID_STATUS = {"task_ready", "source_only", "scored"}


def fingerprint(task_path):
    with np.load(task_path) as z:
        s = z["source"]
    return hashlib.md5(np.ascontiguousarray(s[0, ::8, ::8]).tobytes()).hexdigest()[:12]


def frozen_hyperparameters():
    """Every threshold / constant a held-out score depends on, read from the code (so drift is detectable)."""
    from . import motion_eval as ME, regions as R, schedule_eval as SE, schema, structural as ST, timing as TM
    from . import single_body as SB
    return {
        "schema_T": {k: list(v) if isinstance(v, tuple) else v for k, v in schema.T.items()},
        "regions": {"R1_MARGIN": R.R1_MARGIN, "QUAD_LEN": R.QUAD_LEN, "QUAD_H": R.QUAD_H, "FOOT_AX": list(R.FOOT_AX),
                    "SHADOW_RATIO": R.SHADOW_RATIO, "SHADOW_MIN_DIFF": R.SHADOW_MIN_DIFF},
        "timing": {"LO": TM.LO, "HI": TM.HI},
        "single_body_v1": {"TOP_HUMAN": SB.TOP_HUMAN, "BOTTOM_ANIMAL": SB.BOTTOM_ANIMAL},
        "structural": dict(ST.DEFAULTS, SPIKE=ST.SPIKE, SPIKE_WIN=ST.SPIKE_WIN, LEG_BAND=list(ST.LEG_BAND), GAP=ST.GAP, ABSTAIN_FILL=ST.ABSTAIN_FILL,
                           TOWER=[ST.TOWER_PROM, ST.TOWER_W, ST.TOWER_ASPECT],
                           FG_HI=ST.FG_HI, FG_LO=ST.FG_LO),
        "motion_eval": {"TOL_PX": ME.TOL_PX, "MOVE_THR": ME.MOVE_THR, "CHANGE_THR": ME.CHANGE_THR,
                        "OVERHANG": ME.OVERHANG, "WORK_W": ME.WORK_W, "MIN_INLIERS": ME.MIN_INLIERS,
                        "WEAK_THR": ME.WEAK_THR},
        "schedule_eval": {"MIN_SEP": SE.MIN_SEP, "COLLAPSE_L1": SE.COLLAPSE_L1, "COLLAPSE_SPREAD": SE.COLLAPSE_SPREAD},
        "models": {"clip": "openai/clip-vit-base-patch32@3d74acf9", "dino": "facebook/dinov2-base@f9e44c81",
                   "lpips": "alex"},
    }


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def validate_spec(spec, current=None):
    """Raise ValueError on a malformed spec, tuning / held-out overlap, or frozen-parameter drift."""
    for k in ("version", "frozen", "frozen_sha256", "tuning_sources", "heldout"):
        if k not in spec:
            raise ValueError(f"spec missing {k}")
    if digest(spec["frozen"]) != spec["frozen_sha256"]:
        raise ValueError("frozen block edited after locking (sha256 mismatch)")
    cur = current or frozen_hyperparameters()
    if digest(cur) != spec["frozen_sha256"]:
        diff = [k for k in cur if cur.get(k) != spec["frozen"].get(k)]
        raise ValueError(f"frozen hyperparameters drifted from the code: {diff}")
    tune = {t["fingerprint"] for t in spec["tuning_sources"]}
    ids = set()
    for h in spec["heldout"]:
        for k in ("id", "fingerprint", "status"):
            if k not in h:
                raise ValueError(f"held-out entry missing {k}: {h}")
        if h["status"] not in VALID_STATUS:
            raise ValueError(f"bad status {h['status']}")
        if h["fingerprint"] in tune:
            raise ValueError(f"held-out {h['id']} overlaps a tuning source")
        if h["id"] in ids:
            raise ValueError(f"duplicate held-out id {h['id']}")
        ids.add(h["id"])
    return True


def validate_manifest(man, spec):
    from .timing import parse_schedule
    ids = {h["id"] for h in spec["heldout"]}
    for c in man.get("clips", []):
        for k in ("id", "heldout_id", "path", "schedule", "animal", "refs"):
            if k not in c:
                raise ValueError(f"clip missing {k}: {c}")
        if c["heldout_id"] not in ids:
            raise ValueError(f"{c['id']}: {c['heldout_id']} is not a held-out source in the spec")
        try:
            parse_schedule(c["schedule"], 81)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"{c['id']}: bad schedule {c['schedule']}: {e}")
        if not c["refs"]:
            raise ValueError(f"{c['id']}: needs a target reference")
    return True


def audit():
    tuning = [{"id": k, "task": str(p), "fingerprint": fingerprint(p)} for k, p in TUNING_TASKS.items() if p.exists()]
    tfp = {t["fingerprint"] for t in tuning}
    held, excluded = [], []
    cands = [(p.parent.name, p) for p in sorted(STUDY.glob("*/task.npz"))]
    cands += [(p.parents[1].name, p) for p in sorted(FBR.glob("*/assets/task.npz"))]
    seen = set()
    for name, p in cands:
        fp = fingerprint(p)
        with np.load(p) as z:
            shape = list(z["source"].shape)
            kind = "football_runner" if "runner" in z.files else "study_parts"
            animal = str(z["animal"]) if "animal" in z.files else None
        rec = {"id": name, "task": str(p), "fingerprint": fp, "frames": shape[0], "hw": shape[1:3], "kind": kind,
               "animal": animal}
        if fp in tfp or name in TUNING_TASKS:
            continue
        if name in NEAR_DUP:
            excluded.append({**rec, "reason": "same scene as a tuning source (other window / crop / alignment)"})
            continue
        if name.startswith("lsu2_"):
            excluded.append({**rec, "reason": "two-animal task (different protocol: two subjects)"})
            continue
        if fp in seen:
            excluded.append({**rec, "reason": "duplicate source of another held-out task (alt animal / alignment)"})
            continue
        seen.add(fp)
        held.append({**rec, "status": "task_ready", "outputs": [],
                     "note": "task exists; needs renders (no method output scored yet)"})
    # windows picked in football/windows_81.tsv without a prepared 81f task: source-only held-out intervals
    tsv = MORPH_RUNS / "football/windows_81.tsv"
    have = {h["id"].replace("_81w", "") for h in held} | {t["id"].replace("_81w", "") for t in tuning}
    have |= {e["id"].replace("_81w", "") for e in excluded}
    for line in tsv.read_text().splitlines()[1:]:
        c = line.split("\t")
        if len(c) < 9 or c[0] in have or c[0].startswith("lsu2"):
            continue
        held.append({"id": c[0], "task": None, "fingerprint": f"src:{c[2]}@{c[7]}-{c[8]}", "status": "source_only",
                     "source": f"football/raw/{c[2]}", "window_s": [float(c[7]), float(c[8])], "direction": c[1],
                     "note": "interval only: run fb_assets (SAM 2 runner mask + clean plate) to build task.npz"})
    frozen = frozen_hyperparameters()
    spec = {"version": 1, "created": "2026-12-09", "frozen": frozen, "frozen_sha256": digest(frozen),
            "tuning_sources": tuning, "heldout": held, "excluded": excluded,
            "protocol": ["Score held-out clips ONLY via `ingest_heldout score` (refuses on any frozen-parameter drift).",
                         "No threshold, region constant, structural parameter or crop rule may change after a held-out "
                         "clip is scored; a change = new spec version + all held-out scores discarded.",
                         "Schedules are the requested ones from the render settings, fixed before scoring.",
                         "Report v1 and v2 schema verdicts side by side; no per-clip overrides."]}
    validate_spec(spec, frozen)
    SPEC.parent.mkdir(parents=True, exist_ok=True)
    SPEC.write_text(json.dumps(spec, indent=1))
    print(f"tuning {len(tuning)}, held-out {len(held)} ({sum(h['status'] == 'task_ready' for h in held)} task-ready), "
          f"excluded {len(excluded)} -> {SPEC}")
    return spec


def score(manifest_path, device=None):
    from . import eval_v2 as EV, schema
    from .common import Models
    from .score import TaskCtx, score_clip
    from .timing import parse_schedule
    spec = json.loads(SPEC.read_text())
    validate_spec(spec)
    man = json.loads(Path(manifest_path).read_text())
    validate_manifest(man, spec)
    task_of = {h["id"]: h["task"] for h in spec["heldout"]}
    models = Models(device)
    out_dir = SPEC.parent / "heldout_scores"
    out_dir.mkdir(exist_ok=True)
    for c in man["clips"]:
        task = task_of[c["heldout_id"]]
        if task is None:
            raise ValueError(f"{c['heldout_id']} has no task.npz yet (source_only)")
        ctx = TaskCtx(task, c["refs"], models, animal=c["animal"])
        r1 = score_clip(c["path"], ctx, c["schedule"])
        t2 = EV.Task(task)
        _, legs = parse_schedule(c["schedule"], t2.n)
        v2, _ = EV.score_v2(c["path"], t2, models, legs)
        rr = r1.get("s_hat_end") is not None
        f1, f2 = schema.metric_flags(r1), EV.flags_v2(r1, v2)
        rec = {"clip": c, "spec_sha256": spec["frozen_sha256"], "v1": r1, "v2": v2,
               "cond_v1": schema.conditions(f1, rr), "cond_v2": schema.conditions(f2, rr)}
        (out_dir / f"{c['id']}.json").write_text(json.dumps(rec, indent=1, default=str))
        print(c["id"], "v1", rec["cond_v1"]["Pass"], "v2", rec["cond_v2"]["Pass"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "check", "score"])
    ap.add_argument("--manifest")
    ap.add_argument("--device")
    a = ap.parse_args()
    if a.cmd == "audit":
        audit()
    elif a.cmd == "check":
        validate_spec(json.loads(SPEC.read_text()))
        print("spec OK: frozen hyperparameters match the code")
    else:
        score(a.manifest, a.device)


if __name__ == "__main__":
    main()

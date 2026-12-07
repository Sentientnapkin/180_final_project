"""Dependency-free CLI contract checks."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
MASK_ARGS = ["--task", "missing-test-task", "--out_bundle", "bundle.zip"]
RENDER_ARGS = ["--bundle", "bundle.zip", "--out_mp4", "render.mp4", "--gpu", "7"]
EVAL_ARGS = ["--mp4", "render.mp4", "--task", "runner-lion", "--out_dir", "eval"]

CLI_ARGS = {
    "edit_mask.py": MASK_ARGS + [
        "--frame_range", "6:21", "--region", "limbs", "--dilate_px", "0",
        "--wave_speed", "1.0", "--mid_lock", "22:26", "--seed", "0",
    ],
    "run_vace.py": RENDER_ARGS + ["--cfg", "5.5", "--steps", "20", "--seed", "0", "--teacache"],
    "run_flf2v.py": RENDER_ARGS + ["--teacache"],
    "eval_clip.py": EVAL_ARGS,
}


def invoke(script, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class StudyContractTest(unittest.TestCase):
    def test_help_exposes_contract_flags(self):
        for script, args in CLI_ARGS.items():
            with self.subTest(script=script):
                result = invoke(script, "--help")
                self.assertEqual(result.returncode, 0)
                self.assertEqual(result.stderr, "")
                for flag in (arg for arg in args if arg.startswith("--")):
                    self.assertIn(flag, result.stdout)

    def test_missing_inputs_report_json(self):
        for script, args in CLI_ARGS.items():
            with self.subTest(script=script):
                result = invoke(script, *args)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stderr, "")
                error = {
                    "edit_mask.py": "task_data_missing",
                    "eval_clip.py": "clip_missing",
                }.get(script, "bundle_missing")
                self.assertEqual(json.loads(result.stdout), {"error": error})

    def test_invalid_arguments_report_json(self):
        bad_invocations = (
            ("edit_mask.py", *MASK_ARGS, "--frame_range", "0:49"),
            ("edit_mask.py", *MASK_ARGS, "--mid_lock", "26:22"),
            ("edit_mask.py", *MASK_ARGS, "--region", "background"),
            ("edit_mask.py", *MASK_ARGS, "--dilate_px", "-1"),
            ("run_vace.py", *RENDER_ARGS[:-1], "8"),
            ("run_flf2v.py", *RENDER_ARGS[:-1], "-1"),
            ("eval_clip.py", "--task", "runner-lion"),
        )
        for script, *args in bad_invocations:
            with self.subTest(script=script, args=args):
                result = invoke(script, *args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stderr, "")
                self.assertEqual(json.loads(result.stdout), {"error": "invalid_arguments"})


if __name__ == "__main__":
    unittest.main()

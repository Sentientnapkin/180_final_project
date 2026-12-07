"""Shared constants and CLI behavior for the morph-repair study."""

import argparse
import json

FRAMES = 49
WIDTH = 832
HEIGHT = 480
FPS = 16
BF16 = "bfloat16"
DECODE_DTYPE = "float32"
PRESERVE_MASK = 0
GENERATE_MASK = 255
GRAY_FLOAT = 127.5
GRAY_UINT8 = 128
ENDPOINT_LOCKS = ((0, 5), (43, 48))
MID_LOCK = (22, 26)
TRANSITIONS = ((6, 21), (27, 42))
GRID_SIZE = (768, 512)
GRID_LAYOUT = (3, 2)
SCORED_STEPS = 20
SCORED_CFG_RANGE = (5.0, 6.0)
DEFAULT_CFG = 5.5


class StudyParser(argparse.ArgumentParser):
    def __init__(self, **kwargs):
        super().__init__(allow_abbrev=False, **kwargs)

    def error(self, message):
        # Keep stdout machine-readable and bounded even for malformed input.
        emit_error("invalid_arguments")
        self.exit(2)


def frame_range(value):
    """Parse a zero-based, inclusive frame range."""
    try:
        first, last = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected FIRST:LAST") from exc
    if not 0 <= first <= last < FRAMES:
        raise argparse.ArgumentTypeError(f"expected 0 <= FIRST <= LAST < {FRAMES}")
    return first, last


def nonnegative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return parsed


def emit_error(code):
    print(json.dumps({"error": code}, separators=(",", ":")))


def render_parser(model):
    parser = StudyParser(description=f"Render a study bundle with {model}.")
    parser.add_argument("--bundle", required=True, help="Path to the study bundle.")
    parser.add_argument(
        "--out_mp4", required=True, help="Destination MP4. Logs go to <out_mp4>.log."
    )
    parser.add_argument("--gpu", required=True, type=int, choices=range(8), help="GPU index.")
    parser.add_argument("--cfg", type=float, default=DEFAULT_CFG, help="Guidance scale (default: %(default)s).")
    parser.add_argument(
        "--steps", type=int, default=SCORED_STEPS, help="Inference steps (default: %(default)s)."
    )
    parser.add_argument("--seed", type=nonnegative_int, help="Random seed for this render.")
    parser.add_argument("--teacache", action="store_true", help="Enable TeaCache.")
    return parser

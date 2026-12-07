#!/usr/bin/env python3
"""Convert a default study mask bundle into the keyframe-only baseline."""

import argparse
import json

from morph_study_contract import FPS, FRAMES, GENERATE_MASK, GRAY_UINT8, TRANSITIONS
from morph_study_bundle import read_bundle, validate_conditioning, write_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out_bundle", required=True)
    args = parser.parse_args()
    video, mask, metadata = read_bundle(args.bundle)
    for start, end in TRANSITIONS:
        mask[start:end + 1] = GENERATE_MASK
        video[start:end + 1] = GRAY_UINT8
    validate_conditioning(video, mask)
    write_bundle(args.out_bundle, video, mask, metadata["task"], metadata["prompt"])
    print(json.dumps({"bundle": args.out_bundle, "frames": FRAMES, "fps": FPS}))


if __name__ == "__main__":
    main()

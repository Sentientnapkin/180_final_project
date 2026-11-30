"""Stage 1: foreground separation & clean-plate recovery.

Produces, for a running clip I_t:
  * M_t   – temporally consistent runner masks (+ optional part masks)
  * B_t   – the empty background ("clean plate") behind the runner
"""
from .video_io import read_video, write_video, write_frames, read_frames
from .masks import (dilate, erode, clean_mask, clean_masks, feather, overlay,
                    save_masks, load_masks, iou, foreground_rgba)
from .segmentation import (Prompt, load_prompts, save_prompts, SAM2VideoSegmenter,
                           background_difference_masks)
from .stabilization import estimate_homographies, is_static_camera
from .clean_plate import (CleanPlate, masked_temporal_median, fill_unobserved,
                          static_plate, plate_from_empty_clip, stabilized_plate,
                          match_plate_to_frames)
from .propainter import propainter_plate

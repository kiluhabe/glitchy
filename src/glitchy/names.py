EFFECT_NAMES = ("block", "pixelsort", "displace")
MOTION_NAMES = ("jitter",)
TARGET_NAMES = ("face",)
ENCODER_NAMES = ("software", "videotoolbox")
# --detail: pixels each mosaic block is drawn with; larger blocks are rendered
# downscaled to this, then enlarged with hard edges
DETAIL_RANGE = (16, 48)

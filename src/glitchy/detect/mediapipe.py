from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from glitchy.detect import Detection, normalized_bbox

# keep the detector permissive; select_top applies the real score cut
_MIN_CONFIDENCE = 0.3


class MediapipeDetector:
    def __init__(self, model: Path):
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=_MIN_CONFIDENCE,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect(self, frame_rgb8: np.ndarray) -> list[Detection]:
        h, w = frame_rgb8.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb8))
        result = self._detector.detect(image)
        dets = []
        for d in result.detections:
            box = d.bounding_box
            bbox = normalized_bbox(box.origin_x, box.origin_y, box.width, box.height, w, h)
            dets.append(Detection(bbox=bbox, score=float(d.categories[0].score)))
        return dets

    def close(self) -> None:
        self._detector.close()

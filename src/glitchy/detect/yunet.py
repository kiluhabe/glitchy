from pathlib import Path

import cv2
import numpy as np

from glitchy.detect import Detection, normalized_bbox

_MIN_CONFIDENCE = 0.3


class YunetDetector:
    def __init__(self, model: Path):
        self._detector = cv2.FaceDetectorYN.create(str(model), "", (320, 320), _MIN_CONFIDENCE)
        self._size = (320, 320)

    def detect(self, frame_rgb8: np.ndarray) -> list[Detection]:
        h, w = frame_rgb8.shape[:2]
        if (w, h) != self._size:
            self._detector.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._detector.detect(cv2.cvtColor(frame_rgb8, cv2.COLOR_RGB2BGR))
        if faces is None:
            return []
        return [
            Detection(bbox=normalized_bbox(*face[:4], w, h), score=float(face[14]))
            for face in faces
        ]

    def close(self) -> None:
        pass

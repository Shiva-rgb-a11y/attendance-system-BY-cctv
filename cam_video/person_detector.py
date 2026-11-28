"""Person detection with a pretrained Ultralytics YOLO model (person class only)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    """A single person detection."""
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float
    class_id: int = 0


class PersonDetector:
    """Loads YOLO once and filters to the person class.

    The model is loaded lazily (on first use) so that importing this module
    never triggers a multi-hundred-MB download.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.5,
        person_class_id: int = 0,
        device: str = "cpu",
    ) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.person_class_id = person_class_id
        self.device = device
        self._model = None

    def _ensure_model(self):  # -> ultralytics.YOLO
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is required for person detection. "
                    "Install it with: pip install ultralytics"
                ) from exc
            try:
                self._model = YOLO(self.model_path)
            except Exception as exc:
                raise IOError(
                    f"Failed to load YOLO model '{self.model_path}': {exc}. "
                    "Check the path in config.py; 'yolov8n.pt' is auto-downloaded "
                    "by ultralytics on first use (needs internet once)."
                ) from exc
        return self._model

    def detect(self, frame: "np.ndarray") -> list[Detection]:
        """Detect persons in a BGR frame. Returns [] when nothing is found."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        model = self._ensure_model()
        try:
            results = model.predict(
                frame, classes=[self.person_class_id], conf=self.conf_threshold,
                verbose=False, device=self.device,
            )
        except Exception:
            return []
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        try:
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
        except Exception:
            return []
        detections: list[Detection] = []
        for b, c, k in zip(xyxy, conf, cls):
            if float(c) < self.conf_threshold:
                continue
            x1, y1, x2, y2 = (float(v) for v in b)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(bbox=(x1, y1, x2, y2), confidence=float(c), class_id=int(k))
            )
        return detections

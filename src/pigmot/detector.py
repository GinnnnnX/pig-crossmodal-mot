"""YOLO detector wrapper with a tracker-neutral output type."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Detections:
    boxes_xyxy: np.ndarray
    confidences: np.ndarray
    class_ids: np.ndarray

    @classmethod
    def empty(cls) -> Detections:
        return cls(
            boxes_xyxy=np.empty((0, 4), dtype=np.float32),
            confidences=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.float32),
        )


class YoloDetector:
    def __init__(
        self,
        weights: str | Path,
        confidence: float,
        iou: float,
        image_size: int,
        device: str,
        classes: Sequence[int] | None,
        half: bool,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Install the base project dependencies before running detection."
            ) from exc
        self.model = YOLO(str(weights))
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = device
        self.classes = list(classes) if classes else None
        self.half = half

    def predict(self, image: object) -> Detections:
        result = self.model.predict(
            source=image,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            classes=self.classes,
            half=self.half,
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return Detections.empty()
        return Detections(
            boxes_xyxy=result.boxes.xyxy.detach().cpu().numpy().astype(np.float32),
            confidences=result.boxes.conf.detach().cpu().numpy().astype(np.float32),
            class_ids=result.boxes.cls.detach().cpu().numpy().astype(np.float32),
        )

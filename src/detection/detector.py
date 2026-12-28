"""Ultralytics YOLO inference wrapper for SmartInspect AI.

Refuses to silently substitute generic COCO weights for smartphone damage detection.
Custom fine-tuned weights (models/detection/best.pt) must be provided for real inference.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.detection.assessment import DetectionItem, describe_region

logger = logging.getLogger("smartinspect.detector")

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "crack": (48, 48, 239),          # red
    "scratch": (0, 165, 255),        # orange
    "white_spot": (255, 215, 0),     # cyan-gold
    "edge_chip": (180, 0, 220),      # magenta
    "surface_smudge": (80, 200, 120), # green
}


class SmartInspectDetector:
    """Lazy-loading Ultralytics YOLO detector for smartphone surface defects."""

    def __init__(
        self,
        weights_path: str | Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "cpu",
        expected_classes: dict[int, str] | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.expected_classes = expected_classes or {
            0: "crack",
            1: "scratch",
            2: "white_spot",
            3: "edge_chip",
            4: "surface_smudge",
        }
        self._model: Any = None
        self._loaded_version: str = "unloaded"

    @property
    def is_ready(self) -> bool:
        return self.weights_path.exists()

    @property
    def model_info(self) -> dict[str, Any]:
        return {
            "weights_path": str(self.weights_path),
            "weights_present": self.weights_path.exists(),
            "loaded": self._model is not None,
            "device": self.device,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "classes": self.expected_classes,
        }

    def load(self) -> None:
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Trained YOLO weights not found at '{self.weights_path}'. "
                "Run Phase 4 GPU training (notebooks/train_yolo_experiments.ipynb) and place "
                "the exported best.pt weights at that path."
            )
        from ultralytics import YOLO

        logger.info("Loading YOLO weights from %s (device=%s)", self.weights_path, self.device)
        self._model = YOLO(str(self.weights_path))
        self._loaded_version = self.weights_path.name

    def predict(self, bgr_image: np.ndarray, imgsz: int = 960) -> tuple[list[DetectionItem], np.ndarray]:
        """Run detection on a BGR image and return (detections, annotated_bgr_image)."""
        if self._model is None:
            self.load()

        h, w = bgr_image.shape[:2]
        img_area = float(max(1, h * w))
        results = self._model.predict(
            source=bgr_image,
            imgsz=imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        result = results[0]
        names = getattr(result, "names", self.expected_classes)
        detections: list[DetectionItem] = []

        annotated = bgr_image.copy()
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy_arr = result.boxes.xyxy.cpu().numpy()
            conf_arr = result.boxes.conf.cpu().numpy()
            cls_arr = result.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                x1, y1, x2, y2 = [float(v) for v in box]
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                area_pct = 100.0 * (bw * bh) / img_area
                cls_name = str(names.get(cls_id, self.expected_classes.get(cls_id, f"class_{cls_id}")))
                region = describe_region([x1, y1, x2, y2], w, h)
                detections.append(
                    DetectionItem(
                        class_id=int(cls_id),
                        class_name=cls_name,
                        confidence=round(float(conf), 4),
                        bbox_xyxy=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        bbox_area_pct=round(area_pct, 3),
                        region=region,
                    )
                )

                color = CLASS_COLORS_BGR.get(cls_name, (0, 255, 255))
                thickness = max(2, int(round(min(h, w) / 400)))
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
                label = f"{cls_name} {conf:.2f}"
                font_scale = max(0.45, min(h, w) / 1400.0)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
                ty = max(th + 6, int(y1))
                cv2.rectangle(annotated, (int(x1), ty - th - 6), (int(x1) + tw + 6, ty), color, -1)
                cv2.putText(
                    annotated,
                    label,
                    (int(x1) + 3, ty - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections, annotated

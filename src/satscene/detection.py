"""Object detection service: YOLO detectors for satellite imagery.

The detector family is project-specific:

* ``scene``     — a YOLO detector fine-tuned on the project's own
                  YOLO-formatted dataset (14 scene classes as objects),
                  stored under ``runs/detector/``.

Detection runs on the best available device (MPS on Apple Silicon) and
returns pixel-coordinate boxes plus class/confidence, ready for canvas
drawing in the web UI. Segment-task checkpoints additionally return instance
mask polygons. Detection outputs are model predictions with the usual caveat:
they are decision support, not survey products.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

DEFAULT_SCENE_WEIGHTS = Path("runs/detector/scene/weights/best.pt")
DEFAULT_SEGMENT_WEIGHTS = Path("runs/detector/segment/weights/best.pt")
_SCENE_DATA_YAML = Path("data/Remote Sensing Data.v2i.yolov8/data.yaml")


def detector_status() -> dict[str, Any]:
    """Which detectors exist locally (no weight loading)."""
    try:
        import ultralytics  # noqa: F401

        runtime = f"ultralytics {ultralytics.__version__}"
    except ImportError:
        runtime = None
    return {
        "runtime": runtime,
        "runtime_missing_hint": "pip install ultralytics",
        "scene_weights": str(DEFAULT_SCENE_WEIGHTS),
        "scene_available": DEFAULT_SCENE_WEIGHTS.is_file(),
        "segment_weights": str(DEFAULT_SEGMENT_WEIGHTS),
        "segment_available": DEFAULT_SEGMENT_WEIGHTS.is_file(),
        "scene_data_yaml": str(_SCENE_DATA_YAML),
        "scene_data_available": _SCENE_DATA_YAML.is_file(),
    }


def train_scene_detector(epochs: int = 40, imgsz: int = 640,
                         device: str | None = None,
                         project: str = "runs/detector_scene") -> dict[str, Any]:
    """Fine-tune YOLOv8n on the project's YOLO dataset (14 scene classes).

    The dataset ships in YOLO detection format, so this trains on the *real*
    annotated task instead of the image-level proxy labels. Returns the run
    directory and the weights path.
    """
    from ultralytics import YOLO

    if not _SCENE_DATA_YAML.is_file():
        raise FileNotFoundError(
            f"dataset yaml not found: {_SCENE_DATA_YAML} — place the "
            "Roboflow YOLO export under data/ first")
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(_SCENE_DATA_YAML), epochs=epochs, imgsz=imgsz,
        device=device or 0 if device is None else device,
        project=project, name="run", exist_ok=True,
        seed=42, patience=10,
    )
    save_dir = Path(str(results.save_dir or (project / "run")))
    weights = save_dir / "weights" / "best.pt"
    return {"save_dir": str(save_dir), "weights": str(weights),
            "epochs": epochs}


class SceneDetector:
    """One loaded YOLO model serving detection requests."""

    def __init__(self, weights: str | Path, confidence: float = 0.25,
                 iou: float = 0.45):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "ultralytics is not installed; run `pip install ultralytics` "
                "to use object detection.") from error
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"detector weights not found: {weights}")
        self.model = YOLO(str(weights))
        self.confidence = confidence
        self.iou = iou
        self.task = getattr(self.model, "task", "detect")

    def detect(self, image_path: str | Path, confidence: float | None = None,
               max_detections: int = 100) -> dict[str, Any]:
        """Detect regions; include pixel-coordinate masks for segment models."""
        import numpy as np

        threshold = float(confidence if confidence is not None
                          else self.confidence)
        results = self.model.predict(
            source=str(image_path), conf=threshold, iou=self.iou,
            verbose=False, max_det=max_detections,
        )
        result = results[0]
        names = result.names
        detections = []
        class_counts: dict[str, int] = {}
        boxes = result.boxes
        masks = getattr(result, "masks", None)
        mask_polygons = masks.xy if masks is not None else []
        if boxes is not None:
            for index, box in enumerate(boxes):
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                class_name = names[int(box.cls.item())]
                detection = {
                    "class": class_name,
                    "class_id": int(box.cls.item()),
                    "confidence": round(float(box.conf.item()), 4),
                    "box": {"x": round(x1, 1), "y": round(y1, 1),
                            "w": round(x2 - x1, 1), "h": round(y2 - y1, 1)},
                }
                if index < len(mask_polygons):
                    points = mask_polygons[index]
                    step = max(1, math.ceil(len(points) / 256))
                    detection["segment"] = [
                        [round(float(point[0]), 1), round(float(point[1]), 1)]
                        for point in points[::step]
                    ]
                detections.append(detection)
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        detections.sort(key=lambda item: -item["confidence"])
        width = height = None
        if result.orig_img is not None:
            height, width = result.orig_img.shape[:2]
        return {
            "detections": detections,
            "count": len(detections),
            "class_counts": dict(sorted(
                class_counts.items(), key=lambda item: (-item[1], item[0]))),
            "segmentation_supported": self.task == "segment",
            "segmentation_available": any(
                len(detection.get("segment", [])) >= 3 for detection in detections),
            "image_size": {"width": width, "height": height},
            "model": str(Path(self.model.ckpt_path).name
                         if getattr(self.model, "ckpt_path", None) else "yolo"),
        }

    def class_counts(self, image_path: str | Path) -> dict[str, int]:
        detections = self.detect(image_path)["detections"]
        counts: dict[str, int] = {}
        for detection in detections:
            counts[detection["class"]] = counts.get(detection["class"], 0) + 1
        return counts


def load_detector(kind: str = "generic", confidence: float = 0.25) -> SceneDetector:
    """Load the project detector or an optional instance-segmentation model."""
    if kind == "scene":
        weights = DEFAULT_SCENE_WEIGHTS
        if not weights.is_file():
            raise FileNotFoundError(
                "scene detector not trained yet — run "
                "`python -m satscene.detection train-scene` first")
    elif kind == "segment":
        weights = DEFAULT_SEGMENT_WEIGHTS
        if not weights.is_file():
            raise FileNotFoundError(
                "instance-segmentation checkpoint not found at "
                f"{weights}; this project dataset contains detection boxes, "
                "not instance masks")
    else:
        raise ValueError(
            f"unknown detector kind {kind!r}; choose 'scene' or 'segment'"
        )
    return SceneDetector(weights, confidence=confidence)

"""Tests for the geo database and the detection service."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from satscene.geodb import GeoDatabase
from satscene.detection import SceneDetector, detector_status


def _summary():
    return {
        "run": "convnextv2_tiny", "model_name": "convnextv2_tiny.fcmae_ft_in1k",
        "raster": "runs/workbench/aoi/demo.tif", "crs": "EPSG:4326",
        "tiles": 2, "tile_size": 224, "stride": 224,
        "per_class": {"Forest": 1, "Desert": 1},
        "tile_rows": [
            {"col": 0, "row": 0, "predicted_class": "Forest", "confidence": 0.9,
             "low_confidence": False, "center_x": 37.59, "center_y": 55.76},
            {"col": 224, "row": 0, "predicted_class": "Desert", "confidence": 0.4,
             "low_confidence": True, "center_x": 37.61, "center_y": 55.76},
        ],
    }


# ------------------------------------------------------------------- geodb
def test_geodb_round_trip(tmp_path):
    with GeoDatabase(tmp_path / "geo.duckdb") as db:
        session_id = db.save_session(_summary())
        assert db.stats()["sessions"] == 1
        assert db.stats()["predictions"] == 2
        assert db.class_counts(session_id) == {"Forest": 1, "Desert": 1}
        collection = db.session_predictions_geojson(session_id)
        assert collection["type"] == "FeatureCollection"
        assert len(collection["features"]) == 2
        first = collection["features"][0]
        assert first["properties"]["predicted_class"] == "Forest"
        assert first["geometry"]["coordinates"][0] == pytest.approx(37.59)


def test_geodb_corrections_and_sessions(tmp_path):
    with GeoDatabase(tmp_path / "geo.duckdb") as db:
        session_id = db.save_session(_summary())
        prediction_id = db.connection.execute(
            "SELECT id FROM predictions WHERE session_id = ? LIMIT 1",
            [session_id]).fetchone()[0]
        db.add_correction(prediction_id, "correct", true_class="River")
        assert db.stats()["corrections"] == 1
        sessions = db.sessions()
        assert sessions[0]["run"] == "convnextv2_tiny"
        restored = db.session_summary(session_id)
        assert restored["summary"]["tiles"] == 2


def test_geodb_rejects_bad_action(tmp_path):
    with GeoDatabase(tmp_path / "geo.duckdb") as db:
        session_id = db.save_session(_summary())
        prediction_id = db.connection.execute(
            "SELECT id FROM predictions LIMIT 1").fetchone()[0]
        with pytest.raises(ValueError):
            db.add_correction(prediction_id, "maybe")


def test_geodb_degrades_without_spatial(tmp_path):
    with GeoDatabase(tmp_path / "geo.duckdb") as db:
        db.save_session(_summary())
        # whichever mode is active, the geojson view must be valid
        collection = db.session_predictions_geojson(1)
        assert json.dumps(collection)  # serializable
        assert all(f["geometry"] is not None
                   for f in collection["features"])


# -------------------------------------------------------------- detection
def test_detector_status_reports_weights(tmp_path, monkeypatch):
    from satscene import detection

    monkeypatch.setattr(detection, "DEFAULT_SCENE_WEIGHTS",
                        tmp_path / "best.pt")
    monkeypatch.setattr(detection, "DEFAULT_SEGMENT_WEIGHTS",
                        tmp_path / "segment" / "best.pt")
    status = detection.detector_status()
    assert status["scene_available"] is False
    assert status["segment_available"] is False
    (tmp_path / "best.pt").write_bytes(b"x")
    (tmp_path / "segment").mkdir()
    (tmp_path / "segment" / "best.pt").write_bytes(b"x")
    status = detection.detector_status()
    assert status["scene_available"] is True
    assert status["segment_available"] is True


def test_scene_detector_requires_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        SceneDetector(tmp_path / "missing.pt")


def test_scene_detector_counts_classes_and_returns_instance_mask():
    class Scalar:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    class Box:
        def __init__(self, class_id, confidence, coords):
            self.xyxy = np.array([coords])
            self.cls = Scalar(class_id)
            self.conf = Scalar(confidence)

    class FakeModel:
        task = "segment"
        ckpt_path = "segment.pt"

        def predict(self, **_kwargs):
            return [SimpleNamespace(
                names={0: "Airport", 1: "River"},
                boxes=[
                    Box(0, 0.8, [10, 12, 50, 45]),
                    Box(0, 0.6, [60, 12, 90, 45]),
                    Box(1, 0.9, [100, 12, 130, 45]),
                ],
                masks=SimpleNamespace(xy=[
                    np.array([[10, 12], [50, 12], [50, 45], [10, 45]]),
                    np.array([[60, 12], [90, 12], [90, 45], [60, 45]]),
                    np.array([[100, 12], [130, 12], [130, 45], [100, 45]]),
                ]),
                orig_img=np.zeros((100, 200, 3), dtype=np.uint8),
            )]

    detector = SceneDetector.__new__(SceneDetector)
    detector.model = FakeModel()
    detector.task = detector.model.task
    detector.confidence = 0.25
    detector.iou = 0.45

    result = detector.detect("unused.jpg")

    assert result["count"] == 3
    assert result["class_counts"] == {"Airport": 2, "River": 1}
    assert result["segmentation_supported"] is True
    assert result["segmentation_available"] is True
    airport = next(item for item in result["detections"]
                   if item["class"] == "Airport")
    assert airport["segment"] == [[10.0, 12.0], [50.0, 12.0],
                                   [50.0, 45.0], [10.0, 45.0]]


def test_detection_only_model_reports_boxes_not_instance_masks():
    class Scalar:
        def item(self):
            return 0

    class Box:
        xyxy = np.array([[1, 2, 10, 12]])
        cls = Scalar()
        conf = Scalar()

    class FakeModel:
        task = "detect"
        ckpt_path = "detect.pt"

        def predict(self, **_kwargs):
            return [SimpleNamespace(
                names={0: "Forest"}, boxes=[Box()], masks=None,
                orig_img=np.zeros((20, 20, 3), dtype=np.uint8),
            )]

    detector = SceneDetector.__new__(SceneDetector)
    detector.model = FakeModel()
    detector.task = detector.model.task
    detector.confidence = 0.25
    detector.iou = 0.45

    result = detector.detect("unused.jpg")

    assert result["count"] == 1
    assert result["class_counts"] == {"Forest": 1}
    assert result["segmentation_supported"] is False
    assert result["segmentation_available"] is False
    assert "segment" not in result["detections"][0]


def test_generic_detector_is_no_longer_available():
    from satscene.detection import load_detector

    with pytest.raises(ValueError, match="choose 'scene' or 'segment'"):
        load_detector("generic")


def test_segment_detector_reports_required_mask_weights(tmp_path, monkeypatch):
    from satscene import detection

    weights = tmp_path / "segment" / "best.pt"
    monkeypatch.setattr(detection, "DEFAULT_SEGMENT_WEIGHTS", weights)

    with pytest.raises(FileNotFoundError, match="not instance masks"):
        detection.load_detector("segment")

"""Tests for the model registry, prediction engine, project store, and geo tiler.

The engine and tiler are exercised through a tiny deterministic stub model so
these tests never download pretrained weights or load the recorded
checkpoints; the registry tests use checkpoints with empty state dicts.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from satscene import engine as engine_module
from satscene.engine import ScenePredictor, reports_to_csv
from satscene.geo import classify_raster, tile_windows
from satscene.model import save_checkpoint
from satscene.project import SceneProject, collect_image_paths
from satscene.registry import inspect_run, list_models, resolve

CLASS_NAMES = [
    "Agriculture", "Airport", "Beach", "City", "Desert", "Forest", "Grassland",
    "Highway", "Lake", "Mountain", "Parking", "Port", "Railway", "River",
]


class TinyNet(nn.Module):
    """Deterministic stand-in backbone: conv -> pool -> linear to 14 logits."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 1, kernel_size=1, bias=False),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1, len(CLASS_NAMES), bias=False),
        )
        with torch.no_grad():
            self.net[0].weight.fill_(1.0)
            self.net[3].weight[:] = torch.linspace(-6.0, 6.0, len(CLASS_NAMES)).view(-1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_run_dir(tmp_path: Path, name: str = "tinynet_run") -> Path:
    """A run directory whose checkpoint matches TinyNet exactly."""
    run_dir = tmp_path / "runs" / name
    run_dir.mkdir(parents=True)
    model = TinyNet()
    save_checkpoint(model, run_dir / "best_model.pth", CLASS_NAMES, "tinynet", 64)
    return run_dir


@pytest.fixture()
def stub_engine(monkeypatch):
    """Route engine model construction to TinyNet regardless of the run name."""
    monkeypatch.setattr(engine_module, "build_model", lambda *args, **kwargs: TinyNet())


# ------------------------------------------------------------------ registry
def test_inspect_run_reads_checkpoint_metadata(tmp_path):
    run_dir = make_run_dir(tmp_path)
    record = inspect_run(run_dir)
    assert record["name"] == "tinynet_run"
    assert record["model_name"] == "tinynet"
    assert record["img_size"] == 64
    assert record["num_classes"] == 14
    assert record["class_names"] == CLASS_NAMES
    assert record["validation"] is None


def test_inspect_run_summarizes_validation_and_config(tmp_path):
    run_dir = make_run_dir(tmp_path)
    (run_dir / "config.json").write_text(json.dumps(
        {"model_name": "tinynet", "img_size": 64, "seed": 42, "batch_size": 16, "extra": 1}
    ))
    (run_dir / "validation").mkdir()
    (run_dir / "validation" / "metrics.json").write_text(json.dumps(
        {"accuracy": 0.8, "macro_f1": 0.79, "temperature_by_calibration_fold": [1.0, 1.4]}
    ))
    record = inspect_run(run_dir)
    assert record["config"] == {"seed": 42, "img_size": 64, "batch_size": 16}
    assert record["validation"]["accuracy"] == 0.8
    assert record["calibration_temperature"] == pytest.approx(1.2)


def test_inspect_run_requires_checkpoint(tmp_path):
    empty = tmp_path / "runs" / "empty"
    empty.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        inspect_run(empty)


def test_inspect_run_rejects_checkpoint_without_metadata(tmp_path):
    run_dir = tmp_path / "runs" / "raw"
    run_dir.mkdir(parents=True)
    torch.save({"state_dict": {}}, run_dir / "best_model.pth")
    with pytest.raises(ValueError):
        inspect_run(run_dir)


def test_list_models_reports_broken_runs_without_aborting(tmp_path):
    make_run_dir(tmp_path)
    broken = tmp_path / "runs" / "broken"
    broken.mkdir()
    (broken / "best_model.pth").write_bytes(b"not a checkpoint")
    records = list_models(tmp_path / "runs")
    by_name = {record["name"]: record for record in records}
    assert "error" in by_name["broken"]
    assert by_name["tinynet_run"]["model_name"] == "tinynet"


def test_resolve_by_name_and_path(tmp_path):
    run_dir = make_run_dir(tmp_path)
    by_name = resolve("tinynet_run", tmp_path / "runs")
    by_path = resolve(str(run_dir / "best_model.pth"))
    assert by_name["checkpoint"] == by_path["checkpoint"]
    with pytest.raises(FileNotFoundError):
        resolve("nope", tmp_path / "runs")


# ------------------------------------------------------------------- project
def test_project_round_trip(tmp_path):
    image = tmp_path / "scene.jpg"
    image.write_bytes(b"jpegbytes")
    with SceneProject(tmp_path / "work.satproj") as project:
        image_id = project.record_image(image, source="test")
        assert image_id == project.record_image(image)  # idempotent on path
        report = {
            "run": "tinynet_run", "model_name": "tinynet", "predicted_class": "Forest",
            "confidence": 0.9, "raw_confidence": 0.8, "low_confidence": False,
            "temperature": 1.1, "probabilities": {"Forest": 0.9}, "top_k": [("Forest", 0.9)],
        }
        prediction_id = project.record_prediction(image_id, report)
        project.add_correction(prediction_id, "accept")
        assert project.class_counts() == {"Forest": 1}
        assert project.correction_counts() == {"accept": 1}
        rows = project.list_predictions()
        assert rows[0]["predicted_class"] == "Forest"
        assert rows[0]["top_k"] == [["Forest", 0.9]]
        assert project.retraining_manifest() == []


def test_project_correction_validation(tmp_path):
    with SceneProject(tmp_path / "work.satproj") as project:
        image_id = project.record_image(_touch(tmp_path / "a.jpg"))
        prediction_id = project.record_prediction(image_id, _report())
        with pytest.raises(ValueError):
            project.add_correction(prediction_id, "maybe")
        with pytest.raises(ValueError):
            project.add_correction(prediction_id, "correct")
        project.add_correction(prediction_id, "correct", true_class="River")
        manifest = project.retraining_manifest()
        assert manifest[0]["analyst_label"] == "River"


def test_project_low_confidence_filter(tmp_path):
    with SceneProject(tmp_path / "work.satproj") as project:
        for flag in (True, False):
            image_id = project.record_image(_touch(tmp_path / f"{flag}.jpg"))
            project.record_prediction(image_id, {**_report(), "low_confidence": flag})
        flagged = project.list_predictions(low_confidence_only=True)
        assert len(flagged) == 1 and flagged[0]["low_confidence"]


def test_collect_image_paths(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.png").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("skip")
    recursive = collect_image_paths(tmp_path)
    assert [p.name for p in recursive] == ["a.jpg", "b.png"]
    flat = collect_image_paths(tmp_path, recursive=False)
    assert [p.name for p in flat] == ["a.jpg"]


# -------------------------------------------------------------------- engine
def test_predict_report_fields(tmp_path, stub_engine):
    run_dir = make_run_dir(tmp_path)
    predictor = ScenePredictor(run_dir, low_confidence=0.999)
    image = _make_image(tmp_path / "tile.jpg")
    report = predictor.predict(str(image))
    assert report["predicted_class"] == "River"  # highest linear weight wins
    assert len(report["top_k"]) == 3
    assert report["low_confidence"] is True  # threshold 0.999 flags everything
    assert report["temperature"] is None
    assert set(report["probabilities"]) == set(CLASS_NAMES)


def test_predict_batch_preserves_order(tmp_path, stub_engine):
    predictor = ScenePredictor(make_run_dir(tmp_path))
    images = [_make_image(tmp_path / f"{index}.jpg") for index in range(3)]
    reports = predictor.predict_batch([str(p) for p in images], batch_size=2)
    assert [report["image"] for report in reports] == [str(p) for p in images]


def test_reports_to_csv_with_folder_labels(tmp_path, stub_engine):
    forest_dir = tmp_path / "Forest"
    forest_dir.mkdir()
    image = _make_image(forest_dir / "tile.jpg")
    predictor = ScenePredictor(make_run_dir(tmp_path))
    reports = predictor.predict_batch([str(image)])
    summary = reports_to_csv(reports, tmp_path / "out.csv",
                             true_class_of=lambda _: "River")
    assert summary["labeled"] == 1 and summary["correct"] == 1
    rows = list(csv.DictReader((tmp_path / "out.csv").open()))
    assert rows[0]["true_class"] == "River" and rows[0]["correct"] == "True"


# ----------------------------------------------------------------------- geo
def test_tile_windows_cover_and_clamp():
    windows = list(tile_windows(64, 64, 32))
    assert windows == [((0, 0), (32, 32)), ((32, 0), (32, 32)),
                       ((0, 32), (32, 32)), ((32, 32), (32, 32))]
    edge = list(tile_windows(64, 64, 48))
    assert ((48, 48), (16, 16)) in edge
    assert sum(w * h for (_, _), (w, h) in edge) >= 64 * 64


def test_classify_raster_end_to_end(tmp_path, stub_engine):
    raster = _make_geotiff(tmp_path / "aoi.tif", 64, 64)
    predictor = ScenePredictor(make_run_dir(tmp_path))
    summary = classify_raster(
        raster, predictor, tile_size=32, stride=32, output_dir=tmp_path / "out",
    )
    assert summary["tiles"] == 4
    assert summary["crs"] == "EPSG:3857"
    assert summary["per_class"] == {"River": 4}
    assert len(summary["tile_rows"]) == 4
    centers = [(row["center_x"], row["center_y"]) for row in summary["tile_rows"]]
    assert all(0 < x < 64 and 0 < y < 64 for x, y in centers)

    import rasterio

    with rasterio.open(summary["outputs"]["classes"]) as theme:
        grid = theme.read(1)
        assert theme.crs.to_string() == "EPSG:3857"
    assert grid.max() == CLASS_NAMES.index("River")  # painted everywhere, no nodata
    with rasterio.open(summary["outputs"]["confidence"]) as confidence:
        value = float(confidence.read(1).max())
        assert 0.0 < value <= 1.0
    rows = list(csv.DictReader(open(summary["outputs"]["tiles_csv"])))
    assert len(rows) == 4 and rows[0]["predicted_class"] == "River"


def test_classify_raster_rejects_single_band(tmp_path, stub_engine):
    import numpy as np

    import rasterio
    from rasterio.transform import from_bounds

    path = tmp_path / "gray.tif"
    profile = {
        "driver": "GTiff", "width": 16, "height": 16, "count": 1, "dtype": "uint8",
        "crs": "EPSG:3857", "transform": from_bounds(0, 0, 16, 16, 16, 16),
    }
    data = np.zeros((1, 16, 16), dtype=np.uint8)
    with rasterio.open(path, "w", **profile) as target:
        target.write(data[0], 1)
    predictor = ScenePredictor(make_run_dir(tmp_path))
    from satscene.geo import GeoEngineError

    with pytest.raises(GeoEngineError):
        classify_raster(path, predictor, tile_size=8)


def test_classify_raster_handles_non_divisible_raster(tmp_path, stub_engine):
    """Edge tiles are smaller than tile_size; padding must keep batches uniform."""
    raster = _make_geotiff(tmp_path / "edge.tif", 100, 70)
    predictor = ScenePredictor(make_run_dir(tmp_path))
    summary = classify_raster(
        raster, predictor, tile_size=32, stride=32, output_dir=tmp_path / "out",
    )
    # 100x70 with 32px tiles: x windows at 0,32,64,96(w=4); y at 0,32,64(h=6)
    assert summary["tiles"] == 4 * 3
    assert sum(summary["per_class"].values()) == summary["tiles"]
    import rasterio

    with rasterio.open(summary["outputs"]["classes"]) as theme:
        grid = theme.read(1)
    assert (grid == 255).sum() == 0  # painted everywhere, no nodata remains


# ------------------------------------------------------------------- helpers
def _touch(path: Path) -> Path:
    path.write_bytes(b"x")
    return path


def _report() -> dict:
    return {
        "run": "tinynet_run", "model_name": "tinynet", "predicted_class": "Forest",
        "confidence": 0.9, "raw_confidence": 0.8, "low_confidence": False,
        "temperature": 1.0, "probabilities": {}, "top_k": [],
    }


def _make_image(path: Path) -> Path:
    from PIL import Image

    Image.new("RGB", (64, 64), (240, 60, 60)).save(path)
    return path


def _make_geotiff(path: Path, width: int, height: int) -> Path:
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    transform = from_bounds(0, 0, width, height, width, height)
    profile = {
        "driver": "GTiff", "width": width, "height": height, "count": 3,
        "dtype": "uint8", "crs": "EPSG:3857", "transform": transform,
    }
    rng = np.random.default_rng(42)
    data = rng.integers(0, 255, size=(3, height, width), dtype=np.uint8)
    with rasterio.open(path, "w", **profile) as target:
        target.write(data)
    return path

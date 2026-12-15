"""Tests for use-case insights, AOI briefs, Grad-CAM, and selective prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from satscene.engine import risk_coverage_rows
from satscene.explain import ExplanationError, compute_gradcam, overlay_cam
from satscene.report import render_brief, write_brief
from satscene.usecases import USE_CASES, build_insight, normalize_rows


def _tile_rows() -> list[dict]:
    """16 tiles: 6 water-ish, 4 urban, 6 other, with three flagged."""
    rows = []
    plan = (["River"] * 3 + ["Lake"] * 3 + ["City"] * 4
            + ["Forest"] * 3 + ["Grassland"] * 3)
    for index, name in enumerate(plan):
        rows.append({
            "col": (index % 4) * 32,
            "row": (index // 4) * 32,
            "center_x": 37.59 + 0.01 * (index % 4),
            "center_y": 55.75 + 0.01 * (index // 4),
            "predicted_class": name,
            "confidence": 0.42 if index % 8 == 0 else 0.9,
            "low_confidence": index % 8 == 0,
        })
    return rows


# ------------------------------------------------------------------- usecases
def test_build_insight_metrics_and_flags():
    insight = build_insight(_tile_rows(), "coastal_hydro")
    assert insight["n"] == 16
    assert insight["metrics"]["water_share"] == pytest.approx(6 / 16)
    assert insight["metrics"]["low_confidence_share"] == pytest.approx(2 / 16)
    levels = [flag["level"] for flag in insight["flags"]]
    # low-confidence share is 2/16 = 12.5%, below the 25% review rule
    assert "review" not in levels
    assert "info" in levels and "screen" in levels


def test_insight_flag_thresholds_respected():
    rows = _tile_rows()
    for row in rows:
        row["low_confidence"] = row["confidence"] < 0.5
    insight = build_insight(rows, "coastal_hydro")
    review_flags = [f for f in insight["flags"] if f["level"] == "review"]
    if insight["metrics"]["low_confidence_share"] < 0.25:
        assert review_flags == []


def test_insight_threshold_override_recomputes_share():
    rows = _tile_rows()
    insight = build_insight(rows, "coastal_hydro", threshold=0.5)
    assert insight["metrics"]["low_confidence_share"] == pytest.approx(2 / 16)
    strict = build_insight(rows, "coastal_hydro", threshold=0.5)
    assert strict["metrics"]["low_confidence_share"] == insight["metrics"]["low_confidence_share"]


def test_insight_includes_knowledge_actions():
    insight = build_insight(_tile_rows(), "urban_infrastructure")
    actions = {action["class"]: action for action in insight["actions"]}
    assert "City" in actions
    assert actions["City"]["suggested_follow_up"]  # from the knowledge table
    assert actions["City"]["tiles"] == 4


def test_insight_rejects_unknown_program_and_empty_rows():
    with pytest.raises(ValueError):
        build_insight(_tile_rows(), "nope")
    with pytest.raises(ValueError):
        build_insight([], "hazard")


def test_normalize_rows_accepts_reports_and_dicts():
    reports = [{"predicted_class": "Forest", "confidence": 0.8, "low_confidence": False}]
    assert normalize_rows(reports) == normalize_rows([dict(reports[0])])
    assert normalize_rows([]) == []


def test_all_programs_define_rules_and_classes():
    for key, program in USE_CASES.items():
        assert program["classes"], key
        assert program["flags"], key
        for rule in program["flags"]:
            assert rule["op"] in (">=", "<")


# --------------------------------------------------------------------- report
def _summary(tile_rows):
    return {
        "run": "tinynet_run",
        "model_name": "tinynet",
        "temperature": 1.1,
        "crs": "EPSG:4326",
        "raster": "aoi.tif",
        "tiles": len(tile_rows),
        "per_class": {},
        "tile_rows": tile_rows,
        "outputs": {},
    }


def test_render_brief_contains_provenance_and_flags():
    summary = _summary(_tile_rows())
    html = render_brief(summary, use_case_key="coastal_hydro")
    assert "tinynet_run" in html
    assert "EPSG:4326" in html
    assert "Use-case assessment" in html
    assert "1.174" not in html  # no stray numbers


def test_render_general_aoi_brief_has_location_and_tile_level_caveat():
    summary = _summary(_tile_rows())
    summary.update({
        "location": "Moscow, Russia",
        "provenance": {
            "source": "esri_world_imagery",
            "attribution": "Imagery © Esri",
        },
        "width": 1100,
        "height": 618,
        "tile_size": 224,
        "stride": 224,
    })

    html = render_brief(summary)

    assert "AOI briefing — Moscow, Russia" in html
    assert "esri_world_imagery" in html
    assert "1100 × 618" in html
    assert "16 classified tiles" in html
    assert "Class shares are based on tile predictions" in html
    assert "not pixel-level segmentation" in html
    assert "Use-case assessment" not in html


def test_render_brief_flagged_rows_and_preview(tmp_path):
    summary = _summary(_tile_rows())
    preview = tmp_path / "preview.png"
    preview.write_bytes(b"\x89PNG fake")
    html = render_brief(summary, use_case_key="hazard", preview_png=preview)
    assert "Flagged tiles" in html
    assert "data:image/png;base64," in html


def test_write_brief_creates_file(tmp_path):
    path = write_brief(_summary(_tile_rows()), tmp_path / "nested" / "brief.html",
                       use_case_key="hazard")
    assert path.is_file() and path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


# -------------------------------------------------------------------- explain
class FeatureStub(nn.Module):
    """timm-convention stub: forward_features -> (B, 4, 4, 4), head -> 14 logits."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Linear(4 * 4 * 4, 14, bias=False)
        nn.init.constant_(self.head.weight, 0.1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)  # (B, 4, 4, 4) — channels-last shape for the heuristic

    def forward_head(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features.flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))


class TokenStub(nn.Module):
    """Token-layout stub: (B, 17, 8) with a class token, grid 4x4."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Conv2d(3, 8, kernel_size=16, stride=16)
        self.cls = nn.Parameter(torch.zeros(1, 1, 8))
        self.head = nn.Linear(8, 14, bias=False)
        nn.init.constant_(self.head.weight, 0.1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.embed(x).flatten(2).transpose(1, 2)  # (B, 16, 8)
        return torch.cat([self.cls.expand(patches.shape[0], -1, -1), patches], dim=1)

    def forward_head(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))


def _stub_predictor(monkeypatch, model):
    from satscene.engine import ScenePredictor

    class _Predictor(ScenePredictor):
        def __init__(self):  # bypass checkpoint loading
            self.record = {
                "name": "stub", "model_name": "stub", "img_size": 64,
                "class_names": [f"C{i}" for i in range(14)],
                "num_classes": 14, "checkpoint": "", "calibration_temperature": None,
            }
            self.class_names = self.record["class_names"]
            from satscene.data import build_transforms
            self.transform = build_transforms(64, train=False)
            self.device = torch.device("cpu")
            self.model = model.eval()
            self.low_confidence = 0.5
            self.temperature = self.record["calibration_temperature"]

    return _Predictor()


def test_compute_gradcam_conv_layout(tmp_path, monkeypatch):
    predictor = _stub_predictor(monkeypatch, FeatureStub())
    from PIL import Image

    image = tmp_path / "tile.jpg"
    Image.new("RGB", (64, 64), (30, 90, 200)).save(image)
    result = compute_gradcam(predictor, str(image))
    assert result["cam"].shape == (4, 4)
    assert 0.0 <= result["cam"].max() <= 1.0
    overlay = overlay_cam(result["cam"], result["image"], str(tmp_path / "cam.png"))
    assert Path(overlay).is_file()


def test_compute_gradcam_token_layout(tmp_path, monkeypatch):
    predictor = _stub_predictor(monkeypatch, TokenStub())
    from PIL import Image

    image = tmp_path / "tile.jpg"
    Image.new("RGB", (64, 64), (200, 90, 30)).save(image)
    result = compute_gradcam(predictor, str(image))
    assert result["cam"].shape == (4, 4)


def test_compute_gradcam_rejects_plain_module(monkeypatch):
    predictor = _stub_predictor(monkeypatch, nn.Flatten())
    with pytest.raises(ExplanationError):
        compute_gradcam(predictor, "unused.jpg")


# ------------------------------------------------------------ risk-coverage
def test_risk_coverage_rows_unlabeled_and_labeled():
    reports = [
        {"predicted_class": "A", "confidence": 0.9, "true_class": "A"},
        {"predicted_class": "A", "confidence": 0.8, "true_class": "B"},
        {"predicted_class": "B", "confidence": 0.7, "true_class": "B"},
        {"predicted_class": "A", "confidence": 0.6, "true_class": "A"},
    ]
    rows = risk_coverage_rows(reports, levels=4)
    assert len(rows) == 4
    assert rows[0]["coverage"] == 0.25 and rows[-1]["coverage"] == 1.0
    assert rows[0]["accuracy"] == 1.0          # only the 0.9 report retained
    assert rows[-1]["accuracy"] == 0.75
    unlabeled = risk_coverage_rows(
        [{"predicted_class": "A", "confidence": c} for c in (0.9, 0.8, 0.7)], levels=3
    )
    assert all(row["accuracy"] is None for row in unlabeled)
    assert risk_coverage_rows([]) == []

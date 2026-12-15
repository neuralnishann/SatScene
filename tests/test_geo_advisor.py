"""Tests for online AOI acquisition, the AI advisor, and change screening."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from satscene.advisor import build_aoi_briefing, build_context, rule_based_narrative
from satscene.geo import (
    GeoEngineError,
    bbox_around_point,
    bbox_from_geojson,
    change_delta,
    create_demo_aoi_raster,
    geocode_place,
    tiles_geojson,
    zoom_for_bbox,
)


# --------------------------------------------------------- city / place input
def test_bbox_around_point_creates_square_area_and_rejects_unsupported_edges():
    west, south, east, north = bbox_around_point(37.6, 55.75, 2)
    assert east - west == pytest.approx(
        (north - south) / math.cos(math.radians(55.75)))
    assert (west + east) / 2 == pytest.approx(37.6)
    assert (south + north) / 2 == pytest.approx(55.75)
    with pytest.raises(GeoEngineError, match="180°"):
        bbox_around_point(179.999, 0, 2)


def test_geocode_place_normalizes_analysis_requests_and_limits_results(monkeypatch):
    import requests

    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return [
                {"place_id": 1, "display_name": "Paris, France",
                 "lat": "48.8566", "lon": "2.3522", "type": "city"},
                {"place_id": 2, "display_name": "Paris, Texas",
                 "lat": "33.6609", "lon": "-95.5555", "type": "town"},
            ]

    def fake_get(url, *, params, headers, timeout):
        calls.append((url, params, headers, timeout))
        return Response()

    monkeypatch.setattr("satscene.geo._nominatim_last_request", 0.0)
    monkeypatch.setattr(requests, "get", fake_get)
    places = geocode_place("Analyze the city of Paris")

    assert calls[0][1]["q"] == "Paris"
    assert calls[0][1]["limit"] == 5
    assert "SatSceneStudio" in calls[0][2]["User-Agent"]
    assert len(places) == 2
    assert places[0]["latitude"] == pytest.approx(48.8566)
    assert places[1]["longitude"] == pytest.approx(-95.5555)


def test_geocode_place_rejects_empty_or_overlong_queries():
    with pytest.raises(ValueError, match="at least two"):
        geocode_place(" ")
    with pytest.raises(ValueError, match="120 characters"):
        geocode_place("x" * 121)


def test_demo_aoi_is_small_rgb_geotiff(tmp_path):
    import rasterio

    path = create_demo_aoi_raster(tmp_path / "demo.tif")
    with rasterio.open(path) as source:
        assert (source.width, source.height, source.count) == (448, 448, 3)
        assert str(source.crs) == "EPSG:4326"
        assert source.bounds.left == pytest.approx(37.58)
        assert source.bounds.right == pytest.approx(37.62)


# ------------------------------------------------------------ bbox / zoom
def test_bbox_from_geojson_handles_point_and_collection():
    point = {"type": "Point", "coordinates": [37.6, 55.75]}
    assert bbox_from_geojson(point) == (37.6, 55.75, 37.6, 55.75)
    collection = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [
                [[37.5, 55.7], [37.7, 55.7], [37.7, 55.8], [37.5, 55.8], [37.5, 55.7]],
            ]}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [37.9, 55.6]}},
        ],
    }
    assert bbox_from_geojson(collection) == (37.5, 55.6, 37.9, 55.8)


def test_bbox_from_geojson_rejects_empty():
    with pytest.raises(GeoEngineError):
        bbox_from_geojson({"type": "FeatureCollection", "features": []})


def test_zoom_for_bbox_respects_max_tiles_and_rejects_invalid():
    zoom = zoom_for_bbox(37.58, 55.74, 37.62, 55.78, max_tiles=24)
    assert 3 <= zoom <= 17
    with pytest.raises(GeoEngineError):
        zoom_for_bbox(50.0, 55.0, 37.0, 56.0)  # west > east


# --------------------------------------------------------- tiles geojson
def test_tiles_geojson_features_carry_predictions():
    summary = {
        "tile_rows": [{
            "col": 0, "row": 0, "center_x": 37.59, "center_y": 55.75,
            "predicted_class": "Desert", "confidence": 0.94,
            "low_confidence": False, "crs": "EPSG:4326",
        }],
    }
    collection = tiles_geojson(summary)
    assert collection["type"] == "FeatureCollection"
    feature = collection["features"][0]
    assert feature["geometry"]["coordinates"] == [37.59, 55.75]
    assert feature["properties"]["predicted_class"] == "Desert"
    assert feature["properties"]["confidence"] == 0.94


# ------------------------------------------------------------- change
def test_change_delta_ranks_largest_change_and_flags_settings():
    a = {"per_class": {"City": 4}, "tiles": 10,
         "class_names": ["City", "Forest"], "tile_size": 224, "stride": 224}
    b = {"per_class": {"City": 2, "Forest": 6}, "tiles": 10,
         "class_names": ["City", "Forest"], "tile_size": 224, "stride": 224}
    delta = change_delta(a, b)
    assert delta["comparable_settings"] is True
    assert delta["largest_change"]["class"] == "Forest"
    assert delta["largest_change"]["change_pp"] == pytest.approx(60.0)
    mismatched = change_delta(a, {**b, "tile_size": 512})
    assert mismatched["comparable_settings"] is False


# ---------------------------------------------------------------- advisor
def _summary():
    return {
        "run": "tinynet_run",
        "model_name": "tinynet",
        "raster": "aoi.tif",
        "crs": "EPSG:4326",
        "tiles": 4,
        "tile_size": 224,
        "stride": 224,
        "per_class": {"Desert": 2, "Parking": 1, "Beach": 1},
        "tile_rows": [
            {"col": 0, "row": 0, "predicted_class": "Desert", "confidence": 0.95,
             "low_confidence": False, "center_x": 37.59, "center_y": 55.76},
            {"col": 224, "row": 0, "predicted_class": "Parking", "confidence": 0.71,
             "low_confidence": False, "center_x": 37.61, "center_y": 55.76},
            {"col": 0, "row": 224, "predicted_class": "Beach", "confidence": 0.64,
             "low_confidence": False, "center_x": 37.59, "center_y": 55.74},
            {"col": 224, "row": 224, "predicted_class": "Desert", "confidence": 0.42,
             "low_confidence": True, "center_x": 37.61, "center_y": 55.74},
        ],
    }


def test_build_context_is_aggregate_only_and_masks_nothing():
    context = build_context(_summary())
    blob = json.dumps(context)
    assert "aoi.tif" in blob or context["n_tiles"] == 4
    assert context["class_mix"]["Desert"]["tiles"] == 2
    assert context["class_mix"]["Desert"]["mean_confidence"] == pytest.approx(0.685)
    assert context["confidence"]["mean"] is not None
    assert context["most_uncertain_tiles"][0]["confidence"] == 0.42
    # no pixel arrays or file paths beyond provenance
    assert "image" not in blob and "numpy" not in blob


def test_build_aoi_briefing_explains_tile_mix_and_review_priority():
    briefing = build_aoi_briefing(_summary())

    assert briefing["tile_count"] == 4
    assert briefing["dominant_class"] == {
        "name": "Desert", "tiles": 2, "share": 0.5,
    }
    assert briefing["class_mix"][0]["mean_confidence"] == pytest.approx(0.685)
    assert briefing["low_confidence"] == {
        "tiles": 1, "share": 0.25, "threshold": None,
    }
    assert briefing["review_tiles"][0]["confidence"] == 0.42
    assert "Mixed scene labels" in briefing["interpretation"]
    assert any("not pixel-level segmentation" in item
               for item in briefing["caveats"])


def test_build_context_includes_insight_and_change():
    from satscene.usecases import build_insight

    insight = build_insight(_summary()["tile_rows"], "coastal_hydro")
    change = change_delta(_summary(), {**_summary(), "per_class": {"Beach": 4}})
    context = build_context(_summary(), insight, change)
    assert context["use_case"]["program"] == "Coastal & hydro monitoring"
    assert context["change_between_dates"]["tiles_a"] == 4


def test_rule_based_narrative_covers_expected_sections():
    text = rule_based_narrative(_summary())
    for section in ("## Scene overview", "## What the numbers say",
                    "## Areas to verify", "## Caveats"):
        assert section in text
    assert "Desert" in text and "0.950" in text


def test_rule_based_narrative_includes_change_block():
    change = change_delta(_summary(), {**_summary(), "per_class": {"Beach": 4}})
    text = rule_based_narrative(_summary(), change=change)
    assert "## Change between dates" in text
    assert "Beach" in text


def test_provider_payload_shapes():
    from satscene.advisor import _anthropic_payload, _openai_compatible_payload

    openai_payload = _openai_compatible_payload("test-model", "sys", {"k": 1})
    assert openai_payload["model"] == "test-model"
    assert openai_payload["messages"][0]["role"] == "system"
    anthropic_payload = _anthropic_payload("test-model", "sys", {"k": 1})
    assert anthropic_payload["system"].startswith("You are a remote-sensing")
    assert anthropic_payload["max_tokens"] == 1600

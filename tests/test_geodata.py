"""Vector/raster readers, change detection and area flags."""
import json
import zipfile

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from satscene import areaintel
from satscene.geodata import (GeoDataError, attribute_profile, bbox_measures,
                              inspect_files, overlay_geojson, spectral_index)


def _square(lon, lat, size):
    return [[[lon, lat], [lon + size, lat], [lon + size, lat + size],
             [lon, lat + size], [lon, lat]]]


def test_geojson_is_measured_geodesically(tmp_path):
    path = tmp_path / "a.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "A", "kind": "park", "pop": 4},
         "geometry": {"type": "Polygon", "coordinates": _square(0.0, 0.0, 0.01)}},
        {"type": "Feature", "properties": {"name": "B", "kind": "road", "pop": 2},
         "geometry": {"type": "LineString", "coordinates": [[0, 0], [0.01, 0]]}}]}))
    state = inspect_files([path])
    summary = state["summary"]
    assert summary["kind"] == "vector" and summary["feature_count"] == 2
    # 0.01° x 0.01° at the equator is about 1.23 km²
    assert summary["total_area_km2"] == pytest.approx(1.23, rel=0.01)
    assert summary["fields"]["pop"]["sum"] == 6
    assert attribute_profile(state["dataset"], "KIND")["field"] == "kind"
    assert len(overlay_geojson(state["dataset"])["features"]) == 2


def test_zipped_shapefile_is_reprojected_to_wgs84(tmp_path):
    shapefile = pytest.importorskip("shapefile")
    from pyproj import CRS

    writer = shapefile.Writer(str(tmp_path / "utm"))
    writer.field("name", "C")
    writer.poly([[[400000, 6170000], [400000, 6171000], [401000, 6171000],
                  [401000, 6170000], [400000, 6170000]]])
    writer.record("square")
    writer.close()
    (tmp_path / "utm.prj").write_text(CRS.from_epsg(32637).to_wkt(version="WKT1_ESRI"))
    archive = tmp_path / "utm.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for ext in ("shp", "shx", "dbf", "prj"):
            bundle.write(tmp_path / f"utm.{ext}", f"utm.{ext}")
    summary = inspect_files([archive])["summary"]
    assert "32637" in summary["source_crs"]
    assert summary["total_area_km2"] == pytest.approx(1.0, rel=0.02)
    west, south, east, north = summary["bounds_wgs84"]
    assert 37 < west < east < 38 and 55 < south < north < 56


def test_csv_points_and_bad_files(tmp_path):
    csv_path = tmp_path / "p.csv"
    csv_path.write_text("id,latitude,longitude\n1,55.7,37.6\n2,55.8,37.7\n")
    assert inspect_files([csv_path])["summary"]["feature_count"] == 2
    bad = tmp_path / "p2.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(GeoDataError):
        inspect_files([bad])
    with pytest.raises(GeoDataError):
        inspect_files([tmp_path / "x.docx"])


def _raster(path, data, bounds=(37.0, 55.0, 37.01, 55.01)):
    count, height, width = data.shape
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                       count=count, dtype=data.dtype, crs="EPSG:4326",
                       transform=from_bounds(*bounds, width, height)) as target:
        target.write(data)
    return path


def test_raster_summary_and_ndvi(tmp_path):
    data = np.zeros((4, 32, 32), dtype="uint16")
    data[2] = 100   # red
    data[3] = 300   # nir
    path = _raster(tmp_path / "ms.tif", data)
    summary = inspect_files([path])["summary"]
    assert summary["band_count"] == 4 and summary["kind_hint"] == "multispectral"
    result = spectral_index(path, 4, 3, "ndvi")
    assert result["mean"] == pytest.approx(0.5)
    assert result["classes"][-1]["share"] == 1.0  # all dense vegetation


def test_pixel_change_finds_the_changed_block(tmp_path):
    rng = np.random.default_rng(0)
    before = np.full((3, 100, 100), 90, dtype="uint8")
    before[1] = 140  # green
    before += rng.integers(0, 4, before.shape, dtype="uint8")
    after = before.copy()
    after[:, 20:60, 20:60] = 230  # bright new surface replaces vegetation
    a = _raster(tmp_path / "a.tif", before)
    b = _raster(tmp_path / "b.tif", after)
    result = areaintel.pixel_change(a, b, tmp_path / "c.png", area_km2=1.0)
    assert 0.12 < result["changed_share"] < 0.22
    assert result["changed_km2"] == pytest.approx(result["changed_share"])
    assert not result["identical_imagery"]
    same = areaintel.pixel_change(a, _raster(tmp_path / "s.tif", before.copy()))
    assert same["identical_imagery"] and same["changed_share"] == 0


def test_pixel_change_splits_change_into_regions(tmp_path):
    rng = np.random.default_rng(1)
    before = np.full((3, 200, 200), 90, dtype="uint8")
    before[1] = 140  # green field
    before += rng.integers(0, 4, before.shape, dtype="uint8")
    after = before.copy()
    after[:, 20:80, 20:80] = 230      # large bright block (new surface)
    after[:, 140:170, 130:160] = 20   # smaller dark, colourless block: a shadow
    a = _raster(tmp_path / "a.tif", before)
    b = _raster(tmp_path / "b.tif", after)
    seen = []

    def classify(crops):
        seen.extend(crop.shape for crop in crops)
        return [{"class": "Forest" if i % 2 == 0 else "City", "confidence": 0.9,
                 "low_confidence": False} for i in range(len(crops))]

    result = areaintel.pixel_change(a, b, area_km2=1.0, tile_size=64,
                                    regions_dir=tmp_path / "regions", classify_fn=classify,
                                    labels=("BEFORE 2018", "AFTER 2024"))
    regions = result["regions"]
    assert [r["id"] for r in regions] == [1, 2]
    big, small = regions
    assert big["area_m2"] > small["area_m2"]
    assert big["type"] == "vegetation_loss" and big["likely_real"]
    # a dark, colourless patch that was bright before is typed as a moved shadow
    assert small["type"] == "shadow" and small["likely_real"] is False
    assert "not a change on the ground" in areaintel.describe_region(small)
    # outline is in lon/lat inside the raster bounds, around the block
    lons = [p[0] for p in big["polygon"]]
    assert 37.0 <= min(lons) < max(lons) <= 37.01
    assert big["bbox"][0] <= big["lon"] <= big["bbox"][2]
    # both dates were classified on the same crop: Forest -> City
    assert seen == [(64, 64, 3)] * 4
    assert big["before_class"] == "Forest" and big["after_class"] == "City"
    assert big["class_changed"] and big["class_change_confident"]
    assert Path(big["thumbnail"]).is_file() and Path(big["composite"]).is_file()
    assert result["region_stats"]["regions_found"] == 2
    assert result["region_stats"]["likely_artefacts"] == 1
    assert areaintel.describe_region(big).startswith("#1 Vegetation loss")


def test_water_colour_change_is_not_reported_as_land_change():
    sea_before = np.zeros((40, 3), dtype="uint8") + np.array([60, 160, 170], dtype="uint8")
    sea_after = np.zeros((40, 3), dtype="uint8") + np.array([10, 40, 45], dtype="uint8")
    refine = areaintel._refine_region_type
    assert refine(sea_before, sea_after, "vegetation_gain") == "water_surface"
    field = np.zeros((40, 3), dtype="uint8") + np.array([90, 140, 80], dtype="uint8")
    roof = np.zeros((40, 3), dtype="uint8") + np.array([200, 190, 180], dtype="uint8")
    assert refine(field, roof, "brightening") is None
    # bright sand that is dark-green sea on the later date is a shoreline change
    sand = np.zeros((40, 3), dtype="uint8") + np.array([194, 185, 181], dtype="uint8")
    dark_sea = np.zeros((40, 3), dtype="uint8") + np.array([35, 88, 55], dtype="uint8")
    assert refine(sand, dark_sea, "vegetation_gain") == "water_gain"
    assert refine(dark_sea, sand, "vegetation_loss") == "water_loss"
    assert areaintel.REFINED_TYPES["water_gain"][3] is True


def test_region_object_changes_counts_inside_each_region():
    regions = [{"id": 1, "bbox": [0.0, 0.0, 1.0, 1.0]}]
    before = {"detections": [{"class": "ship", "center": [0.5, 0.5]},
                             {"class": "ship", "center": [0.6, 0.4]},
                             {"class": "ship", "center": [5.0, 5.0]}]}
    after = {"detections": [{"class": "ship", "center": [0.5, 0.5]},
                            {"class": "plane", "center": [0.2, 0.2]}]}
    areaintel.region_object_changes(regions, before, after)
    changes = {row["class"]: (row["before"], row["after"]) for row in regions[0]["objects"]}
    assert changes == {"ship": (2, 1), "plane": (0, 1)}


def test_area_flags_rank_by_severity():
    summary = {"tiles": 4, "per_class": {"City": 3, "Forest": 1},
               "tile_rows": [{"center_x": 0, "center_y": 0, "predicted_class": "City",
                              "confidence": 0.9}] * 4}
    change = {"tile_transitions": [{"before_class": "Forest", "after_class": "City",
                                    "tiles": 2}]}
    pixel = {"changed_share": 0.2, "changed_km2": 0.2, "identical_imagery": False,
             "types": {"vegetation_loss": 0.1}}
    flags = areaintel.area_flags(summary, change=change, pixel=pixel, area_km2=1.0)
    levels = [flag["level"] for flag in flags]
    assert levels == sorted(levels, key=["critical", "high", "medium", "info"].index)
    titles = {flag["title"] for flag in flags}
    assert {"Urban expansion", "Major surface change", "Vegetation loss",
            "Urban-dominated area"} <= titles


def test_land_cover_profile_and_description():
    profile = areaintel.land_cover_profile({"City": 6, "Forest": 3, "Lake": 1}, 10)
    assert profile["group_shares"]["Built-up"] == 0.6
    text = areaintel.describe_area(profile, {"display_name": "Testville"})
    assert text.startswith("Location: Testville.") and "urban" in text


def test_bbox_measures():
    measures = bbox_measures(0.0, 0.0, 0.01, 0.01)
    assert measures["area_km2"] == pytest.approx(1.23, rel=0.01)
    assert measures["width_km"] == pytest.approx(1.113, rel=0.01)

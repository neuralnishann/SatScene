"""Geospatial tiled inference: classify a GeoTIFF area-of-interest into thematic layers.

Reads an Earth-referenced raster (GeoTIFF) with :mod:`rasterio`, slides a
window across it, classifies every window with the same registered
checkpoints used for single images, and writes back georeferenced products:

* a thematic class raster (uint8 + class colormap),
* a calibrated-confidence raster (float32),
* a per-tile CSV with geographic centers and probabilities.

Windows at raster edges are clamped to the raster bounds and resized by the
same transform used for single images, so border predictions remain valid.
The module requires ``rasterio`` (``pip install rasterio``); the thematic and
confidence outputs keep the source CRS and transform so they overlay
correctly in GIS software.
"""
from __future__ import annotations

import csv
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .data import IMAGENET_MEAN, IMAGENET_STD

try:
    import rasterio
    from rasterio.transform import xy as _transform_xy
except ImportError as error:  # pragma: no cover - exercised only without rasterio
    raise ImportError(
        "satscene.geo requires rasterio; install it with `pip install rasterio`"
    ) from error

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "Agriculture": (132, 191, 70),
    "Airport": (152, 152, 163),
    "Beach": (255, 226, 138),
    "City": (231, 76, 60),
    "Desert": (240, 196, 106),
    "Forest": (27, 122, 62),
    "Grassland": (170, 226, 104),
    "Highway": (66, 66, 74),
    "Lake": (52, 144, 235),
    "Mountain": (168, 140, 102),
    "Parking": (196, 196, 235),
    "Port": (122, 96, 180),
    "Railway": (136, 88, 70),
    "River": (88, 190, 245),
}
UNKNOWN_CLASS_ID = 255


class GeoEngineError(RuntimeError):
    """Raised for unsupported raster layouts (for example fewer than 3 bands)."""


_NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_NOMINATIM_USER_AGENT = (
    "SatSceneStudio/0.1 (https://github.com/neuralnishann/SatScene)"
)
_NOMINATIM_INTERVAL = 1.1
_nominatim_lock = threading.Lock()
_nominatim_last_request = 0.0
_ANALYZE_PREFIX = re.compile(
    r"^\s*(?:please\s+)?(?:analyze|analyse|classify|map)\s+"
    r"(?:(?:the\s+)?(?:area|city|place)\s+(?:in|of|around)\s+)?",
    re.IGNORECASE,
)


def bbox_around_point(longitude: float, latitude: float,
                      width_km: float) -> tuple[float, float, float, float]:
    """Create a square WGS84 bbox centered on a place, with width in km."""
    values = (longitude, latitude, width_km)
    if not all(np.isfinite(value) for value in values):
        raise GeoEngineError("Place coordinates and AOI width must be finite.")
    if not -180 <= longitude <= 180 or not -85.0511 <= latitude <= 85.0511:
        raise GeoEngineError(
            "The selected place is outside the imagery service's supported "
            "Web Mercator latitude/longitude range."
        )
    if not 0.1 <= width_km <= 25:
        raise GeoEngineError("AOI width must be between 0.1 and 25 km.")

    half_latitude = width_km / (2 * 111.32)
    cosine = np.cos(np.radians(latitude))
    if cosine <= 0:
        raise GeoEngineError("Could not calculate an AOI at this latitude.")
    half_longitude = half_latitude / cosine
    west, east = longitude - half_longitude, longitude + half_longitude
    south, north = latitude - half_latitude, latitude + half_latitude
    if west < -180 or east > 180:
        raise GeoEngineError(
            "This AOI would cross the 180° longitude boundary; choose a "
            "smaller width or a nearby center."
        )
    if south < -85.0511 or north > 85.0511:
        raise GeoEngineError(
            "This AOI extends beyond the imagery service's supported latitude."
        )
    return west, south, east, north


def create_demo_aoi_raster(output_path: str | Path,
                           scenario: str = "mixed") -> Path:
    """Write a synthetic, georeferenced RGB raster for AOI demos and smoke tests."""
    from rasterio.transform import from_bounds

    if scenario not in {"mixed", "urban", "coastal", "farmland"}:
        raise GeoEngineError(
            "Unknown synthetic demo scenario. Choose mixed, urban, coastal, or farmland."
        )

    width = height = 448
    y, x = np.indices((height, width))
    rgb = np.empty((3, height, width), dtype=np.uint8)
    if scenario == "urban":
        rgb[:] = np.array([96, 105, 108], dtype=np.uint8)[:, None, None]
        roads = (x % 64 < 12) | (y % 64 < 12)
        rgb[:, roads] = np.array([[55], [62], [67]], dtype=np.uint8)
        buildings = ((x % 64 > 17) & (x % 64 < 58)
                     & (y % 64 > 17) & (y % 64 < 58))
        blocks = ((x // 64 + y // 64) % 3 == 0)
        rgb[:, buildings & blocks] = np.array([[172], [157], [139]], dtype=np.uint8)
        rgb[:, buildings & ~blocks] = np.array([[137], [146], [151]], dtype=np.uint8)
        park = (x > 278) & (x < 390) & (y > 42) & (y < 168)
        rgb[:, park] = np.array([[65], [135], [72]], dtype=np.uint8)
    elif scenario == "coastal":
        rgb[0], rgb[1], rgb[2] = 36, 105, 164
        shoreline = (width * 0.43 + 34 * np.sin(y / 47)).astype(int)
        land = x > shoreline
        rgb[0, land], rgb[1, land], rgb[2, land] = 166, 176, 112
        fields = land & (((x // 24 + y // 38) % 2) == 0)
        rgb[0, fields], rgb[1, fields], rgb[2, fields] = 132, 165, 84
        beach = land & (x < shoreline + 12)
        rgb[0, beach], rgb[1, beach], rgb[2, beach] = 220, 199, 144
        harbor = (x > 278) & (x < 365) & (y > 145) & (y < 195)
        rgb[0, harbor], rgb[1, harbor], rgb[2, harbor] = 57, 91, 128
    elif scenario == "farmland":
        rgb[0], rgb[1], rgb[2] = 92, 153, 72
        field_rows = ((x + 2 * y) // 34) % 2 == 0
        rgb[0, field_rows], rgb[1, field_rows], rgb[2, field_rows] = 157, 177, 88
        farm_track = np.abs((x - 0.62 * y) - 74) < 7
        rgb[0, farm_track], rgb[1, farm_track], rgb[2, farm_track] = 120, 101, 69
        stream_x = (width * 0.82 + 10 * np.sin(y / 33)).astype(int)
        stream = np.abs(x - stream_x) < 5
        rgb[0, stream], rgb[1, stream], rgb[2, stream] = 54, 123, 164
        settlement = (x > 42) & (x < 126) & (y > 286) & (y < 388)
        roofs = settlement & ((x % 25 < 15) & (y % 25 < 15))
        rgb[0, roofs], rgb[1, roofs], rgb[2, roofs] = 154, 127, 112
    else:
        blocks = ((x // 32 + y // 32) % 2).astype(np.uint8)
        rgb[0] = 62 + blocks * 22
        rgb[1] = 104 + ((x // 48) % 2) * 24
        rgb[2] = 63 + ((y // 40) % 2) * 18

        river_x = (width * 0.58 + 22 * np.sin(y / 38)).astype(int)
        water = np.abs(x - river_x) < 15
        rgb[:, water] = np.array([[42], [120], [184]], dtype=np.uint8)
        urban = ((x // 36) % 3 == 0) & ((y // 36) % 3 == 1) & ~water
        rgb[:, urban] = np.array([[144], [139], [128]], dtype=np.uint8)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if scenario == "mixed":
        crs = "EPSG:4326"
        bounds = (37.58, 55.74, 37.62, 55.78)
    else:
        # A local projected grid keeps synthetic examples georeferenced without
        # suggesting that the generated pixels are imagery from a real place.
        crs = "EPSG:3857"
        bounds = (-5_000, -5_000, 5_000, 5_000)
    with rasterio.open(
        output_path, "w", driver="GTiff", width=width, height=height,
        count=3, dtype="uint8", crs=crs,
        transform=from_bounds(*bounds, width, height),
        compress="deflate",
    ) as target:
        target.write(rgb)
    return output_path


def create_temporal_demo_pair(output_dir: str | Path,
                              scenario: str) -> tuple[Path, Path]:
    """Create a synthetic, pixel-aligned before/after GeoTIFF demo pair."""
    import tempfile

    if scenario not in {"urban_growth", "coastal_development"}:
        raise GeoEngineError(
            "Unknown temporal demo. Choose urban_growth or coastal_development."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    first_base, second_base = (
        ("farmland", "urban") if scenario == "urban_growth"
        else ("coastal", "farmland")
    )
    with tempfile.TemporaryDirectory(prefix="satscene-change-demo-") as temp_dir:
        first_path = create_demo_aoi_raster(Path(temp_dir) / "first.tif", first_base)
        second_path = create_demo_aoi_raster(Path(temp_dir) / "second.tif", second_base)
        with rasterio.open(first_path) as first, rasterio.open(second_path) as second:
            before = first.read()
            after_template = second.read()
            profile = first.profile.copy()

    # Keep both rasters on the same base landscape and edit one region to
    # represent a simple synthetic land-cover transition.
    after = before.copy()
    height, width = before.shape[1:]
    y, x = np.indices((height, width))
    if scenario == "urban_growth":
        changed = (x > width * 0.52) & (x < width * 0.9) & (y > height * 0.12) & (y < height * 0.78)
        after[:, changed] = after_template[:, changed]
    else:
        changed = (x > width * 0.48) & (x < width * 0.78) & (y > height * 0.25) & (y < height * 0.75)
        after[:, changed] = after_template[:, changed]

    paths = (output_dir / "before.tif", output_dir / "after.tif")
    for path, pixels in zip(paths, (before, after)):
        with rasterio.open(path, "w", **profile) as target:
            target.write(pixels)
    return paths


def geocode_place(query: str) -> list[dict[str, Any]]:
    """Search up to five places with public Nominatim, respecting its rate limit."""
    query = _ANALYZE_PREFIX.sub("", query).strip().rstrip(" .,")
    if len(query) < 2:
        raise ValueError("Enter at least two characters for a place search.")
    if len(query) > 120:
        raise ValueError("Place searches must be 120 characters or fewer.")

    import requests

    global _nominatim_last_request
    with _nominatim_lock:
        wait = _NOMINATIM_INTERVAL - (time.monotonic() - _nominatim_last_request)
        if wait > 0:
            time.sleep(wait)
        try:
            response = requests.get(
                _NOMINATIM_URL,
                params={"q": query, "format": "jsonv2", "limit": 5},
                headers={"User-Agent": _NOMINATIM_USER_AGENT},
                timeout=10,
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as error:
            _nominatim_last_request = time.monotonic()
            raise GeoEngineError(
                "Place search is unavailable. Check your internet connection "
                "and try again."
            ) from error
        _nominatim_last_request = time.monotonic()

    try:
        payload = response.json()
    except ValueError as error:
        raise GeoEngineError("Place search returned an invalid response.") from error
    if not isinstance(payload, list):
        raise GeoEngineError("Place search returned an unexpected response.")

    results = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        try:
            latitude, longitude = float(item["lat"]), float(item["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if (not np.isfinite(latitude) or not np.isfinite(longitude)
                or not -90 <= latitude <= 90 or not -180 <= longitude <= 180):
            continue
        results.append({
            "place_id": item.get("place_id"),
            "display_name": str(item.get("display_name", query)),
            "latitude": latitude,
            "longitude": longitude,
            "type": str(item.get("type", "")),
        })
    return results


def tile_windows(width: int, height: int, tile_size: int, stride: int | None = None):
    """Yield rasterio-style ``((col, row), (w, h))`` windows covering the raster."""
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    if stride is None:
        stride = tile_size
    if stride < 1:
        raise ValueError("stride must be positive")
    for row in range(0, height, stride):
        for col in range(0, width, stride):
            w = min(tile_size, width - col)
            h = min(tile_size, height - row)
            yield (col, row), (w, h)


def _tile_tensor(window_rgb: np.ndarray) -> np.ndarray:
    """uint8 ``HWC`` RGB window -> normalized float32 ``CHW`` tensor values."""
    chw = window_rgb.astype(np.float32) / 255.0
    chw = chw.transpose(2, 0, 1)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return (chw - mean) / std


def classify_arrays(predictor, images: list[np.ndarray],
                    batch_size: int = 16) -> list[dict[str, Any]]:
    """Scene-classifier prediction for in-memory uint8 RGB crops (same size)."""
    import torch

    out: list[dict[str, Any]] = []
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(np.stack([_tile_tensor(image)
                                           for image in images[start:start + batch_size]]))
        _raw, calibrated = predictor.probabilities_from_tensor(batch)
        for row in calibrated.cpu():
            index = int(row.argmax().item())
            confidence = float(row[index].item())
            out.append({"class": predictor.class_names[index], "confidence": confidence,
                        "low_confidence": confidence < predictor.low_confidence})
    return out


def _class_ids_from_names(names: list[str]) -> dict[str, int]:
    return {name: index for index, name in enumerate(names)}


def classify_raster(
    raster_path: str | Path,
    predictor,
    tile_size: int = 224,
    stride: int | None = None,
    batch_size: int = 16,
    output_dir: str | Path | None = None,
    progress: Callable[[int, int], None] | None = None,
    bands: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Classify every tile of a GeoTIFF and write thematic products.

    ``bands`` selects the three raster bands used as RGB for the model
    (1-indexed; defaults to ``(1, 2, 3)``), which lets multispectral rasters
    be classified without preprocessing. Returns a summary with the tile
    table, per-class counts, and the written file paths. Tile records include
    the geographic center of each window so the workbench can place them on
    a map.
    """
    raster_path = Path(raster_path)
    with rasterio.open(raster_path) as source:
        if source.count < 3:
            raise GeoEngineError(
                f"{raster_path}: expected an RGB raster with >=3 bands, found {source.count}"
            )
        profile = source.profile
        crs = source.crs
        transform = source.transform
        width, height = source.width, source.height
        bounds = tuple(float(value) for value in source.bounds)
        resolution = tuple(float(value) for value in source.res)
        windows = list(tile_windows(width, height, tile_size, stride))
        tile_rows: list[dict[str, Any]] = []
        class_map = _class_ids_from_names(predictor.class_names)
        class_grid = np.full((height, width), UNKNOWN_CLASS_ID, dtype=np.uint8)
        confidence_grid = np.zeros((height, width), dtype=np.float32)
        bands = list(bands or (1, 2, 3))
        if len(bands) != 3 or source.count < max(bands):
            raise GeoEngineError(
                f"{raster_path}: bands {bands} unavailable in a {source.count}-band raster"
            )

        batch_tensors, batch_meta = [], []
        for index, ((col, row), (w, h)) in enumerate(windows):
            read_window = ((row, row + h), (col, col + w))
            rgb = source.read(bands, window=read_window)  # (3, h, w)
            rgb = np.transpose(rgb, (1, 2, 0))  # HWC
            if h < tile_size or w < tile_size:
                # Edge windows are smaller than tile_size; zero-pad so the
                # batch stacks uniformly (the grid is painted per real w/h).
                rgb = np.pad(rgb, ((0, tile_size - h), (0, tile_size - w), (0, 0)))
            batch_tensors.append(_tile_tensor(rgb))
            batch_meta.append((col, row, w, h))
            is_last = index == len(windows) - 1
            if len(batch_tensors) == batch_size or is_last:
                _consume_batch(predictor, batch_tensors, batch_meta, transform, crs,
                               class_map, class_grid, confidence_grid, tile_rows)
                batch_tensors, batch_meta = [], []
                if progress is not None:
                    progress(len(tile_rows), len(windows))

    outputs = {}
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = raster_path.stem
        outputs["classes"] = _write_class_raster(
            output_dir / f"{stem}_classes.tif", profile, class_grid, predictor.class_names
        )
        outputs["confidence"] = _write_confidence_raster(
            output_dir / f"{stem}_confidence.tif", profile, confidence_grid
        )
        outputs["tiles_csv"] = _write_tile_csv(
            output_dir / f"{stem}_tiles.csv", tile_rows
        )

    per_class: dict[str, int] = {}
    for row in tile_rows:
        per_class[row["predicted_class"]] = per_class.get(row["predicted_class"], 0) + 1
    return {
        "raster": str(raster_path),
        "crs": str(crs) if crs else None,
        "width": width,
        "height": height,
        "bounds": bounds,
        "resolution": resolution,
        "tile_size": tile_size,
        "stride": stride or tile_size,
        "tiles": len(tile_rows),
        "per_class": per_class,
        "class_names": list(predictor.class_names),
        "tile_rows": tile_rows,
        "outputs": outputs,
    }


def _consume_batch(predictor, tensors, meta, transform, crs, class_map,
                   class_grid, confidence_grid, tile_rows) -> None:
    """Classify one accumulated batch and paint the output grids."""
    import torch

    batch = torch.from_numpy(np.stack(tensors))
    raw, calibrated = predictor.probabilities_from_tensor(batch)
    for (col, row, w, h), raw_row, cal_row in zip(meta, raw.cpu(), calibrated.cpu()):
        index = int(cal_row.argmax().item())
        name = predictor.class_names[index]
        confidence = float(cal_row[index].item())
        center_col, center_row = col + w / 2.0, row + h / 2.0
        try:
            x, y = _transform_xy(transform, center_row, center_col)
        except Exception:  # pragma: no cover - transform without affine
            x, y = center_col, center_row
        top_values, top_indices = cal_row.topk(min(3, len(predictor.class_names)))
        tile_rows.append({
            "col": col,
            "row": row,
            "width": w,
            "height": h,
            "center_x": float(x),
            "center_y": float(y),
            "crs": str(crs) if crs else None,
            "predicted_class": name,
            "confidence": confidence,
            "raw_confidence": float(raw_row[int(raw_row.argmax().item())].item()),
            "low_confidence": confidence < predictor.low_confidence,
            "top_k": [
                (predictor.class_names[int(i)], float(v))
                for v, i in zip(top_values.tolist(), top_indices.tolist())
            ],
        })
        class_grid[row:row + h, col:col + w] = class_map[name]
        confidence_grid[row:row + h, col:col + w] = confidence


def _write_class_raster(path: Path, profile, class_grid: np.ndarray,
                        class_names: list[str]) -> str:
    profile = profile.copy()
    profile.update(driver="GTiff", count=1, dtype="uint8", nodata=UNKNOWN_CLASS_ID,
                   compress="deflate")
    with rasterio.open(path, "w", **profile) as target:
        target.write(class_grid, 1)
        colormap = {UNKNOWN_CLASS_ID: (0, 0, 0, 0)}
        for name, index in _class_ids_from_names(class_names).items():
            color = CLASS_COLORS.get(name, (200, 200, 200))
            colormap[index] = (*color, 255)
        target.write_colormap(1, colormap)
    return str(path)


def _write_confidence_raster(path: Path, profile, confidence_grid: np.ndarray) -> str:
    profile = profile.copy()
    profile.update(driver="GTiff", count=1, dtype="float32", nodata=None, compress="deflate")
    with rasterio.open(path, "w", **profile) as target:
        target.write(confidence_grid, 1)
    return str(path)


def _write_tile_csv(path: Path, tile_rows: list[dict[str, Any]]) -> str:
    fields = ["col", "row", "width", "height", "center_x", "center_y", "crs",
              "predicted_class", "confidence", "raw_confidence", "low_confidence",
              "top1", "top2", "top3"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in tile_rows:
            record = {key: row[key] for key in fields if key in row}
            for slot, (name, probability) in enumerate(row["top_k"], start=1):
                record[f"top{slot}"] = f"{name} ({probability:.3f})"
            writer.writerow(record)
    return str(path)


def render_preview_png(summary: dict[str, Any], output_path: str | Path) -> str:
    """Render the thematic class grid as a quick-look PNG with the class palette."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    with rasterio.open(summary["outputs"]["classes"]) as source:
        grid = source.read(1)
    class_names = summary["class_names"]
    rgba = np.zeros((*grid.shape, 4), dtype=np.float32)
    for index, name in enumerate(class_names):
        mask = grid == index
        color = np.array(CLASS_COLORS.get(name, (200, 200, 200)), dtype=np.float32) / 255.0
        rgba[mask, :3] = color
        rgba[mask, 3] = 1.0
    rgba[grid == UNKNOWN_CLASS_ID] = 0.0

    # Full 14-class legend so every class is identifiable even when absent
    # from this particular scene; zero-count classes are drawn muted.
    counts = summary.get("per_class") or {}
    legend_items = []
    for name in class_names:
        count = int(counts.get(name, 0))
        color = np.array(CLASS_COLORS.get(name, (200, 200, 200))) / 255.0
        item = Patch(
            facecolor=color if count else np.array([0.45, 0.45, 0.45]),
            label=f"{name} ({count})" if count else f"{name} (absent)",
        )
        if not count:
            item.set_alpha(0.45)
        legend_items.append(item)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgba, interpolation="nearest")
    ax.set_title(f"Tiled classification · {summary['tiles']} tiles · CRS {summary['crs']}")
    ax.axis("off")
    if legend_items:
        ax.legend(handles=legend_items, fontsize=6, loc="center left",
                  bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


# --------------------------------------------------------------------------
# Online AOI acquisition: fetch satellite imagery tiles for a bounding box.
# --------------------------------------------------------------------------
IMAGERY_SOURCES: dict[str, str] = {
    # Public XYZ tile endpoints; Esri World Imagery is widely used for
    # evaluation and requires no key. Attribution is expected in derived work.
    "esri_world_imagery": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
        "MapServer/tile/{z}/{y}/{x}"
    ),
    "osm_standard": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
}
SOURCE_ATTRIBUTION = {
    "esri_world_imagery": "Imagery © Esri, Maxar, Earthstar Geographics (evaluation use)",
    "osm_standard": "© OpenStreetMap contributors",
}
_MAX_CANVAS_BYTES = 96 * 1024 * 1024


def _web_mercator(lon: float, lat: float) -> tuple[float, float]:
    x = 6378137.0 * np.radians(lon)
    y = 6378137.0 * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return float(x), float(y)


def _tile_xy_from_bbox(west: float, south: float, east: float, north: float,
                       zoom: int) -> tuple[slice, slice]:
    """Closed tile-index ranges (x and y) covering the bbox at ``zoom``."""
    n = 2 ** zoom
    xmin_f = (west + 180.0) / 360.0 * n
    xmax_f = (east + 180.0) / 360.0 * n
    def _lat_to_y(lat: float) -> float:
        lat = min(max(lat, -85.05112878), 85.05112878)
        return (1.0 - np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) / np.pi) / 2 * n
    ymin_f, ymax_f = _lat_to_y(north), _lat_to_y(south)
    return (
        slice(int(np.floor(xmin_f)), int(np.floor(xmax_f))),
        slice(int(np.floor(ymin_f)), int(np.floor(ymax_f))),
    )


def zoom_for_bbox(west: float, south: float, east: float, north: float,
                  max_tiles: int = 36, start_zoom: int = 17, min_zoom: int = 3) -> int:
    """Highest zoom whose full tile count over the bbox fits ``max_tiles``."""
    if not (-180 <= west < east <= 180) or not (-85.2 <= south < north <= 85.2):
        raise GeoEngineError(f"Invalid AOI bbox: {(west, south, east, north)}")
    for zoom in range(start_zoom, min_zoom - 1, -1):
        xs, ys = _tile_xy_from_bbox(west, south, east, north, zoom)
        count = max(1, xs.stop - xs.start + 1) * max(1, ys.stop - ys.start + 1)
        if count <= max_tiles:
            return zoom
    return min_zoom


def fetch_aoi_raster(
    west: float, south: float, east: float, north: float,
    output_path: str | Path,
    source: str = "esri_world_imagery",
    zoom: int | None = None,
    max_tiles: int = 36,
    timeout: float = 20.0,
    tile_url: str | None = None,
    attribution: str | None = None,
    clip: bool = False,
    max_side: int = 1100,
) -> dict[str, Any]:
    """Download satellite tiles for a bbox and write one EPSG:4326 GeoTIFF.

    ``tile_url`` overrides the source with any ``{z}/{y}/{x}`` XYZ template
    (used for dated Esri Wayback releases). With ``clip=True`` the output
    covers exactly the requested bbox instead of the whole tile mosaic, so
    two fetches of one bbox at one zoom are pixel-aligned.

    Tiles are fetched from a public XYZ imagery source in Web Mercator,
    mosaicked, reprojected to EPSG:4326 (bilinear), and clipped to the bbox.
    Requires network access; failed tiles are skipped and reported. Returns
    provenance (zoom, tiles fetched, attribution) alongside the path.
    """
    import io

    import requests
    import rasterio.warp
    from PIL import Image
    from rasterio.transform import from_origin

    if tile_url is None and source not in IMAGERY_SOURCES:
        raise GeoEngineError(f"Unknown imagery source {source!r}; "
                             f"available: {sorted(IMAGERY_SOURCES)}")
    zoom = zoom or zoom_for_bbox(west, south, east, north, max_tiles)
    xs, ys = _tile_xy_from_bbox(west, south, east, north, zoom)
    x_range = range(xs.start, xs.stop + 1)
    y_range = range(ys.start, ys.stop + 1)
    n = 2 ** zoom
    res = 40075016.686 / (n * 256)

    from concurrent.futures import ThreadPoolExecutor

    canvas = np.zeros((len(y_range) * 256, len(x_range) * 256, 3), dtype=np.uint8)
    template = tile_url or IMAGERY_SOURCES[source]
    session = requests.Session()
    session.headers["User-Agent"] = _NOMINATIM_USER_AGENT

    def download(job):
        row_index, col_index, tx, ty = job
        url = template.format(z=zoom, x=tx % n, y=ty)
        for _attempt in range(2):
            try:
                response = session.get(url, timeout=timeout)
                response.raise_for_status()
                tile = np.asarray(Image.open(io.BytesIO(response.content)).convert("RGB"))
                return row_index, col_index, tile
            except Exception:
                continue
        return row_index, col_index, None

    jobs = [(ri, ci, tx, ty) for ri, ty in enumerate(y_range)
            for ci, tx in enumerate(x_range)]
    fetched = failed = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row_index, col_index, tile in pool.map(download, jobs):
            if tile is None or tile.shape[:2] != (256, 256):
                failed += 1
                continue
            fetched += 1
            canvas[
                row_index * 256:(row_index + 1) * 256,
                col_index * 256:(col_index + 1) * 256,
            ] = tile
    if fetched == 0:
        raise GeoEngineError(
            f"No imagery tiles could be fetched for the AOI ({failed} failures); "
            "check network connectivity."
        )

    # Web-Mercator geometry of the canvas, then a WGS84 grid sized to it.
    x_left = -20037508.342789244 + min(x_range) * 256 * res
    y_top = 20037508.342789244 - min(y_range) * 256 * res
    src_transform = from_origin(x_left, y_top, res, res)
    dst_transform, dst_w, dst_h = rasterio.warp.calculate_default_transform(
        "EPSG:3857", "EPSG:4326", canvas.shape[1], canvas.shape[0],
        *rasterio.warp.transform_bounds("EPSG:3857", "EPSG:4326",
                                        x_left,
                                        y_top - canvas.shape[0] * res,
                                        x_left + canvas.shape[1] * res, y_top),
    )
    if clip:
        x_res, y_res = dst_transform.a, -dst_transform.e
        dst_w = max(1, int(round((east - west) / x_res)))
        dst_h = max(1, int(round((north - south) / y_res)))
        scale = max(dst_w, dst_h) / max_side
        if scale > 1:
            dst_w, dst_h = max(1, int(dst_w / scale)), max(1, int(dst_h / scale))
        dst_transform = rasterio.transform.from_bounds(west, south, east, north, dst_w, dst_h)
        scale = 1.0
    else:
        scale = max(dst_w, dst_h) / max_side
    if scale > 1:
        dst_w, dst_h = int(dst_w / scale), int(dst_h / scale)
        dst_transform = rasterio.transform.from_bounds(
            *rasterio.warp.transform_bounds("EPSG:3857", "EPSG:4326",
                                            x_left,
                                            y_top - canvas.shape[0] * res,
                                            x_left + canvas.shape[1] * res, y_top),
            dst_w, dst_h,
        )
    output = np.zeros((3, dst_h, dst_w), dtype=np.uint8)
    for band in range(3):
        rasterio.warp.reproject(
            canvas[:, :, band], output[band],
            src_transform=src_transform, src_crs="EPSG:3857",
            dst_transform=dst_transform, dst_crs="EPSG:4326",
            resampling=rasterio.warp.Resampling.bilinear,
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_path, "w", driver="GTiff", width=dst_w, height=dst_h, count=3,
        dtype="uint8", crs="EPSG:4326", transform=dst_transform, compress="deflate",
    ) as target:
        target.write(output)
    return {
        "path": str(output_path),
        "source": source,
        "attribution": attribution or SOURCE_ATTRIBUTION.get(source, source),
        "zoom": zoom,
        # true ground resolution of the source tiles (the output may be resampled)
        "native_gsd_m": round(40075016.686 * math.cos(math.radians((south + north) / 2))
                              / (256 * 2 ** zoom), 3),
        "width": dst_w,
        "height": dst_h,
        "clipped": clip,
        "tiles_fetched": fetched,
        "tiles_failed": failed,
        "bounds": [west, south, east, north],
    }


def bbox_from_geojson(data: dict) -> tuple[float, float, float, float]:
    """Union bounds ``(west, south, east, north)`` of a GeoJSON document.

    Accepts FeatureCollection, Feature, or bare geometry objects; Polygon
    rings and LineString/Point coordinates are flattened recursively.
    """
    lons: list[float] = []
    lats: list[float] = []

    def _flatten(coords) -> None:
        # A position is [lon, lat, ...]: first element numeric. Anything else
        # is a nested ring/multi-geometry list to recurse into.
        if isinstance(coords, (list, tuple)) and coords and isinstance(coords[0], (int, float)):
            lons.append(float(coords[0]))
            lats.append(float(coords[1]))
            return
        for value in coords:
            _flatten(value)

    def _walk(node) -> None:
        if isinstance(node, dict):
            if "coordinates" in node:
                _flatten(node["coordinates"])
            elif "geometry" in node:
                _walk(node["geometry"])
            elif "features" in node:
                for feature in node["features"]:
                    _walk(feature)
            else:
                raise GeoEngineError("GeoJSON object lacks coordinates/features")

    _walk(data)
    if not lons:
        raise GeoEngineError("No coordinates found in GeoJSON document")
    return min(lons), min(lats), max(lons), max(lats)


def tiles_geojson(summary: dict[str, Any]) -> dict[str, Any]:
    """GeoJSON FeatureCollection of per-tile predictions (center points).

    Each feature carries the predicted class, calibrated confidence, tile
    indices, and the flagged flag, in the summary's CRS — ready for QGIS
    "Add vector layer".
    """
    features = []
    for row in summary.get("tile_rows", []):
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [row["center_x"], row["center_y"]],
            },
            "properties": {
                "tile_col": row["col"],
                "tile_row": row["row"],
                "predicted_class": row["predicted_class"],
                "confidence": round(row["confidence"], 4),
                "low_confidence": bool(row.get("low_confidence")),
                "crs": row.get("crs"),
            },
        })
    return {"type": "FeatureCollection", "features": features}


def change_delta(summary_a: dict[str, Any], summary_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two AOI classification summaries over the same class set.

    Returns per-class tile counts, shares, and the share change in percentage
    points, sorted by absolute change. The comparison assumes both summaries
    used the same run, tile size, and stride; that assumption is reported
    back so the caller can surface it.
    """
    counts_a = summary_a.get("per_class", {})
    counts_b = summary_b.get("per_class", {})
    total_a = max(int(summary_a.get("tiles") or 0), 1)
    total_b = max(int(summary_b.get("tiles") or 0), 1)
    rows = []
    for name in summary_a.get("class_names", sorted(set(counts_a) | set(counts_b))):
        share_a = counts_a.get(name, 0) / total_a
        share_b = counts_b.get(name, 0) / total_b
        rows.append({
            "class": name,
            "tiles_a": counts_a.get(name, 0),
            "tiles_b": counts_b.get(name, 0),
            "share_a": round(share_a, 4),
            "share_b": round(share_b, 4),
            "change_pp": round((share_b - share_a) * 100, 2),
        })
    rows.sort(key=lambda row: -abs(row["change_pp"]))
    comparable = (
        summary_a.get("tile_size") == summary_b.get("tile_size")
        and summary_a.get("stride") == summary_b.get("stride")
    )
    return {
        "rows": rows,
        "tiles_a": total_a,
        "tiles_b": total_b,
        "comparable_settings": comparable,
        "largest_change": rows[0] if rows else None,
    }

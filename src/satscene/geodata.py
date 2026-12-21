"""Universal geospatial data reader: vector and raster files in, analysis out.

Studio's data agents work on whatever an analyst brings, not only RGB scenes:

* **Vector** — GeoJSON / JSON, ESRI Shapefile (``.shp`` set or a ``.zip``),
  KML, GPX and CSV with latitude/longitude columns. Geometries are reprojected
  to WGS84 (from GeoJSON ``crs`` members or a Shapefile ``.prj``) and measured
  geodesically on the WGS84 ellipsoid (areas in km², lengths in km).
* **Raster** — GeoTIFF / COG and anything else GDAL reads through rasterio:
  CRS, resolution in metres, footprint, per-band statistics, band roles, and
  normalized-difference spectral indices (NDVI, NDWI, NDBI or custom).

Everything returned is JSON-safe so it can be shown in the UI and handed to
the local agents as recorded evidence.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree

import numpy as np

VECTOR_SUFFIXES = {".geojson", ".json", ".shp", ".zip", ".kml", ".gpx", ".csv"}
RASTER_SUFFIXES = {".tif", ".tiff", ".gtiff", ".img", ".jp2", ".vrt", ".nc"}
SHAPEFILE_PARTS = {".shp", ".shx", ".dbf", ".prj", ".cpg"}
MAX_OVERLAY_FEATURES = 3000
MAX_FEATURE_VERTICES = 4000

INDEX_PRESETS: dict[str, dict[str, Any]] = {
    "ndvi": {"name": "NDVI", "bands": ("nir", "red"),
             "meaning": "vegetation vigour (higher = denser green vegetation)",
             "classes": [(-1.0, 0.0, "water / non-vegetated"), (0.0, 0.2, "bare or built"),
                         (0.2, 0.5, "sparse vegetation"), (0.5, 1.01, "dense vegetation")]},
    "ndwi": {"name": "NDWI", "bands": ("green", "nir"),
             "meaning": "open water (positive values usually water)",
             "classes": [(-1.0, 0.0, "non-water"), (0.0, 0.3, "moist / possible water"),
                         (0.3, 1.01, "open water")]},
    "ndbi": {"name": "NDBI", "bands": ("swir", "nir"),
             "meaning": "built-up surfaces (higher = more built-up / bare)",
             "classes": [(-1.0, 0.0, "vegetation / water"), (0.0, 0.2, "mixed"),
                         (0.2, 1.01, "built-up or bare")]},
}


class GeoDataError(ValueError):
    """The file could not be read as supported geospatial data."""


# ------------------------------------------------------------------ helpers
def _geod():
    from pyproj import Geod

    return Geod(ellps="WGS84")


def _iter_positions(coords: Any) -> Iterable[tuple[float, float]]:
    if isinstance(coords, (list, tuple)) and coords and isinstance(coords[0], (int, float)):
        yield float(coords[0]), float(coords[1])
        return
    for value in coords or []:
        yield from _iter_positions(value)


def _map_positions(coords: Any, fn) -> Any:
    if isinstance(coords, (list, tuple)) and coords and isinstance(coords[0], (int, float)):
        x, y = fn(float(coords[0]), float(coords[1]))
        return [x, y]
    return [_map_positions(value, fn) for value in coords]


def _transformer(crs: Any):
    """A to-WGS84 transformer, or None when the CRS already is WGS84."""
    if crs is None:
        return None
    from pyproj import CRS, Transformer

    source = CRS.from_user_input(crs)
    if source.to_epsg() == 4326 or source.equals(CRS.from_epsg(4326), ignore_axis_order=True):
        return None
    return Transformer.from_crs(source, CRS.from_epsg(4326), always_xy=True)


def _reproject_geometry(geometry: dict[str, Any], transformer) -> dict[str, Any]:
    if transformer is None or not geometry:
        return geometry
    if geometry.get("type") == "GeometryCollection":
        return {"type": "GeometryCollection",
                "geometries": [_reproject_geometry(g, transformer)
                               for g in geometry.get("geometries", [])]}
    return {"type": geometry["type"],
            "coordinates": _map_positions(geometry["coordinates"], transformer.transform)}


def _ring_area_km2(ring: list[list[float]]) -> float:
    if len(ring) < 3:
        return 0.0
    lons = [point[0] for point in ring]
    lats = [point[1] for point in ring]
    area, _perimeter = _geod().polygon_area_perimeter(lons, lats)
    return abs(area) / 1e6


def _line_length_km(line: list[list[float]]) -> float:
    if len(line) < 2:
        return 0.0
    return _geod().line_length([p[0] for p in line], [p[1] for p in line]) / 1000.0


def geometry_measures(geometry: dict[str, Any] | None) -> dict[str, float]:
    """Geodesic area (km²) and length/perimeter (km) of a WGS84 geometry."""
    if not geometry:
        return {"area_km2": 0.0, "length_km": 0.0}
    kind = geometry.get("type")
    coords = geometry.get("coordinates") or []
    area = length = 0.0
    if kind == "Polygon":
        polygons = [coords]
    elif kind == "MultiPolygon":
        polygons = coords
    else:
        polygons = []
    for polygon in polygons:
        if polygon:
            area += _ring_area_km2(polygon[0]) - sum(_ring_area_km2(r) for r in polygon[1:])
            length += _line_length_km(polygon[0])
    if kind == "LineString":
        length += _line_length_km(coords)
    elif kind == "MultiLineString":
        length += sum(_line_length_km(line) for line in coords)
    elif kind == "GeometryCollection":
        for part in geometry.get("geometries", []):
            measures = geometry_measures(part)
            area += measures["area_km2"]
            length += measures["length_km"]
    return {"area_km2": max(area, 0.0), "length_km": length}


def bbox_measures(west: float, south: float, east: float, north: float) -> dict[str, Any]:
    """Geodesic footprint of a WGS84 bounding box."""
    geod = _geod()
    mid_lat = (south + north) / 2
    width = geod.line_length([west, east], [mid_lat, mid_lat]) / 1000
    height = geod.line_length([(west + east) / 2] * 2, [south, north]) / 1000
    area = _ring_area_km2([[west, south], [east, south], [east, north],
                           [west, north], [west, south]])
    return {"area_km2": round(area, 4), "width_km": round(width, 3),
            "height_km": round(height, 3),
            "centroid": [round((west + east) / 2, 6), round(mid_lat, 6)]}


def _thin(coords: Any, step: int) -> Any:
    if isinstance(coords, (list, tuple)) and coords and isinstance(coords[0], (int, float)):
        return [round(float(coords[0]), 6), round(float(coords[1]), 6)]
    if coords and isinstance(coords[0], (list, tuple)) and coords[0] \
            and isinstance(coords[0][0], (int, float)):
        kept = coords[::step]
        if coords[-1] is not kept[-1]:
            kept = list(kept) + [coords[-1]]
        return [_thin(point, step) for point in kept]
    return [_thin(value, step) for value in coords]


def _overlay_geometry(geometry: dict[str, Any]) -> dict[str, Any]:
    if geometry.get("type") == "GeometryCollection":
        return {"type": "GeometryCollection",
                "geometries": [_overlay_geometry(g) for g in geometry.get("geometries", [])]}
    vertices = sum(1 for _ in _iter_positions(geometry.get("coordinates")))
    step = max(1, math.ceil(vertices / MAX_FEATURE_VERTICES))
    return {"type": geometry["type"], "coordinates": _thin(geometry["coordinates"], step)}


# ------------------------------------------------------------------ vector readers
def _geojson_features(data: Any) -> tuple[list[dict[str, Any]], Any]:
    crs = None
    if isinstance(data, dict):
        name = ((data.get("crs") or {}).get("properties") or {}).get("name")
        if name:
            match = re.search(r"EPSG:+(\d+)", str(name))
            crs = f"EPSG:{match.group(1)}" if match else (None if "CRS84" in str(name) else name)
    features: list[dict[str, Any]] = []
    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        kind = node.get("type")
        if kind == "FeatureCollection":
            for feature in node.get("features", []):
                walk(feature)
        elif kind == "Feature":
            features.append({"type": "Feature", "geometry": node.get("geometry"),
                             "properties": dict(node.get("properties") or {})})
        elif kind in {"Point", "MultiPoint", "LineString", "MultiLineString",
                      "Polygon", "MultiPolygon", "GeometryCollection"}:
            features.append({"type": "Feature", "geometry": node, "properties": {}})
    if isinstance(data, list):
        for item in data:
            walk(item)
    else:
        walk(data)
    return features, crs


def _read_shapefile(paths: list[Path]) -> tuple[list[dict[str, Any]], Any]:
    import shapefile  # pyshp

    shp = next((p for p in paths if p.suffix.lower() == ".shp"), None)
    if shp is None:
        raise GeoDataError("A Shapefile needs its .shp part (with .shx and .dbf).")
    stem = shp.with_suffix("")
    parts = {p.suffix.lower(): p for p in paths if p.with_suffix("") == stem}
    prj = parts.get(".prj")
    crs = prj.read_text(errors="ignore") if prj else None
    encoding = "utf-8"
    if ".cpg" in parts:
        encoding = parts[".cpg"].read_text(errors="ignore").strip() or "utf-8"
    try:
        reader = shapefile.Reader(str(shp), encoding=encoding, encodingErrors="replace")
    except shapefile.ShapefileException as error:
        raise GeoDataError(f"Could not read the Shapefile: {error}") from error
    names = [field[0] for field in reader.fields[1:]]
    features = []
    with reader:
        for shape_record in reader.iterShapeRecords():
            geometry = shape_record.shape.__geo_interface__ if shape_record.shape.points else None
            properties = {}
            for name, value in zip(names, shape_record.record):
                if isinstance(value, bytes):
                    value = value.decode(encoding, errors="replace")
                elif hasattr(value, "isoformat"):
                    value = value.isoformat()
                properties[name] = value
            features.append({"type": "Feature", "geometry": geometry, "properties": properties})
    return features, crs


def _kml_coords(text: str | None) -> list[list[float]]:
    points = []
    for token in (text or "").split():
        parts = token.split(",")
        if len(parts) >= 2:
            try:
                points.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue
    return points


def _strip(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _kml_geometry(node: ElementTree.Element) -> dict[str, Any] | None:
    tag = _strip(node.tag)
    if tag == "Point":
        coords = _kml_coords(next((c.text for c in node.iter() if _strip(c.tag) == "coordinates"), ""))
        return {"type": "Point", "coordinates": coords[0]} if coords else None
    if tag == "LineString":
        coords = _kml_coords(next((c.text for c in node.iter() if _strip(c.tag) == "coordinates"), ""))
        return {"type": "LineString", "coordinates": coords} if len(coords) >= 2 else None
    if tag == "Polygon":
        rings = []
        for boundary in node:
            if _strip(boundary.tag) in {"outerBoundaryIs", "innerBoundaryIs"}:
                ring = _kml_coords(next((c.text for c in boundary.iter()
                                         if _strip(c.tag) == "coordinates"), ""))
                if len(ring) >= 3:
                    if _strip(boundary.tag) == "outerBoundaryIs":
                        rings.insert(0, ring)
                    else:
                        rings.append(ring)
        return {"type": "Polygon", "coordinates": rings} if rings else None
    if tag == "MultiGeometry":
        parts = [g for g in (_kml_geometry(child) for child in node) if g]
        return {"type": "GeometryCollection", "geometries": parts} if parts else None
    return None


def _read_kml(text: str) -> list[dict[str, Any]]:
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as error:
        raise GeoDataError(f"Could not parse KML: {error}") from error
    features = []
    for placemark in root.iter():
        if _strip(placemark.tag) != "Placemark":
            continue
        properties: dict[str, Any] = {}
        geometry = None
        for child in placemark:
            tag = _strip(child.tag)
            if tag in {"name", "description"}:
                properties[tag] = (child.text or "").strip()
            elif tag == "ExtendedData":
                for data in child.iter():
                    if _strip(data.tag) in {"Data", "SimpleData"} and data.get("name"):
                        value = data.text
                        for sub in data:
                            if _strip(sub.tag) == "value":
                                value = sub.text
                        properties[data.get("name")] = (value or "").strip()
            elif geometry is None:
                geometry = _kml_geometry(child)
        features.append({"type": "Feature", "geometry": geometry, "properties": properties})
    return features


def _read_gpx(text: str) -> list[dict[str, Any]]:
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as error:
        raise GeoDataError(f"Could not parse GPX: {error}") from error
    features = []
    for node in root.iter():
        tag = _strip(node.tag)
        if tag == "wpt":
            name = next((c.text for c in node if _strip(c.tag) == "name"), None)
            features.append({"type": "Feature", "properties": {"name": name, "kind": "waypoint"},
                             "geometry": {"type": "Point", "coordinates": [
                                 float(node.get("lon")), float(node.get("lat"))]}})
        elif tag in {"trkseg", "rte"}:
            points = [[float(p.get("lon")), float(p.get("lat"))] for p in node
                      if _strip(p.tag) in {"trkpt", "rtept"}]
            if len(points) >= 2:
                features.append({"type": "Feature", "properties": {"kind": "track" if tag == "trkseg" else "route"},
                                 "geometry": {"type": "LineString", "coordinates": points}})
    return features


_LAT_NAMES = ("latitude", "lat", "y", "lat_dd", "decimallatitude")
_LON_NAMES = ("longitude", "lon", "lng", "long", "x", "lon_dd", "decimallongitude")


def _read_csv(text: str) -> list[dict[str, Any]]:
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
    if not rows:
        raise GeoDataError("The CSV file has no data rows.")
    columns = {name.strip().lower(): name for name in rows[0].keys() if name}
    lat = next((columns[n] for n in _LAT_NAMES if n in columns), None)
    lon = next((columns[n] for n in _LON_NAMES if n in columns), None)
    if not lat or not lon:
        raise GeoDataError("The CSV needs latitude/longitude columns "
                           "(e.g. 'lat' and 'lon', or 'latitude' and 'longitude').")
    features = []
    for row in rows:
        try:
            x, y = float(row[lon]), float(row[lat])
        except (TypeError, ValueError):
            continue
        properties = {k: _coerce(v) for k, v in row.items() if k not in {lat, lon} and k}
        features.append({"type": "Feature", "properties": properties,
                         "geometry": {"type": "Point", "coordinates": [x, y]}})
    return features


def _coerce(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text == "":
        return None
    try:
        number = float(text)
        return int(number) if number.is_integer() and "." not in text else number
    except ValueError:
        return text


def read_vector(paths: list[Path] | Path) -> dict[str, Any]:
    """Read one vector dataset (possibly several Shapefile parts) to WGS84."""
    paths = [Path(p) for p in (paths if isinstance(paths, list) else [paths])]
    primary = paths[0]
    suffixes = {p.suffix.lower() for p in paths}
    crs: Any = None
    if ".zip" in suffixes:
        archive = next(p for p in paths if p.suffix.lower() == ".zip")
        workdir = Path(tempfile.mkdtemp(prefix="satscene_shp_"))
        with zipfile.ZipFile(archive) as bundle:
            members = [m for m in bundle.namelist()
                       if not Path(m).name.startswith("._") and not m.startswith("__MACOSX")]
            for member in members:
                target = workdir / Path(member).name
                if Path(member).suffix.lower() in SHAPEFILE_PARTS | {".geojson", ".json", ".kml"}:
                    target.write_bytes(bundle.read(member))
        inner = sorted(workdir.iterdir())
        if any(p.suffix.lower() == ".shp" for p in inner):
            features, crs = _read_shapefile(inner)
            fmt = "ESRI Shapefile (zip)"
        elif inner:
            return {**read_vector(inner[0]), "format": f"{inner[0].suffix[1:].upper()} (zip)"}
        else:
            raise GeoDataError("The zip archive contains no Shapefile, GeoJSON or KML.")
    elif suffixes & SHAPEFILE_PARTS:
        features, crs = _read_shapefile(paths)
        fmt = "ESRI Shapefile"
    else:
        text = primary.read_text(encoding="utf-8-sig", errors="replace")
        suffix = primary.suffix.lower()
        if suffix in {".geojson", ".json"}:
            try:
                features, crs = _geojson_features(json.loads(text))
            except json.JSONDecodeError as error:
                raise GeoDataError(f"Invalid GeoJSON: {error}") from error
            fmt = "GeoJSON"
        elif suffix == ".kml":
            features, fmt = _read_kml(text), "KML"
        elif suffix == ".gpx":
            features, fmt = _read_gpx(text), "GPX"
        elif suffix == ".csv":
            features, fmt = _read_csv(text), "CSV points"
        else:
            raise GeoDataError(f"Unsupported vector format: {suffix}")
    if not features:
        raise GeoDataError("No features were found in the file.")
    try:
        transformer = _transformer(crs)
    except Exception as error:  # unknown projection text
        raise GeoDataError(f"Could not interpret the coordinate system: {error}") from error
    crs_label = "EPSG:4326 (WGS84)"
    if crs:
        from pyproj import CRS

        try:
            source = CRS.from_user_input(crs)
            crs_label = f"{source.name}" + (f" (EPSG:{source.to_epsg()})" if source.to_epsg() else "")
        except Exception:
            crs_label = str(crs)[:80]
    for feature in features:
        if feature.get("geometry"):
            feature["geometry"] = _reproject_geometry(feature["geometry"], transformer)
    return {"format": fmt, "source_crs": crs_label, "features": features,
            "name": primary.name}


def _field_profile(values: list[Any]) -> dict[str, Any]:
    present = [v for v in values if v not in (None, "")]
    numbers = [float(v) for v in present if isinstance(v, (int, float)) and not isinstance(v, bool)]
    profile: dict[str, Any] = {"non_null": len(present), "unique": len({str(v) for v in present})}
    if present and len(numbers) == len(present):
        array = np.asarray(numbers, dtype=float)
        profile.update(type="number", min=round(float(array.min()), 4),
                       max=round(float(array.max()), 4), mean=round(float(array.mean()), 4),
                       median=round(float(np.median(array)), 4),
                       sum=round(float(array.sum()), 4))
    else:
        profile["type"] = "boolean" if present and all(isinstance(v, bool) for v in present) else "text"
        profile["top_values"] = [{"value": str(value)[:60], "count": count}
                                 for value, count in Counter(str(v) for v in present).most_common(6)]
    return profile


def _label_for(properties: dict[str, Any], index: int) -> str:
    for key in ("name", "NAME", "Name", "title", "label", "id", "ID", "fid"):
        if properties.get(key) not in (None, ""):
            return str(properties[key])[:60]
    return f"feature {index + 1}"


def vector_summary(dataset: dict[str, Any]) -> dict[str, Any]:
    """Counts, extent, geodesic measures and an attribute profile."""
    features = dataset["features"]
    geometry_types = Counter((f.get("geometry") or {}).get("type", "None") for f in features)
    lons, lats = [], []
    total_area = total_length = 0.0
    measured = []
    for index, feature in enumerate(features):
        geometry = feature.get("geometry")
        for lon, lat in _iter_positions((geometry or {}).get("coordinates")):
            lons.append(lon)
            lats.append(lat)
        if geometry and geometry.get("type") == "GeometryCollection":
            for part in geometry.get("geometries", []):
                for lon, lat in _iter_positions(part.get("coordinates")):
                    lons.append(lon)
                    lats.append(lat)
        measures = geometry_measures(geometry)
        feature["properties"]["_area_km2"] = round(measures["area_km2"], 6)
        feature["properties"]["_length_km"] = round(measures["length_km"], 4)
        total_area += measures["area_km2"]
        total_length += measures["length_km"]
        measured.append((index, measures))
    if not lons:
        raise GeoDataError("The features have no coordinates.")
    if not (-180.5 <= min(lons) and max(lons) <= 180.5 and -90.5 <= min(lats) and max(lats) <= 90.5):
        raise GeoDataError("Coordinates are outside longitude/latitude ranges; the file's "
                           "projection is missing (add a .prj or GeoJSON 'crs').")
    bounds = [min(lons), min(lats), max(lons), max(lats)]
    keys: list[str] = []
    for feature in features:
        for key in feature["properties"]:
            if key not in keys and not key.startswith("_"):
                keys.append(key)
    fields = {key: _field_profile([f["properties"].get(key) for f in features])
              for key in keys[:60]}
    largest = sorted(measured, key=lambda item: -(item[1]["area_km2"] or item[1]["length_km"]))[:8]
    largest_rows = [{"feature": _label_for(features[i]["properties"], i),
                     "area_km2": round(m["area_km2"], 4), "length_km": round(m["length_km"], 3)}
                    for i, m in largest if m["area_km2"] or m["length_km"]]
    return {
        "kind": "vector",
        "name": dataset["name"],
        "format": dataset["format"],
        "source_crs": dataset["source_crs"],
        "feature_count": len(features),
        "geometry_types": dict(geometry_types),
        "bounds_wgs84": [round(v, 6) for v in bounds],
        "extent": bbox_measures(*bounds) if bounds[2] > bounds[0] and bounds[3] > bounds[1]
                  else {"centroid": [round(bounds[0], 6), round(bounds[1], 6)]},
        "total_area_km2": round(total_area, 4),
        "total_length_km": round(total_length, 3),
        "fields": fields,
        "largest_features": largest_rows,
        "vertex_count": len(lons),
    }


def overlay_geojson(dataset: dict[str, Any]) -> dict[str, Any]:
    """A light WGS84 FeatureCollection for map display."""
    features = []
    for feature in dataset["features"][:MAX_OVERLAY_FEATURES]:
        geometry = feature.get("geometry")
        if not geometry:
            continue
        properties = {k: v for k, v in feature["properties"].items()
                      if isinstance(v, (str, int, float, bool)) or v is None}
        features.append({"type": "Feature", "geometry": _overlay_geometry(geometry),
                         "properties": properties})
    return {"type": "FeatureCollection", "features": features,
            "truncated": len(dataset["features"]) > MAX_OVERLAY_FEATURES}


def attribute_profile(dataset: dict[str, Any], field: str) -> dict[str, Any]:
    features = dataset["features"]
    available = sorted({k for f in features for k in f["properties"] if not k.startswith("_")})
    match = next((k for k in available if k.lower() == str(field).lower()), None)
    if match is None:
        return {"error": f"unknown field {field!r}", "available_fields": available[:60]}
    values = [f["properties"].get(match) for f in features]
    profile = _field_profile(values)
    profile["field"] = match
    if profile.get("type") == "text":
        areas: dict[str, float] = {}
        for feature in features:
            key = str(feature["properties"].get(match))
            areas[key] = areas.get(key, 0.0) + feature["properties"].get("_area_km2", 0.0)
        if any(areas.values()):
            profile["area_km2_by_value"] = dict(sorted(
                ((k, round(v, 4)) for k, v in areas.items()), key=lambda kv: -kv[1])[:10])
    return profile


def feature_lookup(dataset: dict[str, Any], field: str | None = None,
                   value: Any = None, limit: int = 10) -> dict[str, Any]:
    rows = []
    for index, feature in enumerate(dataset["features"]):
        properties = feature["properties"]
        if field and value is not None:
            if str(properties.get(field, "")).lower() != str(value).lower():
                continue
        rows.append({"feature": _label_for(properties, index),
                     "geometry": (feature.get("geometry") or {}).get("type"),
                     "properties": {k: v for k, v in list(properties.items())[:14]}})
        if len(rows) >= limit:
            break
    return {"matches": len(rows), "features": rows}


def matching_vector_features(
    dataset: dict[str, Any],
    search: str = "",
    geometry_type: str = "",
) -> Iterable[tuple[int, dict[str, Any]]]:
    """Yield source features matching a case-insensitive text/type filter."""
    query = search.strip().casefold()
    geometry_filter = geometry_type.strip().casefold()
    for index, feature in enumerate(dataset["features"]):
        geometry = feature.get("geometry") or {}
        kind = str(geometry.get("type") or "None")
        if geometry_filter and kind.casefold() != geometry_filter:
            continue
        properties = feature.get("properties") or {}
        if query:
            searchable = " ".join(
                [kind, _label_for(properties, index)]
                + [f"{key} {value}" for key, value in properties.items()
                   if not key.startswith("_")]
            )
            if query not in searchable.casefold():
                continue
        yield index, feature


def vector_feature_page(
    dataset: dict[str, Any],
    search: str = "",
    geometry_type: str = "",
    offset: int = 0,
    limit: int = 50,
) -> dict[str, Any]:
    """Return one page of feature attributes and the complete match count."""
    rows = []
    total = 0
    for index, feature in matching_vector_features(dataset, search, geometry_type):
        if offset <= total < offset + limit:
            geometry = feature.get("geometry") or {}
            properties = {
                key: value for key, value in (feature.get("properties") or {}).items()
                if not key.startswith("_")
            }
            rows.append({
                "index": index + 1,
                "label": _label_for(properties, index),
                "geometry": geometry.get("type") or "None",
                "properties": properties,
            })
        total += 1
    return {"total": total, "offset": offset, "limit": limit, "features": rows}


# ------------------------------------------------------------------ raster
_ROLE_PATTERNS = {
    "blue": r"\b(blue|b0?2|band ?2)\b", "green": r"\b(green|b0?3)\b",
    "red": r"\b(red|b0?4)\b", "nir": r"\b(nir|near.?infrared|b0?8a?|b5_landsat)\b",
    "swir": r"\b(swir|short.?wave|b1[12])\b",
}


def guess_band_roles(descriptions: list[str | None], colorinterp: list[str],
                     count: int) -> dict[str, int]:
    """Band numbers (1-based) for blue/green/red/nir/swir when they can be inferred."""
    roles: dict[str, int] = {}
    for index, text in enumerate(descriptions):
        label = (text or "").lower()
        for role, pattern in _ROLE_PATTERNS.items():
            if role not in roles and label and re.search(pattern, label):
                roles[role] = index + 1
    for index, interp in enumerate(colorinterp):
        name = str(interp).lower()
        if name in {"red", "green", "blue"} and name not in roles:
            roles[name] = index + 1
    if not roles and count >= 3:
        roles = {"red": 1, "green": 2, "blue": 3}
    return roles


def _sample(source, band: int, max_side: int = 1024) -> np.ma.MaskedArray:
    scale = max(source.width, source.height) / max_side
    shape = (max(1, int(source.height / max(scale, 1))), max(1, int(source.width / max(scale, 1))))
    data = source.read(band, out_shape=shape, masked=True)
    return data.astype("float64")


def raster_summary(path: str | Path) -> dict[str, Any]:
    """Metadata, footprint and per-band statistics of a raster file."""
    import rasterio
    from rasterio.warp import transform_bounds

    path = Path(path)
    try:
        source = rasterio.open(path)
    except rasterio.errors.RasterioError as error:
        raise GeoDataError(f"Could not read the raster: {error}") from error
    with source:
        crs = source.crs
        bounds = list(source.bounds)
        wgs84 = list(transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)) if crs else None
        res_x, res_y = source.res
        pixel_m = None
        if crs is not None:
            if crs.is_geographic and wgs84:
                lat = math.radians((wgs84[1] + wgs84[3]) / 2)
                pixel_m = [round(res_x * 111_320 * math.cos(lat), 3), round(res_y * 110_574, 3)]
            else:
                factor = crs.linear_units_factor[1] if crs.linear_units_factor else 1.0
                pixel_m = [round(res_x * factor, 3), round(res_y * factor, 3)]
        descriptions = list(source.descriptions)
        colorinterp = [ci.name for ci in source.colorinterp]
        bands = []
        for band in range(1, min(source.count, 16) + 1):
            data = _sample(source, band)
            valid = data.compressed()
            stats: dict[str, Any] = {"band": band, "description": descriptions[band - 1],
                                     "color": colorinterp[band - 1],
                                     "dtype": source.dtypes[band - 1],
                                     "nodata_share": round(float(np.ma.getmaskarray(data).mean()), 4)}
            if valid.size:
                p2, p50, p98 = np.percentile(valid, [2, 50, 98])
                stats.update(min=round(float(valid.min()), 4), max=round(float(valid.max()), 4),
                             mean=round(float(valid.mean()), 4), std=round(float(valid.std()), 4),
                             p2=round(float(p2), 4), median=round(float(p50), 4),
                             p98=round(float(p98), 4))
            bands.append(stats)
        roles = guess_band_roles(descriptions, colorinterp, source.count)
        kind_hint = "imagery"
        if source.count == 1:
            band = bands[0]
            if "float" in band["dtype"] and band.get("min") is not None and \
                    -500 <= band["min"] and band["max"] <= 9000 and band["std"] > 1:
                kind_hint = "single-band continuous (possibly elevation / DEM)"
            elif "int" in band["dtype"] and band.get("max") is not None and band["max"] <= 255:
                kind_hint = "single-band (thematic, panchromatic or index)"
            else:
                kind_hint = "single-band"
        elif source.count >= 4:
            kind_hint = "multispectral"
        summary = {
            "kind": "raster",
            "name": path.name,
            "format": source.driver,
            "width": source.width,
            "height": source.height,
            "band_count": source.count,
            "dtypes": sorted(set(source.dtypes)),
            "crs": crs.to_string() if crs else None,
            "crs_name": (crs.to_wkt().split('"')[1] if crs else None),
            "bounds_native": [round(v, 6) for v in bounds],
            "bounds_wgs84": [round(v, 6) for v in wgs84] if wgs84 else None,
            "resolution_native": [res_x, res_y],
            "pixel_size_m": pixel_m,
            "nodata": source.nodata,
            "bands": bands,
            "band_roles": roles,
            "kind_hint": kind_hint,
            "classifiable_rgb": source.count >= 3 and crs is not None,
        }
        if wgs84:
            summary["extent"] = bbox_measures(*wgs84)
        return summary


def _stretch(band: np.ndarray) -> np.ndarray:
    valid = band[np.isfinite(band)]
    if not valid.size:
        return np.zeros(band.shape, dtype=np.uint8)
    low, high = np.percentile(valid, [2, 98])
    scaled = (band - low) / max(high - low, 1e-9)
    return (np.clip(np.nan_to_num(scaled), 0, 1) * 255).astype(np.uint8)


def raster_quicklook(path: str | Path, output_png: str | Path,
                     roles: dict[str, int] | None = None, max_side: int = 1400) -> dict[str, Any]:
    """A WGS84-aligned PNG preview (with transparency) for map overlays."""
    import rasterio
    from PIL import Image
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    with rasterio.open(path) as source:
        if source.crs is None:
            raise GeoDataError("The raster has no CRS, so it cannot be placed on a map.")
        roles = roles or guess_band_roles(list(source.descriptions),
                                          [c.name for c in source.colorinterp], source.count)
        order = [roles.get("red", 1), roles.get("green", 2), roles.get("blue", 3)] \
            if source.count >= 3 else [1, 1, 1]
        transform, width, height = calculate_default_transform(
            source.crs, "EPSG:4326", source.width, source.height, *source.bounds)
        scale = max(width, height) / max_side
        if scale > 1:
            width, height = max(1, int(width / scale)), max(1, int(height / scale))
            transform = transform @ transform.scale(scale, scale)
        channels = []
        alpha = np.ones((height, width), dtype=bool)
        for band in order:
            target = np.full((height, width), np.nan, dtype="float32")
            reproject(rasterio.band(source, band), target, dst_transform=transform,
                      dst_crs="EPSG:4326", resampling=Resampling.bilinear,
                      dst_nodata=np.nan, src_nodata=source.nodata)
            alpha &= np.isfinite(target)
            channels.append(_stretch(target))
        rgba = np.dstack(channels + [(alpha * 255).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(output_png)
        west, north = transform @ (0, 0)
        east, south = transform @ (width, height)
        return {"path": str(output_png), "bounds_wgs84": [west, south, east, north],
                "bands_used": order}


def spectral_index(path: str | Path, band_a: int, band_b: int,
                   preset: str | None = None, output_png: str | Path | None = None) -> dict[str, Any]:
    """Normalized difference (a - b) / (a + b) statistics and optional map PNG."""
    import rasterio

    with rasterio.open(path) as source:
        for band in (band_a, band_b):
            if not 1 <= band <= source.count:
                raise GeoDataError(f"Band {band} does not exist (the raster has {source.count}).")
        a = _sample(source, band_a, 1400).filled(np.nan)
        b = _sample(source, band_b, 1400).filled(np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        index = (a - b) / (a + b)
    valid = index[np.isfinite(index)]
    if not valid.size:
        raise GeoDataError("The selected bands produce no valid index values.")
    info = INDEX_PRESETS.get((preset or "").lower())
    result: dict[str, Any] = {
        "index": info["name"] if info else f"ND(b{band_a}, b{band_b})",
        "bands": {"a": band_a, "b": band_b},
        "meaning": info["meaning"] if info else "normalized difference of the two bands",
        "mean": round(float(valid.mean()), 4), "std": round(float(valid.std()), 4),
        "min": round(float(valid.min()), 4), "max": round(float(valid.max()), 4),
        "p10": round(float(np.percentile(valid, 10)), 4),
        "median": round(float(np.median(valid)), 4),
        "p90": round(float(np.percentile(valid, 90)), 4),
        "valid_pixels_sampled": int(valid.size),
    }
    if info:
        result["classes"] = [
            {"range": [low, min(high, 1.0)], "label": label,
             "share": round(float(((valid >= low) & (valid < high)).mean()), 4)}
            for low, high, label in info["classes"]]
    if output_png is not None:
        from PIL import Image

        scaled = np.clip((np.nan_to_num(index, nan=-1) + 1) / 2, 0, 1)
        # brown (low) → yellow → green (high)
        stops = np.array([[140, 81, 10], [246, 232, 195], [90, 180, 172], [1, 102, 94]], float) \
            if info and info["name"] != "NDVI" else \
            np.array([[165, 0, 38], [253, 174, 97], [217, 239, 139], [26, 152, 80]], float)
        position = scaled * (len(stops) - 1)
        low = np.floor(position).astype(int).clip(0, len(stops) - 2)
        frac = (position - low)[..., None]
        rgb = stops[low] * (1 - frac) + stops[low + 1] * frac
        alpha = np.isfinite(index) * 255
        Image.fromarray(np.dstack([rgb.astype(np.uint8), alpha.astype(np.uint8)]), "RGBA") \
            .save(output_png)
        result["png"] = str(output_png)
    return result


# ------------------------------------------------------------------ dispatch
def detect_kind(paths: list[Path]) -> str:
    suffixes = {p.suffix.lower() for p in paths}
    if suffixes & RASTER_SUFFIXES:
        return "raster"
    if suffixes & (VECTOR_SUFFIXES | SHAPEFILE_PARTS):
        return "vector"
    raise GeoDataError(
        "Unsupported file type. Use GeoJSON, Shapefile (.zip or .shp/.shx/.dbf/.prj), "
        "KML, GPX, CSV with lat/lon, or a GeoTIFF/COG raster.")


def inspect_files(paths: list[Path]) -> dict[str, Any]:
    """Read uploaded file(s) and return ``{"kind", "summary", "dataset"?}``."""
    kind = detect_kind(paths)
    if kind == "raster":
        raster = next(p for p in paths if p.suffix.lower() in RASTER_SUFFIXES)
        return {"kind": "raster", "path": str(raster), "summary": raster_summary(raster)}
    dataset = read_vector(paths)
    return {"kind": "vector", "dataset": dataset, "summary": vector_summary(dataset)}


def agent_overview(state: dict[str, Any]) -> dict[str, Any]:
    """Compact, model-facing digest of the active dataset."""
    summary = dict(state.get("summary") or {})
    if summary.get("kind") == "vector":
        fields = summary.get("fields", {})
        summary["fields"] = {
            name: {k: v for k, v in profile.items() if k in
                   ("type", "non_null", "unique", "min", "max", "mean", "sum", "top_values")}
            for name, profile in list(fields.items())[:25]}
    elif summary.get("kind") == "raster":
        summary["bands"] = summary.get("bands", [])[:8]
        if state.get("index"):
            summary["last_spectral_index"] = state["index"]
    return summary

"""Area intelligence: what is in a selected map area, and what changed.

Building blocks behind Studio's map-area workflow and its data agents:

* :func:`land_cover_profile` / :func:`describe_area` — turn tile labels into
  land-cover groups, diversity and a plain-language area character.
* :func:`reverse_geocode` — "where is this" from OpenStreetMap Nominatim.
* :func:`wayback_releases` / :func:`capture_metadata` — dated Esri World
  Imagery Wayback releases and the real acquisition date/sensor at a point.
* :class:`ObjectCounter` — oriented-box object detection (DOTA classes:
  vehicles, planes, ships, storage tanks, courts, pools…) over a GeoTIFF in
  windows, with boxes returned in map coordinates.
* :func:`pixel_change` — radiometrically normalised change detection between
  two pixel-aligned rasters (Otsu threshold) with change-type breakdown and a
  map overlay.
* :func:`area_flags` — programme flags with severity from composition,
  objects, change and quality evidence.
"""
from __future__ import annotations

import math
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

OBJECT_WEIGHTS = Path("models/detectors/yolo11s-obb.pt")
OBJECT_WEIGHTS_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-obb.pt")
WAYBACK_CONFIG_URL = (
    "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json")
_NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"

LAND_GROUPS: dict[str, tuple[str, ...]] = {
    "Built-up": ("City", "Highway", "Parking", "Railway", "Airport", "Port"),
    "Vegetation": ("Forest", "Grassland", "Agriculture"),
    "Water & coast": ("Lake", "River", "Beach"),
    "Bare & relief": ("Desert", "Mountain"),
}
OBJECT_GROUPS: dict[str, tuple[str, ...]] = {
    "Vehicles": ("small vehicle", "large vehicle"),
    "Aircraft": ("plane", "helicopter"),
    "Maritime": ("ship", "harbor"),
    "Infrastructure": ("storage tank", "bridge", "roundabout"),
    "Sports & leisure": ("baseball diamond", "tennis court", "basketball court",
                         "ground track field", "soccer ball field", "swimming pool"),
}
GROUP_OF_CLASS = {name: group for group, names in LAND_GROUPS.items() for name in names}
# DOTA imagery is ~0.1–1 m/pixel; small vehicles vanish above ~1.5 m/pixel
OBJECT_MAX_GSD_M = 1.6


# ----------------------------------------------------------------- composition
def land_cover_profile(per_class: dict[str, int], tiles: int | None = None) -> dict[str, Any]:
    total = max(int(tiles or sum(per_class.values()) or 0), 1)
    shares = {name: count / total for name, count in per_class.items() if count}
    groups = {group: round(sum(shares.get(n, 0.0) for n in names), 4)
              for group, names in LAND_GROUPS.items()}
    ranked = sorted(shares.items(), key=lambda kv: -kv[1])
    entropy = -sum(p * math.log(p) for p in shares.values() if p > 0)
    evenness = entropy / math.log(len(shares)) if len(shares) > 1 else 0.0
    dominant_group = max(groups.items(), key=lambda kv: kv[1])
    return {
        "class_shares": {name: round(share, 4) for name, share in ranked},
        "group_shares": dict(sorted(groups.items(), key=lambda kv: -kv[1])),
        "dominant_class": ranked[0][0] if ranked else None,
        "dominant_share": round(ranked[0][1], 4) if ranked else 0.0,
        "dominant_group": dominant_group[0],
        "diversity_shannon": round(entropy, 3),
        "evenness": round(evenness, 3),
        "classes_present": len(shares),
    }


_CHARACTER = {
    "Built-up": "urban or developed land",
    "Vegetation": "vegetated land",
    "Water & coast": "water and shoreline",
    "Bare & relief": "bare or mountainous terrain",
}


def describe_area(profile: dict[str, Any], place: dict[str, Any] | None = None,
                  objects: dict[str, Any] | None = None) -> str:
    """One deterministic paragraph saying what the area is."""
    groups = profile["group_shares"]
    top_group, top_share = next(iter(groups.items()))
    second = [g for g, s in list(groups.items())[1:] if s >= 0.15]
    if top_share >= 0.6:
        character = f"predominantly {_CHARACTER[top_group]} ({top_share:.0%})"
    elif top_share >= 0.4:
        character = f"mainly {_CHARACTER[top_group]} ({top_share:.0%})"
    else:
        character = "a mixed landscape"
    if second:
        character += " with " + " and ".join(
            f"{_CHARACTER[g]} ({groups[g]:.0%})" for g in second[:2])
    classes = list(profile["class_shares"].items())[:3]
    parts = [f"The selected area is {character}."]
    if classes:
        parts.append("Most common scene types: " + ", ".join(
            f"{name} {share:.0%}" for name, share in classes) + ".")
    if profile["evenness"] >= 0.75 and profile["classes_present"] >= 4:
        parts.append("Land use is highly heterogeneous.")
    if place and place.get("display_name"):
        parts.insert(0, f"Location: {place['display_name']}.")
    if objects and objects.get("count"):
        top = ", ".join(f"{n} {name}" for name, n in list(objects["class_counts"].items())[:4])
        parts.append(f"Detected objects: {top}.")
    return " ".join(parts)


# ----------------------------------------------------------------- reverse geocode
def reverse_geocode(latitude: float, longitude: float, zoom: int = 14,
                    timeout: float = 10.0) -> dict[str, Any] | None:
    """Nominatim reverse lookup; ``None`` when offline or not found."""
    import requests

    from satscene import geo

    with geo._nominatim_lock:
        wait = geo._NOMINATIM_INTERVAL - (time.monotonic() - geo._nominatim_last_request)
        if wait > 0:
            time.sleep(wait)
        try:
            response = requests.get(
                _NOMINATIM_REVERSE_URL,
                params={"lat": f"{latitude:.6f}", "lon": f"{longitude:.6f}",
                        "format": "jsonv2", "zoom": zoom, "addressdetails": 1},
                headers={"User-Agent": geo._NOMINATIM_USER_AGENT,
                         "Accept-Language": "en"}, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
        except Exception:
            return None
        finally:
            geo._nominatim_last_request = time.monotonic()
    if not isinstance(payload, dict) or "error" in payload:
        return None
    address = payload.get("address") or {}
    locality = next((address[k] for k in ("city", "town", "village", "suburb",
                                          "municipality", "county") if address.get(k)), None)
    return {
        "display_name": str(payload.get("display_name", ""))[:240],
        "name": payload.get("name") or locality,
        "category": payload.get("category"),
        "type": payload.get("type"),
        "locality": locality,
        "region": address.get("state") or address.get("region"),
        "country": address.get("country"),
        "country_code": (address.get("country_code") or "").upper() or None,
    }


# ----------------------------------------------------------------- wayback imagery
_wayback_cache: dict[str, Any] = {}
_wayback_lock = threading.Lock()


def wayback_releases(timeout: float = 15.0) -> list[dict[str, Any]]:
    """Dated Esri World Imagery Wayback releases, newest first (cached 6 h)."""
    import re

    import requests

    with _wayback_lock:
        cached = _wayback_cache.get("releases")
        if cached and time.time() - cached[0] < 6 * 3600:
            return cached[1]
        response = requests.get(WAYBACK_CONFIG_URL, timeout=timeout)
        response.raise_for_status()
        releases = []
        for release_id, item in response.json().items():
            match = re.search(r"(\d{4}-\d{2}-\d{2})", item.get("itemTitle", ""))
            if not match:
                continue
            url = item["itemURL"].replace("{level}", "{z}").replace("{row}", "{y}") \
                .replace("{col}", "{x}")
            releases.append({"id": int(release_id), "date": match.group(1),
                             "label": f"Wayback {match.group(1)}", "tile_url": url,
                             "metadata_url": item.get("metadataLayerUrl")})
        releases.sort(key=lambda r: r["date"], reverse=True)
        _wayback_cache["releases"] = (time.time(), releases)
        return releases


def wayback_release(release_id: int | str) -> dict[str, Any]:
    for release in wayback_releases():
        if str(release["id"]) == str(release_id):
            return release
    raise KeyError(f"unknown Wayback release {release_id}")


def capture_metadata(release: dict[str, Any], longitude: float, latitude: float,
                     zoom: int, timeout: float = 10.0) -> dict[str, Any] | None:
    """Acquisition date, sensor and resolution of the imagery at a point."""
    import datetime as dt

    import requests

    if not release.get("metadata_url"):
        return None
    layer = int(min(max(23 - zoom, 0), 13))
    for candidate in (layer, layer + 1, layer - 1):
        if not 0 <= candidate <= 13:
            continue
        try:
            response = requests.get(
                f"{release['metadata_url']}/{candidate}/query",
                params={"geometry": f"{longitude},{latitude}",
                        "geometryType": "esriGeometryPoint", "inSR": 4326,
                        "spatialRel": "esriSpatialRelIntersects",
                        "outFields": "SRC_DATE2,SRC_RES,SRC_DESC,NICE_DESC",
                        "returnGeometry": "false", "f": "json"}, timeout=timeout)
            features = response.json().get("features") or []
        except Exception:
            return None
        if features:
            attributes = features[0]["attributes"]
            stamp = attributes.get("SRC_DATE2")
            date = (dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).date().isoformat()
                    if stamp else None)
            return {"capture_date": date, "sensor": attributes.get("SRC_DESC"),
                    "provider": attributes.get("NICE_DESC"),
                    "resolution_m": attributes.get("SRC_RES")}
    return None


# ----------------------------------------------------------------- raster helpers
def _read_rgb(path: str | Path) -> tuple[np.ndarray, Any, Any]:
    import rasterio

    with rasterio.open(path) as source:
        bands = [1, 2, 3] if source.count >= 3 else [1, 1, 1]
        data = source.read(bands)
        return np.transpose(data, (1, 2, 0)), source.transform, source.crs


def pixel_size_m(transform: Any, crs: Any, height: int) -> float:
    """Approximate ground sample distance (metres per pixel)."""
    res = abs(transform.a)
    if crs is not None and crs.is_geographic:
        lat = transform.f + transform.e * height / 2
        return res * 111_320 * math.cos(math.radians(lat))
    return res


def _to_uint8(rgb: np.ndarray) -> np.ndarray:
    if rgb.dtype == np.uint8:
        return rgb
    out = np.zeros(rgb.shape, dtype=np.uint8)
    for band in range(rgb.shape[2]):
        channel = rgb[..., band].astype("float64")
        low, high = np.percentile(channel, [2, 98])
        out[..., band] = (np.clip((channel - low) / max(high - low, 1e-9), 0, 1) * 255)
    return out


# ----------------------------------------------------------------- object detection
class ObjectCounter:
    """Count objects in a GeoTIFF with a YOLO model, window by window."""

    def __init__(self, weights: str | Path = OBJECT_WEIGHTS, confidence: float = 0.3,
                 imgsz: int = 1024):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(
                f"object-detection weights not found at {weights}; download "
                f"{OBJECT_WEIGHTS_URL} to that path")
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.task = getattr(self.model, "task", "detect")
        self.confidence = confidence
        self.imgsz = imgsz
        self.names = dict(self.model.names)
        self.lock = threading.Lock()

    def detect_raster(self, path: str | Path, area_km2: float | None = None,
                      confidence: float | None = None, window: int = 1024,
                      max_return: int = 1500) -> dict[str, Any]:
        rgb, transform, crs = _read_rgb(path)
        rgb = _to_uint8(rgb)
        height, width = rgb.shape[:2]
        gsd = pixel_size_m(transform, crs, height)
        threshold = float(confidence if confidence is not None else self.confidence)
        detections: list[dict[str, Any]] = []
        with self.lock:
            for top in range(0, height, window):
                for left in range(0, width, window):
                    chunk = rgb[top:top + window, left:left + window]
                    if chunk.shape[0] < 32 or chunk.shape[1] < 32 or not chunk.any():
                        continue
                    result = self.model.predict(
                        np.ascontiguousarray(chunk[..., ::-1]), imgsz=self.imgsz,
                        conf=threshold, verbose=False, max_det=600)[0]
                    detections.extend(self._collect(result, left, top, transform))
        counts = Counter(d["class"] for d in detections)
        class_counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
        groups = {group: sum(counts.get(n, 0) for n in names)
                  for group, names in OBJECT_GROUPS.items()}
        groups = {g: n for g, n in groups.items() if n}
        detections.sort(key=lambda d: -d["confidence"])
        reliable = gsd <= OBJECT_MAX_GSD_M
        return {
            "model": Path(str(getattr(self.model, "ckpt_path", "") or "yolo")).name,
            "task": self.task,
            "count": len(detections),
            "class_counts": class_counts,
            "group_counts": groups,
            "density_per_km2": ({name: round(n / area_km2, 2) for name, n in class_counts.items()}
                                if area_km2 else {}),
            "mean_confidence": round(float(np.mean([d["confidence"] for d in detections])), 3)
            if detections else None,
            "gsd_m": round(gsd, 3),
            "reliable_resolution": reliable,
            "resolution_note": None if reliable else (
                f"Imagery is {gsd:.1f} m/pixel; vehicles and small objects need ≤{OBJECT_MAX_GSD_M} m. "
                "Draw a smaller area so it is fetched at a higher zoom."),
            "confidence_threshold": threshold,
            "detections": detections[:max_return],
            "truncated": len(detections) > max_return,
        }

    def _collect(self, result, left: int, top: int, transform) -> list[dict[str, Any]]:
        rows = []
        names = result.names
        if getattr(result, "obb", None) is not None and len(result.obb):
            polygons = result.obb.xyxyxyxy.cpu().numpy()
            classes = result.obb.cls.cpu().numpy()
            scores = result.obb.conf.cpu().numpy()
        elif getattr(result, "boxes", None) is not None and len(result.boxes):
            boxes = result.boxes.xyxy.cpu().numpy()
            polygons = np.stack([np.stack([boxes[:, 0], boxes[:, 1]], 1),
                                 np.stack([boxes[:, 2], boxes[:, 1]], 1),
                                 np.stack([boxes[:, 2], boxes[:, 3]], 1),
                                 np.stack([boxes[:, 0], boxes[:, 3]], 1)], 1)
            classes = result.boxes.cls.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
        else:
            return rows
        for polygon, cls, score in zip(polygons, classes, scores):
            ring = []
            for px, py in polygon:
                x, y = transform @ (left + float(px), top + float(py))
                ring.append([round(x, 7), round(y, 7)])
            center = [round(sum(p[0] for p in ring) / 4, 7), round(sum(p[1] for p in ring) / 4, 7)]
            rows.append({"class": names[int(cls)], "confidence": round(float(score), 3),
                         "polygon": ring, "center": center})
        return rows


def object_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not before or not after:
        return []
    names = sorted(set(before["class_counts"]) | set(after["class_counts"]))
    rows = []
    for name in names:
        a, b = before["class_counts"].get(name, 0), after["class_counts"].get(name, 0)
        rows.append({"class": name, "before": a, "after": b, "change": b - a,
                     "change_pct": round((b - a) / a * 100, 1) if a else None})
    rows.sort(key=lambda r: -abs(r["change"]))
    return rows


# ----------------------------------------------------------------- change detection
def _box_blur(array: np.ndarray, radius: int) -> np.ndarray:
    if radius < 1:
        return array
    padded = np.pad(array, radius, mode="edge")
    integral = padded.cumsum(0).cumsum(1)
    integral = np.pad(integral, ((1, 0), (1, 0)))
    size = 2 * radius + 1
    total = (integral[size:, size:] - integral[:-size, size:]
             - integral[size:, :-size] + integral[:-size, :-size])
    return total / (size * size)


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    histogram, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    weight1 = np.cumsum(histogram)
    weight2 = np.cumsum(histogram[::-1])[::-1]
    mean1 = np.cumsum(histogram * centers) / np.maximum(weight1, 1)
    mean2 = (np.cumsum((histogram * centers)[::-1]) / np.maximum(weight2[::-1], 1))[::-1]
    variance = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    return float(centers[:-1][int(np.argmax(variance))])


def pixel_change(path_a: str | Path, path_b: str | Path, output_png: str | Path | None = None,
                 area_km2: float | None = None, tile_rows: list[dict[str, Any]] | None = None,
                 tile_size: int | None = None, regions_dir: str | Path | None = None,
                 classify_fn: Any = None, labels: tuple[str, str] = ("Before", "After"),
                 region_limit: int = 25) -> dict[str, Any]:
    """Pixel-level change between two aligned rasters.

    Band means/stds of the later image are matched to the earlier one on
    pixels that probably did not change, the
    per-pixel colour-difference magnitude is smoothed (5×5), and an Otsu
    threshold (floored at a noise level) separates change. Changed pixels are
    typed by their vegetation index (VARI) and brightness shift.

    The changed mask is then split into connected change regions
    (:func:`change_regions`), each with a map outline, its dominant change
    type and area. With ``classify_fn`` (uint8 RGB crops -> predictions) the
    scene classifier labels every region on both dates; with
    ``regions_dir`` a before|after thumbnail per region and a numbered
    side-by-side composite (for the vision model) are written there.
    """
    a, transform, crs = _read_rgb(path_a)
    b, _, _ = _read_rgb(path_b)
    a_u8, b_u8 = _to_uint8(a), _to_uint8(b)
    if a.shape != b.shape:
        raise ValueError(f"rasters are not aligned: {a.shape} vs {b.shape}")
    a = a.astype("float64")
    b = b.astype("float64")
    valid = (a.sum(2) > 0) & (b.sum(2) > 0)
    if valid.mean() < 0.05:
        raise ValueError("the two rasters have almost no overlapping valid pixels")
    raw_difference = float(np.abs(a - b)[valid].mean())
    # Radiometric normalisation fitted only on probably-unchanged pixels (the
    # 60 % with the smallest raw difference), so real change cannot dominate
    # the gain; the gain is bounded to avoid amplifying or erasing contrast.
    raw_magnitude = np.sqrt(((a - b) ** 2).mean(2))
    stable = valid & (raw_magnitude <= np.percentile(raw_magnitude[valid], 60))
    normalised = np.empty_like(b)
    for band in range(3):
        ma, sa = a[..., band][stable].mean(), a[..., band][stable].std()
        mb, sb = b[..., band][stable].mean(), b[..., band][stable].std()
        gain = float(np.clip(sa / sb, 0.5, 2.0)) if sb > 1e-6 else 1.0
        normalised[..., band] = (b[..., band] - mb) * gain + ma
    magnitude = np.sqrt(((a - normalised) ** 2).sum(2) / 3)
    magnitude = _box_blur(magnitude, 2)
    magnitude[~valid] = 0
    values = magnitude[valid]
    identical = raw_difference < 0.5
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) * 1.4826
    noise_floor = median + 3 * mad
    threshold = max(otsu_threshold(values), noise_floor, 12.0)
    changed = (magnitude > threshold) & valid
    if identical:
        changed[:] = False

    def vari(rgb: np.ndarray) -> np.ndarray:
        r, g, bl = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        denominator = g + r - bl
        with np.errstate(divide="ignore", invalid="ignore"):
            index = np.where(np.abs(denominator) >= 20, (g - r) / denominator, 0.0)
        return np.clip(np.nan_to_num(index), -1, 1)

    vari_a, vari_b = vari(a), vari(normalised)
    bright_a, bright_b = a.mean(2), normalised.mean(2)

    def green(rgb: np.ndarray, index: np.ndarray) -> np.ndarray:
        # vegetation must look green, not just score high on an unstable ratio
        r, g, bl = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        return (g > r + 4) & (g >= bl) & (index > 0.06)

    green_a, green_b = green(a, vari_a), green(normalised, vari_b)
    veg_loss = changed & green_a & ~green_b
    veg_gain = changed & green_b & ~green_a
    brighter = changed & ~veg_loss & ~veg_gain & (bright_b - bright_a > 15)
    darker = changed & ~veg_loss & ~veg_gain & (bright_a - bright_b > 15)
    other = changed & ~(veg_loss | veg_gain | brighter | darker)
    n_valid = max(int(valid.sum()), 1)

    def share(mask: np.ndarray) -> float:
        return round(float(mask.sum() / n_valid), 4)

    changed_share = share(changed)
    result: dict[str, Any] = {
        "method": "robust band normalisation on stable pixels, RGB difference, 5×5 "
                  "smoothing, Otsu threshold floored at median+3·MAD; types from "
                  "VARI vegetation index and brightness",
        "identical_imagery": identical,
        "mean_raw_difference": round(raw_difference, 2),
        "threshold": round(threshold, 2),
        "changed_share": changed_share,
        "changed_km2": round(changed_share * area_km2, 4) if area_km2 else None,
        "types": {
            "vegetation_loss": share(veg_loss), "vegetation_gain": share(veg_gain),
            "brightening (construction / bare soil)": share(brighter),
            "darkening (water / shadow / new roofs)": share(darker),
            "other": share(other),
        },
        "vegetation_index_mean": {"before": round(float(vari_a[valid].mean()), 4),
                                  "after": round(float(vari_b[valid].mean()), 4)},
        "pixels": int(n_valid),
    }
    if area_km2:
        result["types_km2"] = {k: round(v * area_km2, 4) for k, v in result["types"].items()}
    if tile_rows and tile_size:
        hotspots = []
        for row in tile_rows:
            c, r = int(row["col"]), int(row["row"])
            w, h = int(row.get("width", tile_size)), int(row.get("height", tile_size))
            window = changed[r:r + h, c:c + w]
            if window.size:
                tile_share = float(window.mean())
                row["pixel_change_share"] = round(tile_share, 4)
                if tile_share >= 0.1:
                    hotspots.append({"col": c, "row": r, "lon": row.get("center_x"),
                                     "lat": row.get("center_y"),
                                     "changed_share": round(tile_share, 3),
                                     "before_class": row.get("before_class"),
                                     "after_class": row.get("predicted_class")})
        hotspots.sort(key=lambda h: -h["changed_share"])
        result["hotspots"] = hotspots[:12]
    type_index = np.zeros(changed.shape, dtype=np.uint8)
    for code, mask in enumerate((veg_loss, veg_gain, brighter, darker, other), start=1):
        type_index[mask] = code
    regions, region_stats = change_regions(changed, type_index, magnitude, transform, crs,
                                           limit=region_limit, before=a_u8, after=b_u8)
    if regions and classify_fn is not None:
        _classify_regions(regions, a_u8, b_u8, classify_fn, tile_size or 224)
    if regions and regions_dir is not None:
        _region_images(regions, a_u8, b_u8, Path(regions_dir), labels)
    result["regions"] = regions
    result["region_stats"] = region_stats
    if output_png is not None:
        from PIL import Image

        overlay = np.zeros(changed.shape + (4,), dtype=np.uint8)
        palette = [(veg_loss, (229, 83, 75)), (veg_gain, (63, 191, 134)),
                   (brighter, (245, 166, 35)), (darker, (77, 142, 247)), (other, (192, 105, 255))]
        for mask, colour in palette:
            overlay[mask] = (*colour, 200)
        Image.fromarray(overlay, "RGBA").save(output_png)
        result["overlay_png"] = str(output_png)
    return result


# ----------------------------------------------------------------- change regions
#: change-type codes used in ``type_index``: (id, label, what it usually means, colour)
CHANGE_TYPES: tuple[tuple[str, str, str, str], ...] = (
    ("vegetation_loss", "Vegetation loss",
     "green cover removed: clearing, construction or seasonal die-back", "#e5534b"),
    ("vegetation_gain", "Vegetation gain",
     "new green cover: planting, regrowth or season", "#3fbf86"),
    ("brightening", "New bright surface",
     "construction, bare soil, concrete, sand or a lighter roof", "#f5a623"),
    ("darkening", "Darkening",
     "new water, dark roofs, asphalt or shadow", "#4d8ef7"),
    ("other", "Other change", "colour or texture change without a clear direction", "#c069ff"),
)
#: region-only types found by looking at both dates' colours: (label, meaning,
#: colour, likely a real change on the ground)
REFINED_TYPES: dict[str, tuple[str, str, str, bool]] = {
    "water_gain": ("Now water",
                   "flooding, a new pond or pool, tide or a shoreline shift", "#1f8fd6", True),
    "water_loss": ("No longer water",
                   "land reclamation, a drained pond, tide or a shoreline shift", "#b07a3f", True),
    "shadow": ("Shadow shift",
               "a shadow that moved with a different sun angle, not change on the ground",
               "#7d8796", False),
    "water_surface": ("Water surface",
                      "water colour, glint or turbidity on both dates, not change on land",
                      "#38b6f0", False),
}


def _refine_region_type(before: np.ndarray, after: np.ndarray, type_id: str) -> str | None:
    """Retype a region by what both dates look like, or ``None`` to keep it.

    ``before``/``after`` are the region's uint8 RGB pixels (N×3). Water on
    both dates is a water-surface effect; water on one date only is water
    gain/loss; a dark, colourless patch on one date where the other date is
    much brighter is a moved shadow.
    """
    def water(rgb: np.ndarray) -> float:
        # open water: red is the weakest band (blue, turquoise or dark-green
        # sea); vegetation has blue lowest, sand and concrete have red highest
        red, green, blue = (rgb[:, i].astype(float) for i in range(3))
        deep = (red < 0.6 * blue) & (blue > 20)
        tinted = (green - red >= 6) & (blue - red >= -2) & (rgb.mean(1) < 200)
        return float((deep | tinted).mean())

    water_before, water_after = water(before), water(after)
    if water_before > 0.5 and water_after > 0.5:
        return "water_surface"
    if water_after > 0.6 and water_before < 0.25:
        return "water_gain"
    if water_before > 0.6 and water_after < 0.25:
        return "water_loss"
    bright_a, bright_b = before.mean(), after.mean()
    chroma_a = float((before.max(1).astype(int) - before.min(1)).mean())
    chroma_b = float((after.max(1).astype(int) - after.min(1)).mean())
    if type_id in ("darkening", "other", "vegetation_loss") and bright_b < 70 \
            and chroma_b < 30 and bright_b < 0.6 * bright_a:
        return "shadow"
    if type_id in ("brightening", "other", "vegetation_gain") and bright_a < 70 \
            and chroma_a < 30 and bright_a < 0.6 * bright_b:
        return "shadow"
    return None


def _simplify_ring(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas–Peucker simplification of a polygon ring (first == last)."""
    if len(points) <= 8:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        segment = points[end] - points[start]
        offsets = points[start + 1:end] - points[start]
        length = math.hypot(*segment)
        if length == 0:
            distance = np.hypot(offsets[:, 0], offsets[:, 1])
        else:
            distance = np.abs(segment[0] * offsets[:, 1] - segment[1] * offsets[:, 0]) / length
        index = int(np.argmax(distance))
        if distance[index] > tolerance:
            middle = start + 1 + index
            keep[middle] = True
            stack += [(start, middle), (middle, end)]
    return points[keep]


def _to_lonlat(xs: list[float], ys: list[float], crs: Any) -> tuple[list[float], list[float]]:
    if crs is None or (crs.is_geographic and crs.to_epsg() == 4326):
        return list(xs), list(ys)
    from rasterio.warp import transform as warp_transform

    lons, lats = warp_transform(crs, "EPSG:4326", list(xs), list(ys))
    return list(lons), list(lats)


def change_regions(changed: np.ndarray, type_index: np.ndarray, magnitude: np.ndarray,
                   transform: Any, crs: Any, limit: int = 25,
                   min_area_m2: float = 120.0, before: np.ndarray | None = None,
                   after: np.ndarray | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Split a changed-pixel mask into connected regions with map outlines.

    Speckle is removed by a 3×3 opening after a closing that joins pieces of
    one change (a roof, a cleared plot) into a single region. Regions smaller
    than ``min_area_m2`` are ignored; the ``limit`` largest are returned with
    a WGS84 outline, centroid, bounding box, area, dominant change type with
    the share of each type, and mean change strength.

    With both dates' uint8 RGB (``before``/``after``) a region that is
    probably a moved shadow or a water-colour difference is typed as such
    (``likely_real: False``); real changes are listed before those.
    """
    from rasterio.features import shapes
    from rasterio.windows import Window, transform as window_transform
    from scipy import ndimage

    height = changed.shape[0]
    gsd = pixel_size_m(transform, crs, height)
    pixel_m2 = max(gsd * gsd, 1e-6)
    joined = ndimage.binary_closing(changed, structure=np.ones((3, 3)), iterations=2)
    joined = ndimage.binary_opening(joined, structure=np.ones((3, 3))) & (magnitude > 0)
    labels, count = ndimage.label(joined)
    stats = {"regions_found": 0, "regions_shown": 0, "min_area_m2": min_area_m2,
             "pixel_m": round(gsd, 2)}
    if count == 0:
        return [], stats
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    min_pixels = max(12, int(min_area_m2 / pixel_m2))
    eligible = np.flatnonzero(sizes >= min_pixels)
    stats["regions_found"] = int(len(eligible))
    candidates = eligible[np.argsort(-sizes[eligible])][:limit * 4]
    slices = ndimage.find_objects(labels)
    typed = []
    for label in candidates:
        rows, cols = slices[label - 1]
        region = labels[rows, cols] == label
        codes = type_index[rows, cols][region]
        codes = codes[codes > 0]
        type_counts = np.bincount(codes, minlength=len(CHANGE_TYPES) + 1)[1:]
        dominant = int(np.argmax(type_counts)) if type_counts.sum() else len(CHANGE_TYPES) - 1
        type_id, type_label, meaning, colour = CHANGE_TYPES[dominant]
        real = True
        refined = None
        if before is not None and after is not None:
            refined = _refine_region_type(before[rows, cols][region],
                                          after[rows, cols][region], type_id)
        if refined:
            type_label, meaning, colour, real = REFINED_TYPES[refined]
            type_id = refined
        typed.append((label, rows, cols, region, type_counts, type_id, type_label,
                      meaning, colour, real))
    stats["likely_artefacts"] = sum(not item[-1] for item in typed)
    stats["checked_regions"] = len(typed)
    # real changes first (largest first), then shadow / water effects
    typed.sort(key=lambda item: (not item[-1], -sizes[item[0]]))
    regions: list[dict[str, Any]] = []
    for rank, (label, rows, cols, region, type_counts, type_id, type_label, meaning,
               colour, real) in enumerate(typed[:limit], start=1):
        local = window_transform(Window(cols.start, rows.start, cols.stop - cols.start,
                                        rows.stop - rows.start), transform)
        rings = [geometry["coordinates"][0] for geometry, value
                 in shapes(region.astype(np.uint8), mask=region, transform=local) if value]
        ring = np.asarray(max(rings, key=len), dtype="float64")
        ring = _simplify_ring(ring, tolerance=abs(transform.a) * 1.5)
        lons, lats = _to_lonlat(ring[:, 0].tolist(), ring[:, 1].tolist(), crs)
        centre_row, centre_col = ndimage.center_of_mass(region)
        cx, cy = transform @ (cols.start + centre_col + 0.5, rows.start + centre_row + 0.5)
        (clon,), (clat,) = _to_lonlat([cx], [cy], crs)
        total = max(int(type_counts.sum()), 1)
        regions.append({
            "id": rank,
            "type": type_id, "label": type_label, "meaning": meaning, "color": colour,
            "likely_real": real,
            "type_shares": {CHANGE_TYPES[i][0]: round(float(n) / total, 3)
                            for i, n in enumerate(type_counts) if n},
            "area_m2": round(float(sizes[label]) * pixel_m2, 1),
            "strength": round(float(magnitude[rows, cols][region].mean()), 1),
            "lon": round(float(clon), 6), "lat": round(float(clat), 6),
            "bbox": [round(min(lons), 6), round(min(lats), 6),
                     round(max(lons), 6), round(max(lats), 6)],
            "polygon": [[round(x, 6), round(y, 6)] for x, y in zip(lons, lats)],
            "pixel_box": [int(cols.start), int(rows.start), int(cols.stop), int(rows.stop)],
        })
    stats["regions_shown"] = len(regions)
    stats["real_shown"] = sum(r["likely_real"] for r in regions)
    stats["shown_area_m2"] = round(sum(r["area_m2"] for r in regions), 1)
    return regions, stats


def _region_crop(image: np.ndarray, box: list[int], side: int) -> np.ndarray:
    """Square crop of at least ``side`` pixels centred on a pixel box."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    side = int(min(max(side, (x1 - x0) * 1.3, (y1 - y0) * 1.3), width, height))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left = int(min(max(cx - side // 2, 0), width - side))
    top = int(min(max(cy - side // 2, 0), height - side))
    return image[top:top + side, left:left + side]


def _classify_regions(regions: list[dict[str, Any]], before: np.ndarray, after: np.ndarray,
                      classify_fn: Any, tile_size: int) -> None:
    """Scene-classifier label for each region on both dates (same crop window)."""
    from PIL import Image

    crops = []
    for region in regions:
        for image in (before, after):
            crop = _region_crop(image, region["pixel_box"], tile_size)
            crops.append(np.asarray(Image.fromarray(crop).resize((tile_size, tile_size),
                                                                 Image.BILINEAR)))
    predictions = classify_fn(crops)
    for index, region in enumerate(regions):
        first, second = predictions[2 * index], predictions[2 * index + 1]
        region["before_class"] = first["class"]
        region["before_confidence"] = round(float(first["confidence"]), 3)
        region["after_class"] = second["class"]
        region["after_confidence"] = round(float(second["confidence"]), 3)
        region["class_changed"] = first["class"] != second["class"]
        region["class_change_confident"] = bool(
            region["class_changed"] and not first.get("low_confidence")
            and not second.get("low_confidence"))


def _region_images(regions: list[dict[str, Any]], before: np.ndarray, after: np.ndarray,
                   folder: Path, labels: tuple[str, str]) -> None:
    """Before|after thumbnails per region and one numbered composite."""
    from PIL import Image, ImageDraw, ImageFont

    folder.mkdir(parents=True, exist_ok=True)
    thumb = 180
    for region in regions:
        x0, y0, x1, y1 = region["pixel_box"]
        side = int(min(max(96, (x1 - x0) * 1.6, (y1 - y0) * 1.6), before.shape[1], before.shape[0]))
        pair = Image.new("RGB", (thumb * 2 + 4, thumb), (255, 255, 255))
        for slot, image in enumerate((before, after)):
            height, width = image.shape[:2]
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            left = int(min(max(cx - side // 2, 0), width - side))
            top = int(min(max(cy - side // 2, 0), height - side))
            tile = Image.fromarray(image[top:top + side, left:left + side]).resize((thumb, thumb))
            draw = ImageDraw.Draw(tile)
            scale = thumb / side
            draw.rectangle([(x0 - left) * scale, (y0 - top) * scale,
                            (x1 - left) * scale, (y1 - top) * scale],
                           outline=region["color"], width=2)
            pair.paste(tile, (slot * (thumb + 4), 0))
        path = folder / f"region_{region['id']}.jpg"
        pair.save(path, quality=86)
        region["thumbnail"] = str(path)

    # numbered side-by-side composite for the vision model
    height, width = before.shape[:2]
    scale = min(1.0, 640 / max(width, height))
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    header = 28
    canvas = Image.new("RGB", (size[0] * 2 + 12, size[1] + header), (255, 255, 255))
    try:
        font = ImageFont.load_default(size=16)
        small = ImageFont.load_default(size=13)
    except TypeError:  # pragma: no cover - Pillow < 10.1
        font = small = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for slot, (image, label) in enumerate(zip((before, after), labels)):
        offset = slot * (size[0] + 12)
        canvas.paste(Image.fromarray(image).resize(size), (offset, header))
        draw.text((offset + 4, 5), label, fill=(0, 0, 0), font=font)
        for region in regions[:12]:
            x0, y0, x1, y1 = (v * scale for v in region["pixel_box"])
            box = [offset + x0, header + y0, offset + max(x1, x0 + 3), header + max(y1, y0 + 3)]
            draw.rectangle(box, outline=region["color"], width=2)
            tag = str(region["id"])
            draw.rectangle([box[0], box[1] - 15, box[0] + 9 * len(tag) + 5, box[1]],
                           fill=region["color"])
            draw.text((box[0] + 3, box[1] - 15), tag, fill=(255, 255, 255), font=small)
    composite = folder / "change_composite.jpg"
    canvas.save(composite, quality=88)
    for region in regions:
        region["composite"] = str(composite)


def region_object_changes(regions: list[dict[str, Any]], before: dict[str, Any] | None,
                          after: dict[str, Any] | None) -> None:
    """Attach per-region detector counts on both dates (centre inside the outline box)."""
    if not regions or not before or not after:
        return

    def counts(objects: dict[str, Any], bbox: list[float]) -> Counter:
        west, south, east, north = bbox
        pad_x, pad_y = (east - west) * 0.1, (north - south) * 0.1
        return Counter(det["class"] for det in objects.get("detections") or []
                       if west - pad_x <= det["center"][0] <= east + pad_x
                       and south - pad_y <= det["center"][1] <= north + pad_y)

    for region in regions:
        first, second = counts(before, region["bbox"]), counts(after, region["bbox"])
        rows = [{"class": name, "before": first[name], "after": second[name],
                 "change": second[name] - first[name]}
                for name in sorted(set(first) | set(second)) if first[name] != second[name]]
        rows.sort(key=lambda row: -abs(row["change"]))
        region["objects"] = rows[:4]


def describe_region(region: dict[str, Any]) -> str:
    """One line: what changed in a region, by the pixel and classifier evidence."""
    area = region["area_m2"]
    size = f"{area / 1e6:.3f} km²" if area >= 100_000 else f"{area:,.0f} m²"
    text = f"#{region['id']} {region['label']} · {size}"
    if region.get("likely_real") is False:
        text += " · probably not a change on the ground"
    if region.get("before_class"):
        if region["class_changed"]:
            text += f" · classifier {region['before_class']} → {region['after_class']}"
            if not region.get("class_change_confident"):
                text += " (low confidence)"
        else:
            text += f" · classifier {region['after_class']} on both dates"
    for row in region.get("objects") or []:
        text += f" · {row['class']} {row['before']} → {row['after']}"
    return text


# ----------------------------------------------------------------- flags
_LEVEL_ORDER = {"critical": 0, "high": 1, "medium": 2, "info": 3}


def _tiles_of(tile_rows: list[dict[str, Any]], classes: set[str], limit: int = 8) -> list[dict[str, Any]]:
    return [{"lon": round(row["center_x"], 6), "lat": round(row["center_y"], 6),
             "class": row["predicted_class"], "confidence": round(row["confidence"], 3)}
            for row in tile_rows if row.get("predicted_class") in classes][:limit]


def area_flags(summary: dict[str, Any] | None = None, objects: dict[str, Any] | None = None,
               change: dict[str, Any] | None = None, pixel: dict[str, Any] | None = None,
               object_changes: list[dict[str, Any]] | None = None,
               area_km2: float | None = None) -> list[dict[str, Any]]:
    """Severity-ranked programme flags from all available evidence."""
    flags: list[dict[str, Any]] = []

    def add(flag_id, level, programme, title, detail, value=None, tiles=None):
        flags.append({"id": flag_id, "level": level, "programme": programme, "title": title,
                      "detail": detail, "value": value, "tiles": tiles or []})

    if summary and summary.get("tiles"):
        tile_rows = summary.get("tile_rows") or []
        profile = land_cover_profile(summary.get("per_class") or {}, summary.get("tiles"))
        groups, shares = profile["group_shares"], profile["class_shares"]
        if groups.get("Built-up", 0) >= 0.5:
            add("urban_dominant", "info", "Urban & infrastructure", "Urban-dominated area",
                f"{groups['Built-up']:.0%} of tiles are built-up scene types.",
                groups["Built-up"], _tiles_of(tile_rows, set(LAND_GROUPS["Built-up"])))
        water = groups.get("Water & coast", 0)
        if water >= 0.2:
            add("water_presence", "medium", "Water & flood", "Significant water and shoreline",
                f"{water:.0%} of tiles are lake, river or beach — relevant for flood and coastal monitoring.",
                water, _tiles_of(tile_rows, set(LAND_GROUPS["Water & coast"])))
        if shares.get("Forest", 0) >= 0.3:
            add("forest_cover", "info", "Forest & vegetation", "Substantial forest cover",
                f"Forest covers {shares['Forest']:.0%} of tiles; track it over time for loss.",
                shares["Forest"], _tiles_of(tile_rows, {"Forest"}))
        if shares.get("Agriculture", 0) >= 0.3:
            add("cropland", "info", "Agriculture", "Agricultural land",
                f"Agriculture covers {shares['Agriculture']:.0%} of tiles — candidates for crop monitoring.",
                shares["Agriculture"], _tiles_of(tile_rows, {"Agriculture"}))
        transport = sum(shares.get(n, 0) for n in ("Airport", "Port", "Railway", "Highway"))
        if transport >= 0.1:
            add("transport_hub", "medium", "Urban & infrastructure", "Transport infrastructure",
                f"Airport, port, railway or highway scenes make up {transport:.0%} of tiles.",
                round(transport, 4), _tiles_of(tile_rows, {"Airport", "Port", "Railway", "Highway"}))
        if groups.get("Bare & relief", 0) >= 0.4:
            add("arid_terrain", "info", "Hazard & terrain", "Arid or rugged terrain",
                f"{groups['Bare & relief']:.0%} desert or mountain tiles; consider erosion and landslide checks.",
                groups["Bare & relief"], _tiles_of(tile_rows, {"Desert", "Mountain"}))
        low = [r for r in tile_rows if r.get("low_confidence")]
        if tile_rows and len(low) / len(tile_rows) >= 0.25:
            add("low_confidence", "medium", "Data quality", "Classifier is unsure on many tiles",
                f"{len(low)} of {len(tile_rows)} tiles are below the review threshold; verify before reporting.",
                round(len(low) / len(tile_rows), 4),
                [{"lon": round(r["center_x"], 6), "lat": round(r["center_y"], 6),
                  "class": r["predicted_class"], "confidence": round(r["confidence"], 3)}
                 for r in sorted(low, key=lambda r: r["confidence"])[:8]])
        if summary.get("tiles", 0) < 4:
            add("few_tiles", "medium", "Data quality", "Too few tiles for a composition estimate",
                "Fewer than 4 tiles were classified; draw a larger area or use a smaller tile size.",
                summary.get("tiles"))

    if objects:
        counts = objects.get("class_counts") or {}
        vehicles = counts.get("small vehicle", 0) + counts.get("large vehicle", 0)
        if objects.get("reliable_resolution") is False:
            add("object_resolution", "medium", "Data quality", "Imagery too coarse for object counts",
                objects.get("resolution_note") or "", objects.get("gsd_m"))
        if area_km2 and vehicles:
            density = vehicles / area_km2
            level = "high" if density >= 500 else "medium" if density >= 100 else "info"
            add("vehicle_density", level, "Urban & infrastructure", "Vehicle concentration",
                f"{vehicles} vehicles detected ({density:,.0f} per km²).", round(density, 1))
        if counts.get("plane", 0) or counts.get("helicopter", 0):
            n = counts.get("plane", 0) + counts.get("helicopter", 0)
            add("aircraft", "medium", "Urban & infrastructure", "Aircraft present",
                f"{n} aircraft detected — airfield or apron activity.", n)
        if counts.get("ship", 0) or counts.get("harbor", 0):
            add("maritime", "medium", "Water & flood", "Maritime activity",
                f"{counts.get('ship', 0)} ships and {counts.get('harbor', 0)} harbour structures detected.",
                counts.get("ship", 0))
        if counts.get("storage tank", 0) >= 3:
            add("storage_tanks", "high", "Hazard & terrain", "Industrial storage tanks",
                f"{counts['storage tank']} storage tanks — possible fuel/chemical facility; include in hazard registers.",
                counts["storage tank"])

    if pixel:
        if pixel.get("identical_imagery"):
            add("same_imagery", "info", "Data quality", "No imagery update between the dates",
                "Both dates show the same image (no new capture in between); pick dates further apart.")
        else:
            share = pixel.get("changed_share", 0)
            km2 = pixel.get("changed_km2")
            extent = f" ({km2:.3f} km²)" if km2 else ""
            if share >= 0.15:
                add("major_change", "high", "Change monitoring", "Major surface change",
                    f"{share:.1%} of the area changed{extent}.", share, pixel.get("hotspots"))
            elif share >= 0.04:
                add("moderate_change", "medium", "Change monitoring", "Localised surface change",
                    f"{share:.1%} of the area changed{extent}.", share, pixel.get("hotspots"))
            types = pixel.get("types", {})
            if types.get("vegetation_loss", 0) >= 0.03:
                add("vegetation_loss", "high", "Forest & vegetation", "Vegetation loss",
                    f"{types['vegetation_loss']:.1%} of the area lost green vegetation.",
                    types["vegetation_loss"], pixel.get("hotspots"))
            build = types.get("brightening (construction / bare soil)", 0)
            if build >= 0.03:
                add("new_bright_surfaces", "medium", "Urban & infrastructure",
                    "New bright surfaces (construction or cleared soil)",
                    f"{build:.1%} of the area became brighter without vegetation — typical of "
                    "construction, new roads or cleared land.", build, pixel.get("hotspots"))

    if change:
        for row in change.get("tile_transitions", []):
            before, after, tiles = row["before_class"], row["after_class"], row["tiles"]
            gb, ga = GROUP_OF_CLASS.get(before), GROUP_OF_CLASS.get(after)
            if gb == "Vegetation" and ga == "Built-up":
                add(f"urban_expansion_{before}_{after}", "high", "Urban & infrastructure",
                    "Urban expansion", f"{tiles} tile(s) changed from {before} to {after}.", tiles)
            elif before == "Forest" and after != "Forest":
                add(f"forest_loss_{after}", "high", "Forest & vegetation", "Forest loss",
                    f"{tiles} tile(s) changed from Forest to {after}.", tiles)
            elif ga == "Water & coast" and gb not in ("Water & coast", None):
                add(f"water_gain_{before}", "critical" if tiles >= 3 else "high", "Water & flood",
                    "Water expansion (possible flooding)",
                    f"{tiles} tile(s) changed from {before} to {after}.", tiles)
            elif gb == "Water & coast" and ga not in ("Water & coast", None):
                add(f"water_loss_{after}", "medium", "Water & flood", "Water retreat or reclamation",
                    f"{tiles} tile(s) changed from {before} to {after}.", tiles)

    for row in object_changes or []:
        if row["before"] >= 5 and row["change_pct"] is not None and abs(row["change_pct"]) >= 50:
            direction = "rose" if row["change"] > 0 else "fell"
            add(f"object_change_{row['class'].replace(' ', '_')}", "medium", "Change monitoring",
                f"{row['class'].capitalize()} count {direction}",
                f"{row['class']} {direction} from {row['before']} to {row['after']} ({row['change_pct']:+.0f}%).",
                row["change"])

    flags.sort(key=lambda f: (_LEVEL_ORDER.get(f["level"], 9), f["title"]))
    return flags

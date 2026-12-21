"""SatScene Studio: the FastAPI backend for the modern web application.

Serves the single-page frontend (``webapp/static``) and a JSON API that
exposes the whole SatScene engine to the browser:

* ``POST /api/classify``      — image upload → scene classification (agent
                                report optional) → persisted to the geo DB
* ``POST /api/analyze_aoi``   — GeoTIFF upload or bbox+fetch → tiled
                                classification with preview overlay
* ``POST /api/geocode_place`` — place name → selectable global coordinates
* ``POST /api/compare_aoi``   — aligned date pair → per-class change screening
* ``POST /api/detect``        — image upload → fine-tuned YOLO scene detection
* ``POST /api/chat``          — multi-turn agent chat with tools (local Qwen)
* ``POST /api/agent_report``  — full agentic report for a session
* ``GET  /api/dashboard``     — KPIs, run registry, geo-DB statistics
* ``GET  /api/sessions/{id}/geojson`` — predictions as GeoJSON

Stateless HTTP layer over :mod:`satscene.engine`, :mod:`satscene.geo`,
:mod:`satscene.detection`, :mod:`satscene.agentic`, :mod:`satscene.geodb`,
and :mod:`satscene.registry`; heavy resources are cached per-process.
"""
from __future__ import annotations

import csv
import ipaddress
import json
import os
import platform
import secrets
import shutil
import threading
import time
import urllib.parse
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Literal

import numpy as np
import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPBasic
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from satscene.agentic import (
    AnalysisToolkit,
    ChatSession,
    MlxWorker,
    load_local_config,
    model_status,
)
from satscene.detection import SceneDetector, detector_status, load_detector
from satscene.engine import ScenePredictor, reports_to_csv
from satscene.geodb import GeoDatabase
from satscene.housekeeping import (
    STUDIO_KEEP_AOI_RUNS,
    STUDIO_KEEP_EXPORTS,
    STUDIO_MAX_AGE_DAYS,
    clear_studio_cache,
    prune_studio,
    studio_usage,
)
from satscene.registry import auto_select_run, list_models
from satscene.labels import collect_split

ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = ROOT / "runs" / "studio"
PROJECTS_DIR = ROOT / "runs" / "studio_projects"
PROJECTS_DB_PATH = PROJECTS_DIR / "projects.sqlite3"
STATIC_DIR = Path(__file__).resolve().parent.parent / "webapp" / "static"
DB_PATH = ROOT / "runs" / "geo.duckdb"

app = FastAPI(title="SatScene Studio", version="0.3.0")
_allowed_hosts = [
    host.strip()
    for host in os.environ.get(
        "SATSCENE_ALLOWED_HOSTS", "localhost,127.0.0.1"
    ).split(",")
    if host.strip()
]
if not _allowed_hosts:
    raise RuntimeError("SATSCENE_ALLOWED_HOSTS must contain at least one host.")
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=_allowed_hosts,
)
_remote_basic_auth = HTTPBasic(auto_error=False, realm="SatScene Studio")
_cache: dict[str, Any] = {}


def _is_loopback_address(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


@app.middleware("http")
async def require_remote_auth(request: Request, call_next):
    """Require Basic auth for network mode and non-loopback clients."""
    client = request.client
    remote_mode = os.environ.get("SATSCENE_STUDIO_REMOTE_AUTH") == "1"
    if (
        not remote_mode
        and client is not None
        and _is_loopback_address(client.host)
    ):
        return await call_next(request)

    username = os.environ.get("SATSCENE_STUDIO_USERNAME")
    password = os.environ.get("SATSCENE_STUDIO_PASSWORD")
    if not username or not password:
        return JSONResponse(
            status_code=503,
            content={
                "detail": (
                    "Network access requires SATSCENE_STUDIO_USERNAME and "
                    "SATSCENE_STUDIO_PASSWORD."
                )
            },
            headers={"Cache-Control": "no-store"},
        )

    credentials = await _remote_basic_auth(request)
    provided_username = credentials.username if credentials else ""
    provided_password = credentials.password if credentials else ""
    username_matches = secrets.compare_digest(
        username.encode("utf-8"), provided_username.encode("utf-8")
    )
    password_matches = secrets.compare_digest(
        password.encode("utf-8"), provided_password.encode("utf-8")
    )
    if not (username_matches and password_matches):
        return JSONResponse(
            status_code=401,
            content={"detail": "Authentication required."},
            headers={
                "WWW-Authenticate": 'Basic realm="SatScene Studio"',
                "Cache-Control": "no-store",
            },
        )
    return await call_next(request)


class TileCorrection(BaseModel):
    tile_col: int
    tile_row: int
    action: Literal["accept", "correct", "reject"]
    true_class: str | None = None
    note: str | None = None


class TileImageRequest(BaseModel):
    col: int
    row: int


class PlaceSearchRequest(BaseModel):
    query: str


class StudioProjectCreate(BaseModel):
    name: str
    description: str = ""


class StudioProjectUpdate(BaseModel):
    name: str
    description: str = ""
    map_state: dict[str, Any] = Field(default_factory=dict)


class StudioProjectLayerUpdate(BaseModel):
    visible: bool
    opacity: float
    position: int


class SatelliteCatalogSearch(BaseModel):
    bbox: list[float] = Field(min_length=4, max_length=4)
    collection: Literal["sentinel-2-c1-l2a", "landsat-c2-l2"]
    start_date: str
    end_date: str
    max_cloud: float = Field(default=30, ge=0, le=100)
    limit: int = Field(default=15, ge=1, le=50)


# One persistent thread owns every MLX operation (loads, chat, vision,
# reports); see MlxWorker for why (MLX GPU streams are thread-local).
_agent_worker = MlxWorker(name="mlx-studio")


@app.on_event("startup")
def _warmup() -> None:
    """Load heavy models in the background so first requests are fast."""
    import threading

    try:
        cleanup = prune_studio(WORK_DIR)
        if cleanup["deleted_files"]:
            print(
                "[storage] Retention removed "
                f"{cleanup['deleted_files']} Studio files "
                f"({cleanup['freed_mb']} MB)."
            )
    except OSError as error:
        print(f"[storage] Automatic cleanup failed: {error}")

    def _load():
        try:
            _predictor(_resolve_run("auto"))
        except Exception as error:
            print(f"[warmup] predictor unavailable: {error}")
        try:
            _local_runner()
            print("[warmup] agent model ready")
        except Exception as error:
            print(f"[warmup] agent unavailable: {error}")
        try:
            _detector("scene")
        except Exception as error:
            print(f"[warmup] scene detector unavailable: {error}")

    threading.Thread(target=_load, daemon=True).start()


def _predictor(run_name: str) -> ScenePredictor:
    key = f"predictor:{run_name}"
    if key not in _cache:
        _cache[key] = ScenePredictor(run_name)
    return _cache[key]


_detector_lock = threading.Lock()


def _detector(kind: str) -> SceneDetector:
    key = f"detector:{kind}"
    if key not in _cache:
        _cache[key] = load_detector(kind)
    return _cache[key]


def _db() -> GeoDatabase:
    key = "geodb"
    if key not in _cache:
        try:
            _cache[key] = GeoDatabase(DB_PATH)
        except Exception as error:
            if "lock" not in str(error).lower():
                raise
            try:
                _cache[key] = GeoDatabase(DB_PATH, read_only=True)
            except Exception:
                # When another Studio process owns the shared DuckDB lock,
                # keep this process usable with an isolated in-memory store.
                _cache[key] = GeoDatabase(":memory:")
    return _cache[key]


def _project_store():
    key = "studio_projects"
    if key not in _cache:
        from satscene.studio_projects import StudioProjectStore

        _cache[key] = StudioProjectStore(PROJECTS_DB_PATH)
    return _cache[key]


def _public_project(project: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in project.items() if key != "layers"
    } | {
        "layers": [
            {key: value for key, value in layer.items() if key != "files"}
            for layer in project["layers"]
        ],
    }


def _project_layer_paths(project_id: str, layer: dict[str, Any]) -> list[Path]:
    project_dir = (PROJECTS_DIR / project_id).resolve()
    paths = []
    for relative in layer["files"]:
        path = (PROJECTS_DIR / relative).resolve()
        if project_dir not in path.parents or not path.is_file():
            raise HTTPException(410, "A saved project layer file is missing.")
        paths.append(path)
    return paths


def _save_upload(upload: UploadFile, suffix: str | None = None) -> Path:
    destination = WORK_DIR / "uploads"
    destination.mkdir(parents=True, exist_ok=True)
    safe_name = Path(upload.filename or "upload").name
    suffix = suffix or Path(safe_name).suffix or ".bin"
    path = destination / f"{time.time_ns()}_{safe_name}"
    path = path.with_suffix(suffix)
    path.write_bytes(upload.file.read())
    return path


def _prepare_classification_image(path: Path) -> Path:
    """Convert supported raster uploads to RGB PNG for the OpenCV predictor."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(path) as source:
            if getattr(source, "n_frames", 1) > 1:
                source.seek(0)
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as error:
        raise HTTPException(
            422, f"Could not read {path.name} as a supported raster image: {error}"
        ) from error

    normalized_path = path.with_name(f"{path.stem}_classification.png")
    image.save(normalized_path, format="PNG")
    return normalized_path


# --------------------------------------------------------------------- meta
@app.get("/api/runs")
def api_runs() -> dict[str, Any]:
    try:
        record, reason = auto_select_run("runs")
    except FileNotFoundError:
        record, reason = None, None
    return {
        "runs": list_models("runs"),
        "auto": {"name": record["name"], "reason": reason} if record else None,
        "detector": detector_status(),
        "agent": model_status(load_local_config()),
        "database": _db().stats(),
    }


@app.get("/api/runs/{run_name}/diagnostics")
def api_run_diagnostics(run_name: str) -> dict[str, Any]:
    """Return recorded validation diagnostics and training history for a run."""
    records = {record["name"]: record for record in list_models(ROOT / "runs")
               if "error" not in record}
    record = records.get(run_name)
    if record is None:
        raise HTTPException(404, f"Unknown model run: {run_name}")
    run_dir = (ROOT / "runs" / run_name).resolve()
    if (ROOT / "runs").resolve() not in run_dir.parents:
        raise HTTPException(404, f"Unknown model run: {run_name}")

    history_path = run_dir / "training" / "history.json"
    history_data = None
    if history_path.is_file():
        try:
            with history_path.open(encoding="utf-8") as file:
                history_data = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise HTTPException(
                500, f"Could not read training history for {run_name}: {error}") from error
        if not isinstance(history_data, dict):
            raise HTTPException(500, f"Invalid training history for {run_name}")

    def read_csv(path: Path) -> list[dict[str, str]]:
        if not path.is_file():
            return []
        try:
            with path.open(newline="", encoding="utf-8") as file:
                return list(csv.DictReader(file))
        except OSError as error:
            raise HTTPException(500, f"Could not read {path.name}: {error}") from error

    per_class = read_csv(run_dir / "validation" / "per_class_metrics.csv")
    confusion_path = run_dir / "validation" / "confusion_normalized.csv"
    confusion_classes: list[str] = []
    confusion_rows: list[list[float]] = []
    if confusion_path.is_file():
        try:
            with confusion_path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.reader(file))
        except OSError as error:
            raise HTTPException(
                500, f"Could not read {confusion_path.name}: {error}") from error
        if rows:
            confusion_classes = rows[0]
            try:
                confusion_rows = [[float(value) for value in row]
                                  for row in rows[1:]]
            except ValueError as error:
                raise HTTPException(
                    500, f"Invalid values in {confusion_path.name}") from error
            if (len(confusion_rows) != len(confusion_classes)
                    or any(len(row) != len(confusion_classes)
                           for row in confusion_rows)):
                raise HTTPException(
                    500, f"Invalid matrix dimensions in {confusion_path.name}")

    history = history_data.get("history", []) if history_data else []
    if (not isinstance(history, list)
            or any(not isinstance(epoch, dict) for epoch in history)):
        raise HTTPException(500, f"Invalid training history for {run_name}")
    return {
        "run": {key: record.get(key) for key in (
            "name", "model_name", "img_size", "class_names", "config", "validation")},
        "training": {
            "available": history_data is not None,
            "history": history,
            "best_epoch": history_data.get("best_epoch") if history_data else None,
            "epochs_completed": (history_data.get("epochs_completed")
                                if history_data else None),
        },
        "per_class": per_class,
        "confusion": {
            "available": bool(confusion_rows),
            "classes": confusion_classes,
            "rows": confusion_rows,
        },
    }


@app.get("/api/agent/status")
def api_agent_status() -> dict[str, Any]:
    """Connection state of the on-device agent and what it is looking at."""
    runner = _cache.get("local_runner")
    active = _cache.get("active_session") or _last_session_summary()
    labeled = bool(active and any(row.get("true_class")
                                  for row in active.get("tile_rows", [])))
    return {
        "agent_loaded": runner is not None,
        "multimodal": bool(runner and runner.model_type == "vlm"),
        "model_type": runner.model_type if runner else None,
        "model_name": Path(str(load_local_config().get("model_path"))).name,
        "busy": _agent_worker.busy,
        "context": ({"tiles": active.get("tiles"), "run": active.get("run"),
                     "source": active.get("raster"), "labeled": labeled,
                     "crs": active.get("crs"),
                     "location": active.get("location"),
                     "tile_size": active.get("tile_size"),
                     "stride": active.get("stride"),
                     "change_available": bool(_cache.get("active_change"))}
                    if active else None),
        "classifier_loaded": any(key.startswith("predictor:") for key in _cache),
        "detectors_loaded": (
            ["scene"] if "detector:scene" in _cache else []),
    }


@app.get("/api/dashboard")
def api_dashboard() -> dict[str, Any]:
    db = _db()
    runs = [record for record in list_models("runs")
            if "error" not in record and record.get("validation")]
    sessions = db.sessions(limit=8)
    for session in sessions:
        session["map_area"] = Path(session.get("raster") or "").parent.name.startswith("area_")
    return {
        "kpis": {
            "runs": len(runs),
            "predictions": db.stats()["predictions"],
            "sessions": db.stats()["sessions"],
            "corrections": db.stats()["corrections"],
            "database_spatial": db.spatial_enabled,
        },
        "runs": [
            {"name": record["name"], "model": record["model_name"],
             "img_size": record["img_size"],
             "macro_f1": record["validation"].get("macro_f1"),
             "accuracy": record["validation"].get("accuracy"),
             "balanced": record["validation"].get("balanced_accuracy")}
            for record in runs
        ],
        "sessions": sessions,
        "class_counts": db.class_counts(),
    }


@app.get("/api/sessions/{session_id}/geojson")
def api_session_geojson(session_id: int) -> dict[str, Any]:
    """Export saved tile-centre predictions as RFC 7946 GeoJSON points."""
    try:
        session = _db().session_summary(session_id)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    summary = session["summary"]
    crs = summary.get("crs")
    tile_rows = summary.get("tile_rows") or []
    if not crs or not tile_rows:
        raise HTTPException(422, "This session has no georeferenced tile predictions.")
    if any("center_x" not in row or "center_y" not in row for row in tile_rows):
        raise HTTPException(422, "This session is missing tile coordinates.")
    xs = [float(row["center_x"]) for row in tile_rows]
    ys = [float(row["center_y"]) for row in tile_rows]
    if str(crs).upper() != "EPSG:4326":
        try:
            from rasterio.errors import CRSError
            from rasterio.warp import transform
            xs, ys = transform(str(crs), "EPSG:4326", xs, ys)
        except (ValueError, RuntimeError, CRSError) as error:
            raise HTTPException(
                422, f"Could not convert session coordinates to EPSG:4326: {error}") from error
    review_history: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for review in _db().corrections_for_session(session_id):
        key = (review["tile_col"], review["tile_row"])
        review_history.setdefault(key, []).append({
            "action": review["action"], "true_class": review["true_class"],
            "note": review["note"], "created_at": review["created_at"],
        })
    features = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": {
            "tile_col": int(row["col"]),
            "tile_row": int(row["row"]),
            "predicted_class": row["predicted_class"],
            "confidence": round(float(row["confidence"]), 4),
            "low_confidence": bool(row.get("low_confidence")),
            "review_history": review_history.get((int(row["col"]), int(row["row"])), []),
        },
    } for row, lon, lat in zip(tile_rows, xs, ys)]
    return {"type": "FeatureCollection", "features": features}


@app.get("/api/sessions/{session_id}")
def api_session_detail(session_id: int) -> dict[str, Any]:
    """Reopen a saved Map Area session with its current analyst review history."""
    try:
        session = _db().session_summary(session_id)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    summary = session["summary"]
    area = summary.get("area")
    raster_path = Path(summary.get("raster") or "")
    is_map_area = (summary.get("analysis_type") == "map_area"
                   or raster_path.parent.name.startswith("area_"))
    if not is_map_area:
        raise HTTPException(422, "This saved session is not a reopenable Map Area analysis.")
    if not isinstance(area, dict):
        from satscene import areaintel

        bbox = (summary.get("provenance") or {}).get("bounds") or summary.get("bounds")
        if not bbox or len(bbox) != 4:
            raise HTTPException(422, "The saved Map Area session is missing its extent.")
        measures = _check_bbox(*bbox)
        profile = areaintel.land_cover_profile(summary.get("per_class") or {}, summary.get("tiles"))
        quality = _aoi_quality_summary(
            summary.get("tile_rows") or [], summary.get("provenance") or {},
            float(summary.get("low_confidence_threshold", 0.5)))
        area = {
            "id": raster_path.parent.name, "bbox": list(bbox), "measures": measures,
            "place": None, "profile": profile,
            "description": areaintel.describe_area(profile),
            "objects": None, "flags": areaintel.area_flags(summary, area_km2=measures["area_km2"]),
            "profile_analysis": None, "quality": quality,
            "imagery": {"source": (summary.get("provenance") or {}).get("source", "Saved imagery"),
                        "zoom": (summary.get("provenance") or {}).get("zoom"),
                        "gsd_m": (summary.get("provenance") or {}).get("native_gsd_m")},
        }
    quality = summary.get("quality") or area.get("quality")
    reviews: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for review in _db().corrections_for_session(session_id):
        key = (review["tile_col"], review["tile_row"])
        reviews.setdefault(key, []).append(review)
    tile_rows = []
    for row in summary.get("tile_rows") or []:
        history = reviews.get((int(row.get("col", -1)), int(row.get("row", -1))), [])
        latest = history[-1] if history else None
        tile_rows.append({**row, "review_action": latest["action"] if latest else None,
                          "true_class": latest["true_class"] if latest else None,
                          "review_history": history})
    outputs = summary.get("outputs") or {}
    downloads = {}
    for name, value in outputs.items():
        if not isinstance(value, str):
            continue
        path = Path(value).resolve()
        if WORK_DIR.resolve() in path.parents and path.is_file():
            downloads[name] = _artifact_url(path)
    return {
        "session_id": session_id,
        "run": session["run"],
        "summary": {key: summary.get(key) for key in (
            "raster", "crs", "width", "height", "tiles", "tile_size", "stride",
            "bounds", "resolution", "per_class", "class_names", "location", "model_name")},
        "quality": quality,
        "area": area,
        "tile_rows": tile_rows,
        "downloads": downloads,
    }


@app.post("/api/sessions/{session_id}/corrections")
def api_correct_tile(session_id: int, correction: TileCorrection) -> dict[str, Any]:
    """Persist an analyst accept/correct/reject action for a saved tile."""
    db = _db()
    try:
        session = db.session_summary(session_id)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    prediction = db.prediction_for_tile(
        session_id, correction.tile_col, correction.tile_row)
    if prediction is None:
        raise HTTPException(404, "No saved prediction exists for this tile.")
    if correction.action == "correct":
        class_names = session["summary"].get("class_names") or []
        if correction.true_class not in class_names:
            raise HTTPException(
                422, "A correction must name one of this model's known classes.")
    elif correction.true_class is not None:
        raise HTTPException(
            422, "true_class is only accepted when action is 'correct'.")
    correction_id = db.add_correction(
        prediction["id"], correction.action,
        correction.true_class, (correction.note or "")[:500] or None)
    return {
        "correction_id": correction_id,
        "action": correction.action,
        "predicted_class": prediction["predicted_class"],
        "true_class": correction.true_class,
    }


# --------------------------------------------------------------- classify
_predictor_lock = threading.Lock()
_EVAL_BATCH = 16
_SPLITS = ("train", "valid", "test")
_DATASET_ROOT = ROOT / "data" / "Remote Sensing Data.v2i.yolov8"
_STREAM_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _predict_batch(predictor: ScenePredictor, paths: list[str]) -> list[dict[str, Any]]:
    """Inference under one lock: the predictor is shared by all requests."""
    with _predictor_lock:
        return predictor.predict_batch(paths)


def _context_row(index: int, report: dict[str, Any],
                 true_class: str | None = None) -> dict[str, Any]:
    """One classified item in the row schema the agent's tools read."""
    row: dict[str, Any] = {
        "col": index, "row": 0,
        "image": Path(report["image"]).name,
        "predicted_class": report["predicted_class"],
        "confidence": report["confidence"],
        "low_confidence": report["low_confidence"],
        "top_k": report.get("top_k"),
    }
    if true_class:
        row["true_class"] = true_class
    return row


def _session_summary(run_name: str, model_name: str, rows: list[dict[str, Any]],
                     label: str) -> dict[str, Any]:
    """Session summary in the schema the agent's tools read."""
    per_class: dict[str, int] = {}
    for row in rows:
        name = row["predicted_class"]
        per_class[name] = per_class.get(name, 0) + 1
    return {"run": run_name, "model_name": model_name, "raster": label,
            "crs": None, "tiles": len(rows), "per_class": per_class,
            "tile_rows": rows}


def _remember_batch(batch_id: str, run_name: str, model_name: str,
                    rows: list[dict[str, Any]], label: str) -> None:
    """Make a classification the analysis the agent answers about.

    The live UI sends images one at a time so results can appear as they
    are classified; ``batch_id`` ties those requests back into one
    analysis, so the agent's context grows with the gallery on screen.
    """
    _cache.pop("active_change", None)
    if not batch_id:
        _cache.pop("active_area", None)
        _cache["active_session"] = _session_summary(
            run_name, model_name, rows, label)
        return
    batches = _cache.setdefault("batches", {})
    if batch_id not in batches and len(batches) >= 4:
        batches.pop(next(iter(batches)))  # bound memory: oldest batch first
    batches[batch_id] = batches.get(batch_id, []) + rows
    _cache.pop("active_area", None)
    _cache["active_session"] = _session_summary(
        run_name, model_name, batches[batch_id], f"live classification ({label})")


def _evaluation_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy of the labeled items of an evaluation."""
    per_class: dict[str, list[int]] = {}
    confusions: dict[str, int] = {}
    for row in rows:
        truth = row.get("true_class")
        if not truth:
            continue
        bucket = per_class.setdefault(str(truth), [0, 0])
        bucket[1] += 1
        if row["predicted_class"] == truth:
            bucket[0] += 1
        else:
            pair = f"{truth} -> {row['predicted_class']}"
            confusions[pair] = confusions.get(pair, 0) + 1
    labeled = sum(bucket[1] for bucket in per_class.values())
    correct = sum(bucket[0] for bucket in per_class.values())
    return {
        "n": labeled, "correct": correct,
        "accuracy": correct / labeled if labeled else None,
        "per_class": {
            name: {"correct": bucket[0], "total": bucket[1],
                   "accuracy": bucket[0] / bucket[1]}
            for name, bucket in sorted(per_class.items(),
                                       key=lambda kv: kv[1][0] / kv[1][1])
        },
        "confusions": [
            {"true": pair.split(" -> ")[0], "predicted_as": pair.split(" -> ")[1],
             "count": count}
            for pair, count in sorted(confusions.items(), key=lambda kv: -kv[1])
        ],
        "flagged": sum(bool(row.get("low_confidence")) for row in rows),
        "mean_confidence": (sum(row["confidence"] for row in rows) / len(rows)
                            if rows else None),
    }


def _write_eval_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "true_class", "predicted_class",
                         "confidence", "flagged", "correct"])
        for row in rows:
            writer.writerow([
                row["image"], row.get("true_class", ""), row["predicted_class"],
                f"{row['confidence']:.4f}", bool(row.get("low_confidence")),
                row.get("true_class", "") == row["predicted_class"]
                if row.get("true_class") else "",
            ])


def _split_paths(split: str, limit: int | None) -> tuple[list[Any], list[int]]:
    """Image paths and class ids of a labeled dataset split."""
    if split not in _SPLITS:
        raise HTTPException(400, "split must be train, valid, or test")
    if not _DATASET_ROOT.is_dir():
        raise HTTPException(404, "The built-in dataset directory is not available")
    index = collect_split(str(_DATASET_ROOT), split)
    if not index.paths:
        raise HTTPException(404, f"No labeled images found in split {split}")
    paths = index.paths[:limit] if limit and limit > 0 else index.paths
    return list(paths), list(index.labels[:len(paths)])


@app.post("/api/classify")
def api_classify(
    files: list[UploadFile] = File(...),
    run: str = Form("auto"),
    agent_report: bool = Form(False),
    persist: bool = Form(True),
    batch_id: str = Form(""),
) -> Any:
    """Classify uploaded images with the selected (or auto) model.

    ``persist`` stores the batch as one geo-DB session and writes a CSV.
    The live UI instead sends images one at a time with ``persist=false``
    and a shared ``batch_id``, so each result is shown the moment it is
    ready and the agent's context follows the growing batch.
    """
    run_name = _resolve_run(run)
    predictor = _predictor(run_name)
    paths = [_save_upload(file) for file in files]
    normalized_paths: list[Path] = []
    try:
        for path in paths:
            normalized_paths.append(_prepare_classification_image(path))
        reports = _predict_batch(predictor, [str(path) for path in normalized_paths])
    finally:
        for path in normalized_paths:
            path.unlink(missing_ok=True)
    for path, report in zip(paths, reports):
        report["image"] = str(path)
    rows = [_context_row(index, report) for index, report in enumerate(reports)]
    _remember_batch(batch_id, run_name, predictor.record["model_name"], rows,
                    f"{len(paths)} uploaded image(s)")

    session_id = None
    csv_url = None
    if persist:
        csv_path = WORK_DIR / f"classify_{int(time.time() * 1000)}.csv"
        reports_to_csv(reports, csv_path)
        prune_studio(WORK_DIR, protect=[csv_path])
        csv_url = f"/api/download_output?name={csv_path.name}"
        session_id = _db().save_session(_session_summary(
            run_name, predictor.record["model_name"], rows,
            f"batch upload ({len(paths)} images)"))
    return JSONResponse({
        "run": run_name,
        "model_name": predictor.record["model_name"],
        "temperature": predictor.temperature,
        "reports": reports,
        "image_names": [path.name for path in paths],
        "image_refs": [f"upload:{path.name}" for path in paths],
        "csv_url": csv_url,
        "session_id": session_id,
        "summary": {
            "rows": len(reports),
            "low_confidence": sum(bool(report["low_confidence"]) for report in reports),
        },
        **({"agent_report": _agent_report(_reports_as_summary(reports))}
           if agent_report else {}),
    })


def _reports_as_summary(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Decision reports as a session summary for the agent's tools."""
    return _session_summary(
        reports[0]["run"] if reports else None,
        reports[0]["model_name"] if reports else None,
        [_context_row(index, report) for index, report in enumerate(reports)],
        "uploaded images")


@app.post("/api/eval_stream")
def api_eval_stream(
    split: str = Form("test"),
    run: str = Form("auto"),
    limit: int | None = Form(None),
) -> StreamingResponse:
    """Evaluate a labeled dataset split with live progress.

    Server-Sent Events: ``start`` (total), one ``batch`` per processed chunk
    (per-image results with their true labels), ``done`` (accuracy summary)
    or ``error``. Aborting the request stops at the end of the current chunk.
    """
    _cache.pop("active_change", None)
    run_name = _resolve_run(run)
    predictor = _predictor(run_name)
    paths, labels = _split_paths(split, limit)
    names = predictor.class_names
    model_name = predictor.record["model_name"]
    label = f"{split} split evaluation"

    def sse() -> Iterator[str]:
        rows: list[dict[str, Any]] = []
        try:
            yield f"data: {json.dumps({'type': 'start', 'total': len(paths), 'split': split, 'run': run_name, 'model_name': model_name})}\n\n"
            for start in range(0, len(paths), _EVAL_BATCH):
                chunk = paths[start:start + _EVAL_BATCH]
                reports = _predict_batch(predictor, [str(path) for path in chunk])
                items = []
                for path, class_id, report in zip(
                        chunk, labels[start:start + _EVAL_BATCH], reports):
                    truth = names[class_id]
                    row = _context_row(len(rows), report, truth)
                    row["split"] = split
                    rows.append(row)
                    items.append({**row, "correct": report["predicted_class"] == truth})
                _cache.pop("active_area", None)
                _cache["active_session"] = _session_summary(
                    run_name, model_name, rows, label)
                yield f"data: {json.dumps({'type': 'batch', 'items': items, 'done': len(rows)}, ensure_ascii=False)}\n\n"
            csv_path = WORK_DIR / f"eval_{split}_{int(time.time() * 1000)}.csv"
            _write_eval_csv(csv_path, rows)
            prune_studio(WORK_DIR, protect=[csv_path])
            session_id = None
            try:
                session_id = _db().save_session(
                    _session_summary(run_name, model_name, rows, label))
            except Exception:
                pass  # the evaluation stands without its database record
            yield f"data: {json.dumps({'type': 'done', 'session_id': session_id, 'csv_url': f'/api/download_output?name={csv_path.name}', 'summary': _evaluation_metrics(rows)}, ensure_ascii=False)}\n\n"
        except Exception as error:
            yield f"data: {json.dumps({'type': 'error', 'error': f'{type(error).__name__}: {error}'})}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers=_STREAM_HEADERS)


@app.post("/api/batch_dataset")
def api_batch_dataset(
    split: str = Form("test"),
    run: str = Form("auto"),
    limit: int | None = Form(None),
) -> dict[str, Any]:
    """Classify an existing train/valid/test split and return it in one go."""
    run_name = _resolve_run(run)
    predictor = _predictor(run_name)
    paths, labels = _split_paths(split, limit)
    names = predictor.class_names
    rows: list[dict[str, Any]] = []
    for start in range(0, len(paths), _EVAL_BATCH):
        reports = _predict_batch(predictor, [str(path) for path in paths[start:start + _EVAL_BATCH]])
        for class_id, report in zip(labels[start:start + _EVAL_BATCH], reports):
            rows.append(_context_row(len(rows), report, names[class_id]))
    metrics = _evaluation_metrics(rows)
    csv_path = WORK_DIR / f"batch_{split}_{int(time.time() * 1000)}.csv"
    _write_eval_csv(csv_path, rows)
    prune_studio(WORK_DIR, protect=[csv_path])
    try:
        session_id = _db().save_session(_session_summary(
            run_name, predictor.record["model_name"], rows, f"{split} split evaluation"))
    except Exception:
        session_id = None
    return {
        "run": run_name,
        "model_name": predictor.record["model_name"],
        "split": split,
        "session_id": session_id,
        "reports": rows[:250],
        "summary": {
            "accuracy": metrics["accuracy"],
            "per_class": {name: {"correct": value["correct"], "total": value["total"]}
                          for name, value in metrics["per_class"].items()},
            "confusions": {f"{item['true']} -> {item['predicted_as']}": item["count"]
                           for item in metrics["confusions"][:12]},
            "flagged": metrics["flagged"],
            "csv_url": f"/api/download_output?name={csv_path.name}",
        },
    }


# ------------------------------------------------------------------- aoi
@app.post("/api/sessions/{session_id}/tile-image")
def api_session_tile_image(session_id: int, tile: TileImageRequest) -> dict[str, str]:
    """Prepare a saved raster tile for visual chat without accepting a file path."""
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.windows import Window

    try:
        summary = _db().session_summary(session_id)["summary"]
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    matches = [row for row in summary.get("tile_rows", [])
               if row.get("col") == tile.col and row.get("row") == tile.row]
    if len(matches) != 1:
        raise HTTPException(404, "No unique saved prediction exists for this tile.")
    row = matches[0]
    width, height = row.get("width"), row.get("height")
    if (type(width) is not int or type(height) is not int or tile.col < 0 or tile.row < 0
            or width < 1 or height < 1 or width * height > 16_000_000):
        raise HTTPException(422, "The saved tile window is invalid or too large.")
    raster = summary.get("raster")
    if not isinstance(raster, str) or not raster:
        raise HTTPException(404, "The session raster is unavailable.")
    path = Path(raster).resolve()
    allowed = [(WORK_DIR / folder).resolve() for folder in ("uploads", "aoi")]
    if not any(folder in path.parents for folder in allowed):
        raise HTTPException(403, "The session raster is not a Studio-managed file.")
    if not path.is_file():
        raise HTTPException(404, "The session raster is unavailable or has been removed.")
    try:
        with rasterio.open(path) as source:
            if (source.count < 3 or tile.col + width > source.width
                    or tile.row + height > source.height
                    or (summary.get("width") is not None and summary["width"] != source.width)
                    or (summary.get("height") is not None and summary["height"] != source.height)):
                raise HTTPException(422, "The saved tile window does not match the raster.")
            rgb = source.read([1, 2, 3], window=Window(tile.col, tile.row, width, height))
    except rasterio.errors.RasterioError as error:
        raise HTTPException(422, f"Could not read the session raster: {error}") from error
    rgb = np.nan_to_num(rgb, nan=0, posinf=255, neginf=0)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8).transpose(1, 2, 0)
    destination = WORK_DIR / "uploads"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"tile_{uuid.uuid4().hex}.png"
    Image.fromarray(rgb, "RGB").save(target)
    return {"image_ref": f"upload:{target.name}"}


def _prune_aoi_outputs(keep: int, protect: Path) -> None:
    """Keep recent AOI pairs and generated exports under Studio's retention policy."""
    prune_studio(WORK_DIR, keep_aoi=keep, protect=[protect])


def _aoi_quality_summary(tile_rows: list[dict[str, Any]], provenance: dict[str, Any],
                         confidence_threshold: float) -> dict[str, Any]:
    """Build transparent source-fetch and model-confidence diagnostics for an AOI."""
    scores = [float(row["confidence"]) for row in tile_rows
              if row.get("confidence") is not None and np.isfinite(float(row["confidence"]))]
    count = len(tile_rows)
    low_confidence = sum(bool(row.get("low_confidence")) for row in tile_rows)
    fetched = int(provenance.get("tiles_fetched", 0) or 0)
    failed = int(provenance.get("tiles_failed", 0) or 0)
    requested = fetched + failed
    fetch_status = "not_reported" if requested == 0 else ("complete" if failed == 0 else "partial")
    return {
        "source_tile_fetch": {
            "status": fetch_status,
            "fetched": fetched if requested else None,
            "failed": failed if requested else None,
            "requested": requested if requested else None,
            "success_share": round(fetched / requested, 4) if requested else None,
            "scope": "source XYZ tile request success; this is not per-pixel valid-data coverage",
        },
        "classifier": {
            "threshold": confidence_threshold,
            "tiles": count,
            "mean_confidence": round(float(np.mean(scores)), 4) if scores else None,
            "median_confidence": round(float(np.median(scores)), 4) if scores else None,
            "min_confidence": round(min(scores), 4) if scores else None,
            "max_confidence": round(max(scores), 4) if scores else None,
            "low_confidence_tiles": low_confidence,
            "low_confidence_share": round(low_confidence / count, 4) if count else None,
            "tiles_at_or_above_threshold": count - low_confidence,
        },
        "native_gsd_m": provenance.get("native_gsd_m"),
        "classification_basis": "equal-weight tile predictions; overlapping tiles may be counted more than once",
    }


def _artifact_url(path: str | Path) -> str:
    relative = Path(path).resolve().relative_to(WORK_DIR.resolve()).as_posix()
    return "/api/artifact?path=" + urllib.parse.quote(relative)


def _tile_bounds_wgs84(raster_path: Path, tile_rows: list[dict[str, Any]]) -> None:
    """Add a WGS84 ``bbox`` [west, south, east, north] to every tile row."""
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(raster_path) as source:
        transform, crs = source.transform, source.crs
    geographic = crs is not None and crs.to_epsg() == 4326
    for row in tile_rows:
        west, north = transform @ (row["col"], row["row"])
        east, south = transform @ (row["col"] + row["width"], row["row"] + row["height"])
        bounds = (min(west, east), min(south, north), max(west, east), max(south, north))
        if not geographic and crs is not None:
            bounds = transform_bounds(crs, "EPSG:4326", *bounds)
        row["bbox"] = [round(float(v), 7) for v in bounds]


def _classify_aoi(raster_path: Path, run_name: str, predictor: ScenePredictor,
                  aoi_id: str, tile_size: int, stride: int,
                  location_name: str | None,
                  provenance: dict[str, Any], persist_session: bool = True) -> dict[str, Any]:
    """Classify an AOI raster, write its products and make it the active session."""
    import rasterio
    from rasterio.errors import RasterioError
    from satscene.geo import GeoEngineError, classify_raster, render_preview_png

    try:
        with rasterio.open(raster_path) as source:
            if source.crs is None:
                raise HTTPException(
                    422, "The AOI GeoTIFF has no CRS; upload a georeferenced raster.")
            if source.count < 3:
                raise HTTPException(
                    422, f"The AOI GeoTIFF needs at least 3 bands; found {source.count}.")
    except RasterioError as error:
        raise HTTPException(422, f"Could not read the AOI GeoTIFF: {error}") from error

    output_dir = WORK_DIR / "tiles" / aoi_id
    try:
        summary = classify_raster(
            raster_path, predictor, tile_size=tile_size, stride=stride,
            output_dir=output_dir,
        )
    except GeoEngineError as error:
        raise HTTPException(422, str(error)) from error
    # the dashboard's session history shows which model produced each AOI
    summary["run"] = run_name
    summary["model_name"] = predictor.record["model_name"]
    summary["location"] = location_name
    summary["low_confidence_threshold"] = predictor.low_confidence
    summary["quality"] = _aoi_quality_summary(
        summary["tile_rows"], provenance, predictor.low_confidence)
    summary["provenance"] = {
        key: provenance[key]
        for key in ("source", "attribution", "synthetic", "tiles_fetched",
                    "tiles_failed", "bounds", "zoom", "native_gsd_m")
        if key in provenance
    }
    preview = output_dir / "preview.png"
    render_preview_png(summary, preview)
    from satscene.advisor import build_aoi_briefing
    from satscene.report import render_brief

    briefing = build_aoi_briefing(summary)
    briefing_path = output_dir / "aoi_briefing.html"
    briefing_path.write_text(
        render_brief(
            summary, preview_png=preview,
            threshold=predictor.low_confidence,
        ),
        encoding="utf-8",
    )
    summary["outputs"]["briefing_html"] = str(briefing_path)
    session_id = _db().save_session(summary) if persist_session else None
    # the agent now answers about this area of interest
    _cache["active_session"] = summary
    _cache.pop("active_change", None)
    _cache.pop("active_area", None)
    _prune_aoi_outputs(keep=STUDIO_KEEP_AOI_RUNS, protect=output_dir)

    url = _artifact_url
    _tile_bounds_wgs84(raster_path, summary["tile_rows"])
    outputs = summary["outputs"]
    return {
        "session_id": session_id,
        "run": run_name,
        "summary": {key: summary[key] for key in (
            "raster", "crs", "width", "height", "tiles", "tile_size",
            "stride", "bounds", "resolution", "per_class", "class_names", "location",
            "model_name", "quality")},
        "quality": summary["quality"],
        "briefing": briefing,
        "provenance": provenance,
        "preview_url": url(preview),
        "downloads": {"source_geotiff": url(raster_path),
                      "classes": url(outputs["classes"]),
                      "confidence": url(outputs["confidence"]),
                      "tiles_csv": url(outputs["tiles_csv"]),
                      "briefing_html": url(briefing_path)},
        "tile_rows": summary["tile_rows"],
    }


@app.post("/api/analyze_aoi")
def api_analyze_aoi(
    raster: UploadFile | None = File(None),
    west: float | None = Form(None),
    south: float | None = Form(None),
    east: float | None = Form(None),
    north: float | None = Form(None),
    run: str = Form("auto"),
    tile_size: int = Form(224),
    stride: int = Form(224),
    fetch: bool = Form(False),
    demo: bool = Form(False),
    demo_scenario: str = Form("mixed"),
    location: str | None = Form(None),
    place_lat: float | None = Form(None),
    place_lon: float | None = Form(None),
    area_km: float = Form(2.0),
) -> dict[str, Any]:
    if not 1 <= tile_size <= 512 or not 1 <= stride <= tile_size:
        raise HTTPException(422, "Tile size and stride must be between 1 and 512, with stride no larger than tile size.")
    if sum((raster is not None, fetch, demo)) != 1:
        raise HTTPException(400, "Choose exactly one source: place/coordinates, GeoTIFF upload, or demo.")

    run_name = _resolve_run(run)
    predictor = _predictor(run_name)
    aoi_id = f"aoi_{uuid.uuid4().hex}"
    location_name = location.strip() if location else None
    if fetch:
        from satscene.geo import GeoEngineError, bbox_around_point, fetch_aoi_raster

        if place_lat is not None or place_lon is not None:
            if place_lat is None or place_lon is None:
                raise HTTPException(400, "Both selected-place coordinates are required.")
            try:
                west, south, east, north = bbox_around_point(
                    place_lon, place_lat, area_km)
            except GeoEngineError as error:
                raise HTTPException(422, str(error)) from error
            if not location_name:
                location_name = f"{place_lat:.5f}, {place_lon:.5f}"
        elif None in (west, south, east, north):
            raise HTTPException(400, "Enter a complete bounding box or select a place.")
        else:
            location_name = location_name or "Manual bounding box"

        destination = WORK_DIR / "aoi" / aoi_id / "source.tif"
        try:
            provenance = fetch_aoi_raster(
                float(west), float(south), float(east), float(north),
                destination, max_tiles=24)
        except GeoEngineError as error:
            raise HTTPException(502, str(error)) from error
        provenance["location"] = location_name
        raster_path = Path(provenance["path"])
    elif demo:
        from satscene.geo import GeoEngineError, create_demo_aoi_raster

        demo_path = ROOT / "runs" / "demo_aoi_mosaic.tif"
        raster_path = WORK_DIR / "aoi" / aoi_id / "source.tif"
        scenario = (demo_scenario or "mixed").strip().lower()
        if scenario in ("moscow", "mixed") and demo_path.is_file():
            raster_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(demo_path, raster_path)
            location_name = "Moscow demo AOI"
            provenance = {"source": "project demo GeoTIFF", "synthetic": False}
        else:
            effective = "mixed" if scenario in ("moscow", "") else scenario
            try:
                create_demo_aoi_raster(raster_path, scenario=effective)
            except GeoEngineError as error:
                raise HTTPException(422, str(error)) from error
            location_name = _DEMO_SCENARIO_LABELS.get(
                effective, "Synthetic demo area (not satellite imagery)")
            provenance = {
                "source": f"synthetic demo GeoTIFF · {effective}",
                "synthetic": True,
            }
        provenance.update({"attribution": None, "location": location_name})
    elif raster is not None:
        raster_path = _save_upload(raster, ".tif")
        provenance = {"source": "upload", "attribution": None}

    return _classify_aoi(raster_path, run_name, predictor, aoi_id, tile_size,
                         stride, location_name, provenance)


_DEMO_SCENARIO_LABELS = {
    "mixed": "Synthetic demo area (not satellite imagery)",
    "urban": "Synthetic urban demo area (not satellite imagery)",
    "coastal": "Synthetic coastal demo area (not satellite imagery)",
    "farmland": "Synthetic farmland demo area (not satellite imagery)",
}
_DEMO_GEOTIFF_SCENARIOS = {"moscow", "mixed", "urban", "coastal", "farmland"}
_TEMPORAL_DEMO_SCENARIOS = {"urban_growth", "coastal_development"}


@app.get("/api/aoi_demo/{scenario}")
def api_aoi_demo(scenario: str) -> FileResponse:
    """Demo AOI GeoTIFF: the bundled Moscow mosaic or a synthetic scenario."""
    scenario = scenario.strip().lower()
    if scenario not in _DEMO_GEOTIFF_SCENARIOS:
        raise HTTPException(404, f"Unknown demo scenario: {scenario}")
    if scenario == "moscow":
        demo_path = ROOT / "runs" / "demo_aoi_mosaic.tif"
        if demo_path.is_file():
            return FileResponse(
                demo_path, media_type="image/tiff", filename="moscow-demo.tif",
                headers={"X-Aoi-Demo-Synthetic": "false"})
    from satscene.geo import GeoEngineError, create_demo_aoi_raster

    effective = "mixed" if scenario == "moscow" else scenario
    target = WORK_DIR / "aoi_demo" / f"{effective}.tif"
    try:
        if not target.is_file():
            create_demo_aoi_raster(target, scenario=effective)
    except GeoEngineError as error:
        raise HTTPException(422, str(error)) from error
    return FileResponse(
        target, media_type="image/tiff", filename=f"{effective}-demo.tif",
        headers={"X-Aoi-Demo-Synthetic": "true"})


@app.get("/api/temporal_demo/{scenario}/{side}")
def api_temporal_demo(scenario: str, side: str) -> FileResponse:
    """One half (before/after) of a synthetic, pixel-aligned demo pair."""
    scenario = scenario.strip().lower()
    if scenario not in _TEMPORAL_DEMO_SCENARIOS:
        raise HTTPException(404, f"Unknown temporal demo: {scenario}")
    if side not in {"before", "after"}:
        raise HTTPException(404, "side must be 'before' or 'after'")
    from satscene.geo import GeoEngineError, create_temporal_demo_pair

    directory = WORK_DIR / "temporal_demo" / scenario
    try:
        if not (directory / "after.tif").is_file():
            create_temporal_demo_pair(directory, scenario)
    except GeoEngineError as error:
        raise HTTPException(422, str(error)) from error
    target = directory / f"{side}.tif"
    if not target.is_file():
        raise HTTPException(500, f"Temporal demo asset {side}.tif was not created")
    return FileResponse(
        target, media_type="image/tiff", filename=f"{scenario}-{side}.tif",
        headers={"X-Aoi-Demo-Synthetic": "true"})


@app.post("/api/geocode_place")
def api_geocode_place(request: PlaceSearchRequest) -> dict[str, Any]:
    """Resolve a typed place name to safe, selectable center coordinates."""
    from satscene.geo import GeoEngineError, geocode_place

    try:
        results = geocode_place(request.query)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except GeoEngineError as error:
        raise HTTPException(502, str(error)) from error
    return {
        "results": results,
        "attribution": "© OpenStreetMap contributors",
    }


def _validate_comparison_grid(before_path: Path, after_path: Path) -> dict[str, Any]:
    """Require the two dates to cover the same georeferenced pixel grid."""
    import rasterio

    try:
        with rasterio.open(before_path) as before, rasterio.open(after_path) as after:
            if before.crs is None or after.crs is None:
                raise HTTPException(
                    422, "Both date rasters must have a defined coordinate reference system.")
            if (before.crs != after.crs or before.transform != after.transform
                    or before.width != after.width or before.height != after.height):
                raise HTTPException(
                    422,
                    "The date rasters are not pixel-aligned. Reproject and resample "
                    "them to the same CRS, transform, width, and height before comparing.")
            if before.count < 3 or after.count < 3:
                raise HTTPException(
                    422, "Both date rasters must contain at least 3 bands.")
            return {
                "crs": str(after.crs),
                "width": after.width,
                "height": after.height,
            }
    except rasterio.errors.RasterioError as error:
        raise HTTPException(422, f"Could not read a date raster: {error}") from error


@app.post("/api/compare_aoi")
def api_compare_aoi(
    before: UploadFile = File(...),
    after: UploadFile = File(...),
    before_label: str = Form("Before"),
    after_label: str = Form("After"),
    run: str = Form("auto"),
    tile_size: int = Form(224),
    stride: int = Form(224),
) -> dict[str, Any]:
    """Compare two pixel-aligned satellite dates with the same classifier."""
    if tile_size < 1 or stride < 1 or stride > tile_size:
        raise HTTPException(
            422, "Tile size and stride must be positive, with stride no greater than tile size.")
    before_path = _save_upload(before, ".tif")
    after_path = _save_upload(after, ".tif")
    grid = _validate_comparison_grid(before_path, after_path)

    run_name = _resolve_run(run)
    predictor = _predictor(run_name)
    from satscene.geo import change_delta, classify_raster

    before_summary = classify_raster(
        before_path, predictor, tile_size=tile_size, stride=stride)
    after_summary = classify_raster(
        after_path, predictor, tile_size=tile_size, stride=stride)
    comparison = {
        **change_delta(before_summary, after_summary),
        "before_label": before_label.strip()[:120] or "Before",
        "after_label": after_label.strip()[:120] or "After",
        "crs": grid["crs"],
    }
    before_tiles = {
        (int(row["col"]), int(row["row"])): row
        for row in before_summary["tile_rows"]
    }
    after_positions = {
        (int(row["col"]), int(row["row"]))
        for row in after_summary["tile_rows"]
    }
    if before_tiles.keys() != after_positions:
        raise HTTPException(
            422, "The two rasters did not produce the same tile grid.")
    transitions: dict[tuple[str, str], int] = {}
    tile_rows = []
    for row in after_summary["tile_rows"]:
        before_class = before_tiles[(int(row["col"]), int(row["row"]))][
            "predicted_class"]
        class_changed = before_class != row["predicted_class"]
        tile_rows.append({
            **row, "before_class": before_class, "class_changed": class_changed,
        })
        if class_changed:
            key = (before_class, row["predicted_class"])
            transitions[key] = transitions.get(key, 0) + 1
    tile_transitions = [
        {"before_class": before_class, "after_class": after_class, "tiles": count}
        for (before_class, after_class), count in sorted(
            transitions.items(), key=lambda item: (-item[1], item[0]))
    ]
    comparison["tile_changes"] = sum(transitions.values())
    comparison["tile_transitions"] = tile_transitions

    review_summary = {**after_summary, "tile_rows": tile_rows,
                      "comparison": comparison, "run": run_name,
                      "model_name": predictor.record["model_name"]}
    session_id = _db().save_session(review_summary)
    _cache.pop("active_area", None)
    _cache["active_session"] = review_summary
    _cache["active_change"] = comparison
    return {
        "session_id": session_id,
        "run": run_name,
        "grid": grid,
        "before": {
            "label": comparison["before_label"],
            "tiles": before_summary["tiles"],
            "per_class": before_summary["per_class"],
        },
        "after": {
            "label": comparison["after_label"],
            "tiles": after_summary["tiles"],
            "per_class": after_summary["per_class"],
            "class_names": after_summary["class_names"],
            "tile_size": after_summary["tile_size"],
            "stride": after_summary["stride"],
            "crs": after_summary["crs"],
        },
        "comparison": comparison,
        "tile_rows": tile_rows,
    }


# ------------------------------------------------------ streaming chat
_AGENT_MAX_IMAGE_PX = 768


def _active_session_summary() -> dict[str, Any]:
    """The analysis the agent answers about.

    The latest Studio classification, evaluation or area of interest comes
    first; then the last workbench session; then an empty placeholder.
    """
    active = _cache.get("active_session")
    if active:
        return active
    last = _last_session_summary()
    if last:
        return last
    try:
        run_name = _resolve_run("auto")
    except HTTPException:
        run_name = "unknown"
    return _demo_summary(run_name)


def _toolkit(runner: Any, summary: dict[str, Any] | None = None,
             run_name: str | None = None) -> AnalysisToolkit:
    """Agent tools bound to the analysis Studio is currently looking at."""
    image_classifier_fn = None
    if run_name:
        def classify_chat_image(path: str) -> dict[str, Any]:
            predictor = _predictor(run_name)
            report = _predict_batch(predictor, [path])[0]
            return {
                "checkpoint": report.get("run", run_name),
                "model": report.get("model_name"),
                "predicted_class": report.get("predicted_class"),
                "confidence_score": round(float(report.get("confidence", 0)), 4),
                "confidence_calibrated": predictor.temperature is not None,
                "low_confidence_flag": bool(report.get("low_confidence")),
                "review_threshold": predictor.low_confidence,
                "top_alternatives": [
                    {"class": name, "score": round(float(score), 4)}
                    for name, score in (report.get("top_k") or [])[1:3]
                ],
                "scope": "one scene label for the whole image or tile",
            }

        image_classifier_fn = classify_chat_image
    return AnalysisToolkit(
        summary if summary is not None else _active_session_summary(),
        change=(summary.get("comparison") if summary is not None
                else _cache.get("active_change")),
        runs_dir="runs",
        project_path=str(ROOT / "runs" / "workbench" / "workbench.satproj"),
        vision_fn=_vision_fn(runner) if runner.model_type == "vlm" else None,
        image_classifier_fn=image_classifier_fn,
        area=_cache.get("active_area") if summary is None else None,
        geodata=_cache.get("active_geodata"),
        context_image=_cache.get("area_preview") if summary is None else None,
        change_image=_cache.get("change_composite") if summary is None else None,
    )


def _resolve_image_ref(ref: str) -> Path:
    """Server-side copy of an image Studio already holds (no re-upload).

    ``upload:<file>`` names a file under ``runs/studio/uploads`` and
    ``dataset:<split>:<file>`` an image of a labeled dataset split.
    """
    kind, _, rest = ref.partition(":")
    if kind == "upload":
        path = WORK_DIR / "uploads" / Path(rest).name
    elif kind == "dataset":
        split, _, name = rest.partition(":")
        if split not in _SPLITS:
            raise HTTPException(400, "unknown dataset split in image reference")
        path = _DATASET_ROOT / split / "images" / Path(name).name
    else:
        raise HTTPException(
            400, "image_ref must be 'upload:<file>' or 'dataset:<split>:<file>'")
    if not path.is_file():
        raise HTTPException(404, "referenced image not found")
    return path


def _prepare_image_for_agent(path: Path) -> Path:
    """Bound what the vision model has to process (first-token latency).

    The image processor accepts very large images, which cost thousands of
    visual tokens; anything above 1024 px (or in another format) is
    reduced to a JPEG copy first.
    """
    from PIL import Image

    try:
        with Image.open(path) as source:
            if getattr(source, "n_frames", 1) != 1:
                source.seek(0)
            image = source.convert("RGB")
    except Exception:
        return path  # not something PIL reads; let the vision model decide
    if (max(image.size) <= _AGENT_MAX_IMAGE_PX
            and path.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        return path
    image.thumbnail((_AGENT_MAX_IMAGE_PX, _AGENT_MAX_IMAGE_PX))
    target = path.with_name(f"{path.stem}_agent.jpg")
    image.save(target, "JPEG", quality=90)
    return target


def _chat_image(image: UploadFile | None, image_ref: str) -> tuple[Path | None, str]:
    """Prepare an attached image and return its reusable Studio reference."""
    if image is not None:
        path = _save_upload(image)
        return _prepare_image_for_agent(path), f"upload:{path.name}"
    if image_ref:
        return _prepare_image_for_agent(_resolve_image_ref(image_ref)), image_ref
    return None, ""


def _chat_image_path(image: UploadFile | None, image_ref: str) -> Path | None:
    """The image attached to a chat message, if any."""
    return _chat_image(image, image_ref)[0]


def _chat_history(raw: str) -> list[dict[str, str]]:
    """Earlier turns sent by the browser, reduced to role and text."""
    try:
        turns = json.loads(raw)
    except json.JSONDecodeError as error:
        raise HTTPException(400, f"history must be a JSON list: {error}") from error
    if not isinstance(turns, list):
        raise HTTPException(400, "history must be a JSON list")
    return [{"role": str(turn["role"]), "content": str(turn["content"])[:2400]}
            for turn in turns[-8:]
            if isinstance(turn, dict) and turn.get("role") in ("user", "assistant")
            and turn.get("content")]


@app.post("/api/chat/stream")
def api_chat_stream(
    message: str = Form(...),
    history: str = Form("[]"),
    run: str = Form("auto"),
    image: UploadFile | None = File(None),
    image_ref: str = Form(""),
    session_id: int | None = Form(None),
    agent: str = Form("auto"),
) -> StreamingResponse:
    """Real-time agent chat: the answer streams as the model generates it.

    Server-Sent Events (``data:`` JSON lines): ``agent`` naming the agent
    that answers (``agent`` form field: ``auto`` or an id from
    ``/api/agents``), ``image`` with a reusable
    image reference when attached, ``trace`` once the lookup tools have run,
    ``token`` per generated chunk, then ``done`` with the
    complete answer — or ``error``. An attached image is looked at in the
    same generation as the answer (one pass, not two). Aborting the request
    stops the generation.
    """
    turns = _chat_history(history)
    try:
        run_name = _resolve_run(run)
    except HTTPException as error:
        if error.status_code != 409:
            raise
        run_name = None
    def sse() -> Iterator[str]:
        started = time.perf_counter()
        cancel = threading.Event()
        events = None
        try:
            yield f"data: {json.dumps({'type': 'status', 'phase': 'starting'})}\n\n"
            runner = _local_runner_or_503()
            if (image is not None or image_ref) and runner.model_type != "vlm":
                raise HTTPException(400, "Image analysis requires a multimodal VLM model")
            active = None
            if session_id is not None:
                try:
                    active = _db().session_summary(session_id)["summary"]
                except ValueError as error:
                    raise HTTPException(404, str(error)) from error
            image_path, resolved_ref = _chat_image(image, image_ref)
            if resolved_ref:
                yield f"data: {json.dumps({'type': 'image', 'image_ref': resolved_ref}, ensure_ascii=False)}\n\n"

            def stream_fn(
                messages: list[dict[str, str]],
                max_tokens: int | None = None,
                images: list[str] | None = None,
            ) -> Iterator[str]:
                return _agent_worker.stream(lambda: runner.stream_chat(
                    messages, images=images, max_tokens=max_tokens, cancel=cancel))

            session = ChatSession(
                _local_chat_fn(), _toolkit(runner, active, run_name), stream_fn=stream_fn,
                is_vlm=runner.model_type == "vlm",
            )
            session.messages.extend(turns)
            events = session.send_stream(
                message, images=[str(image_path)] if image_path else None,
                agent=agent)
            for event in events:
                if event["type"] == "done":
                    active = active if active is not None else _active_session_summary()
                    event = {**event,
                             "elapsed_s": round(time.perf_counter() - started, 2),
                             "context": {"tiles": active.get("tiles"),
                                         "source": active.get("raster")}}
                yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
        except HTTPException as error:
            yield f"data: {json.dumps({'type': 'error', 'error': error.detail})}\n\n"
        except Exception as error:
            yield f"data: {json.dumps({'type': 'error', 'error': f'{type(error).__name__}: {error}'})}\n\n"
        finally:
            cancel.set()  # a disconnected client stops the generation
            if events is not None:
                events.close()

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers=_STREAM_HEADERS)


@app.get("/api/dataset_image")
def api_dataset_image(split: str, name: str) -> FileResponse:
    """An image of a labeled dataset split (thumbnails for evaluations)."""
    return FileResponse(_resolve_image_ref(f"dataset:{split}:{name}"))


@app.get("/api/artifact")
def api_artifact(path: str) -> FileResponse:
    """A file Studio produced: previews, GeoTIFF layers, CSV exports."""
    target = (WORK_DIR / path).resolve()
    if not target.is_file() or WORK_DIR.resolve() not in target.parents:
        raise HTTPException(404, "artifact not found")
    return FileResponse(target, filename=target.name)


@app.get("/api/agent/context")
def api_agent_context() -> dict[str, Any]:
    """What the agent currently answers about (rows limited for display)."""
    active = _cache.get("active_session") or _last_session_summary()
    if not active:
        return {"tiles": 0, "run": None, "source": None, "labeled": False,
                "per_class": {}, "rows": []}
    rows = active.get("tile_rows", [])
    return {
        "tiles": active.get("tiles", len(rows)),
        "run": active.get("run"),
        "model_name": active.get("model_name"),
        "source": active.get("raster"),
        "location": active.get("location"),
        "crs": active.get("crs"),
        "bounds": active.get("bounds"),
        "width": active.get("width"),
        "height": active.get("height"),
        "tile_size": active.get("tile_size"),
        "stride": active.get("stride"),
        "labeled": any(row.get("true_class") for row in rows),
        "per_class": active.get("per_class", {}),
        "change": _cache.get("active_change"),
        "rows": [{**row, "label": AnalysisToolkit._row_label(row)}
                 for row in rows[:300]],
    }


def _clear_agent_context_state() -> None:
    _cache.pop("active_session", None)
    _cache.pop("batches", None)
    _cache.pop("active_change", None)


def _clear_studio_analysis_state() -> None:
    _clear_agent_context_state()
    for key in ("active_area", "area_preview", "change_composite", "active_geodata"):
        _cache.pop(key, None)


@app.delete("/api/agent/context")
def api_clear_agent_context() -> dict[str, Any]:
    """Forget the current analysis (the agent's context) — 'New analysis'."""
    _clear_agent_context_state()
    return {"ok": True}


@app.delete("/api/cache")
def api_clear_cache() -> dict[str, Any]:
    """Clear active analysis state, generated Studio scratch, and uploads."""
    cleanup = clear_studio_cache(WORK_DIR)
    _clear_studio_analysis_state()
    return {"ok": True, **cleanup, "storage": studio_usage(WORK_DIR)}


@app.get("/api/storage")
def api_studio_storage() -> dict[str, Any]:
    """Report Studio scratch usage and its automatic retention policy."""
    return {
        **studio_usage(WORK_DIR),
        "retention": {
            "aoi_runs": STUDIO_KEEP_AOI_RUNS,
            "exports_per_type": STUDIO_KEEP_EXPORTS,
            "max_age_days": STUDIO_MAX_AGE_DAYS,
        },
    }


# --------------------------------------------------------------- detection
@app.post("/api/detect")
def api_detect(
    image: UploadFile = File(...),
    kind: str = Form("scene"),
    confidence: float = Form(0.25),
) -> dict[str, Any]:
    if not 0 <= confidence <= 1:
        raise HTTPException(422, "confidence must be between 0 and 1.")
    try:
        detector = _detector(kind)
    except FileNotFoundError as error:
        raise HTTPException(409, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    path = _save_upload(image)
    started = time.time()
    with _detector_lock:
        result = detector.detect(path, confidence=confidence)
    image_url = f"/api/upload_file?name={path.name}"
    if path.suffix.lower() in {".tif", ".tiff"}:
        from PIL import Image

        preview_path = path.with_name(f"{path.stem}_preview.png")
        try:
            with Image.open(path) as source:
                source.thumbnail((2048, 2048))
                source.convert("RGB").save(preview_path, format="PNG")
        except OSError as error:
            raise HTTPException(
                422, f"Could not create an image preview: {error}") from error
        image_url = f"/api/upload_file?name={preview_path.name}"
    result["kind"] = kind
    result["elapsed_s"] = round(time.time() - started, 2)
    result["image_url"] = image_url
    result["image_ref"] = f"upload:{path.name}"
    result["image_ref"] = f"upload:{path.name}"
    return result


@app.get("/api/upload_file")
def api_upload_file(name: str) -> FileResponse:
    safe = Path(name).name
    path = WORK_DIR / "uploads" / safe
    if not path.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(path)


@app.get("/api/download_output")
def api_download_output(name: str) -> FileResponse:
    safe = Path(name).name
    path = WORK_DIR / safe
    if not path.is_file():
        raise HTTPException(404, "output file not found")
    return FileResponse(path, filename=safe, media_type="text/csv")


# -------------------------------------------------- blocking agent routes
@app.post("/api/chat")
def api_chat(
    message: str = Form(...),
    history: str = Form("[]"),
    run: str = Form("auto"),
    max_steps: int = Form(4),
    image: UploadFile | None = File(None),
    image_ref: str = Form(""),
    agent: str = Form("auto"),
) -> dict[str, Any]:
    """Agent chat in one response (the UI uses the streaming route)."""
    try:
        run_name = _resolve_run(run)
    except HTTPException as error:
        if error.status_code != 409:
            raise
        run_name = None
    runner = _local_runner_or_503()
    session = ChatSession(_local_chat_fn(), _toolkit(runner, run_name=run_name),
                          is_vlm=runner.model_type == "vlm")
    session.messages.extend(_chat_history(history))
    image_path = _chat_image_path(image, image_ref)
    outcome = session.send(message, max_steps=max_steps,
                           images=[str(image_path)] if image_path else None,
                           agent=agent)
    return {"answer": outcome["answer"], "trace": outcome["trace"],
            "agent": outcome["agent"],
            "multimodal": runner.model_type == "vlm"}


@app.get("/api/agents")
def api_agents() -> dict[str, Any]:
    """The agent roles the local model can take, for the chat UI."""
    from satscene.agents import agent_directory

    return {"auto": True, "agents": agent_directory()}


@app.post("/api/vqa")
def api_vqa(
    image: UploadFile = File(...),
    question: str = Form("Describe this satellite image: land cover, visible "
                         "structures, colors, textures, and anything notable."),
) -> dict[str, Any]:
    """Visual Q&A with the multimodal local model (imagery stays on-device)."""
    runner = _local_runner_or_503()
    if runner.model_type != "vlm":
        raise HTTPException(409, "the configured agent model is not multimodal")
    path = _prepare_image_for_agent(_save_upload(image))
    started = time.time()
    answer = _agent_worker.run(
        lambda: runner.ask_about_image(question, str(path), max_tokens=400))
    return {"answer": answer, "image": path.name,
            "elapsed_s": round(time.time() - started, 2)}


@app.post("/api/agent_report")
def api_agent_report(run: str = Form("auto")) -> dict[str, Any]:
    """Full narrative report on the current analysis (tools first, then prose)."""
    from satscene.agentic import deep_report, run_agent as agent_loop

    runner = _local_runner_or_503()
    _resolve_run(run)
    toolkit = _toolkit(runner)
    if runner.model_type == "vlm":
        return _agent_worker.run(lambda: deep_report(runner, toolkit))
    return _agent_worker.run(lambda: agent_loop(runner, toolkit, max_steps=5))


def _vision_fn(runner):
    """Vision Q&A that always executes on the MLX worker thread."""
    def _ask(question: str, image_path: str) -> str:
        return _agent_worker.run(
            lambda: runner.ask_about_image(question, image_path))
    return _ask


def _local_runner():
    key = "local_runner"
    if key not in _cache:
        from satscene.agentic import LocalModelRunner, load_local_config

        _cache[key] = _agent_worker.run(
            lambda: LocalModelRunner(load_local_config()))
    return _cache[key]


def _local_runner_or_503():
    try:
        return _local_runner()
    except RuntimeError as error:
        detail = f"Local Qwen agent unavailable: {error}"
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            detail += (
                " The configured MLX model requires native macOS on Apple "
                "Silicon; run SatScene natively instead of in Docker."
            )
        raise HTTPException(status_code=503, detail=detail) from error


def _local_chat_fn():
    runner = _local_runner()

    def chat_fn(messages: list[dict[str, str]], max_tokens: int | None = None,
                images: list[str] | None = None) -> str:
        # MLX generation must run on the owning thread.
        return _agent_worker.run(
            lambda: runner.chat(messages, images=images, max_tokens=max_tokens))

    chat_fn.is_vlm = runner.model_type == "vlm"
    return chat_fn


def _last_session_summary() -> dict[str, Any] | None:
    from satscene.housekeeping import load_last_session

    snapshot = load_last_session()
    return (snapshot or {}).get("summary")


def _demo_summary(run_name: str) -> dict[str, Any]:
    return {
        "run": run_name,
        "model_name": "unknown",
        "raster": "no session yet",
        "tiles": 0,
        "per_class": {},
        "tile_rows": [],
    }


def _agent_report(summary: dict[str, Any]) -> dict[str, Any]:
    from satscene.agentic import AnalysisToolkit, deep_report, run_agent as agent_loop

    toolkit = AnalysisToolkit(summary, runs_dir="runs",
                              vision_fn=_vision_fn(_local_runner())
                              if _local_runner().model_type == "vlm" else None)
    runner = _local_runner()
    if runner.model_type == "vlm":
        return _agent_worker.run(lambda: deep_report(runner, toolkit))
    return _agent_worker.run(
        lambda: agent_loop(runner, toolkit, max_steps=4))


def _resolve_run(reference: str) -> str:
    if reference != "auto":
        return reference
    try:
        record, _reason = auto_select_run("runs")
        return record["name"]
    except FileNotFoundError as error:
        raise HTTPException(409, str(error)) from error


# -------------------------------------------------------- imagery catalog
_EARTH_SEARCH_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
_CATALOG_COLLECTION_LABELS = {
    "sentinel-2-c1-l2a": "Sentinel-2 Collection 1 Level-2A",
    "landsat-c2-l2": "Landsat Collection 2 Level-2",
}


def _catalog_asset_href(assets: Any, *keys: str) -> str | None:
    if not isinstance(assets, dict):
        return None
    for key in keys:
        asset = assets.get(key)
        href = asset.get("href") if isinstance(asset, dict) else None
        parsed = urllib.parse.urlsplit(href or "")
        if parsed.scheme == "https" and parsed.hostname:
            return href
    return None


@app.post("/api/catalog/search")
def api_satellite_catalog_search(payload: SatelliteCatalogSearch) -> dict[str, Any]:
    bbox = payload.bbox
    if (not all(np.isfinite(value) for value in bbox)
            or not -180 <= bbox[0] < bbox[2] <= 180
            or not -90 <= bbox[1] < bbox[3] <= 90):
        raise HTTPException(422, "Map extent must be [west, south, east, north] within the world bounds.")
    try:
        start = date.fromisoformat(payload.start_date)
        end = date.fromisoformat(payload.end_date)
    except ValueError as error:
        raise HTTPException(422, "Start and end dates must use YYYY-MM-DD.") from error
    if start.isoformat() != payload.start_date or end.isoformat() != payload.end_date:
        raise HTTPException(422, "Start and end dates must use YYYY-MM-DD.")
    if end < start:
        raise HTTPException(422, "End date must be on or after the start date.")

    request_body = {
        "collections": [payload.collection],
        "bbox": bbox,
        "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
        "limit": payload.limit,
        "query": {"eo:cloud_cover": {"lte": payload.max_cloud}},
    }
    try:
        response = requests.post(
            _EARTH_SEARCH_SEARCH_URL, json=request_body, timeout=(5, 25))
        response.raise_for_status()
        result = response.json()
    except requests.Timeout as error:
        raise HTTPException(504, "Earth Search did not respond in time.") from error
    except requests.RequestException as error:
        raise HTTPException(502, f"Earth Search request failed: {error}") from error
    except ValueError as error:
        raise HTTPException(502, "Earth Search returned invalid JSON.") from error

    features = result.get("features") if isinstance(result, dict) else None
    if not isinstance(features, list):
        raise HTTPException(502, "Earth Search returned an invalid item list.")
    items = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        properties = feature.get("properties") or {}
        bbox = feature.get("bbox")
        if (not isinstance(properties, dict) or not isinstance(bbox, list) or len(bbox) != 4
                or not all(isinstance(value, (int, float)) and np.isfinite(value) for value in bbox)
                or not -180 <= bbox[0] < bbox[2] <= 180
                or not -90 <= bbox[1] < bbox[3] <= 90):
            continue
        cloud_cover = properties.get("eo:cloud_cover")
        if (isinstance(cloud_cover, bool)
                or not isinstance(cloud_cover, (int, float))
                or not np.isfinite(cloud_cover)):
            cloud_cover = None
        if cloud_cover is not None and cloud_cover > payload.max_cloud:
            continue
        assets = feature.get("assets")
        item_id = str(feature.get("id", ""))
        if not item_id:
            continue
        instruments = properties.get("instruments", [])
        if not isinstance(instruments, list):
            instruments = [str(instruments)] if instruments else []
        items.append({
            "id": item_id,
            "collection": payload.collection,
            "collection_label": _CATALOG_COLLECTION_LABELS[payload.collection],
            "datetime": properties.get("datetime") if isinstance(properties.get("datetime"), str) else None,
            "platform": str(properties.get("platform") or "Unknown"),
            "instruments": instruments,
            "cloud_cover": cloud_cover,
            "gsd": properties.get("gsd"),
            "bbox": bbox,
            "thumbnail_url": _catalog_asset_href(
                assets, "thumbnail", "reduced_resolution_browse"),
            "visual_url": _catalog_asset_href(assets, "visual"),
        })
    items.sort(key=lambda item: item["datetime"] or "", reverse=True)
    context = result.get("context")
    matched = result.get("numberMatched")
    if matched is None and isinstance(context, dict):
        matched = context.get("matched")
    return {
        "provider": "Earth Search by Element 84",
        "collection": payload.collection,
        "matched": matched,
        "returned": len(items),
        "items": items[:payload.limit],
    }


# ---------------------------------------------------------------- frontend
# --------------------------------------------------------------- projects
def _find_project_layer(project_id: str, layer_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    project = _project_store().get_project(project_id)
    if project is None:
        raise HTTPException(404, "Project not found.")
    layer = next((item for item in project["layers"] if item["id"] == layer_id), None)
    if layer is None:
        raise HTTPException(404, "Project layer not found.")
    return project, layer


@app.get("/api/projects")
def api_projects() -> dict[str, Any]:
    return {"projects": _project_store().list_projects()}


@app.post("/api/projects")
def api_create_project(payload: StudioProjectCreate) -> dict[str, Any]:
    name = payload.name.strip()
    description = payload.description.strip()
    if not name or len(name) > 100:
        raise HTTPException(422, "Project name must be between 1 and 100 characters.")
    if len(description) > 1000:
        raise HTTPException(422, "Project description must be 1000 characters or fewer.")
    return _public_project(_project_store().create_project(name, description))


@app.get("/api/projects/{project_id}")
def api_project(project_id: str) -> dict[str, Any]:
    project = _project_store().get_project(project_id)
    if project is None:
        raise HTTPException(404, "Project not found.")
    return _public_project(project)


@app.put("/api/projects/{project_id}")
def api_update_project(project_id: str, payload: StudioProjectUpdate) -> dict[str, Any]:
    name = payload.name.strip()
    description = payload.description.strip()
    if not name or len(name) > 100:
        raise HTTPException(422, "Project name must be between 1 and 100 characters.")
    if len(description) > 1000:
        raise HTTPException(422, "Project description must be 1000 characters or fewer.")
    map_state = payload.map_state
    center = map_state.get("center")
    if center is not None and (
            not isinstance(center, list) or len(center) != 2
            or not all(isinstance(value, (int, float)) and np.isfinite(value)
                       for value in center)
            or not -90 <= center[0] <= 90 or not -180 <= center[1] <= 180):
        raise HTTPException(422, "Map center must be a valid [latitude, longitude] pair.")
    zoom = map_state.get("zoom")
    if zoom is not None and (not isinstance(zoom, (int, float)) or not 1 <= zoom <= 19):
        raise HTTPException(422, "Map zoom must be between 1 and 19.")
    basemap = map_state.get("basemap", "imagery")
    if basemap not in {"imagery", "streets"}:
        raise HTTPException(422, "Basemap must be 'imagery' or 'streets'.")
    project = _project_store().update_project(
        project_id, name=name, description=description, map_state=map_state)
    if project is None:
        raise HTTPException(404, "Project not found.")
    return _public_project(project)


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str) -> dict[str, Any]:
    project = _project_store().delete_project(project_id)
    if project is None:
        raise HTTPException(404, "Project not found.")
    asset_dir = (PROJECTS_DIR / project["id"]).resolve()
    if PROJECTS_DIR.resolve() not in asset_dir.parents:
        raise HTTPException(500, "Refusing to remove files outside the project store.")
    if asset_dir.is_dir():
        shutil.rmtree(asset_dir)
    return {"deleted": project_id}


@app.post("/api/projects/{project_id}/layers")
def api_add_project_layer(
    project_id: str, files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    from satscene.geodata import GeoDataError, inspect_files

    project = _project_store().get_project(project_id)
    if project is None:
        raise HTTPException(404, "Project not found.")
    if not files:
        raise HTTPException(400, "Choose at least one layer file.")
    if len(files) > 12:
        raise HTTPException(413, "A project layer upload can contain at most 12 files.")
    layer_id = uuid.uuid4().hex
    layer_dir = (PROJECTS_DIR / project["id"] / layer_id).resolve()
    if PROJECTS_DIR.resolve() not in layer_dir.parents:
        raise HTTPException(500, "Invalid project layer storage path.")
    layer_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for upload in files[:12]:
        name = Path(upload.filename or "upload").name
        if not name or name.startswith("._"):
            continue
        target = layer_dir / name
        if target.exists():
            target = layer_dir / f"{uuid.uuid4().hex}_{name}"
        with target.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        paths.append(target)
    if not paths:
        shutil.rmtree(layer_dir)
        raise HTTPException(400, "No usable layer files were uploaded.")
    try:
        state = inspect_files(paths)
    except GeoDataError as error:
        shutil.rmtree(layer_dir)
        raise HTTPException(422, str(error)) from error
    stored_files = [str(path.relative_to(PROJECTS_DIR.resolve())) for path in paths]
    layer = _project_store().add_layer(
        project_id, name=state["summary"]["name"], kind=state["kind"],
        files=stored_files, summary=state["summary"], layer_id=layer_id)
    if layer is None:
        shutil.rmtree(layer_dir)
        raise HTTPException(404, "Project not found.")
    return {key: value for key, value in layer.items() if key != "files"}


@app.put("/api/projects/{project_id}/layers/{layer_id}")
def api_update_project_layer(
    project_id: str, layer_id: str, payload: StudioProjectLayerUpdate,
) -> dict[str, Any]:
    if not 0 <= payload.opacity <= 1 or payload.position < 0:
        raise HTTPException(422, "Layer opacity must be 0–1 and position non-negative.")
    layer = _project_store().update_layer(
        project_id, layer_id, visible=payload.visible,
        opacity=payload.opacity, position=payload.position)
    if layer is None:
        raise HTTPException(404, "Project layer not found.")
    return {key: value for key, value in layer.items() if key != "files"}


@app.delete("/api/projects/{project_id}/layers/{layer_id}")
def api_delete_project_layer(project_id: str, layer_id: str) -> dict[str, Any]:
    _find_project_layer(project_id, layer_id)
    layer = _project_store().remove_layer(project_id, layer_id)
    if layer is None:
        raise HTTPException(404, "Project layer not found.")
    layer_dir = (PROJECTS_DIR / project_id / layer_id).resolve()
    project_dir = (PROJECTS_DIR / project_id).resolve()
    if project_dir not in layer_dir.parents:
        raise HTTPException(500, "Refusing to remove files outside the project layer.")
    if layer_dir.is_dir():
        shutil.rmtree(layer_dir)
    return {"deleted": layer_id}


@app.get("/api/projects/{project_id}/layers/{layer_id}/data")
def api_project_layer_data(project_id: str, layer_id: str) -> dict[str, Any]:
    from satscene.geodata import (
        GeoDataError, inspect_files, overlay_geojson, raster_quicklook,
    )

    _project, layer = _find_project_layer(project_id, layer_id)
    paths = _project_layer_paths(project_id, layer)
    try:
        state = inspect_files(paths)
    except GeoDataError as error:
        raise HTTPException(422, str(error)) from error
    response: dict[str, Any] = {
        "kind": state["kind"], "summary": state["summary"],
    }
    if state["kind"] == "vector":
        response["geojson"] = overlay_geojson(state["dataset"])
    else:
        preview = (PROJECTS_DIR / project_id / layer_id / "quicklook.png").resolve()
        try:
            quicklook = raster_quicklook(state["path"], preview)
        except GeoDataError as error:
            response["overlay_error"] = str(error)
        else:
            response["overlay"] = {
                "url": f"/api/projects/{project_id}/layers/{layer_id}/preview",
                "bounds": quicklook["bounds_wgs84"],
            }
    return response


@app.get("/api/projects/{project_id}/layers/{layer_id}/preview")
def api_project_layer_preview(project_id: str, layer_id: str) -> FileResponse:
    _project, layer = _find_project_layer(project_id, layer_id)
    if layer["kind"] != "raster":
        raise HTTPException(422, "Only raster layers have image previews.")
    preview = (PROJECTS_DIR / project_id / layer_id / "quicklook.png").resolve()
    if (PROJECTS_DIR.resolve() not in preview.parents or not preview.is_file()):
        raise HTTPException(404, "Raster preview is not available; reload the project layer.")
    return FileResponse(preview, media_type="image/png")


# ------------------------------------------------------ map areas & geodata
AREA_MAX_KM2 = 2500.0
_OBJECT_FETCH_MAX_TILES = 256


def _object_counter():
    if "object_counter" not in _cache:
        from satscene.areaintel import ObjectCounter

        _cache["object_counter"] = ObjectCounter()
    return _cache["object_counter"]


def _check_bbox(west: float, south: float, east: float, north: float) -> dict[str, Any]:
    from satscene.geodata import bbox_measures

    if not (-180 <= west < east <= 180 and -85 <= south < north <= 85):
        raise HTTPException(422, "Draw a valid area: west < east, south < north, "
                                 "within ±180° longitude and ±85° latitude.")
    measures = bbox_measures(west, south, east, north)
    if measures["area_km2"] > AREA_MAX_KM2:
        raise HTTPException(422, f"The selected area is {measures['area_km2']:,.0f} km²; "
                                 f"draw an area under {AREA_MAX_KM2:,.0f} km².")
    if measures["area_km2"] < 0.005:
        raise HTTPException(422, "The selected area is too small; draw at least ~70 × 70 m.")
    return measures


def _imagery_for(release: str) -> dict[str, Any]:
    """Tile template and labels for 'latest' or a Wayback release id."""
    if not release or release == "latest":
        return {"tile_url": None, "source": "esri_world_imagery", "release": None,
                "label": "Esri World Imagery (current)"}
    from satscene.areaintel import wayback_release

    try:
        item = wayback_release(release)
    except KeyError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        raise HTTPException(502, "The Esri Wayback catalogue is unreachable.") from error
    return {"tile_url": item["tile_url"], "source": f"esri_wayback_{item['id']}",
            "release": item, "label": item["label"], "date": item["date"]}


def _fetch_area(bbox: tuple[float, float, float, float], imagery: dict[str, Any],
                destination: Path, zoom: int | None = None, max_tiles: int = 64,
                max_side: int = 2048) -> dict[str, Any]:
    from satscene.geo import GeoEngineError, fetch_aoi_raster, zoom_for_bbox

    zoom = zoom or min(18, zoom_for_bbox(*bbox, max_tiles))
    try:
        return fetch_aoi_raster(
            *bbox, destination, zoom=zoom, max_tiles=max_tiles, clip=True,
            max_side=max_side, tile_url=imagery["tile_url"],
            attribution=("Imagery © Esri World Imagery Wayback" if imagery["tile_url"] else None),
            timeout=12)
    except GeoEngineError as error:
        raise HTTPException(502, str(error)) from error


def _count_objects(bbox, imagery, base_raster: Path, measures: dict[str, Any],
                   work: Path, label: str = "objects",
                   base_fetch: dict[str, Any] | None = None) -> dict[str, Any]:
    """Object detection at the sharpest zoom the tile budget allows.

    Vehicles need sub-metre imagery, so unless the classification mosaic is
    already that sharp, the area is re-fetched at up to zoom 19 within
    ``_OBJECT_FETCH_MAX_TILES`` tiles.
    """
    from satscene.areaintel import OBJECT_MAX_GSD_M
    from satscene.geo import _tile_xy_from_bbox

    try:
        counter = _object_counter()
    except (FileNotFoundError, ImportError, RuntimeError) as error:
        return {"error": str(error), "count": 0, "class_counts": {}}
    raster, native = base_raster, (base_fetch or {}).get("native_gsd_m")
    base_zoom = (base_fetch or {}).get("zoom", 0)
    zoom = 19
    while zoom > base_zoom:
        xs, ys = _tile_xy_from_bbox(*bbox, zoom)
        if (xs.stop - xs.start + 1) * (ys.stop - ys.start + 1) <= _OBJECT_FETCH_MAX_TILES:
            break
        zoom -= 1
    if zoom > base_zoom:
        detail = _fetch_area(bbox, imagery, work / f"{label}_detail.tif", zoom=zoom,
                             max_tiles=_OBJECT_FETCH_MAX_TILES, max_side=8192)
        if detail.get("tiles_failed", 0) <= detail.get("tiles_fetched", 0):
            raster, native = Path(detail["path"]), detail.get("native_gsd_m")
    result = counter.detect_raster(raster, area_km2=measures["area_km2"])
    if native:
        result["gsd_m"] = native
        result["reliable_resolution"] = native <= OBJECT_MAX_GSD_M
        result["resolution_note"] = None if result["reliable_resolution"] else (
            f"Imagery is {native:.1f} m/pixel; vehicles and small objects need "
            f"≤{OBJECT_MAX_GSD_M} m. Draw a smaller area so it is fetched at a higher zoom.")
    result["zoom_source"] = raster.name
    return result


def _area_preview(raster_path: Path, destination: Path, max_side: int = 768) -> Path:
    import rasterio
    from PIL import Image

    with rasterio.open(raster_path) as source:
        rgb = np.transpose(source.read([1, 2, 3]), (1, 2, 0))
    image = Image.fromarray(rgb.astype("uint8"))
    image.thumbnail((max_side, max_side))
    image.save(destination, "JPEG", quality=88)
    return destination


def _area_png(raster_path: Path, destination: Path) -> Path:
    import rasterio
    from PIL import Image

    with rasterio.open(raster_path) as source:
        rgb = np.transpose(source.read([1, 2, 3]), (1, 2, 0)).astype("uint8")
    Image.fromarray(rgb).save(destination, "PNG", optimize=False)
    return destination


@app.get("/api/wayback/releases")
def api_wayback_releases() -> dict[str, Any]:
    from satscene.areaintel import wayback_releases

    try:
        releases = wayback_releases()
    except Exception as error:
        raise HTTPException(502, "The Esri Wayback catalogue is unreachable; check the "
                                 "internet connection.") from error
    return {"releases": [{k: r[k] for k in ("id", "date", "label", "tile_url")}
                         for r in releases],
            "attribution": "Esri World Imagery Wayback"}


@app.post("/api/area/analyze")
def api_area_analyze(
    west: float = Form(...), south: float = Form(...),
    east: float = Form(...), north: float = Form(...),
    run: str = Form("auto"), tile_size: int = Form(224), stride: int = Form(224),
    release: str = Form("latest"), count_objects: bool = Form(False),
    location: str | None = Form(None), analysis_profile: str = Form("general"),
) -> dict[str, Any]:
    """Classify, describe, geocode, count objects and flag a drawn map area."""
    from satscene import areaintel
    from satscene.usecases import USE_CASES, build_insight

    if not 32 <= tile_size <= 512 or not 1 <= stride <= tile_size:
        raise HTTPException(422, "Tile size must be 32–512 and stride no larger than it.")
    if analysis_profile != "general" and analysis_profile not in USE_CASES:
        raise HTTPException(422, f"Unknown analysis profile: {analysis_profile}")
    bbox = (float(west), float(south), float(east), float(north))
    measures = _check_bbox(*bbox)
    imagery = _imagery_for(release)
    run_name = _resolve_run(run)
    predictor = _predictor(run_name)
    aoi_id = f"area_{uuid.uuid4().hex}"
    work = WORK_DIR / "aoi" / aoi_id
    provenance = _fetch_area(bbox, imagery, work / "source.tif")
    center_lon, center_lat = measures["centroid"]
    place = areaintel.reverse_geocode(center_lat, center_lon)
    location_name = (location or "").strip() or (place or {}).get("name") \
        or f"{center_lat:.5f}, {center_lon:.5f}"
    provenance["location"] = location_name
    result = _classify_aoi(Path(provenance["path"]), run_name, predictor, aoi_id,
                           tile_size, stride, location_name, provenance, persist_session=False)
    summary = _cache["active_session"]
    capture = None
    if imagery.get("release"):
        capture = areaintel.capture_metadata(imagery["release"], center_lon, center_lat,
                                             provenance["zoom"])
    objects = (_count_objects(bbox, imagery, Path(provenance["path"]), measures, work,
                              base_fetch=provenance)
               if count_objects else None)
    profile = areaintel.land_cover_profile(summary["per_class"], summary["tiles"])
    flags = areaintel.area_flags(summary, objects=objects if objects and not objects.get("error") else None,
                                 area_km2=measures["area_km2"])
    profile_analysis = (build_insight(summary["tile_rows"], analysis_profile,
                                      threshold=predictor.low_confidence)
                        if analysis_profile != "general" else None)
    area = {
        "id": aoi_id, "bbox": list(bbox), "measures": measures, "place": place,
        "profile": profile,
        "description": areaintel.describe_area(profile, place, objects),
        "objects": objects, "flags": flags,
        "profile_analysis": profile_analysis,
        "quality": summary["quality"],
        "imagery": {"source": imagery["label"], "zoom": provenance["zoom"],
                    "gsd_m": provenance.get("native_gsd_m"),
                    "date": imagery.get("date"), "capture": capture,
                    "attribution": provenance.get("attribution")},
    }
    preview = _area_preview(Path(provenance["path"]), work / "area_preview.jpg")
    _cache["active_area"] = area
    _cache["area_preview"] = str(preview)
    _cache.pop("change_composite", None)
    summary["analysis_type"] = "map_area"
    summary["analysis_profile"] = analysis_profile
    summary["profile_analysis"] = profile_analysis
    summary["area"] = {
        key: area[key] for key in (
            "id", "bbox", "measures", "place", "profile", "description",
            "flags", "profile_analysis", "quality", "imagery")
    }
    summary["area"]["objects"] = (
        {key: objects.get(key) for key in (
            "count", "class_counts", "density_per_km2", "gsd_m",
            "reliable_resolution", "resolution_note", "error")}
        if objects else None)
    output_dir = Path(summary["outputs"]["classes"]).parent
    manifest_path = output_dir / "run_manifest.json"
    summary["outputs"]["manifest"] = str(manifest_path)
    session_id = _db().save_session(summary)
    manifest = {
        "schema": "satscene.aoi-run-manifest/v1",
        "session_id": session_id,
        "analysis_type": "map_area",
        "inputs": {
            "bbox_wgs84": list(bbox),
            "area_km2": measures["area_km2"],
            "imagery": area["imagery"],
            "source_fetch_quality": summary["quality"]["source_tile_fetch"],
        },
        "model": {"run": run_name, "name": predictor.record["model_name"],
                  "confidence_threshold": predictor.low_confidence},
        "parameters": {"tile_size_px": tile_size, "stride_px": stride,
                       "analysis_profile": analysis_profile},
        "results": {"land_cover_profile": profile, "quality": summary["quality"],
                    "objects": ({key: objects.get(key) for key in (
                        "count", "class_counts", "density_per_km2", "gsd_m",
                        "reliable_resolution", "resolution_note", "error")}
                                if objects else None),
                    "flags": flags,
                    "profile_analysis": profile_analysis},
        "artifacts": {
            name: Path(path).name for name, path in summary["outputs"].items()
            if name != "manifest" and isinstance(path, str)
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
                             encoding="utf-8")
    result["session_id"] = session_id
    result["profile_analysis"] = profile_analysis
    result["downloads"]["manifest"] = _artifact_url(manifest_path)
    _cache["active_session"] = summary
    public_objects = None
    if objects:
        public_objects = {k: v for k, v in objects.items()}
    result["area"] = {**area, "objects": public_objects,
                      "image_url": _artifact_url(_area_png(Path(provenance["path"]),
                                                           work / "area.png"))}
    return result


def _transitions(before_summary: dict[str, Any], after_summary: dict[str, Any]):
    before_tiles = {(int(r["col"]), int(r["row"])): r for r in before_summary["tile_rows"]}
    transitions: dict[tuple[str, str], int] = {}
    tile_rows = []
    for row in after_summary["tile_rows"]:
        before = before_tiles.get((int(row["col"]), int(row["row"])))
        if before is None:
            continue
        changed = before["predicted_class"] != row["predicted_class"]
        tile_rows.append({**row, "before_class": before["predicted_class"],
                          "before_confidence": before["confidence"],
                          "before_low_confidence": bool(before.get("low_confidence")),
                          "class_changed": changed})
        if changed:
            key = (before["predicted_class"], row["predicted_class"])
            transitions[key] = transitions.get(key, 0) + 1
    return tile_rows, [
        {"before_class": a, "after_class": b, "tiles": n}
        for (a, b), n in sorted(transitions.items(), key=lambda item: (-item[1], item[0]))]


def _urban_growth_screening(tile_rows: list[dict[str, Any]], pixel: dict[str, Any]) -> dict[str, Any]:
    """Summarize urban-change signals without presenting image cues as ground truth.

    RGB brightening and vegetation loss are screening candidates. A transition
    into ``City`` is kept as a separate, classifier-supported evidence stream.
    """
    city_rows = [row for row in tile_rows
                 if row.get("class_changed") and row.get("predicted_class") == "City"]
    confirmed = [row for row in city_rows if row.get("change_confirmed")]
    unconfirmed = [row for row in city_rows if not row.get("change_confirmed")]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in confirmed:
        grouped.setdefault(str(row.get("before_class") or "Unknown"), []).append(row)
    transitions = []
    for before_class, rows in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        transitions.append({
            "before_class": before_class,
            "after_class": "City",
            "tiles": len(rows),
            "mean_confidence": round(sum(float(row.get("confidence", 0)) for row in rows) / len(rows), 4),
            "mean_pixel_change_share": round(sum(float(row.get("pixel_change_share", 0)) for row in rows) / len(rows), 4),
        })

    types = pixel.get("types") or {}
    areas = pixel.get("types_km2") or {}
    bright_key = "brightening (construction / bare soil)"
    bright_share = float(types.get(bright_key, 0) or 0)
    vegetation_loss_share = float(types.get("vegetation_loss", 0) or 0)
    bright_area = areas.get(bright_key)
    vegetation_loss_area = areas.get("vegetation_loss")
    examples = sorted(confirmed, key=lambda row: (
        float(row.get("pixel_change_share", 0)) * float(row.get("confidence", 0)),
        float(row.get("pixel_change_share", 0))), reverse=True)[:8]
    evaluated = max(len(tile_rows), 1)
    low_confidence = sum(bool(row.get("low_confidence") or row.get("before_low_confidence"))
                         for row in tile_rows)
    has_signal = bool(confirmed or unconfirmed or bright_share > 0 or vegetation_loss_share > 0)
    return {
        "status": "screening_evidence" if has_signal else "no_signal_detected",
        "scope": "two-date RGB screening; candidate signals require review",
        "candidate_bright_surface_share": round(bright_share, 4),
        "candidate_bright_surface_km2": bright_area,
        "candidate_vegetation_loss_share": round(vegetation_loss_share, 4),
        "candidate_vegetation_loss_km2": vegetation_loss_area,
        "evaluated_tiles": len(tile_rows),
        "confirmed_city_transition_tiles": len(confirmed),
        "unconfirmed_city_transition_tiles": len(unconfirmed),
        "city_transition_share_of_tiles": round(len(confirmed) / evaluated, 4),
        "mean_city_transition_confidence": (round(sum(float(row.get("confidence", 0)) for row in confirmed)
                                                    / len(confirmed), 4) if confirmed else None),
        "low_confidence_tile_share": round(low_confidence / evaluated, 4),
        "city_transitions": transitions,
        "city_transition_examples": [{
            "before_class": row.get("before_class"), "after_class": "City",
            "confidence": round(float(row.get("confidence", 0)), 4),
            "before_confidence": round(float(row.get("before_confidence", 0)), 4),
            "pixel_change_share": round(float(row.get("pixel_change_share", 0)), 4),
            "bbox": row.get("bbox"),
        } for row in examples],
        "caveats": [
            "Brightening can indicate bare soil, sand, concrete, a lighter roof, or illumination change; it does not prove construction.",
            "Vegetation loss can reflect construction, seasonal change, or image conditions.",
            "City transitions are tile-level scene-classifier evidence, not building footprints or parcel-level verification.",
        ],
    }


@app.post("/api/area/compare")
def api_area_compare(
    west: float = Form(...), south: float = Form(...),
    east: float = Form(...), north: float = Form(...),
    before_release: str = Form(...), after_release: str = Form("latest"),
    run: str = Form("auto"), tile_size: int = Form(224), stride: int = Form(224),
    count_objects: bool = Form(False), minimum_pixel_change: float = Form(0.05),
) -> dict[str, Any]:
    """Two dates of one drawn area: classes, pixel change, objects and flags."""
    from satscene import areaintel
    from satscene.geo import change_delta, classify_arrays, classify_raster, zoom_for_bbox

    if before_release == after_release:
        raise HTTPException(422, "Choose two different imagery dates.")
    if not 32 <= tile_size <= 512 or not 1 <= stride <= tile_size:
        raise HTTPException(422, "Tile size must be 32–512 and stride no larger than it.")
    if not 0 <= minimum_pixel_change <= 1:
        raise HTTPException(422, "Minimum pixel change must be between 0 and 1.")
    bbox = (float(west), float(south), float(east), float(north))
    measures = _check_bbox(*bbox)
    before_img, after_img = _imagery_for(before_release), _imagery_for(after_release)
    if before_img.get("date") and after_img.get("date") and before_img["date"] > after_img["date"]:
        before_img, after_img = after_img, before_img
    zoom = min(18, zoom_for_bbox(*bbox, 64))
    compare_id = f"compare_{uuid.uuid4().hex}"
    work = WORK_DIR / "aoi" / compare_id
    before_fetch = _fetch_area(bbox, before_img, work / "before.tif", zoom=zoom)
    after_fetch = _fetch_area(bbox, after_img, work / "after.tif", zoom=zoom)
    before_path, after_path = Path(before_fetch["path"]), Path(after_fetch["path"])

    run_name = _resolve_run(run)
    predictor = _predictor(run_name)
    before_summary = classify_raster(before_path, predictor, tile_size=tile_size, stride=stride)
    after_summary = classify_raster(after_path, predictor, tile_size=tile_size, stride=stride)
    tile_rows, transitions = _transitions(before_summary, after_summary)
    _tile_bounds_wgs84(after_path, tile_rows)

    def classify_crops(crops: list[Any]) -> list[dict[str, Any]]:
        with _predictor_lock:
            return classify_arrays(predictor, crops)

    labels = tuple(f"{key.upper()} {img.get('date') or 'current'}"
                   for key, img in (("before", before_img), ("after", after_img)))
    pixel = areaintel.pixel_change(before_path, after_path, work / "change.png",
                                   area_km2=measures["area_km2"], tile_rows=tile_rows,
                                   tile_size=tile_size, regions_dir=work / "regions",
                                   classify_fn=classify_crops, labels=labels)
    # A class transition is confirmed only when both dates are classified
    # confidently AND the tile's pixels actually changed; otherwise it is
    # likely classifier instability between two renderings of the same place.
    confirmed: dict[tuple[str, str], int] = {}
    for row in tile_rows:
        row["change_confirmed"] = bool(
            row["class_changed"] and not row.get("low_confidence")
            and not row.get("before_low_confidence")
            and row.get("pixel_change_share", 0) >= minimum_pixel_change)
        if row["change_confirmed"]:
            key = (row["before_class"], row["predicted_class"])
            confirmed[key] = confirmed.get(key, 0) + 1
    confirmed_transitions = [
        {"before_class": a, "after_class": b, "tiles": n}
        for (a, b), n in sorted(confirmed.items(), key=lambda item: (-item[1], item[0]))]
    urban_growth = _urban_growth_screening(tile_rows, pixel)
    center_lon, center_lat = measures["centroid"]
    dates = {}
    for key, img in (("before", before_img), ("after", after_img)):
        capture = (areaintel.capture_metadata(img["release"], center_lon, center_lat, zoom)
                   if img.get("release") else None)
        dates[key] = {"label": img["label"], "release_date": img.get("date"),
                      "capture": capture}
    transition_rule = (
        "confirmed = both dates above the checkpoint confidence threshold and "
        f"at least {minimum_pixel_change:.0%} of the tile's pixels changed")
    urban_growth["provenance"] = {
        "comparison_id": compare_id,
        "checkpoint": run_name,
        "model": predictor.record["model_name"],
        "bbox": list(bbox),
        "area_km2": measures["area_km2"],
        "tile_size_px": tile_size,
        "stride_px": stride,
        "before_release": before_img.get("date") or before_img["label"],
        "after_release": after_img.get("date") or after_img["label"],
        "change_method": pixel.get("method"),
        "city_transition_rule": transition_rule,
        "checkpoint_confidence_threshold": predictor.low_confidence,
        "minimum_pixel_change_share": minimum_pixel_change,
    }
    objects_before = objects_after = None
    if count_objects:
        objects_before = _count_objects(bbox, before_img, before_path, measures, work,
                                        "before", base_fetch=before_fetch)
        objects_after = _count_objects(bbox, after_img, after_path, measures, work,
                                       "after", base_fetch=after_fetch)
    valid_objects = (objects_before and objects_after and not objects_before.get("error")
                     and not objects_after.get("error"))
    object_changes = areaintel.object_delta(objects_before, objects_after) if valid_objects else []
    regions = pixel.get("regions") or []
    if valid_objects:
        areaintel.region_object_changes(regions, objects_before, objects_after)
    for region in regions:
        region["summary"] = areaintel.describe_region(region)
        if region.get("thumbnail"):
            region["thumbnail_url"] = _artifact_url(region["thumbnail"])
    composite = next((r["composite"] for r in regions if r.get("composite")), None)
    comparison = {
        **change_delta(before_summary, after_summary),
        "before_label": dates["before"]["label"], "after_label": dates["after"]["label"],
        "crs": after_summary["crs"], "tile_changes": sum(t["tiles"] for t in transitions),
        "tile_transitions": transitions,
        "confirmed_tile_changes": sum(t["tiles"] for t in confirmed_transitions),
        "confirmed_transitions": confirmed_transitions,
        "urban_growth": urban_growth,
        "transition_rule": transition_rule,
    }
    place = areaintel.reverse_geocode(center_lat, center_lon)
    review_summary = {**after_summary, "tile_rows": tile_rows, "comparison": comparison,
                      "run": run_name, "model_name": predictor.record["model_name"],
                      "location": (place or {}).get("name") or "Selected area",
                      "low_confidence_threshold": predictor.low_confidence}
    flags = areaintel.area_flags(
        review_summary, objects=objects_after if valid_objects else None,
        change={"tile_transitions": confirmed_transitions}, pixel=pixel, object_changes=object_changes,
        area_km2=measures["area_km2"])
    profile = areaintel.land_cover_profile(after_summary["per_class"], after_summary["tiles"])
    area = {"id": compare_id, "bbox": list(bbox), "measures": measures, "place": place,
            "profile": profile,
            "description": areaintel.describe_area(profile, place, objects_after if valid_objects else None),
            "objects": objects_after, "objects_before": objects_before,
            "object_changes": object_changes, "pixel_change": pixel, "flags": flags,
            "dates": dates, "imagery": {"source": after_img["label"], "zoom": zoom}}
    session_id = _db().save_session(review_summary)
    _cache["active_session"] = review_summary
    _cache["active_change"] = comparison
    _cache["active_area"] = area
    _cache["area_preview"] = str(_area_preview(after_path, work / "area_preview.jpg"))
    if composite:
        _cache["change_composite"] = composite
    else:
        _cache.pop("change_composite", None)
    public_pixel = {**pixel, "regions": [
        {k: v for k, v in region.items() if k not in ("thumbnail", "composite", "pixel_box")}
        for region in regions]}
    return {
        "session_id": session_id, "run": run_name, "bbox": list(bbox), "measures": measures,
        "place": place, "dates": dates, "comparison": comparison, "pixel_change": public_pixel,
        "urban_growth": urban_growth,
        "objects_before": objects_before, "objects_after": objects_after,
        "object_changes": object_changes, "flags": flags, "tile_rows": tile_rows,
        "before": {"per_class": before_summary["per_class"], "tiles": before_summary["tiles"]},
        "after": {"per_class": after_summary["per_class"], "tiles": after_summary["tiles"],
                  "class_names": after_summary["class_names"]},
        "images": {"before": _artifact_url(_area_png(before_path, work / "before.png")),
                   "after": _artifact_url(_area_png(after_path, work / "after.png")),
                   "change": _artifact_url(work / "change.png"),
                   "composite": _artifact_url(composite) if composite else None},
    }


@app.post("/api/geodata/inspect")
def api_geodata_inspect(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Load GeoJSON, Shapefile parts/zip, KML, GPX, CSV points or a raster."""
    from satscene.geodata import GeoDataError, inspect_files, overlay_geojson, raster_quicklook

    if not files:
        raise HTTPException(400, "Choose at least one file.")
    folder = WORK_DIR / "geodata" / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for upload in files[:12]:
        name = Path(upload.filename or "upload").name
        if name.startswith("._"):
            continue
        target = folder / name
        with target.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        paths.append(target)
    if not paths:
        raise HTTPException(400, "No usable files were uploaded.")
    try:
        state = inspect_files(paths)
    except GeoDataError as error:
        raise HTTPException(422, str(error)) from error
    response: dict[str, Any] = {"kind": state["kind"], "summary": state["summary"]}
    if state["kind"] == "vector":
        response["geojson"] = overlay_geojson(state["dataset"])
    else:
        try:
            look = raster_quicklook(state["path"], folder / "quicklook.png")
            response["overlay"] = {"url": _artifact_url(look["path"]),
                                   "bounds": look["bounds_wgs84"]}
        except Exception as error:  # rasters without CRS still get statistics
            response["overlay_error"] = str(error)
    _cache["active_geodata"] = state
    return response


@app.get("/api/geodata/features")
def api_geodata_features(search: str = "", geometry_type: str = "",
                         offset: int = 0, limit: int = 50) -> dict[str, Any]:
    """Return a searchable page of attributes from the active vector dataset."""
    from satscene.geodata import vector_feature_page

    state = _cache.get("active_geodata")
    if not state or state.get("kind") != "vector":
        raise HTTPException(409, "Load a vector layer first.")
    if offset < 0 or not 1 <= limit <= 100:
        raise HTTPException(422, "Offset must be non-negative and limit must be 1–100.")
    if len(search) > 200:
        raise HTTPException(422, "Search text must be 200 characters or fewer.")
    return vector_feature_page(
        state["dataset"], search, geometry_type, offset, limit)


@app.get("/api/geodata/export")
def api_geodata_export(search: str = "", geometry_type: str = "",
                       format: Literal["geojson", "csv"] = "geojson") -> StreamingResponse:
    """Download all active vector features matching the current filters."""
    import io

    from satscene.geodata import matching_vector_features

    state = _cache.get("active_geodata")
    if not state or state.get("kind") != "vector":
        raise HTTPException(409, "Load a vector layer first.")
    if len(search) > 200:
        raise HTTPException(422, "Search text must be 200 characters or fewer.")

    dataset = state["dataset"]

    def public_properties(feature: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value for key, value in (feature.get("properties") or {}).items()
            if not key.startswith("_")
        }

    name = Path(state["summary"]["name"]).stem or "geodata"
    if format == "geojson":
        def geojson_rows() -> Iterator[str]:
            yield '{"type":"FeatureCollection","features":['
            first = True
            for _index, feature in matching_vector_features(
                    dataset, search, geometry_type):
                if not first:
                    yield ","
                first = False
                yield json.dumps({
                    "type": "Feature",
                    "geometry": feature.get("geometry"),
                    "properties": public_properties(feature),
                }, ensure_ascii=False, separators=(",", ":"))
            yield "]}"

        filename = f"{name}_filtered.geojson"
        media_type = "application/geo+json"
        content = geojson_rows()
    else:
        fields = list(dict.fromkeys(
            key for feature in dataset["features"]
            for key in (feature.get("properties") or {})
            if not key.startswith("_")
        ))

        def csv_rows() -> Iterator[str]:
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(["feature_index", "label", "geometry_type", "geometry"]
                            + [f"attr:{field}" for field in fields])
            yield buffer.getvalue()
            for index, feature in matching_vector_features(
                    dataset, search, geometry_type):
                properties = public_properties(feature)
                label = f"feature {index + 1}"
                for key in ("name", "NAME", "Name", "title", "label", "id", "ID", "fid"):
                    if properties.get(key) not in (None, ""):
                        label = str(properties[key])
                        break
                buffer.seek(0)
                buffer.truncate(0)
                writer.writerow([
                    index + 1,
                    csv_value(label),
                    (feature.get("geometry") or {}).get("type") or "None",
                    json.dumps(feature.get("geometry"), ensure_ascii=False,
                               separators=(",", ":")),
                    *[
                        csv_value(properties.get(field))
                        for field in fields
                    ],
                ])
                yield buffer.getvalue()

        filename = f"{name}_filtered.csv"
        media_type = "text/csv; charset=utf-8"
        content = csv_rows()

    disposition = f"attachment; filename*=UTF-8''{urllib.parse.quote(filename)}"
    return StreamingResponse(
        content, media_type=media_type,
        headers={"Content-Disposition": disposition},
    )


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


@app.post("/api/geodata/index")
def api_geodata_index(preset: str = Form("ndvi"), band_a: int | None = Form(None),
                      band_b: int | None = Form(None)) -> dict[str, Any]:
    from satscene.geodata import GeoDataError, INDEX_PRESETS, spectral_index

    state = _cache.get("active_geodata")
    if not state or state.get("kind") != "raster":
        raise HTTPException(409, "Load a raster first.")
    roles = state["summary"].get("band_roles") or {}
    preset = (preset or "").lower()
    if not (band_a and band_b):
        if preset not in INDEX_PRESETS:
            raise HTTPException(422, "Choose ndvi, ndwi, ndbi or give two bands.")
        first, second = INDEX_PRESETS[preset]["bands"]
        band_a, band_b = roles.get(first), roles.get(second)
        if not (band_a and band_b):
            missing = " and ".join(r for r in (first, second) if not roles.get(r))
            known = ", ".join(f"{k}=band {v}" for k, v in roles.items()) or "none"
            raise HTTPException(422, f"{preset.upper()} needs a {missing} band, which this "
                                     f"raster does not label (known: {known}). Choose "
                                     "Custom and pick the two bands.")
    png = Path(state["path"]).with_name(f"index_{preset or 'custom'}_{band_a}_{band_b}.png")
    try:
        result = spectral_index(state["path"], int(band_a), int(band_b),
                                preset if preset in INDEX_PRESETS else None, png)
    except GeoDataError as error:
        raise HTTPException(422, str(error)) from error
    state["index"] = {k: v for k, v in result.items() if k != "png"}
    bounds = state["summary"].get("bounds_wgs84")
    return {**state["index"], "overlay": {"url": _artifact_url(png), "bounds": bounds}
            if bounds else None}


@app.post("/api/geodata/classify")
def api_geodata_classify(run: str = Form("auto"), tile_size: int = Form(224),
                         red: int = Form(1), green: int = Form(2),
                         blue: int = Form(3)) -> dict[str, Any]:
    """Classify the loaded raster tile by tile with the scene classifier."""
    from satscene import areaintel
    from satscene.geo import GeoEngineError, classify_raster

    state = _cache.get("active_geodata")
    if not state or state.get("kind") != "raster":
        raise HTTPException(409, "Load a raster first.")
    summary_in = state["summary"]
    if not summary_in.get("crs"):
        raise HTTPException(422, "The raster has no CRS, so tiles cannot be placed on the map.")
    if summary_in["band_count"] < 3 and not (red == green == blue):
        raise HTTPException(422, "Classification needs three bands (or one band repeated).")
    run_name = _resolve_run(run)
    predictor = _predictor(run_name)
    path = Path(state["path"])
    try:
        summary = classify_raster(path, predictor, tile_size=tile_size, stride=tile_size,
                                  bands=(red, green, blue))
    except GeoEngineError as error:
        raise HTTPException(422, str(error)) from error
    _tile_bounds_wgs84(path, summary["tile_rows"])
    summary.update(run=run_name, model_name=predictor.record["model_name"],
                   location=summary_in["name"], low_confidence_threshold=predictor.low_confidence)
    profile = areaintel.land_cover_profile(summary["per_class"], summary["tiles"])
    flags = areaintel.area_flags(summary, area_km2=(summary_in.get("extent") or {}).get("area_km2"))
    _cache["active_session"] = summary
    _cache.pop("active_change", None)
    _cache["active_area"] = {
        "bbox": summary_in.get("bounds_wgs84"), "measures": summary_in.get("extent"),
        "place": None, "profile": profile, "flags": flags,
        "description": areaintel.describe_area(profile),
        "imagery": {"source": f"uploaded raster {summary_in['name']}"},
    }
    _cache.pop("area_preview", None)
    _cache.pop("change_composite", None)
    return {"tiles": summary["tiles"], "per_class": summary["per_class"],
            "profile": profile, "flags": flags, "tile_rows": summary["tile_rows"],
            "description": _cache["active_area"]["description"]}


@app.get("/api/geodata/active")
def api_geodata_active() -> dict[str, Any]:
    state = _cache.get("active_geodata")
    return {"kind": state["kind"], "summary": state["summary"]} if state else {"kind": None}


@app.get("/")
def index() -> FileResponse:
    # Always revalidate the shell page so a Studio update is picked up at once;
    # its CSS/JS URLs carry version query strings and may be cached normally.
    return FileResponse(STATIC_DIR / "index.html",
                        headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main() -> None:
    """Run Studio locally, or require credentials when bound to the network."""
    import uvicorn

    host = os.environ.get("SATSCENE_STUDIO_HOST", "127.0.0.1").strip()
    if not host:
        raise RuntimeError("SATSCENE_STUDIO_HOST cannot be empty.")
    if (
        not _is_loopback_address(host)
        or os.environ.get("SATSCENE_STUDIO_REMOTE_AUTH") == "1"
    ):
        username = os.environ.get("SATSCENE_STUDIO_USERNAME")
        password = os.environ.get("SATSCENE_STUDIO_PASSWORD")
        if bool(username) != bool(password):
            raise RuntimeError(
                "Set both SATSCENE_STUDIO_USERNAME and SATSCENE_STUDIO_PASSWORD."
            )
        if not username:
            username = "satscene"
            password = secrets.token_urlsafe(32)
            os.environ["SATSCENE_STUDIO_USERNAME"] = username
            os.environ["SATSCENE_STUDIO_PASSWORD"] = password
            print(
                "Generated Studio network login: "
                f"username={username} password={password}",
                flush=True,
            )
        else:
            print("Studio network authentication is enabled.", flush=True)

    uvicorn.run(app, host=host, port=8000)


if __name__ == "__main__":
    main()

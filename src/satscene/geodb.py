"""Geospatial database: DuckDB-backed storage for sessions and predictions.

A single DuckDB file (``runs/geo.duckdb``) is the workbench's analytical
store. Unlike the analyst ``.satproj`` file (workflow facts), this database
is queryable with spatial SQL: predictions carry POINT geometries in the
session CRS, sessions carry raster provenance, and corrections mirror the
review workflow. The DuckDB ``spatial`` extension provides the geometry
type and ``ST_*`` functions; the first ``LOAD`` fetches the extension, so an
offline first run degrades gracefully to plain columns.

Schema (v1):
    sessions(id, created_at, run, model_name, raster, crs, n_tiles,
             summary_json)
    predictions(id, session_id, tile_col, tile_row, predicted_class,
                confidence, low_confidence, lon, lat, geom POINT)
    corrections(id, prediction_id, action, true_class, note, created_at)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import duckdb
except ImportError as error:  # pragma: no cover
    raise ImportError("satscene.geodb requires duckdb; "
                      "install it with `pip install duckdb`") from error

DEFAULT_DB_PATH = Path("runs/geo.duckdb")
SCHEMA_VERSION = "1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class GeoDatabase:
    """Connection wrapper owning the DuckDB spatial store."""

    def __init__(self, path: str | Path = DEFAULT_DB_PATH, read_only: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = duckdb.connect(str(self.path), read_only=read_only)
        self._spatial = False
        self._read_only = read_only
        if not read_only:
            self._initialize()

    # ------------------------------------------------------------ lifecycle
    def _initialize(self) -> None:
        try:
            self.connection.execute("LOAD spatial")
            self._spatial = True
        except Exception:
            # offline first run: geometry column degrades to lon/lat doubles
            self._spatial = False
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS meta ("
            " key VARCHAR PRIMARY KEY, value VARCHAR)"
        )
        self.connection.execute(
            "INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)",
            [SCHEMA_VERSION],
        )
        # DuckDB has no SQLite-style autoincrement: sequences back the PKs.
        for sequence in ("seq_sessions", "seq_predictions", "seq_corrections"):
            self.connection.execute(
                f"CREATE SEQUENCE IF NOT EXISTS {sequence}")
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS sessions (
                 id INTEGER PRIMARY KEY DEFAULT nextval('seq_sessions'),
                 created_at VARCHAR,
                 run VARCHAR,
                 model_name VARCHAR,
                 raster VARCHAR,
                 crs VARCHAR,
                 n_tiles INTEGER,
                 summary_json VARCHAR)"""
        )
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                 id INTEGER PRIMARY KEY DEFAULT nextval('seq_predictions'),
                 session_id INTEGER REFERENCES sessions(id),
                 tile_col INTEGER,
                 tile_row INTEGER,
                 predicted_class VARCHAR,
                 confidence DOUBLE,
                 low_confidence BOOLEAN,
                 lon DOUBLE,
                 lat DOUBLE,
                 geom TEXT)"""
        )
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS corrections (
                 id INTEGER PRIMARY KEY DEFAULT nextval('seq_corrections'),
                 prediction_id INTEGER REFERENCES predictions(id),
                 action VARCHAR,
                 true_class VARCHAR,
                 note VARCHAR,
                 created_at VARCHAR)"""
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_pred_session "
            "ON predictions(session_id)"
        )

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "GeoDatabase":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @property
    def spatial_enabled(self) -> bool:
        return self._spatial

    # -------------------------------------------------------------- writes
    def save_session(self, summary: dict[str, Any]) -> int:
        """Insert one classification session and its per-tile predictions.

        Returns the session id. Prediction geometry uses the tile centers
        when they are geographic (EPSG:4326); otherwise lon/lat stay NULL.
        """
        created = _utc_now()
        cursor = self.connection.execute(
            "INSERT INTO sessions(created_at, run, model_name, raster, crs, "
            "n_tiles, summary_json) VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING id",
            [created, summary.get("run"), summary.get("model_name"),
             summary.get("raster"), summary.get("crs"),
             int(summary.get("tiles") or 0),
             json.dumps(summary, default=str)],
        )
        session_id = int(cursor.fetchone()[0])
        geographic = (str(summary.get("crs")) == "EPSG:4326"
                      and all("center_x" in row and "center_y" in row
                              for row in summary.get("tile_rows", [])))
        for index, row in enumerate(summary.get("tile_rows", [])):
            col = int(row.get("col", row.get("index", index)))
            tile_row = int(row.get("row", 0) or 0)
            center_x = row.get("center_x")
            center_y = row.get("center_y")
            lon = float(center_x) if geographic else None
            lat = float(center_y) if geographic else None
            geom = None
            if geographic and self._spatial:
                geom = f"POINT({center_x} {center_y})"
            self.connection.execute(
                "INSERT INTO predictions(session_id, tile_col, tile_row, "
                "predicted_class, confidence, low_confidence, lon, lat, geom) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [session_id, col, tile_row,
                 row["predicted_class"], float(row["confidence"]),
                 bool(row.get("low_confidence")), lon, lat, geom],
            )
        return session_id

    def add_correction(self, prediction_id: int, action: str,
                       true_class: str | None = None, note: str | None = None) -> int:
        if action not in ("accept", "correct", "reject"):
            raise ValueError(f"unknown action {action!r}")
        cursor = self.connection.execute(
            "INSERT INTO corrections(prediction_id, action, true_class, note, "
            "created_at) VALUES (?, ?, ?, ?, ?) RETURNING id",
            [prediction_id, action, true_class, note, _utc_now()],
        )
        return int(cursor.fetchone()[0])

    def prediction_for_tile(self, session_id: int, tile_col: int,
                            tile_row: int) -> dict[str, Any] | None:
        """Find the saved prediction for one tile in a session."""
        row = self.connection.execute(
            "SELECT id, predicted_class FROM predictions "
            "WHERE session_id = ? AND tile_col = ? AND tile_row = ?",
            [session_id, tile_col, tile_row],
        ).fetchone()
        if not row:
            return None
        return {"id": int(row[0]), "predicted_class": str(row[1])}

    def corrections_for_session(self, session_id: int) -> list[dict[str, Any]]:
        """Return the append-only analyst review history for session tiles."""
        rows = self.connection.execute(
            "SELECT p.tile_col, p.tile_row, c.action, c.true_class, c.note, c.created_at "
            "FROM corrections c JOIN predictions p ON p.id = c.prediction_id "
            "WHERE p.session_id = ? ORDER BY c.id", [session_id]
        ).fetchall()
        return [{"tile_col": int(col), "tile_row": int(row), "action": action,
                 "true_class": true_class, "note": note, "created_at": created_at}
                for col, row, action, true_class, note, created_at in rows]

    # --------------------------------------------------------------- reads
    def sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT id, created_at, run, model_name, raster, crs, n_tiles "
            "FROM sessions ORDER BY id DESC LIMIT ?", [limit]
        ).fetchall()
        return [
            {"id": row[0], "created_at": row[1], "run": row[2],
             "model_name": row[3], "raster": row[4], "crs": row[5],
             "n_tiles": row[6]}
            for row in rows
        ]

    def class_counts(self, session_id: int | None = None) -> dict[str, int]:
        clause, params = ("WHERE session_id = ?", [session_id]) if session_id \
            else ("", [])
        rows = self.connection.execute(
            "SELECT predicted_class, COUNT(*) FROM predictions " + clause
            + " GROUP BY predicted_class ORDER BY 2 DESC",
            params,
        ).fetchall()
        return {row[0]: row[1] for row in rows}

    def session_summary(self, session_id: int) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT id, created_at, run, model_name, raster, crs, n_tiles, "
            "summary_json FROM sessions WHERE id = ?", [session_id]
        ).fetchone()
        if not row:
            raise ValueError(f"unknown session {session_id}")
        return {
            "id": row[0], "created_at": row[1], "run": row[2],
            "model_name": row[3], "raster": row[4], "crs": row[5],
            "n_tiles": row[6], "summary": json.loads(row[7]),
        }

    def session_predictions_geojson(self, session_id: int) -> dict[str, Any]:
        """Predictions as a GeoJSON FeatureCollection (spatial query path).

        Uses ``ST_AsGeoJSON`` when the spatial extension is loaded, falling
        back to lon/lat coordinates otherwise.
        """
        features: list[dict[str, Any]] = []
        if self._spatial:
            rows = self.connection.execute(
                "SELECT predicted_class, confidence, low_confidence, "
                "ST_AsGeoJSON(geom) FROM predictions "
                "WHERE session_id = ? AND geom IS NOT NULL", [session_id]
            ).fetchall()
            for predicted, confidence, flagged, geojson in rows:
                features.append({
                    "type": "Feature",
                    "geometry": json.loads(geojson),
                    "properties": {"predicted_class": predicted,
                                   "confidence": round(confidence, 4),
                                   "low_confidence": bool(flagged)},
                })
        else:
            rows = self.connection.execute(
                "SELECT predicted_class, confidence, low_confidence, lon, lat "
                "FROM predictions WHERE session_id = ? AND lon IS NOT NULL",
                [session_id],
            ).fetchall()
            for predicted, confidence, flagged, lon, lat in rows:
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point",
                                 "coordinates": [lon, lat]},
                    "properties": {"predicted_class": predicted,
                                   "confidence": round(confidence, 4),
                                   "low_confidence": bool(flagged)},
                })
        return {"type": "FeatureCollection", "features": features}

    def stats(self) -> dict[str, Any]:
        sessions = self._scalar("SELECT COUNT(*) FROM sessions")
        predictions = self._scalar("SELECT COUNT(*) FROM predictions")
        corrections = self._scalar("SELECT COUNT(*) FROM corrections")
        return {"sessions": sessions, "predictions": predictions,
                "corrections": corrections, "spatial": self._spatial}

    def _scalar(self, query: str, params: list | None = None) -> int:
        row = self.connection.execute(query, params or []).fetchone()
        return int(row[0]) if row else 0

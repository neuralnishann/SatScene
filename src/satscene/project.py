"""Analyst project file: a single-file SQLite store for predictions and review.

A *project* (``*.satproj``) records what was classified, by which run, with
which probabilities, and what a human analyst decided about each prediction.
It is the persistence layer behind the workbench GUI and the batch CLI: every
inference session can be reopened, filtered, corrected, and exported.

Schema version 1 keeps three facts separate:

* ``images``      — what was classified (path, checksum, geometry),
* ``predictions`` — what the model said (raw and calibrated confidence),
* ``corrections`` — what the analyst decided (accept / correct / reject).

Corrections are the seed of a future retraining manifest; they never modify
predictions, so the model record stays auditable.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = "1"
_CORRECTION_ACTIONS = ("accept", "correct", "reject")
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    sha256 TEXT,
    width INTEGER,
    height INTEGER,
    source TEXT,
    first_seen TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL REFERENCES images(id),
    run TEXT NOT NULL,
    model_name TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    raw_confidence REAL NOT NULL,
    low_confidence INTEGER NOT NULL DEFAULT 0,
    temperature REAL,
    probabilities TEXT,
    top_k TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL REFERENCES predictions(id),
    action TEXT NOT NULL CHECK (action IN ('accept', 'correct', 'reject')),
    true_class TEXT,
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_image ON predictions(image_id);
CREATE INDEX IF NOT EXISTS idx_predictions_run ON predictions(run);
CREATE INDEX IF NOT EXISTS idx_corrections_prediction ON corrections(prediction_id);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_of(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_image_paths(root: str | Path, recursive: bool = True) -> list[Path]:
    """List supported image files under a directory or a glob pattern, sorted."""
    root = Path(root)
    if root.is_dir():
        iterator = root.rglob("*") if recursive else root.glob("*")
        return sorted(p for p in iterator if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS)
    if root.is_file():
        return [root]
    return sorted(p for p in root.parent.glob(root.name) if p.suffix.lower() in _IMAGE_EXTENSIONS)


class SceneProject:
    """Open (or create) a ``.satproj`` SQLite file and record workflow facts."""

    def __init__(self, path: str | Path, create: bool = True):
        self.path = Path(path)
        if not create and not self.path.is_file():
            raise FileNotFoundError(f"Project file not found: {self.path}")
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('created_at', ?)",
            (_utc_now(),),
        )
        self._conn.commit()

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SceneProject":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def info(self) -> dict[str, Any]:
        counts = {
            "images": self._scalar("SELECT COUNT(*) FROM images"),
            "predictions": self._scalar("SELECT COUNT(*) FROM predictions"),
            "corrections": self._scalar("SELECT COUNT(*) FROM corrections"),
        }
        runs = [
            dict(row) for row in self._conn.execute(
                "SELECT run, model_name, COUNT(*) AS predictions FROM predictions GROUP BY run"
            )
        ]
        return {"path": str(self.path), "schema_version": SCHEMA_VERSION, "counts": counts, "runs": runs}

    # --------------------------------------------------------------- images
    def record_image(self, image_path: str | Path, source: str | None = None) -> int:
        """Register an image, updating checksum when the file changed."""
        image_path = Path(image_path)
        digest = sha256_of(image_path)
        now = _utc_now()
        existing = self._conn.execute(
            "SELECT id, sha256 FROM images WHERE path = ?", (str(image_path),)
        ).fetchone()
        if existing:
            if existing["sha256"] != digest:
                self._conn.execute(
                    "UPDATE images SET sha256 = ?, source = COALESCE(?, source) WHERE id = ?",
                    (digest, source, existing["id"]),
                )
            self._conn.commit()
            return int(existing["id"])
        width = height = None
        cursor = self._conn.execute(
            "INSERT INTO images(path, sha256, width, height, source, first_seen) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (str(image_path), digest, width, height, source, now),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    # ---------------------------------------------------------- predictions
    def record_prediction(self, image_id: int, report: dict[str, Any]) -> int:
        """Store one engine decision report for a registered image."""
        cursor = self._conn.execute(
            "INSERT INTO predictions(image_id, run, model_name, predicted_class, confidence,"
            " raw_confidence, low_confidence, temperature, probabilities, top_k, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                image_id,
                report["run"],
                report["model_name"],
                report["predicted_class"],
                float(report["confidence"]),
                float(report["raw_confidence"]),
                int(bool(report["low_confidence"])),
                report.get("temperature"),
                json.dumps(report.get("probabilities"), sort_keys=True),
                json.dumps(report.get("top_k"), sort_keys=True),
                _utc_now(),
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    # ---------------------------------------------------------- corrections
    def add_correction(self, prediction_id: int, action: str, true_class: str | None = None,
                       note: str | None = None) -> int:
        """Record an analyst decision about a prediction.

        ``action`` is one of ``accept`` (label confirmed), ``correct`` (the
        true class is supplied), or ``reject`` (tile unusable). Predictions
        are never overwritten.
        """
        if action not in _CORRECTION_ACTIONS:
            raise ValueError(f"action must be one of {_CORRECTION_ACTIONS}, got {action!r}")
        if action == "correct" and not true_class:
            raise ValueError("action 'correct' requires true_class")
        cursor = self._conn.execute(
            "INSERT INTO corrections(prediction_id, action, true_class, note, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (prediction_id, action, true_class, note, _utc_now()),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    # -------------------------------------------------------------- queries
    def list_predictions(self, run: str | None = None,
                         low_confidence_only: bool = False,
                         limit: int | None = None) -> list[dict[str, Any]]:
        """Joined prediction rows, newest first, optionally filtered."""
        query = (
            "SELECT predictions.id, images.path, predictions.run, predictions.model_name,"
            " predictions.predicted_class, predictions.confidence, predictions.raw_confidence,"
            " predictions.low_confidence, predictions.temperature, predictions.top_k,"
            " predictions.created_at"
            " FROM predictions JOIN images ON images.id = predictions.image_id"
        )
        conditions, params = [], []
        if run:
            conditions.append("predictions.run = ?")
            params.append(run)
        if low_confidence_only:
            conditions.append("predictions.low_confidence = 1")
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY predictions.id DESC"
        if limit:
            query += " LIMIT ?"
            params.append(int(limit))
        return [
            {
                "prediction_id": row["id"],
                "image": row["path"],
                "run": row["run"],
                "model_name": row["model_name"],
                "predicted_class": row["predicted_class"],
                "confidence": row["confidence"],
                "raw_confidence": row["raw_confidence"],
                "low_confidence": bool(row["low_confidence"]),
                "temperature": row["temperature"],
                "top_k": json.loads(row["top_k"]) if row["top_k"] else None,
                "created_at": row["created_at"],
            }
            for row in self._conn.execute(query, params)
        ]

    def class_counts(self, run: str | None = None) -> dict[str, int]:
        clause, params = ("WHERE run = ?", [run]) if run else ("", [])
        return {
            row["predicted_class"]: row["n"]
            for row in self._conn.execute(
                f"SELECT predicted_class, COUNT(*) AS n FROM predictions {clause}"
                " GROUP BY predicted_class ORDER BY n DESC",
                params,
            )
        }

    def correction_counts(self, run: str | None = None) -> dict[str, int]:
        clause, params = (
            ("WHERE predictions.run = ?", [run]) if run else ("", [])
        )
        return {
            row["action"]: row["n"]
            for row in self._conn.execute(
                "SELECT corrections.action, COUNT(*) AS n FROM corrections"
                " JOIN predictions ON predictions.id = corrections.prediction_id "
                f"{clause} GROUP BY corrections.action",
                params,
            )
        }

    def retraining_manifest(self, run: str | None = None) -> list[dict[str, Any]]:
        """Rows suitable as a future fine-tuning list: analyst-supplied labels only.

        Only ``correct`` actions carry a replacement label, so ``accept`` and
        ``reject`` decisions are excluded from the manifest.
        """
        clause, params = (
            ("WHERE predictions.run = ? AND corrections.true_class IS NOT NULL", [run])
            if run
            else ("WHERE corrections.true_class IS NOT NULL", [])
        )
        return [
            {
                "image": row["path"],
                "model_label": row["predicted_class"],
                "analyst_label": row["true_class"],
                "action": row["action"],
            }
            for row in self._conn.execute(
                "SELECT images.path, predictions.predicted_class, corrections.true_class,"
                " corrections.action FROM corrections"
                " JOIN predictions ON predictions.id = corrections.prediction_id"
                " JOIN images ON images.id = predictions.image_id "
                f"{clause} ORDER BY corrections.id",
                params,
            )
        ]

    # -------------------------------------------------------------- helpers
    def _scalar(self, query: str, params: Iterable[Any] = ()) -> int:
        return int(self._conn.execute(query, tuple(params)).fetchone()[0])

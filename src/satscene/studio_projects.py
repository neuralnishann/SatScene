"""Persistent project and layer catalog for the Studio web application."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StudioProjectStore:
    """Small SQLite catalog; uploaded assets live beside the catalog."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    map_state_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS project_layers (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    files_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    visible INTEGER NOT NULL DEFAULT 1,
                    opacity REAL NOT NULL DEFAULT 1.0,
                    position INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_project_layers_order
                    ON project_layers(project_id, position);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _layer(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "kind": row["kind"],
            "files": json.loads(row["files_json"]),
            "summary": json.loads(row["summary_json"]),
            "visible": bool(row["visible"]),
            "opacity": float(row["opacity"]),
            "position": int(row["position"]),
            "created_at": row["created_at"],
        }

    def create_project(self, name: str, description: str = "") -> dict[str, Any]:
        project_id = uuid.uuid4().hex
        now = _utc_now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO projects(id, name, description, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (project_id, name, description, now, now),
            )
        return self.get_project(project_id)

    def list_projects(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT p.id, p.name, p.description, p.created_at, p.updated_at,
                          COUNT(l.id) AS layer_count
                   FROM projects p LEFT JOIN project_layers l ON l.project_id = p.id
                   GROUP BY p.id ORDER BY p.updated_at DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if row is None:
                return None
            layers = connection.execute(
                "SELECT * FROM project_layers WHERE project_id = ? "
                "ORDER BY position, created_at, id",
                (project_id,),
            ).fetchall()
        return {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "map_state": json.loads(row["map_state_json"]),
            "layers": [self._layer(layer) for layer in layers],
        }

    def update_project(self, project_id: str, *, name: str,
                       description: str, map_state: dict[str, Any]) -> dict[str, Any] | None:
        now = _utc_now()
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE projects SET name = ?, description = ?, map_state_json = ?, "
                "updated_at = ? WHERE id = ?",
                (name, description, json.dumps(map_state), now, project_id),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> dict[str, Any] | None:
        project = self.get_project(project_id)
        if project is None:
            return None
        with self._connection() as connection:
            connection.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        return project

    def add_layer(self, project_id: str, *, name: str, kind: str,
                  files: list[str], summary: dict[str, Any],
                  layer_id: str | None = None) -> dict[str, Any] | None:
        layer_id = layer_id or uuid.uuid4().hex
        now = _utc_now()
        with self._connection() as connection:
            project = connection.execute(
                "SELECT id FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if project is None:
                return None
            position = connection.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM project_layers "
                "WHERE project_id = ?", (project_id,),
            ).fetchone()[0]
            connection.execute(
                """INSERT INTO project_layers
                   (id, project_id, name, kind, files_json, summary_json,
                    position, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (layer_id, project_id, name, kind, json.dumps(files),
                 json.dumps(summary, default=str), position, now),
            )
        project = self.get_project(project_id)
        return next(layer for layer in project["layers"] if layer["id"] == layer_id)

    def update_layer(self, project_id: str, layer_id: str, *,
                     visible: bool, opacity: float, position: int) -> dict[str, Any] | None:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE project_layers SET visible = ?, opacity = ?, position = ? "
                "WHERE project_id = ? AND id = ?",
                (int(visible), opacity, position, project_id, layer_id),
            )
            if cursor.rowcount == 0:
                return None
        project = self.get_project(project_id)
        return next(layer for layer in project["layers"] if layer["id"] == layer_id)

    def remove_layer(self, project_id: str, layer_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM project_layers WHERE project_id = ? AND id = ?",
                (project_id, layer_id),
            ).fetchone()
            if row is None:
                return None
            layer = self._layer(row)
            connection.execute(
                "DELETE FROM project_layers WHERE project_id = ? AND id = ?",
                (project_id, layer_id),
            )
        return layer

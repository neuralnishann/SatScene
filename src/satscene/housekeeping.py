"""Workbench cache housekeeping: keep scratch directories small and useful.

The workbench writes timestamped scratch artifacts (tiled-classification
outputs, AOI imagery fetches, briefs, explanation overlays, uploads). Without
pruning these accumulate forever. This module implements a conservative
cleanup policy:

* keep the newest ``keep`` items of each rotating category,
* always protect paths that the active session references,
* never touch anything outside ``runs/workbench`` (and the known demo
  artifacts), and return a report of what was removed so the UI can show it.

Also owns the *last-session* persistence: a small JSON snapshot that lets the
Map workspace (and the agent chat) restore the most recent classification
after a server restart, instead of silently losing it.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

WORKBENCH_DIR = Path("runs/workbench")
LAST_SESSION_PATH = WORKBENCH_DIR / "last_session.json"
ROTATING_DIRS = ("tiles_*",)
ROTATING_FILES = ("brief_*.html",)
LIMITED_DIRS = {
    "aoi": 3,          # fetched imagery rasters
    "uploads": 6,      # user-uploaded rasters / second dates
    "explanations": 12,  # Grad-CAM overlays
}
MAX_AGE_DAYS = 14
_LAST_SESSION_TILE_CAP = 400
STUDIO_KEEP_AOI_RUNS = 3
STUDIO_KEEP_EXPORTS = 5
STUDIO_MAX_AGE_DAYS = 14
_STUDIO_AOI_DIRECTORY = re.compile(r"(?:aoi|area|compare)_[0-9a-f]{32}\Z")
_STUDIO_LEGACY_AOI_FILE = re.compile(r"aoi_[0-9]{13}\.tif\Z")
_STUDIO_EXPORT_PATTERNS = (
    "classify_*.csv",
    "eval_train_*.csv",
    "eval_valid_*.csv",
    "eval_test_*.csv",
    "batch_train_*.csv",
    "batch_valid_*.csv",
    "batch_test_*.csv",
)


def studio_usage(base: Path) -> dict[str, Any]:
    """Return storage usage for Studio-managed files without following links."""
    base = Path(base)
    if not base.is_dir() or base.is_symlink():
        return {"files": 0, "total_bytes": 0, "total_mb": 0.0}
    total_bytes = 0
    files = 0
    for entry in base.rglob("*"):
        if entry.is_file() and not entry.is_symlink():
            try:
                total_bytes += entry.stat().st_size
            except OSError:
                continue
            files += 1
    return {
        "files": files,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 1),
    }


def _studio_entry_size(entry: Path) -> tuple[int, int]:
    paths = [entry] if entry.is_file() else (
        path for path in entry.rglob("*") if path.is_file()
    )
    total_bytes = 0
    files = 0
    for path in paths:
        if path.is_symlink():
            continue
        try:
            total_bytes += path.stat().st_size
        except OSError:
            continue
        files += 1
    return total_bytes, files


def _remove_studio_entry(entry: Path) -> tuple[int, int]:
    if entry.is_symlink():
        return 0, 0
    size, files = _studio_entry_size(entry)
    if entry.is_dir():
        shutil.rmtree(entry)
    elif entry.is_file():
        entry.unlink()
    else:
        return 0, 0
    return size, files


def _studio_path_is_protected(path: Path, protected: set[Path]) -> bool:
    resolved = path.resolve()
    return any(
        resolved == item or resolved in item.parents or item in resolved.parents
        for item in protected
    )


def prune_studio(
    base: Path,
    *,
    keep_aoi: int = STUDIO_KEEP_AOI_RUNS,
    keep_exports: int = STUDIO_KEEP_EXPORTS,
    max_age_days: int = STUDIO_MAX_AGE_DAYS,
    protect: list[str | Path] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Bound generated Studio artifacts while preserving active analysis paths."""
    base = Path(base)
    if not base.is_dir() or base.is_symlink():
        return {"removed": [], "deleted_files": 0, "freed_mb": 0.0}
    if keep_aoi < 0 or keep_exports < 0 or max_age_days < 0:
        raise ValueError("Studio retention limits must be non-negative.")

    protected = {Path(item).resolve() for item in (protect or [])}
    protected_aoi_ids = {
        part for path in protected for part in path.parts
        if _STUDIO_AOI_DIRECTORY.fullmatch(part)
    }
    cutoff = (time.time() if now is None else now) - max_age_days * 86400
    removed: list[str] = []
    freed_bytes = 0
    deleted_files = 0

    def remove(entry: Path) -> None:
        nonlocal freed_bytes, deleted_files
        if _studio_path_is_protected(entry, protected):
            return
        size, files = _remove_studio_entry(entry)
        if files or not entry.exists():
            removed.append(str(entry))
            freed_bytes += size
            deleted_files += files

    aoi_groups: dict[str, list[Path]] = {}
    for category in ("aoi", "tiles"):
        directory = base / category
        if not directory.is_dir() or directory.is_symlink():
            continue
        for entry in directory.iterdir():
            if (entry.is_dir() and not entry.is_symlink()
                    and _STUDIO_AOI_DIRECTORY.fullmatch(entry.name)):
                aoi_groups.setdefault(entry.name, []).append(entry)
            elif (category == "aoi" and entry.is_file()
                  and not entry.is_symlink()
                  and _STUDIO_LEGACY_AOI_FILE.fullmatch(entry.name)):
                aoi_groups.setdefault(entry.name, []).append(entry)

    ordered_aoi = sorted(
        aoi_groups,
        key=lambda name: max(_mtime(path) for path in aoi_groups[name]),
        reverse=True,
    )
    retained_aoi = set(ordered_aoi[:keep_aoi]) | protected_aoi_ids
    for name, entries in aoi_groups.items():
        newest = max(_mtime(path) for path in entries)
        if name in retained_aoi and (newest >= cutoff or name in protected_aoi_ids):
            continue
        for entry in entries:
            remove(entry)

    for pattern in _STUDIO_EXPORT_PATTERNS:
        exports = sorted(
            (path for path in base.glob(pattern)
             if path.is_file() and not path.is_symlink()),
            key=_mtime,
            reverse=True,
        )
        for index, entry in enumerate(exports):
            if (_studio_path_is_protected(entry, protected)
                    or (index < keep_exports and _mtime(entry) >= cutoff)):
                continue
            remove(entry)

    return {
        "removed": removed,
        "deleted_files": deleted_files,
        "freed_mb": round(freed_bytes / 1e6, 1),
    }


def clear_studio_cache(base: Path) -> dict[str, Any]:
    """Delete Studio scratch files and uploads, but not saved model data."""
    base = Path(base)
    if not base.is_dir() or base.is_symlink():
        return {
            "deleted_files": 0, "deleted_uploads": 0, "freed_mb": 0.0,
        }

    removed: list[Path] = []
    for category in ("aoi", "tiles"):
        directory = base / category
        if not directory.is_dir() or directory.is_symlink():
            continue
        removed.extend(
            entry for entry in directory.iterdir()
            if entry.is_dir() and not entry.is_symlink()
            and _STUDIO_AOI_DIRECTORY.fullmatch(entry.name)
        )
        if category == "aoi":
            removed.extend(
                entry for entry in directory.iterdir()
                if entry.is_file() and not entry.is_symlink()
                and _STUDIO_LEGACY_AOI_FILE.fullmatch(entry.name)
            )

    for pattern in _STUDIO_EXPORT_PATTERNS:
        removed.extend(
            path for path in base.glob(pattern)
            if path.is_file() and not path.is_symlink()
        )

    for category in ("aoi_demo", "temporal_demo", "geodata"):
        directory = base / category
        if directory.is_dir() and not directory.is_symlink():
            removed.append(directory)

    upload_dir = base / "uploads"
    uploads = (
        [path for path in upload_dir.rglob("*")
         if path.is_file() and not path.is_symlink() and path.name != ".DS_Store"]
        if upload_dir.is_dir() and not upload_dir.is_symlink()
        else []
    )
    removed.extend(uploads)

    freed_bytes = 0
    deleted_files = 0
    deleted_uploads = len(uploads)
    for entry in removed:
        size, files = _remove_studio_entry(entry)
        freed_bytes += size
        deleted_files += files

    return {
        "deleted_files": deleted_files,
        "deleted_uploads": deleted_uploads,
        "freed_mb": round(freed_bytes / 1e6, 1),
    }


def _mtime(entry: Path) -> float:
    try:
        return entry.stat().st_mtime
    except OSError:
        return 0.0


def workbench_usage(base: Path | None = None) -> dict[str, Any]:
    """Size/count breakdown of the scratch tree for the UI."""
    base = Path(base or WORKBENCH_DIR)
    if not base.is_dir():
        return {"total_mb": 0.0, "categories": {}, "files": 0}
    categories: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    files = 0
    for entry in base.rglob("*"):
        if not entry.is_file():
            continue
        files += 1
        size = entry.stat().st_size
        total_bytes += size
        relative = entry.relative_to(base)
        category = relative.parts[0] if len(relative.parts) > 1 else "(root)"
        bucket = categories.setdefault(
            category, {"files": 0, "mb": 0.0, "newest": 0.0})
        bucket["files"] += 1
        bucket["mb"] += size / 1e6
        bucket["newest"] = max(bucket["newest"], _mtime(entry))
    return {
        "total_mb": round(total_bytes / 1e6, 1),
        "files": files,
        "categories": {
            name: {
                "files": bucket["files"],
                "mb": round(bucket["mb"], 1),
                "newest": bucket["newest"],
            }
            for name, bucket in sorted(categories.items(),
                                       key=lambda item: -item[1]["mb"])
        },
    }


def prune_workbench(base: Path | None = None, keep: int = 3,
                    protect: list[str | Path] | None = None,
                    max_age_days: int = MAX_AGE_DAYS) -> dict[str, Any]:
    """Apply the retention policy; returns removed paths and freed MB."""
    base = Path(base or WORKBENCH_DIR)
    protected = {str(Path(item).resolve()) for item in (protect or [])}
    removed: list[str] = []
    freed_bytes = 0

    def _remove(entry: Path) -> None:
        nonlocal freed_bytes
        resolved = str(entry.resolve())
        if resolved in protected or not entry.exists():
            return
        size = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file()) \
            if entry.is_dir() else entry.stat().st_size
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        removed.append(str(entry))
        freed_bytes += size

    if not base.is_dir():
        return {"removed": [], "freed_mb": 0.0}

    cutoff = time.time() - max_age_days * 86400

    # 1) rotating classification outputs and briefs: keep the newest N
    for pattern in ROTATING_DIRS:
        entries = sorted(base.glob(pattern), key=_mtime, reverse=True)
        for entry in entries[keep:]:
            _remove(entry)
    for pattern in ROTATING_FILES:
        entries = sorted(base.glob(pattern), key=_mtime, reverse=True)
        for entry in entries[keep:]:
            _remove(entry)

    # 2) capped directories: unconditionally keep only the newest N
    #    (stale files inside the cap are caught by the age sweep below)
    for name, cap in LIMITED_DIRS.items():
        directory = base / name
        if not directory.is_dir():
            continue
        entries = sorted(directory.iterdir(), key=_mtime, reverse=True)
        for entry in entries[cap:]:
            _remove(entry)

    # 3) stale uploads/scratch files past the age limit, wherever they are
    for entry in base.rglob("*"):
        if entry.is_file() and _mtime(entry) < cutoff:
            _remove(entry)

    return {"removed": removed,
            "freed_mb": round(freed_bytes / 1e6, 1)}


# ------------------------------------------------------- last-session store
def save_last_session(payload: dict[str, Any],
                      path: Path | None = None) -> Path:
    """Snapshot the latest classification for restore after a restart.

    ``payload`` needs ``raster``, ``aoi_key``, and ``summary``; tile rows are
    capped to keep the file small. Preview and source metadata ride along.
    """
    target = Path(path or LAST_SESSION_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    summary = dict(payload.get("summary") or {})
    rows = summary.get("tile_rows") or []
    if len(rows) > _LAST_SESSION_TILE_CAP:
        summary["tile_rows"] = rows[:_LAST_SESSION_TILE_CAP]
        summary["tiles_truncated"] = len(rows)
    snapshot = {
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "raster": payload.get("raster"),
        "aoi_key": payload.get("aoi_key"),
        "preview": payload.get("preview"),
        "aoi_source": payload.get("aoi_source"),
        "summary": summary,
    }
    target.write_text(json.dumps(snapshot), encoding="utf-8")
    return target


def load_last_session(path: Path | None = None) -> dict[str, Any] | None:
    """Return the stored snapshot when its raster still exists on disk."""
    target = Path(path or LAST_SESSION_PATH)
    if not target.is_file():
        return None
    try:
        snapshot = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raster = snapshot.get("raster")
    if not raster or not Path(raster).is_file():
        return None
    return snapshot


def clean_demo_artifacts(runs_dir: str | Path = "runs") -> list[str]:
    """Remove known one-off demo artifacts (keeps the demo AOI mosaic).

    Only deletes the specific files/dirs generated by earlier demos; anything
    unrecognized is left alone.
    """
    runs_dir = Path(runs_dir)
    targets = [
        "demo_batch_test.csv",
        "demo_workbench.satproj",
        "demo_cam_desert.png",
        "demo_cam_parking.png",
        "demo_tiles_aoi",
        "batch_convnextv2_tiny.csv",
    ]
    removed = []
    for name in targets:
        entry = runs_dir / name
        if entry.is_dir():
            shutil.rmtree(entry)
            removed.append(str(entry))
        elif entry.is_file():
            entry.unlink()
            removed.append(str(entry))
    return removed


def main(argv: list[str] | None = None) -> None:
    """Cache-cleanup CLI: prune workbench scratch and old demo artifacts.

    Example:
        python -m satscene.housekeeping --keep 3 --dry-run
    """
    import argparse

    parser = argparse.ArgumentParser(description="Clean workbench cache files")
    parser.add_argument("--keep", type=int, default=3,
                        help="how many newest items of each kind to keep")
    parser.add_argument("--max-age-days", type=int, default=MAX_AGE_DAYS)
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would be removed without deleting")
    parser.add_argument("--skip-demo", action="store_true",
                        help="do not remove old demo artifacts")
    args = parser.parse_args(argv)

    usage = workbench_usage()
    print(f"Workbench scratch: {usage['files']} files, {usage['total_mb']} MB")
    if args.dry_run:
        print("(dry run — nothing deleted)")
        return
    result = prune_workbench(keep=args.keep, max_age_days=args.max_age_days)
    removed = list(result["removed"])
    removed.extend(clean_demo_artifacts())
    after = workbench_usage()
    print(f"Removed {len(removed)} items, freed {result['freed_mb']} MB")
    print(f"Now: {after['files']} files, {after['total_mb']} MB")
    for entry in removed[:20]:
        print(f"  - {entry}")


if __name__ == "__main__":
    main()

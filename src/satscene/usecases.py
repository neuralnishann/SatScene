"""Domain use-case modules: turn tile-level predictions into decision support.

The 14 dataset classes map onto four analyst programs. Each use case groups
its classes, reuses the knowledge table's follow-up actions, and defines
flag rules evaluated against the class mix of one classification session
(a tiled AOI or a batch of images). Flags are *advisory*: they name what a
human should look at, they never gate predictions.

Metrics available to rules (computed by :func:`build_insight`):

* ``<class>_share``            — fraction of tiles/predictions of that class
* ``<group>_share``            — fraction belonging to a class group
* ``low_confidence_share``     — fraction below the confidence threshold
* ``<class>_mean_confidence``  — mean calibrated confidence of that class
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

from .knowledge import lookup

USE_CASES: dict[str, dict[str, Any]] = {
    "coastal_hydro": {
        "title": "Coastal & hydro monitoring",
        "focus": "Shoreline change, water-surface extent, flood-risk screening",
        "classes": ["Beach", "Lake", "River", "Port"],
        "groups": {"water": ["Lake", "River"], "coast": ["Beach", "Port"]},
        "flags": [
            {"metric": "water_share", "op": ">=", "value": 0.35, "level": "info",
             "message": "Water surfaces dominate this scene; prioritise extent change "
                        "and algal-bloom checks over land-use inventories."},
            {"metric": "River_share", "op": ">=", "value": 0.10, "level": "screen",
             "message": "A sizable river share was classified; check flood-risk "
                        "indicators and water quality downstream."},
            {"metric": "low_confidence_share", "op": ">=", "value": 0.25, "level": "review",
             "message": "More than a quarter of tiles are low-confidence; queue them "
                        "for analyst review before acting on this program."},
        ],
    },
    "urban_infrastructure": {
        "title": "Urban & infrastructure",
        "focus": "Built-up footprint, transport corridors, parking/port activity",
        "classes": ["City", "Highway", "Parking", "Railway", "Airport", "Port"],
        "groups": {"built": ["City", "Parking"], "transport": ["Highway", "Railway", "Airport"]},
        "flags": [
            {"metric": "built_share", "op": ">=", "value": 0.4, "level": "info",
             "message": "Built-up classes dominate; compare with a later acquisition "
                        "for growth screening."},
            {"metric": "transport_share", "op": ">=", "value": 0.2, "level": "info",
             "message": "Transport corridors are prominent; evaluate infrastructure "
                        "condition and maintenance needs."},
            {"metric": "City_mean_confidence", "op": "<", "value": 0.6, "level": "screen",
             "message": "City tiles are classified with low average confidence; "
                        "dense urban texture is easily confused at this resolution."},
        ],
    },
    "agriculture_vegetation": {
        "title": "Agriculture & vegetation",
        "focus": "Crop and grassland monitoring, canopy cover, desert-margin change",
        "classes": ["Agriculture", "Grassland", "Forest", "Desert"],
        "groups": {"vegetated": ["Agriculture", "Grassland", "Forest"]},
        "flags": [
            {"metric": "vegetated_share", "op": ">=", "value": 0.5, "level": "info",
             "message": "Vegetated classes dominate; schedule NDVI/seasonality "
                        "monitoring for crop-health tracking."},
            {"metric": "Desert_share", "op": ">=", "value": 0.3, "level": "screen",
             "message": "Desert-like appearance is frequent; consider dust exposure "
                        "and solar-farm siting rules for this margin."},
        ],
    },
    "hazard": {
        "title": "Hazard screening",
        "focus": "Flood-prone water features, slope-stability terrain, sparse cover",
        "classes": ["River", "Lake", "Mountain", "Desert", "Grassland"],
        "groups": {"water": ["River", "Lake"], "steep": ["Mountain"]},
        "flags": [
            {"metric": "steep_share", "op": ">=", "value": 0.25, "level": "screen",
             "message": "Mountain terrain is prominent; assess slope stability and "
                        "landslide susceptibility from DEM derivatives."},
            {"metric": "water_share", "op": ">=", "value": 0.2, "level": "screen",
             "message": "Permanent water is present; keep flood-risk indicators "
                        "active for this area."},
            {"metric": "low_confidence_share", "op": ">=", "value": 0.3, "level": "review",
             "message": "Low-confidence share is high; hazard screening needs manual "
                        "verification before any alert."},
        ],
    },
}

_OPERATORS: dict[str, Callable[[float, float], bool]] = {
    ">=": lambda left, right: left >= right,
    "<": lambda left, right: left < right,
}


def normalize_rows(rows: Iterable[Any]) -> list[dict[str, Any]]:
    """Accept geo tile rows or engine decision reports; yield common fields."""
    common = []
    for row in rows:
        if hasattr(row, "get"):  # plain mapping
            if "predicted_class" in row and "confidence" in row:
                common.append({
                    "predicted_class": row["predicted_class"],
                    "confidence": float(row["confidence"]),
                    "low_confidence": bool(row.get("low_confidence", False)),
                })
                continue
        report = dict(row) if hasattr(row, "keys") else row
        if isinstance(report, dict) and "predicted_class" in report:
            common.append({
                "predicted_class": report["predicted_class"],
                "confidence": float(report["confidence"]),
                "low_confidence": bool(report.get("low_confidence", False)),
            })
    return common


def build_insight(rows: Iterable[Any], use_case_key: str,
                  threshold: float | None = None) -> dict[str, Any]:
    """Compute program metrics, evaluate flag rules, and attach follow-ups.

    ``rows`` are geo tile rows or engine decision reports. When ``threshold``
    is given it recomputes the low-confidence share instead of trusting the
    stored flag, so the brief can explore different operating points.
    """
    if use_case_key not in USE_CASES:
        raise ValueError(f"Unknown use case {use_case_key!r}; "
                         f"available: {sorted(USE_CASES)}")
    program = USE_CASES[use_case_key]
    items = normalize_rows(rows)
    total = len(items)
    if total == 0:
        raise ValueError("No predictions supplied for the use-case insight")

    metrics: dict[str, float] = {}
    counts: dict[str, int] = {}
    confidences: dict[str, list[float]] = {}
    low_confidence = 0
    for item in items:
        name = item["predicted_class"]
        counts[name] = counts.get(name, 0) + 1
        confidences.setdefault(name, []).append(item["confidence"])
        if threshold is not None:
            low_confidence += item["confidence"] < threshold
        else:
            low_confidence += item["low_confidence"]
    for name, count in counts.items():
        metrics[f"{name}_share"] = count / total
        metrics[f"{name}_mean_confidence"] = sum(confidences[name]) / count
    metrics["low_confidence_share"] = low_confidence / total
    for group, classes in program["groups"].items():
        metrics[f"{group}_share"] = sum(counts.get(name, 0) for name in classes) / total

    flags = []
    for rule in program["flags"]:
        value = metrics.get(rule["metric"])
        if value is None:
            continue
        if _OPERATORS[rule["op"]](value, rule["value"]):
            flags.append({
                "level": rule["level"],
                "metric": rule["metric"],
                "observed": round(value, 4),
                "message": rule["message"],
            })

    actions = []
    for name in program["classes"]:
        if counts.get(name):
            title, follow_up = lookup(name)
            actions.append({
                "class": name,
                "tiles": counts[name],
                "share": round(counts[name] / total, 4),
                "title": title,
                "suggested_follow_up": follow_up,
            })
    actions.sort(key=lambda entry: -entry["tiles"])

    return {
        "use_case": use_case_key,
        "title": program["title"],
        "focus": program["focus"],
        "n": total,
        "counts": counts,
        "metrics": {key: round(value, 4) for key, value in metrics.items()},
        "flags": flags,
        "actions": actions,
    }

"""AOI brief generator: a self-contained HTML decision-support report.

Renders the outcome of one classification session (tiled GeoTIFF or batch)
as a single HTML file: provenance, class mix with palette swatches,
use-case metrics and flags, suggested follow-up actions, flagged tiles,
and the standing limitations. The report is advisory — it names what a
human should verify, never asserts ground truth.

``jinja2`` is a transitive dependency of Streamlit, so the template keeps
escaping on by default; the preview image is embedded as a base64 data URI.
"""
from __future__ import annotations

import base64
import html as _html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SatScene brief · {{ title }}</title>
<style>
  body { font-family: -apple-system, 'Segoe UI', sans-serif; margin: 2rem auto;
         max-width: 900px; color: #14222e; line-height: 1.45; }
  h1 { font-size: 1.5rem; margin-bottom: 0; }
  h2 { font-size: 1.1rem; margin-top: 1.8rem; border-bottom: 1px solid #dde4ea; padding-bottom: 4px; }
  .meta { color: #5b6b78; font-size: 0.85rem; }
  table { border-collapse: collapse; width: 100%; font-size: 0.85rem; margin-top: 0.6rem; }
  th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid #e8edf2; }
  th { background: #f4f7fa; }
  .swatch { display: inline-block; width: 12px; height: 12px; border-radius: 3px;
            margin-right: 6px; vertical-align: middle; border: 1px solid #c9d2da; }
  .flag { border-left: 4px solid #e0a437; background: #fdf6e7; padding: 8px 12px;
          margin: 8px 0; font-size: 0.9rem; }
  .flag.review { border-color: #c04c3c; background: #faeae7; }
  .flag.info { border-color: #3d7ea6; background: #eaf3f9; }
  .limitations { font-size: 0.8rem; color: #5b6b78; background: #f4f7fa;
                 padding: 10px 14px; border-radius: 8px; }
  img.preview { max-width: 100%; border: 1px solid #dde4ea; border-radius: 8px; }
</style>
</head>
<body>
<h1>{{ title }}</h1>
<p class="meta">{{ focus }} · generated {{ generated_at }} · {{ n }} classified {{ units }}</p>

<h2>Provenance</h2>
<table>
  <tr><th>Run</th><td>{{ run }}</td></tr>
  <tr><th>Model</th><td>{{ model_name }}</td></tr>
  <tr><th>Calibration temperature</th><td>{{ temperature or "not recorded" }}</td></tr>
  <tr><th>Low-confidence threshold</th><td>{{ threshold }}</td></tr>
{% if location %}<tr><th>AOI/location</th><td>{{ location }}</td></tr>{% endif %}
{% if source %}<tr><th>Imagery source</th><td>{{ source }}</td></tr>{% endif %}
{% if attribution %}<tr><th>Attribution</th><td>{{ attribution }}</td></tr>{% endif %}
{% if crs %}<tr><th>CRS</th><td>{{ crs }}</td></tr>{% endif %}
{% if width and height %}<tr><th>Raster dimensions</th><td>{{ width }} × {{ height }}</td></tr>{% endif %}
{% if tile_size %}<tr><th>Tile size / stride</th><td>{{ tile_size }} / {{ stride }}</td></tr>{% endif %}
{% if raster %}<tr><th>Source raster</th><td>{{ raster }}</td></tr>{% endif %}
</table>

<h2>Class mix</h2>
<table>
  <tr><th>Class</th><th>{{ units|capitalize }}</th><th>Share</th><th>Mean confidence</th></tr>
{% for row in class_rows %}
  <tr><td><span class="swatch" style="background: rgb{{ row.color }}"></span>{{ row.name }}</td>
      <td>{{ row.count }}</td><td>{{ row.share }}</td><td>{{ row.mean_confidence }}</td></tr>
{% endfor %}
</table>
{% if is_tiled %}
<p class="meta">Class shares are based on tile predictions, not pixel or land-area percentages.</p>
{% endif %}

{% if insight.title %}
<h2>Use-case assessment — {{ insight.title }}</h2>
<p class="meta">{{ insight.focus }}</p>
{% for flag in insight.flags %}
  <div class="flag {{ flag.level }}"><strong>[{{ flag.level }}]</strong> {{ flag.message }}
    <span class="meta">({{ flag.metric }} = {{ flag.observed }})</span></div>
{% else %}
  <p>No flag rules triggered for this class mix.</p>
{% endfor %}

{% if insight.actions %}
<h2>Suggested follow-ups</h2>
<table>
  <tr><th>Class</th><th>Units</th><th>Analyst follow-up</th></tr>
{% for action in insight.actions %}
  <tr><td>{{ action.title }}</td><td>{{ action.tiles }}</td>
      <td>{{ action.suggested_follow_up }}</td></tr>
{% endfor %}
</table>
{% endif %}
{% endif %}

{% if flagged_rows %}
<h2>Flagged {{ units }} ({{ flagged_rows|length }} shown)</h2>
<table>
  <tr><th>Location / image</th><th>Predicted</th><th>Confidence</th></tr>
{% for row in flagged_rows %}
  <tr><td>{{ row.location }}</td><td>{{ row.predicted_class }}</td>
      <td>{{ row.confidence }}</td></tr>
{% endfor %}
</table>
{% endif %}

{% if preview_data_uri %}
<h2>Quick look</h2>
<img class="preview" src="{{ preview_data_uri }}" alt="Classification preview">
{% endif %}

<h2>Limitations</h2>
<div class="limitations">
  Predictions come from one fine-tuned checkpoint with proxy image-level labels
  and a single training seed; they are decision support, not measurements.
{% if is_tiled %}
  Each tile receives one scene-level label; this is not pixel-level segmentation.
  Tile shares are not land-area estimates, and the thematic GeoTIFF paints each
  tile with its predicted label.
{% endif %}
  Confidence values are softmax outputs of the model, temperature-adjusted when
  a validation-fitted temperature is recorded; a high confidence is not a
  calibrated probability of correctness. Imagery acquisition dates may be
  unavailable. Verify flagged units before acting.
</div>
</body>
</html>
"""


def render_brief(
    summary: dict[str, Any],
    insight: dict[str, Any] | None = None,
    use_case_key: str | None = None,
    preview_png: str | Path | None = None,
    threshold: float = 0.5,
) -> str:
    """Render the HTML brief for one classification summary.

    ``summary`` is a :func:`satscene.geo.classify_raster` result (which has
    tile rows and provenance) or a minimal mapping with ``per_class``,
    ``tiles``/``n``, and ``run``/``model_name``. When ``insight`` is omitted
    but ``use_case_key`` is given, the insight is computed here.
    """
    from .usecases import USE_CASES, build_insight

    tile_rows = summary.get("tile_rows") or []
    n = int(summary.get("tiles") or summary.get("n") or len(tile_rows))
    per_class: dict[str, int] = dict(summary.get("per_class") or {})
    if not per_class and tile_rows:
        for row in tile_rows:
            name = row["predicted_class"]
            per_class[name] = per_class.get(name, 0) + 1

    confidences: dict[str, list[float]] = {}
    low_share_rows = 0
    for row in tile_rows:
        confidences.setdefault(row["predicted_class"], []).append(row["confidence"])
        low_share_rows += bool(row.get("low_confidence"))
    total_rows = len(tile_rows)

    from .geo import CLASS_COLORS

    class_rows = []
    for name, count in sorted(per_class.items(), key=lambda item: -item[1]):
        share = count / n if n else 0.0
        if tile_rows and confidences.get(name):
            mean_confidence = f"{sum(confidences[name]) / len(confidences[name]):.3f}"
        elif total_rows:
            mean_confidence = "n/a"
        else:
            mean_confidence = "n/a"
        class_rows.append({
            "name": _html.escape(name),
            "count": count,
            "share": f"{share:.1%}",
            "mean_confidence": mean_confidence,
            "color": CLASS_COLORS.get(name, (200, 200, 200)),
        })

    if insight is None and use_case_key:
        source_rows = tile_rows or [
            {"predicted_class": name, "confidence": threshold, "low_confidence": False}
            for name, count in per_class.items() for _ in range(count)
        ]
        insight = build_insight(source_rows, use_case_key, threshold=threshold)
    if insight is None:
        insight = {"title": "", "focus": "", "flags": [], "actions": []}

    flagged_rows = [
        {
            "location": (
                f"tile ({row['col']},{row['row']}) at "
                f"({row['center_x']:.5f}, {row['center_y']:.5f})"
                if "center_x" in row else Path(row.get("image", "?")).name
            ),
            "predicted_class": row["predicted_class"],
            "confidence": f"{row['confidence']:.3f}",
        }
        for row in tile_rows
        if row.get("low_confidence")
    ][:10]

    preview_data_uri = None
    if preview_png is not None and Path(preview_png).is_file():
        encoded = base64.b64encode(Path(preview_png).read_bytes()).decode()
        preview_data_uri = f"data:image/png;base64,{encoded}"

    report = summary.get("run") or summary.get("run_name") or "unknown run"
    is_tiled = bool(tile_rows) and all(
        "col" in row and "row" in row for row in tile_rows
    )
    provenance = summary.get("provenance") or {}
    location = summary.get("location")
    template_context = {
        "title": (
            insight.get("title")
            or (f"AOI briefing — {location}" if location
                else "SatScene classification brief")
        ),
        "focus": insight.get("focus") or (
            "Tile-level scene classification summary" if is_tiled
            else "Image-level classification summary"
        ),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n": n,
        "units": "tiles" if is_tiled else "images",
        "is_tiled": is_tiled,
        "run": _html.escape(str(report)),
        "model_name": _html.escape(str(summary.get("model_name", ""))),
        "temperature": summary.get("temperature"),
        "threshold": threshold,
        "location": location,
        "source": provenance.get("source"),
        "attribution": provenance.get("attribution"),
        "crs": summary.get("crs"),
        "width": summary.get("width"),
        "height": summary.get("height"),
        "tile_size": summary.get("tile_size"),
        "stride": summary.get("stride"),
        "raster": _html.escape(str(summary["raster"])) if summary.get("raster") else None,
        "class_rows": class_rows,
        "insight": insight,
        "flagged_rows": flagged_rows,
        "preview_data_uri": preview_data_uri,
    }

    from jinja2 import Environment

    environment = Environment(autoescape=True)
    return environment.from_string(TEMPLATE).render(**template_context)


def write_brief(summary: dict[str, Any], output_path: str | Path,
                **kwargs: Any) -> Path:
    """Render and write the brief; returns the written path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_brief(summary, **kwargs), encoding="utf-8")
    return output_path

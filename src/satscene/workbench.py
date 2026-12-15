"""SatScene Workbench: a local analyst GUI for batch and georeferenced inference.

Launch from the repository root with::

    python -m satscene.workbench            # starts the Streamlit server

The workbench has four areas:

* **Project**    — open a ``.satproj`` file, inspect its contents and class mix.
* **Batch**      — classify uploaded images with any registered run; review
                   ranked predictions with calibrated confidence; export CSV.
* **Map (AOI)**  — upload a GeoTIFF, run tiled classification, and overlay the
                   thematic class layer and confidence raster on a Leaflet map,
                   with class highlighting, a full 14-class legend, and a
                   click-to-inspect tile viewer.
* **Review**     — accept / correct / reject flagged predictions; export the
                   corrected-label manifest for future retraining.

The UI is a thin layer over :mod:`satscene.engine`, :mod:`satscene.geo`,
:mod:`satscene.registry`, and :mod:`satscene.project`; it stores no model
logic of its own.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from satscene.engine import ScenePredictor
from satscene.geo import (CLASS_COLORS, IMAGERY_SOURCES, bbox_from_geojson,
                          classify_raster, fetch_aoi_raster)
from satscene.housekeeping import (
    clean_demo_artifacts,
    load_last_session,
    prune_workbench,
    save_last_session,
    workbench_usage,
)
from satscene.project import SceneProject, collect_image_paths

st.set_page_config(page_title="SatScene Workbench", page_icon="🛰️", layout="wide")

WORK_DIR = Path("runs/workbench")
_HEX = {name: "#%02x%02x%02x" % color for name, color in CLASS_COLORS.items()}


@st.cache_resource(show_spinner="Loading checkpoint…")
def get_predictor(run_name: str) -> ScenePredictor:
    return ScenePredictor(run_name)


@st.cache_resource(show_spinner=False)
def get_local_runner(model_path: str):
    """Load (and cache) the on-device agentic model from its project path."""
    from satscene.agentic import LocalModelRunner, load_local_config

    config = load_local_config()
    config["model_path"] = model_path
    return LocalModelRunner(config)


def _run_options() -> list[str]:
    from satscene.registry import list_models

    return [
        record["name"]
        for record in list_models("runs")
        if "error" not in record
    ]


def _project_path_input() -> Path:
    default = WORK_DIR / "workbench.satproj"
    value = st.text_input("Project file (.satproj)", str(default))
    return Path(value)


def _safe_project(path: Path) -> SceneProject:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    return SceneProject(path, create=not path.is_file())


def _hero() -> None:
    """Gradient application banner with the full 14-class palette."""
    dots = "".join(
        f'<span title="{name}" style="display:inline-block;width:13px;height:13px;'
        f'border-radius:4px;background:rgb{color};margin:0 3px;'
        f'box-shadow:0 1px 4px rgba(0,0,0,.4);"></span>'
        for name, color in CLASS_COLORS.items()
    )
    st.html(
        f"""
        <div style="border-radius:18px; padding:20px 26px; margin-bottom:10px;
                    background:linear-gradient(115deg,#0e2a47 0%,#14406b 42%,#0d5c46 100%);
                    color:#eaf3fb; border:1px solid #23405c;">
          <div style="font-size:11px; letter-spacing:.2em; text-transform:uppercase;
                      color:#7fc4f5; font-weight:700;">satellite scene intelligence</div>
          <div style="font-size:29px; font-weight:800; margin:6px 0 7px;">
              🛰️ SatScene Workbench</div>
          <div style="font-size:13.5px; color:#c9dcec; max-width:820px; line-height:1.5;">
              Batch classification, georeferenced AOI mapping, Grad-CAM explanations,
              and analyst review — powered by the recorded comparison checkpoints.</div>
          <div style="margin-top:12px;">{dots}</div>
        </div>
        """,
    )


def _chip(name: str, suffix: str | None = None) -> str:
    """Small colored class chip as inline HTML for st.markdown."""
    rgb = CLASS_COLORS.get(name, (200, 200, 200))
    label = f"{name} · {suffix}" if suffix else name
    return (
        f'<span style="background:rgba({rgb[0]},{rgb[1]},{rgb[2]},.18);'
        f'color:rgb{rgb};border:1px solid rgb{rgb};border-radius:999px;'
        f'padding:2px 10px;font-size:12px;font-weight:600;white-space:nowrap;">{label}</span>'
    )


def _class_mix_chart(per_class: dict[str, int], class_names: list[str],
                     height: int = 260) -> "alt.Chart":
    """All-14-classes bar chart colored by the shared palette (absent = zero)."""
    import altair as alt

    data = pd.DataFrame({
        "class": class_names,
        "tiles": [int(per_class.get(name, 0)) for name in class_names],
    })
    palette = [_HEX.get(name, "#c8c8c8") for name in class_names]
    return (
        alt.Chart(data)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("class:N", sort=list(class_names),
                    axis=alt.Axis(labelAngle=40, labelFontSize=10)),
            y=alt.Y("tiles:Q", title="classified units"),
            color=alt.Color("class:N", scale=alt.Scale(domain=list(class_names),
                                                       range=palette), legend=None),
            tooltip=[alt.Tooltip("class:N", title="class"),
                     alt.Tooltip("tiles:Q", title="units")],
        )
        .properties(height=height)
    )


# ------------------------------------------------------------------- pages
def page_dashboard() -> None:
    st.markdown("## :material/space_dashboard: Dashboard")
    st.caption("Everything at a glance: your models, the latest session, "
               "project statistics — and the fastest way to start an analysis.")

    # ---- quick start: one upload zone routes to the right workspace --------
    st.subheader(":material/upload: Quick start")
    kind = st.segmented_control(
        "Data type", ("GeoTIFF raster", "GeoJSON AOI", "Image batch"),
        key="quickstart_kind")
    uploaded = st.file_uploader(
        "Drop a file",
        type={"GeoTIFF raster": ["tif", "tiff"],
              "GeoJSON AOI": ["geojson", "json"],
              "Image batch": ["jpg", "jpeg", "png"]}[kind or "GeoTIFF raster"],
        key="quickstart_upload",
        accept_multiple_files=kind == "Image batch",
    )
    go_to = None
    if uploaded:
        if kind == "GeoTIFF raster":
            destination = WORK_DIR / "uploads" / uploaded[0].name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(uploaded[0].getvalue())
            st.session_state["aoi_source"] = {
                "path": str(destination), "kind": "uploaded GeoTIFF", "meta": {}}
            go_to = "Analysis (AOI)"
            st.success(f"Raster ready: {uploaded[0].name}")
        elif kind == "GeoJSON AOI":
            try:
                data = json.loads(uploaded[0].getvalue())
                bbox = bbox_from_geojson(data)
                st.session_state["pending_geojson_bbox"] = bbox
                go_to = "Analysis (AOI)"
                st.success(f"AOI bounding box: {[round(v, 4) for v in bbox]}")
            except Exception as error:
                st.error(f"Could not parse GeoJSON: {error}")
        else:
            stash = WORK_DIR / "uploads" / "batch_queue"
            stash.mkdir(parents=True, exist_ok=True)
            for upload in uploaded:
                (stash / upload.name).write_bytes(upload.getvalue())
            st.success(f"{len(uploaded)} image(s) queued for batch classification.")
            go_to = "Batch"
    left_go, _spacer = st.columns([1, 3])
    if go_to and left_go.button(f"Continue in {go_to}", icon=":material/arrow_forward:",
                                type="primary"):
        st.session_state["nav"] = go_to
        if st.session_state.get("pending_geojson_bbox"):
            # auto-fetch imagery for the GeoJSON AOI on arrival
            st.session_state["auto_fetch_geojson"] = True
        st.rerun()

    # ---- KPIs ---------------------------------------------------------------
    st.subheader(":material/monitoring: Overview")
    runs = [record for record in _registry_records()]
    best = max((r for r in runs if (r.get("validation") or {}).get("macro_f1")),
               key=lambda r: r["validation"]["macro_f1"], default=None)
    active = st.session_state.get("project_path", str(WORK_DIR / "workbench.satproj"))
    project_counts = {}
    corrections = 0
    if Path(active).is_file():
        with _safe_project(Path(active)) as project:
            info = project.info()
            project_counts = project.class_counts()
            corrections = info["counts"]["corrections"]
            predictions = info["counts"]["predictions"]
    else:
        predictions = 0
    usage = workbench_usage()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(":material/satellite_alt: Recorded runs", len(runs))
    k2.metric(":material/psychology: Predictions in project", predictions)
    k3.metric(":material/how_to_reg: Analyst corrections", corrections)
    k4.metric(":material/database: Scratch", f"{usage['total_mb']} MB")
    if best:
        st.caption(f":material/star: Strongest recorded run: **{best['name']}** "
                   f"({best['model_name']}, validation macro-F1 "
                   f"{best['validation']['macro_f1']:.3f}) — auto-selected by default.")

    col_mix, col_runs = st.columns([2, 3])
    with col_mix:
        st.markdown("**Project class mix**")
        _class_mix_chart(project_counts, _all_class_names(), height=240)
    with col_runs:
        st.markdown("**Recorded runs — validation scores**")
        if runs:
            import altair as alt
            import pandas as pd

            runs_df = pd.DataFrame([
                {"run": r["name"],
                 "macro-F1": r["validation"].get("macro_f1") or 0,
                 "accuracy": r["validation"].get("accuracy") or 0,
                 "balanced": r["validation"].get("balanced_accuracy") or 0}
                for r in runs
            ])
            chart = alt.Chart(runs_df).transform_fold(
                ["macro-F1", "accuracy", "balanced"], as_=["metric", "value"]
            ).mark_bar(cornerRadius=2).encode(
                x=alt.X("run:N", sort=list(runs_df["run"]),
                        axis=alt.Axis(labelAngle=25, labelFontSize=9)),
                y=alt.Y("value:Q", title="score", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("metric:N",
                                legend=alt.Legend(orient="top")),
                tooltip=["run:N", "metric:N", "value:Q"],
            ).properties(height=240)
            st.altair_chart(chart)
        else:
            st.caption("No runs recorded yet.")

    # ---- recent session -------------------------------------------------------
    st.subheader(":material/history: Latest session")
    snapshot = load_last_session()
    if snapshot:
        summary = snapshot.get("summary") or {}
        c1, c2, c3 = st.columns(3)
        c1.metric("Tiles", summary.get("tiles", 0))
        c2.metric("Run", summary.get("run", "—"))
        c3.metric("Saved at", snapshot.get("saved_at", "—"))
        st.caption(f"Raster: `{snapshot.get('raster')}` — available in "
                   "Analysis (AOI) after a restart.")
    else:
        st.caption("No classification session yet — start from Quick start or "
                   "the Analysis workspace.")


def _registry_records() -> list[dict]:
    """Error-free records that also carry validation metrics."""
    from satscene.registry import list_models

    return [record for record in list_models("runs")
            if "error" not in record and record.get("validation")]


def page_project() -> None:
    st.markdown("## :material/folder_open: Project")
    path = _project_path_input()
    if st.button("Open / create project"):
        st.session_state["project_path"] = str(path)
    active = Path(st.session_state.get("project_path", str(path)))
    st.caption(f"Active project: `{active}`")
    with _safe_project(active) as project:
        info = project.info()
        col1, col2, col3 = st.columns(3)
        col1.metric(":material/image: Images", info["counts"]["images"])
        col2.metric(":material/psychology: Predictions", info["counts"]["predictions"])
        col3.metric(":material/how_to_reg: Corrections", info["counts"]["corrections"])
        if info["runs"]:
            st.subheader("Sessions by run")
            st.dataframe(
                [{"run": r["run"], "model": r["model_name"], "predictions": r["predictions"]}
                 for r in info["runs"]],
                width="stretch",
                hide_index=True,
            )
        st.subheader("Predicted class mix")
        _class_mix_chart(project.class_counts(),
                         _all_class_names(), height=230).interactive()

    st.subheader(":material/cleaning_services: Storage & cache")
    usage = workbench_usage()
    u1, u2 = st.columns(2)
    u1.metric("Scratch size", f"{usage['total_mb']} MB")
    u2.metric("Files", usage["files"])
    if usage["categories"]:
        st.dataframe([
            {"folder": name, "files": bucket["files"], "size (MB)": bucket["mb"]}
            for name, bucket in usage["categories"].items()
        ], width="stretch", hide_index=True)
    clean_cols = st.columns(2)
    if clean_cols[0].button("Clean up cache files", icon=":material/cleaning_services:",
                            help="Keeps the newest tiling outputs, briefs, AOI "
                                 "fetches, and explanations; removes the rest "
                                 "and anything older than 14 days."):
        result = prune_workbench()
        st.success(f"Removed {len(result['removed'])} items, "
                   f"freed {result['freed_mb']} MB.")
    if clean_cols[1].button("Remove old demo artifacts",
                            help="Deletes one-off demo outputs under runs/ "
                                 "(the demo AOI mosaic is kept)."):
        removed = clean_demo_artifacts()
        st.success(f"Removed {len(removed)} demo artifacts.") if removed else             st.info("Nothing to remove.")


def _analysis_model_options() -> tuple[list[str], dict[str, str]]:
    """Sidebar model options: Auto first, then every recorded run."""
    runs = _run_options()
    options = ["Auto — best validation macro-F1"] + runs
    return options, {option: option for option in options}


def _resolved_run() -> tuple[str, str | None]:
    """Resolve the sidebar model choice (with auto switching) to a run name."""
    runs = _run_options()
    if not runs:
        raise FileNotFoundError("No runs with checkpoints found under runs/.")
    choice = st.session_state.get("analysis_model", "Auto — best validation macro-F1")
    if not choice.startswith("Auto"):
        return choice, None
    from satscene.registry import auto_select_run

    try:
        record, reason = auto_select_run("runs")
        if record["name"] not in runs:
            raise FileNotFoundError
        return record["name"], reason
    except FileNotFoundError:
        return runs[0], None


def _all_class_names() -> list[str]:
    """Canonical 14-class order, from the registry without loading weights."""
    from satscene.registry import list_models

    for record in list_models("runs"):
        if record.get("class_names"):
            return record["class_names"]
    return list(CLASS_COLORS)


def page_batch() -> None:
    st.markdown("## :material/photo_library: Batch classification")
    runs = _run_options()
    if not runs:
        st.warning("No runs with checkpoints found under runs/.")
        return
    run_name, auto_reason = _resolved_run()
    if auto_reason:
        st.caption(f":material/auto_awesome: Auto-selected `{run_name}` ({auto_reason})")
    threshold = st.slider("Low-confidence threshold", 0.0, 1.0, 0.5, 0.05)
    uploads = st.file_uploader(
        "Upload images (JPEG/PNG)", type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
    if not uploads:
        st.caption("…or classify a folder already on disk:")
        disk_dir = st.text_input("Directory on disk", "data/Remote Sensing Data.v2i.yolov8/test/images")
        if disk_dir and Path(disk_dir).is_dir() and st.button("Classify directory"):
            paths = collect_image_paths(disk_dir, recursive=True)[:100]
            uploads = [_DiskFile(path) for path in paths]
    if not uploads:
        return

    predictor = get_predictor(run_name)
    predictor.low_confidence = threshold
    temp_dir = Path(tempfile.mkdtemp(prefix="workbench_batch_"))
    saved = []
    for upload in uploads:
        path = temp_dir / upload.name
        path.write_bytes(upload.getvalue())
        saved.append(path)

    progress = st.progress(0.0, text="Classifying…")
    reports = []
    for index, report in enumerate(predictor.predict_batch([str(p) for p in saved]), start=1):
        reports.append(report)
        progress.progress(index / len(saved), text=f"{index}/{len(saved)}")

    st.success(f"Classified {len(reports)} images · run `{run_name}`")
    flagged = 0
    rows = []
    for report in reports:
        flagged += report["low_confidence"]
        rows.append({
            "image": Path(report["image"]).name,
            "prediction": report["predicted_class"],
            "confidence": round(report["confidence"], 4),
            "raw": round(report["raw_confidence"], 4),
            "flagged": report["low_confidence"],
            "top3": ", ".join(f"{n} ({p:.2f})" for n, p in report["top_k"]),
        })
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption(f"{flagged} images below the {threshold:.2f} threshold are flagged for review.")

    st.markdown("**Predictions by class**")
    per_class: dict[str, int] = {}
    for report in reports:
        per_class[report["predicted_class"]] = per_class.get(report["predicted_class"], 0) + 1
    chips = " ".join(
        _chip(name, str(count)) for name, count in
        sorted(per_class.items(), key=lambda item: -item[1])
    )
    st.markdown(chips, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    col1.download_button("Download CSV", _rows_to_csv(rows),
                         "batch_predictions.csv", "text/csv")
    if col2.button("Save session to project"):
        active = Path(st.session_state.get("project_path", str(WORK_DIR / "workbench.satproj")))
        with _safe_project(active) as project:
            for report in reports:
                image_id = project.record_image(report["image"], source=f"workbench:{run_name}")
                project.record_prediction(image_id, report)
        st.success(f"Recorded {len(reports)} predictions in {active}")

    st.subheader("Prediction gallery")
    per_row = 4
    for start in range(0, min(len(saved), 24), per_row):
        columns = st.columns(per_row)
        for column, (path, report) in zip(columns, list(zip(saved, reports))[start:start + per_row]):
            column.image(str(path), use_container_width=True)
            column.markdown(
                _chip(report["predicted_class"], f"{report['confidence']:.2f}"
                      + ("  ⚠️" if report["low_confidence"] else "")),
                unsafe_allow_html=True,
            )

    _analysis_section(predictor, reports, saved)


def _analysis_section(predictor, reports: list[dict], saved: list[Path]) -> None:
    """Abstention curve and optional Grad-CAM overlays for the classified batch."""
    from satscene.engine import risk_coverage_rows

    st.subheader("Selective prediction (abstention)")
    curve = risk_coverage_rows(reports)
    if curve:
        labeled = any(report.get("true_class") for report in reports)
        chart = {str(row["coverage"]): row["mean_confidence"] for row in curve}
        if labeled:
            chart = {str(row["coverage"]): (row["accuracy"] or 0) for row in curve}
        st.line_chart(chart, x_label="Coverage (share retained)",
                      y_label="Accuracy" if labeled else "Mean confidence", color="#58bef5")
        st.caption(
            "Operating points when the lowest-confidence predictions are deferred "
            "for review (abstained) instead of accepted."
        )

    st.subheader("Explanations (Grad-CAM)")
    flagged = [report for report in reports if report["low_confidence"]] or reports[:3]
    if not flagged:
        return
    if not st.button(f"Explain {min(len(flagged), 6)} image(s)",
                     icon=":material/psychology:"):
        st.caption("Compute Grad-CAM overlays for the flagged images (up to six) "
                   "to see which regions drove each prediction.")
        return
    from satscene.explain import explain_image

    path_by_image = {report["image"]: path for path, report in zip(saved, reports)}
    explain_dir = WORK_DIR / "explanations"
    explain_dir.mkdir(parents=True, exist_ok=True)
    progress = st.progress(0.0, text="Computing Grad-CAM…")
    columns = st.columns(3)
    for index, report in enumerate(flagged[:6]):
        path = path_by_image[report["image"]]
        try:
            result = explain_image(predictor, report["image"],
                                   str(explain_dir / f"cam_{Path(path).stem}.png"))
            columns[index % 3].image(result["overlay"], width="stretch")
            columns[index % 3].markdown(
                _chip(result["predicted_class"], f"{result['confidence']:.2f}"),
                unsafe_allow_html=True,
            )
        except Exception as error:
            st.warning(f"Explanation unavailable for {Path(report['image']).name}: {error}")
        progress.progress((index + 1) / min(len(flagged), 6))
    progress.progress(1.0, text="Done")


class _DiskFile:
    """Minimal file-like wrapper so disk paths share the upload code path."""

    def __init__(self, path: Path):
        self.name = path.name
        self._path = path

    def getvalue(self) -> bytes:
        return self._path.read_bytes()


def _rows_to_csv(rows: list[dict]) -> bytes:
    import csv
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def page_map() -> None:
    st.markdown("## :material/map: Map workspace (AOI)")
    st.caption("Pick any place on Earth (draw a box on the map), upload a GeoTIFF, "
               "or drop a GeoJSON AOI — the workbench classifies every tile and "
               "overlays the thematic layer on a Leaflet map. EPSG:4326 rasters get "
               "a live map overlay; other CRS use the quick-look PNG.")
    runs = _run_options()
    if not runs:
        st.warning("No runs with checkpoints found under runs/.")
        return

    ingest_tabs = st.tabs(["🗺️ Pick on map", "📄 Upload raster", "🧭 GeoJSON AOI"])
    with ingest_tabs[0]:
        _map_picker_tab()
    with ingest_tabs[1]:
        _upload_tab()
    with ingest_tabs[2]:
        _geojson_tab()

    # Dashboard handoff: auto-fetch imagery for a GeoJSON AOI bounding box
    if st.session_state.pop("auto_fetch_geojson", None):
        bbox = st.session_state.pop("pending_geojson_bbox", None)
        if bbox:
            try:
                _fetch_aoi(*bbox, source="esri_world_imagery", max_tiles=24,
                           kind="GeoJSON AOI (dashboard)")
            except Exception as error:
                st.error(f"AOI fetch failed: {error}")

    source = st.session_state.get("aoi_source")
    if not source:
        # After a server restart the in-memory session is gone; restore the
        # most recent classification so analysis + agent remain available.
        snapshot = load_last_session()
        if snapshot:
            st.session_state["aoi_source"] = {
                "path": snapshot["raster"], "kind": "restored session",
                "meta": (snapshot.get("aoi_source") or {}).get("meta", {}),
            }
            st.caption(f"Restored last session from {snapshot['saved_at']} "
                       f"(`{snapshot['raster']}`)")
        else:
            return
    source = st.session_state["aoi_source"]
    raster_path = Path(source["path"])
    meta = source.get("meta", {})
    if meta.get("attribution"):
        st.caption(f"Imagery source: {source['kind']} · {meta['attribution']} · "
                   f"zoom {meta.get('zoom')} · {meta.get('tiles_fetched', 0)} tiles fetched")

    run_name, auto_reason = _resolved_run()
    if auto_reason:
        st.caption(f":material/auto_awesome: Auto-selected `{run_name}` ({auto_reason})")
    col2, col3 = st.columns(2)
    tile_size = col2.number_input("Tile size (px)", 64, 512, 224, step=32)
    stride = col3.number_input("Stride (px, ≤ tile size = overlap)", 32, 512, 224, step=32)

    # ---- band selection for multispectral rasters --------------------------
    import rasterio

    with rasterio.open(raster_path) as src:
        band_count = src.count
    bands = (1, 2, 3)
    if band_count > 3:
        with st.expander(":material/tune: Band selection (multispectral raster)",
                         expanded=False):
            st.caption(f"This raster has {band_count} bands; choose the three bands "
                       "that form natural-color RGB for the model.")
            picks = st.columns(3)
            r_band = picks[0].selectbox("Red band", range(1, band_count + 1), 1)
            g_band = picks[1].selectbox("Green band", range(1, band_count + 1), min(2, band_count))
            b_band = picks[2].selectbox("Blue band", range(1, band_count + 1), min(3, band_count))
            bands = (int(r_band), int(g_band), int(b_band))

    predictor = get_predictor(run_name)
    predictor.low_confidence = 0.5

    # Classify once per (raster, run, tiling, bands) combination; map
    # interactions below rerun the script and must not re-run inference.
    aoi_key = f"{raster_path}|{run_name}|{int(tile_size)}|{int(stride)}|{bands}"
    if st.session_state.get("aoi_key") != aoi_key or "aoi_summary" not in st.session_state:
        # Stable per-configuration output directory: re-runs reuse it instead
        # of piling up timestamped copies (housekeeping still prunes).
        import hashlib

        digest = hashlib.md5(aoi_key.encode()).hexdigest()[:8]
        output_dir = WORK_DIR / f"tiles_{run_name}_{digest}"
        progress = st.progress(0.0, text="Tiling and classifying…")

        def tile_progress(done: int, total: int) -> None:
            progress.progress(done / total, text=f"{done}/{total} tiles")

        try:
            summary = classify_raster(
                raster_path, predictor, tile_size=int(tile_size), stride=int(stride),
                output_dir=output_dir, progress=tile_progress, bands=bands,
            )
        except Exception as error:  # unreadable raster, wrong band count, …
            st.error(f"Tiled classification failed: {error}")
            return
        progress.progress(1.0, text="Done")
        from satscene.geo import render_preview_png

        preview = output_dir / "preview.png"
        render_preview_png(summary, preview)
        st.session_state.update({
            "aoi_key": aoi_key,
            "aoi_summary": summary,
            "aoi_preview": str(preview),
        })
        # Persist for restore after a server restart (fixes the "agent
        # disappeared" problem) and keep the scratch tree small.
        save_last_session({
            "raster": str(raster_path), "aoi_key": aoi_key,
            "preview": str(preview), "aoi_source": source, "summary": summary,
        })
        prune_workbench(protect=[raster_path, preview])
    summary = st.session_state["aoi_summary"]
    preview = Path(st.session_state["aoi_preview"])

    # ---- change screening ---------------------------------------------------
    change = _change_section(summary, predictor, int(tile_size), int(stride), bands)
    if change is not None:
        st.session_state["aoi_change"] = change
    else:
        st.session_state.pop("aoi_change", None)

    # ---- metric chips -------------------------------------------------------
    per_class: dict[str, int] = summary["per_class"]
    class_names = summary["class_names"]
    total = max(summary["tiles"], 1)
    flagged = sum(bool(r["low_confidence"]) for r in summary["tile_rows"])
    mean_conf = (
        sum(r["confidence"] for r in summary["tile_rows"]) / len(summary["tile_rows"])
        if summary["tile_rows"] else 0.0
    )
    dominant = max(per_class.items(), key=lambda item: item[1])[0] if per_class else "—"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(":material/grid_on: Tiles", summary["tiles"])
    m2.metric(":material/flag: Flagged", flagged,
              delta=f"{flagged / total:.0%} below threshold" if flagged else None)
    m3.metric(":material/verified: Mean confidence", f"{mean_conf:.3f}")
    m4.metric(":material/star: Dominant class", dominant,
              delta=f"{per_class[dominant] / total:.0%} of tiles" if per_class else None)

    # ---- map + full class mix -----------------------------------------------
    present = [name for name in class_names if per_class.get(name)]
    selected = st.pills(
        "Highlight classes on the map (none selected = show all)",
        present, selection_mode="multi",
    )
    col_map, col_side = st.columns([3, 2])
    with col_map:
        try:
            _map_with_layers(summary, selected)
        except Exception as error:  # non-4326 CRS or folium trouble
            st.info(f"Map overlay unavailable ({error}); showing quick-look preview.")
            st.image(str(preview))
        st.caption("Thematic overlay respects the highlighted classes; toggle the "
                   "confidence layer in the map's layer control.")
    with col_side:
        st.markdown("**Class mix (all 14 classes)**")
        st.altair_chart(_class_mix_chart(per_class, class_names, height=250))
        st.image(str(preview), caption="Quick-look preview (absent classes muted)")

    # ---- interactive tile inspector ------------------------------------------
    st.subheader("Tile inspector")
    st.caption("Select a row to view the actual tile crop, its ranked predictions, "
               "and an on-demand Grad-CAM overlay.")
    report_df = pd.DataFrame([
        {
            "tile": f"({r['col']},{r['row']})",
            "class": r["predicted_class"],
            "confidence": round(r["confidence"], 3),
            "center_x": round(r["center_x"], 5),
            "center_y": round(r["center_y"], 5),
            "flagged": r["low_confidence"],
        }
        for r in summary["tile_rows"]
    ])
    event = st.dataframe(
        report_df, width="stretch", hide_index=True,
        on_select="rerun", selection_mode="single-row", key="tile_table",
    )
    chosen = event.selection.rows
    if chosen:
        _tile_inspector(summary, predictor, summary["tile_rows"][chosen[0]])

    _analysis_panels(summary)

    # ---- downloads + brief ----------------------------------------------------
    st.subheader("Downloads (GIS-ready)")
    from satscene.geo import tiles_geojson

    geojson_payload = json.dumps(tiles_geojson(summary), indent=1).encode()
    columns = st.columns(4)
    download_specs = [
        ("classes", "Thematic classes GeoTIFF"),
        ("confidence", "Confidence GeoTIFF"),
        ("tiles_csv", "Tile CSV"),
    ]
    for column, (key, label) in zip(columns, download_specs):
        path = summary["outputs"].get(key)
        if path and Path(path).is_file():
            suffix = Path(path).suffix
            mime = "text/csv" if suffix == ".csv" else "application/geotiff"
            column.download_button(label, Path(path).read_bytes(), Path(path).name, mime,
                                   icon=":material/download:")
    columns[3].download_button("Tile predictions GeoJSON", geojson_payload,
                               "tile_predictions.geojson", "application/geo+json",
                               icon=":material/download:")

    _brief_section(summary, preview)
    _advisor_section(summary, change)


# ------------------------------------------------------------- ingest tabs
def _map_picker_tab() -> None:
    """Draw a box anywhere on Earth and fetch satellite imagery for it."""
    import folium
    from folium.plugins import Draw
    from streamlit_folium import st_folium

    st.caption("Draw a rectangle over your area of interest (rectangle tool in "
               "the map's top-left), then fetch imagery. Manual coordinates also "
               "work below.")
    fmap = folium.Map(location=[55.7522, 37.6156], zoom_start=10, control_scale=True)
    Draw(export=False, draw_options={"polyline": False, "circlemarker": False},
         position="topleft").add_to(fmap)
    draw_group = folium.FeatureGroup(control=False)
    interaction = st_folium(
        fmap, feature_group_to_add=draw_group, returned_objects=["all_drawings"],
        width=740, height=420,
    )

    st.markdown("**…or enter coordinates manually**")
    cols = st.columns(4)
    west = cols[0].number_input("West lon", -180.0, 180.0, 37.580, format="%.4f", key="west")
    east = cols[1].number_input("East lon", -180.0, 180.0, 37.620, format="%.4f", key="east")
    south = cols[2].number_input("South lat", -85.0, 85.0, 55.740, format="%.4f", key="south")
    north = cols[3].number_input("North lat", -85.0, 85.0, 55.780, format="%.4f", key="north")
    source = st.selectbox("Imagery source", list(IMAGERY_SOURCES), format_func=lambda key: {
        "esri_world_imagery": "Esri World Imagery (satellite)",
        "osm_standard": "OpenStreetMap (street basemap)",
    }.get(key, key))
    max_tiles = st.slider("Max tiles to fetch (detail vs speed)", 4, 49, 24)

    drawn = (interaction or {}).get("all_drawings") or {}
    if st.button("Fetch imagery for AOI", icon=":material/satellite_alt:",
                 type="primary", key="fetch_drawn"):
        try:
            if drawn.get("features"):
                bbox = bbox_from_geojson(drawn)
                st.info(f"Using drawn AOI: {[round(v, 4) for v in bbox]}")
            else:
                bbox = (float(west), float(south), float(east), float(north))
            _fetch_aoi(*bbox, source=source, max_tiles=int(max_tiles), kind="map picker")
        except Exception as error:
            st.error(f"AOI fetch failed: {error}")


def _upload_tab() -> None:
    """Local GeoTIFF upload or the built-in demo AOI."""
    uploaded = st.file_uploader("GeoTIFF (RGB, ≥3 bands)", type=["tif", "tiff"],
                                key="aoi_upload")
    demo = st.checkbox("Use demo AOI (runs/demo_aoi_mosaic.tif, EPSG:4326)")
    if demo:
        demo_path = Path("runs/demo_aoi_mosaic.tif")
        if demo_path.is_file():
            st.session_state["aoi_source"] = {
                "path": str(demo_path), "kind": "demo AOI", "meta": {},
            }
        else:
            st.error("Demo AOI not found; create it with the tiles demo first.")
    elif uploaded is not None:
        destination = WORK_DIR / "uploads" / uploaded.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file() or destination.stat().st_size != len(uploaded.getvalue()):
            destination.write_bytes(uploaded.getvalue())
        st.session_state["aoi_source"] = {
            "path": str(destination), "kind": "uploaded GeoTIFF", "meta": {},
        }


def _geojson_tab() -> None:
    """GeoJSON AOI: derive the bounding box and fetch imagery for it."""
    import json as _json

    st.caption("Upload a GeoJSON FeatureCollection/geometry; its bounding box "
               "defines the imagery fetch area.")
    uploaded = st.file_uploader("GeoJSON file", type=["geojson", "json"],
                                key="geojson_upload")
    if uploaded is None:
        return
    try:
        data = _json.loads(uploaded.getvalue())
        bbox = bbox_from_geojson(data)
    except Exception as error:
        st.error(f"Could not parse GeoJSON: {error}")
        return
    st.success(f"AOI bounding box: {[round(v, 4) for v in bbox]}")
    source = st.selectbox("Imagery source", list(IMAGERY_SOURCES),
                          format_func=lambda key: {
                              "esri_world_imagery": "Esri World Imagery (satellite)",
                              "osm_standard": "OpenStreetMap (street basemap)",
                          }.get(key, key), key="geojson_source")
    if st.button("Fetch imagery for this AOI", icon=":material/satellite_alt:",
                 key="fetch_geojson"):
        try:
            _fetch_aoi(*bbox, source=source, max_tiles=24, kind="GeoJSON AOI")
        except Exception as error:
            st.error(f"AOI fetch failed: {error}")


def _fetch_aoi(west: float, south: float, east: float, north: float,
               source: str, max_tiles: int, kind: str) -> None:
    """Fetch imagery for a bbox and register it as the active AOI source."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    destination = WORK_DIR / "aoi" / f"aoi_{stamp}.tif"
    with st.spinner("Fetching satellite imagery tiles…"):
        result = fetch_aoi_raster(west, south, east, north, destination,
                                  source=source, max_tiles=max_tiles)
    st.session_state["aoi_source"] = {
        "path": result["path"], "kind": kind,
        "meta": {key: result[key] for key in
                 ("source", "attribution", "zoom", "tiles_fetched")},
    }
    st.success(f"Fetched {result['tiles_fetched']} tiles at zoom {result['zoom']} "
               f"→ {result['path']}")


# -------------------------------------------------------- change screening
def _change_section(summary: dict, predictor, tile_size: int, stride: int,
                    bands: tuple[int, int, int]) -> dict | None:
    """Optional two-date comparison driven by a second GeoTIFF upload."""
    from satscene.geo import change_delta

    with st.expander(":material/compare: Change screening (compare two dates)",
                     expanded=bool(st.session_state.get("change_summary"))):
        st.caption("Upload an earlier (or later) acquisition of the same area; "
                   "per-class tile shares are compared against the current AOI.")
        second = st.file_uploader("Second-date GeoTIFF", type=["tif", "tiff"],
                                  key="change_upload")
        if second is None:
            st.session_state.pop("change_summary", None)
            return None
        destination = WORK_DIR / "uploads" / second.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file() or destination.stat().st_size != len(second.getvalue()):
            destination.write_bytes(second.getvalue())
        cache_key = f"change|{destination}|{tile_size}|{stride}|{bands}"
        if st.session_state.get("change_key") != cache_key:
            progress = st.progress(0.0, text="Classifying second date…")
            try:
                second_summary = classify_raster(
                    destination, predictor, tile_size=tile_size, stride=stride,
                    bands=bands, output_dir=WORK_DIR / f"change_{destination.stem}",
                    progress=lambda done, total: progress.progress(done / total),
                )
            except Exception as error:
                st.error(f"Second-date classification failed: {error}")
                return None
            progress.progress(1.0, text="Done")
            st.session_state.update({"change_key": cache_key,
                                     "change_summary": second_summary})
        second_summary = st.session_state["change_summary"]
        delta = change_delta(summary, second_summary)
        if not delta["comparable_settings"]:
            st.warning("Tiling settings differ between the two runs; the comparison "
                       "is indicative only.")
        st.dataframe([
            {"class": row["class"], "date A": row["tiles_a"], "date B": row["tiles_b"],
             "share A": f"{row['share_a']:.1%}", "share B": f"{row['share_b']:.1%}",
             "change": f"{row['change_pp']:+.1f} pp"}
            for row in delta["rows"]
        ], width="stretch", hide_index=True)
        return delta
    return None


# ------------------------------------------------------------- AI analyst
def _program_insight(summary: dict) -> dict | None:
    """Use-case insight for the selected program, or None when unset."""
    program = st.session_state.get("program")
    if not program:
        return None
    from satscene.usecases import build_insight

    try:
        return build_insight(summary["tile_rows"], program)
    except Exception:
        return None


def _local_agent_controls(summary: dict, change: dict | None, local_config: dict,
                          local_status: dict, local_label: str, result_key: str,
                          insight: dict | None) -> None:
    """On-device agentic analysis: config field, model download, tool loop."""
    from satscene.agentic import (
        AnalysisToolkit,
        download_model,
        model_status,
        run_agent,
        save_local_config,
    )

    with st.expander(":material/tune: Local model settings "
                     "(stored in configs/local_ai.yaml)", expanded=False):
        cols = st.columns([3, 1])
        model_path = cols[0].text_input("Model path (inside this project)",
                                        local_config["model_path"])
        max_steps = cols[1].slider("Agent tool steps", 1, 8,
                                   int(local_config["agent_max_steps"]))
        st.caption(f"Runtime: {local_status['runtime'] or local_status['runtime_missing_hint']}"
                   f" · weights downloaded: {local_status['model_downloaded']}"
                   f" ({local_status['size_mb']} MB) · HF repo: `{local_status['hf_repo']}`")
        save_cols = st.columns(2)
        if save_cols[0].button("Save settings", icon=":material/save:"):
            local_config.update({"model_path": model_path, "agent_max_steps": int(max_steps)})
            save_local_config(local_config)
            get_local_runner.clear()
            st.success(f"Saved to configs/local_ai.yaml (model path: {model_path})")
        if not local_status["model_downloaded"]:
            if save_cols[1].button("Download model (~2 GB)", icon=":material/download:"):
                with st.spinner(f"Downloading {local_status['hf_repo']} into the "
                                "project directory…"):
                    try:
                        path = download_model(local_config)
                        st.success(f"Model stored at {path}")
                        get_local_runner.clear()
                        st.rerun()
                    except Exception as error:
                        st.error(f"Download failed: {error}")

    if not local_status["model_downloaded"]:
        st.info("Download the model once (button above); after that all analysis "
                "runs entirely on this Mac.")
        return

    if st.button("Run agentic analysis (on-device)", icon=":material/smart_toy:",
                 type="primary"):
        try:
            with st.status("Running on-device agent…", expanded=True) as status_ui:
                runner = get_local_runner(local_config["model_path"])
                toolkit = AnalysisToolkit(summary, change)
                outcome = run_agent(runner, toolkit, max_steps)
                status_ui.update(label=f"Done — {outcome['steps_used']} agent steps",
                                 state="complete", expanded=False)
        except Exception as error:
            st.error(f"Local agent failed: {error}")
            return
        st.session_state["advisor_result"] = outcome["report"]
        st.session_state["advisor_result_key"] = result_key
        st.session_state["advisor_trace"] = {
            "steps": outcome["steps_used"], "events": outcome["trace"]}
        if outcome.get("fallback"):
            st.warning("The agent reached its tool-step budget; a rule-based "
                       "fallback report was used.")

    cached = st.session_state.get("advisor_result")
    if cached and st.session_state.get("advisor_result_key") == result_key:
        trace = st.session_state.get("advisor_trace")
        if trace:
            with st.expander(f":material/terminal: Agent trace "
                             f"({trace['steps']} steps)"):
                st.json(trace["events"], expanded=False)
        st.markdown(cached)
        st.download_button("Download report (.md)", cached.encode(),
                           "scene_report_local.md", "text/markdown",
                           icon=":material/download:")


def _advisor_section(summary: dict, change: dict | None) -> None:
    """Narrative scene report from the on-device agent, a cloud API, or offline."""
    from satscene import advisor as _advisor_module
    from satscene.agentic import load_local_config, model_status

    st.subheader(":material/auto_awesome: AI analyst")
    st.caption("Agentic analysis of the classification session — aggregate "
               "statistics only, never imagery. The local agent runs a Qwen model "
               "on this Mac via MLX with weights stored in the project; cloud "
               "providers need API keys from the environment or st.secrets.")
    status = _advisor_module.provider_status()
    available = [name for name, info in status.items() if info["has_key"]]
    local_config = load_local_config()
    local_status = model_status(local_config)
    local_label = (f"Local agentic — Qwen on this Mac"
                   f" ({local_status['runtime'] or 'runtime missing'})")
    options = [local_label, "rule-based (offline)"] + [
        _advisor_module.PROVIDER_LABELS[name] for name in available
    ]
    provider_label = st.selectbox("Provider", options)
    provider = next(
        (name for name, label in _advisor_module.PROVIDER_LABELS.items()
         if label == provider_label),
        None,
    )
    result = None
    result_key = f"{summary.get('raster')}|{provider_label}"

    if provider_label == local_label:
        _local_agent_controls(summary, change, local_config, local_status,
                              local_label, result_key, _program_insight(summary))
        return
    if provider:
        model = st.text_input("Model", value=status[provider]["model"] or "model-name")
        result_key = f"{result_key}|{model}"
        if st.button("Generate narrative report", icon=":material/auto_awesome:",
                     type="primary"):
            insight = _program_insight(summary)
            context = _advisor_module.build_context(summary, insight, change)
            with st.spinner(f"Calling {model}…"):
                try:
                    result = _advisor_module.call_model(provider, model, context)
                except Exception as error:
                    st.error(f"Model call failed: {error}")
    else:
        st.caption("No API keys detected — the offline rule-based report is "
                   "available below. Configure OPENAI_API_KEY, ANTHROPIC_API_KEY, "
                   "or CUSTOM_AI_BASE_URL + CUSTOM_AI_API_KEY to enable live models.")
        if st.button("Generate offline report", icon=":material/description:"):
            result = _advisor_module.rule_based_narrative(
                summary, _program_insight(summary), change)

    if result is not None:
        st.session_state["advisor_result"] = result
        st.session_state["advisor_result_key"] = result_key
    cached = st.session_state.get("advisor_result")
    if cached and st.session_state.get("advisor_result_key") == result_key:
        st.markdown(cached)
        st.download_button("Download report (.md)", cached.encode(),
                           "scene_report.md", "text/markdown",
                           icon=":material/download:")


def _analysis_panels(summary: dict) -> None:
    """Selectable deep-analysis panels over the current session + artifacts."""
    st.subheader(":material/analytics: Geoanalysis panels")
    selection = st.pills(
        "Choose analyses",
        ("Risk–coverage", "Calibration", "Run comparison",
         "Dataset audit", "McNemar pairs"),
        selection_mode="multi",
    )
    if not selection:
        st.caption("Select panels to inspect selective prediction, calibration, "
                   "cross-run comparisons, dataset balance, and paired tests.")
        return
    if "Risk–coverage" in selection:
        from satscene.engine import risk_coverage_rows

        curve = risk_coverage_rows(summary["tile_rows"], levels=12)
        if curve:
            chart = {str(row["coverage"]): row["mean_confidence"] for row in curve}
            st.line_chart(chart, x_label="Coverage (share retained)",
                          y_label="Mean confidence", color="#58bef5")
            st.caption("Abstention behavior: accuracy/confidence of the retained "
                       "share as low-confidence predictions are deferred.")
    if "Calibration" in selection:
        import altair as alt
        import pandas as pd

        run_name, _reason = _resolved_run()
        validation = _read_json_file(Path("runs") / run_name
                                     / "validation" / "metrics.json")
        bins = (validation or {}).get("calibration_bins") or []
        if bins:
            frame = pd.DataFrame(bins)
            chart = alt.Chart(frame).mark_circle(size=90).encode(
                x=alt.X("confidence:Q", title="mean confidence",
                        scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("accuracy:Q", title="empirical accuracy",
                        scale=alt.Scale(domain=[0, 1])),
                size=alt.Size("count:Q", title="images"),
                tooltip=["confidence:Q", "accuracy:Q", "count:Q"],
            ) + alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                strokeDash="[3,3]", color="#7a8aa0").encode(x="x:Q", y="y:Q")
            st.altair_chart(chart)
            st.caption(f"Top-label reliability of run `{run_name}` on its "
                       f"recorded validation split · ECE "
                       f"{validation.get('ece_top_label'):.3f} "
                       "(diagonal = perfect calibration).")
        else:
            st.caption("No recorded calibration bins for this run.")
    if "Run comparison" in selection:
        runs = _registry_records()
        if runs:
            st.dataframe([
                {"run": r["name"],
                 "accuracy": r["validation"].get("accuracy"),
                 "macro-F1": r["validation"].get("macro_f1"),
                 "balanced": r["validation"].get("balanced_accuracy"),
                 "ECE": r["validation"].get("ece_top_label")}
                for r in runs
            ], width="stretch", hide_index=True)
            st.caption("Ranked data from each run's recorded validation metrics; "
                       "the sidebar Auto switch picks the macro-F1 leader.")
    if "Dataset audit" in selection:
        from satscene.geo import GeoEngineError  # noqa: F401 (availability probe)

        audit = _read_json_file(Path("runs/comparison/dataset_audit/summary.json"))
        if audit:
            st.dataframe([
                {"split": split, "images": info.get("n_images"),
                 "imbalance": round(info.get("imbalance_ratio", 0), 2),
                 "evenness": round(info.get("shannon_evenness", 0), 3)}
                for split, info in audit.get("splits", {}).items()
            ], width="stretch", hide_index=True)
        else:
            st.caption("Dataset audit not found under runs/comparison.")
    if "McNemar pairs" in selection:
        pairs = _read_json_file(Path("runs/comparison/test_diagnostics/"
                                    "mcnemar_exploratory.json"))
        if pairs:
            st.dataframe([
                {"pair": f"{p.get('model_a')} vs {p.get('model_b')}",
                 "A only correct": p.get("a_only_correct"),
                 "B only correct": p.get("b_only_correct"),
                 "exact p": p.get("p_value")}
                for p in pairs
            ], width="stretch", hide_index=True)
            st.caption("Descriptive paired tests on the already-inspected test "
                       "split; not confirmatory evidence.")


def _read_json_file(path: Path) -> dict | None:
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _tile_inspector(summary: dict, predictor, row: dict) -> None:
    """Show the selected tile's crop, predictions, and optional Grad-CAM."""
    import rasterio

    window = ((row["row"], row["row"] + row["height"]),
              (row["col"], row["col"] + row["width"]))
    with rasterio.open(summary["raster"]) as source:
        crop = source.read([1, 2, 3], window=window)
    crop = np.transpose(crop, (1, 2, 0))

    col_img, col_info = st.columns([1, 2])
    with col_img:
        st.image(crop, caption=f"tile ({row['col']},{row['row']}) "
                               f"from {Path(summary['raster']).name}")
    with col_info:
        st.markdown(_chip(row["predicted_class"], f"{row['confidence']:.3f}"
                          + ("  ⚠️ flagged" if row["low_confidence"] else "")),
                    unsafe_allow_html=True)
        top_k = row.get("top_k") or []
        if top_k:
            st.markdown("&nbsp;&nbsp;".join(
                _chip(name, f"{prob:.3f}") for name, prob in top_k
            ), unsafe_allow_html=True)
        if st.button("Explain this tile (Grad-CAM)", icon=":material/psychology:",
                     key=f"explain_{row['col']}_{row['row']}"):
            from satscene.explain import explain_image

            explain_dir = WORK_DIR / "explanations"
            explain_dir.mkdir(parents=True, exist_ok=True)
            out = explain_dir / f"tile_{row['col']}_{row['row']}_cam.png"
            with st.spinner("Computing Grad-CAM…"):
                result = explain_image(predictor, summary["raster"], str(out))
            st.image(result["overlay"], width="stretch")


def _map_with_layers(summary: dict, highlight: list[str] | None) -> None:
    """Thematic + confidence Leaflet overlay with a full 14-class legend.

    ``highlight`` restricts vivid rendering to the selected classes and dims
    the rest; ``None`` (nothing selected in the pills) renders everything.
    """
    import matplotlib as mpl
    import rasterio
    import folium
    from folium.raster_layers import ImageOverlay
    from streamlit_folium import st_folium

    if summary["crs"] != "EPSG:4326":
        raise ValueError(f"map overlay needs EPSG:4326, got {summary['crs']}")
    with rasterio.open(summary["raster"]) as source:
        west, south, east, north = source.bounds

    with rasterio.open(summary["outputs"]["classes"]) as theme:
        classes = theme.read(1)
    with rasterio.open(summary["outputs"]["confidence"]) as conf_src:
        confidence = conf_src.read(1)

    class_names = summary["class_names"]
    dim = highlight or []
    rgba = np.zeros((*classes.shape, 4), dtype=np.uint8)
    for index, name in enumerate(class_names):
        mask = classes == index
        rgba[mask, :3] = CLASS_COLORS.get(name, (200, 200, 200))
        rgba[mask, 3] = 185 if (not dim or name in dim) else 26
    rgba[classes == 255] = 0

    normalized = (confidence - confidence.min()) / max(
        float(confidence.max() - confidence.min()), 1e-8)
    heat = (mpl.colormaps["viridis"](normalized)[..., :3] * 255).astype(np.uint8)
    heat_rgba = np.dstack([heat, np.full(confidence.shape, 210, np.uint8)])

    counts = summary.get("per_class") or {}
    legend_rows = "".join(
        f'<div style="margin:3px 0;display:flex;align-items:center;">'
        f'<span style="display:inline-block;width:11px;height:11px;border-radius:3px;'
        f'background:rgb{CLASS_COLORS.get(name, (200, 200, 200))};opacity:'
        f'{1 if counts.get(name) else .35};margin-right:7px;"></span>'
        f'<span style="{"opacity:.45;" if not counts.get(name) else ""}">{name}'
        f'&nbsp;<b>· {counts.get(name, 0)}</b></span></div>'
        for name in class_names
    )
    legend_html = (
        '<div style="position:fixed;bottom:16px;left:16px;z-index:9999;'
        'background:rgba(13,21,34,.93);color:#e8eef6;padding:12px 14px;'
        'border-radius:12px;font-size:11.5px;font-family:sans-serif;'
        'border:1px solid #2a3849;max-height:330px;overflow:auto;">'
        '<div style="font-weight:700;margin-bottom:6px;color:#7fc4f5;">'
        '14-class legend · tiles per class</div>'
        f'{legend_rows}</div>'
    )

    center = [(south + north) / 2, (west + east) / 2]
    fmap = folium.Map(location=center, zoom_start=14, control_scale=True)
    ImageOverlay(heat_rgba, bounds=[[south, west], [north, east]], opacity=0.55,
                 name="Confidence", show=False).add_to(fmap)
    ImageOverlay(rgba, bounds=[[south, west], [north, east]], opacity=0.8,
                 name="Predicted classes").add_to(fmap)
    folium.LayerControl(position="topright").add_to(fmap)
    fmap.get_root().html.add_child(folium.Element(legend_html))
    st_folium(fmap, width=780, height=560)


def _brief_section(summary: dict, preview_path: Path) -> None:
    """Use-case assessment: metrics, advisory flags, and an HTML AOI brief."""
    from satscene.usecases import USE_CASES
    from satscene.report import write_brief

    st.subheader("Use-case assessment")
    choice = st.segmented_control(
        "Program",
        list(USE_CASES),
        format_func=lambda key: USE_CASES[key]["title"],
    )
    if choice is None:
        st.session_state.pop("program", None)
        st.caption("Pick a monitoring program to evaluate flag rules against this class mix.")
        return
    st.session_state["program"] = choice
    from satscene.usecases import build_insight

    insight = build_insight(summary["tile_rows"], choice)
    for flag in insight["flags"]:
        ({"review": st.error, "screen": st.warning}.get(flag["level"], st.info))(
            f"**[{flag['level']}]** {flag['message']} · `{flag['metric']}` = {flag['observed']}"
        )
    if not insight["flags"]:
        st.info("No flag rules triggered for this class mix.")
    if insight["actions"]:
        st.dataframe([
            {
                "class": action["class"],
                "units": action["tiles"],
                "follow-up": action["suggested_follow_up"],
            }
            for action in insight["actions"]
        ], width="stretch", hide_index=True)
    brief_path = WORK_DIR / f"brief_{choice}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.html"
    write_brief(summary, brief_path, use_case_key=choice, preview_png=preview_path)
    st.download_button("Download HTML AOI brief", brief_path.read_bytes(),
                       brief_path.name, "text/html",
                       icon=":material/download:",
                       help="Self-contained decision-support report with provenance, "
                            "class mix, flags, and limitations.")


def _chat_context() -> tuple[dict | None, str]:
    """Resolve the analysis context the chat should discuss."""
    summary = st.session_state.get("aoi_summary")
    if summary:
        return summary, ("current AOI session "
                         f"({summary.get('run')} · {summary.get('tiles')} tiles)")
    active = Path(st.session_state.get("project_path",
                                       str(WORK_DIR / "workbench.satproj")))
    if active.is_file():
        with _safe_project(active) as project:
            rows = project.list_predictions(limit=400)
        if rows:
            per_class: dict[str, int] = {}
            for row in rows:
                per_class[row["predicted_class"]] =                     per_class.get(row["predicted_class"], 0) + 1
            tiled = [
                {"col": index, "row": 0, "predicted_class": row["predicted_class"],
                 "confidence": row["confidence"],
                 "low_confidence": row["low_confidence"],
                 "center_x": 0.0, "center_y": 0.0}
                for index, row in enumerate(rows)
            ]
            return {
                "run": rows[0]["run"], "model_name": rows[0]["model_name"],
                "crs": None, "tiles": len(rows), "tile_size": None, "stride": None,
                "per_class": per_class, "tile_rows": tiled,
                "raster": str(active),
            }, (f"saved project session ({active.name}, "
                f"{len(rows)} predictions)")
    return None, ""


def _suggestion_prompt(kind: str, summary: dict) -> str:
    questions = {
        "overview": "Give me a full overview of this analysis: scene composition, "
                    "confidence, flagged tiles, and how the model was trained.",
        "per-class": "Show the per-class performance (precision, recall, F1) for "
                     "this run on validation and test.",
        "recipe": "How was this model trained? Include the optimizer settings, "
                  "augmentation, epochs, and calibration.",
        "verify": "Which tiles should I verify and why?",
        "compare": "Compare the validation metrics of all recorded runs in the "
                   "project and summarize which is strongest.",
        "confusion": "Which classes get confused with each other the most? Give "
                     "the top confusions for the weakest classes.",
    }
    return questions.get(kind, "Give me a full overview.")


def _render_trace(trace: list[dict]) -> None:
    """Compact per-tool trace chips with expandable observations."""
    import json as _json

    for index, event in enumerate(trace):
        tool = event.get("tool", event.get("action", f"step {index + 1}"))
        with st.expander(f":material/build: {tool}", expanded=False):
            st.json(event.get("observation", event), expanded=False)


def _chat_page_impl() -> None:
    from satscene.agentic import AnalysisToolkit, ChatSession, load_local_config, model_status
    from satscene import advisor as _advisor_module

    st.markdown("## :material/forum: Agent chat")
    st.caption("Ask questions about the current analysis — the agent answers "
               "with real numbers from the session, calling its lookup tools as "
               "needed. Runs the local Qwen model on this Mac by default; "
               "imagery never leaves the machine.")

    summary, context_label = _chat_context()
    if summary is None:
        st.info("No analysis to discuss yet — classify an AOI on the Map page "
                "or save a batch session to the project, then come back.")
        return
    st.caption(f"Discussing: {context_label}")

    local_config = load_local_config()
    local_status = model_status(local_config)
    cloud_status = _advisor_module.provider_status()
    cloud_ready = [name for name, info in cloud_status.items() if info["has_key"]]
    if local_status["runtime"] is None and not cloud_ready:
        st.error("No chat backend available: install the local runtime with "
                 "`pip install mlx-lm` and download the model, or set an API "
                 "key (OPENAI_API_KEY / ANTHROPIC_API_KEY / CUSTOM_AI_*).")
        return

    options = [f"Local — Qwen on this Mac ({local_status['runtime'] or 'missing'})"]
    options += [_advisor_module.PROVIDER_LABELS[name] for name in cloud_ready]
    provider_label = st.selectbox("Backend", options)
    change = st.session_state.get("aoi_change")

    active_project = st.session_state.get("project_path",
                                          str(WORK_DIR / "workbench.satproj"))
    cache_key = f"{summary.get('raster')}|{summary.get('tiles')}|{provider_label}"
    if st.session_state.get("chat_key") != cache_key:
        st.session_state["chat_key"] = cache_key
        st.session_state["chat_session"] = ChatSession(
            lambda messages: _chat_fn(provider_label, model_value(summary, cloud_status,
                                             provider_label, local_status), messages),
            AnalysisToolkit(summary, change, runs_dir="runs",
                            project_path=active_project))
        st.session_state["chat_history"] = []

    chat_session: ChatSession = st.session_state["chat_session"]
    history = st.session_state.setdefault("chat_history", [])

    # ---- status header -----------------------------------------------------
    flagged = sum(bool(r.get("low_confidence")) for r in summary.get("tile_rows", []))
    h1, h2, h3, h4 = st.columns(4)
    h1.metric(":material/grid_on: Tiles in context", summary.get("tiles", 0))
    h2.metric(":material/flag: Flagged", flagged)
    h3.metric(":material/psychology: Backend",
              local_status["runtime"] if provider_label.startswith("Local")
              else "cloud API")
    h4.metric(":material/chat: Turns", len([m for m in history
                                            if m["role"] == "user"]))

    # ---- suggested analysis prompts ---------------------------------------
    st.markdown("**One-click analyses**")
    suggestions = [
        ("Give me a full overview", "overview"),
        ("Per-class performance", "per-class"),
        ("How was this model trained?", "recipe"),
        ("Which tiles should I verify?", "verify"),
        ("Compare all recorded runs", "compare"),
        ("Top confusions per class", "confusion"),
    ]
    for row_start in (0, 3):
        columns = st.columns(3)
        for column, (label, kind) in zip(columns, suggestions[row_start:row_start + 3]):
            if column.button(label, key=f"chip_{kind}", icon=":material/bolt:"):
                st.session_state["pending_prompt"] = _suggestion_prompt(kind, summary)

    for message in history:
        with st.chat_message(message["role"],
                             avatar="🧑‍💼" if message["role"] == "user" else "🛰️"):
            st.markdown(message["content"])
            if message.get("trace"):
                _render_trace(message["trace"])

    toolbar = st.columns([1, 1, 3])
    if toolbar[0].button("Clear conversation", icon=":material/refresh:"):
        chat_session.reset()
        st.session_state["chat_history"] = []
        st.rerun()
    if history and toolbar[1].button("Export transcript", icon=":material/download:"):
        lines = ["# SatScene agent chat transcript", ""]
        for message in history:
            who = "🧑‍💼 Analyst" if message["role"] == "user" else "🛰️ Agent"
            lines += [f"**{who}:**", "", message["content"], ""]
            if message.get("trace"):
                lines += ["<details><summary>tool trace</summary>",
                          "```json",
                          json.dumps(message["trace"], indent=1),
                          "```", "</details>", ""]
        st.download_button("Download transcript (.md)",
                           "\n".join(lines).encode(), "agent_chat.md",
                           "text/markdown", key="chat_export")

    pending = st.session_state.pop("pending_prompt", None)
    prompt = pending or st.chat_input("Ask about this analysis…")
    if prompt:
        history.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑‍💼"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🛰️"):
            with st.status("Agent thinking…", expanded=False) as status_ui:
                outcome = chat_session.send(prompt)
                status_ui.update(label=f"Answered ({len(outcome['trace'])} tool calls)",
                                 state="complete", expanded=False)
            st.markdown(outcome["answer"])
            if outcome["trace"]:
                _render_trace(outcome["trace"])
        history.append({"role": "assistant", "content": outcome["answer"],
                        "trace": outcome["trace"]})


def model_value(summary, cloud_status, provider_label, local_status):
    """Model name for the chosen chat backend (local path acts as its id)."""
    if provider_label.startswith("Local"):
        return None  # handled by the local runner
    from satscene import advisor as _advisor_module

    name = next((key for key, label in _advisor_module.PROVIDER_LABELS.items()
                 if label == provider_label), None)
    return cloud_status[name]["model"] or "model-name"


def _chat_fn(provider_label: str, model: str | None, messages: list[dict[str, str]]):
    """Uniform messages-in/text-out callable for both backends."""
    if provider_label.startswith("Local"):
        from satscene.agentic import load_local_config

        local_config = load_local_config()
        runner = get_local_runner(local_config["model_path"])
        return runner.chat(messages)
    from satscene import advisor as _advisor_module

    name = next((key for key, label in _advisor_module.PROVIDER_LABELS.items()
                 if label == provider_label), None)
    return _advisor_module.call_messages(name, model, messages)


def page_chat() -> None:
    try:
        _chat_page_impl()
    except RuntimeError as error:  # missing runtime/weights — explain, don't crash
        st.error(f"Chat backend unavailable: {error}")
        st.caption("Fix: `pip install mlx-lm`, then download the model from the "
                   "Map page → AI analyst → Local model settings.")


def page_review() -> None:
    st.markdown("## :material/verified_user: Analyst review")
    active = Path(st.session_state.get("project_path", str(WORK_DIR / "workbench.satproj")))
    if not active.is_file():
        st.info(f"No project at {active}; classify something first.")
        return
    with _safe_project(active) as project:
        flagged = project.list_predictions(low_confidence_only=True, limit=30)
        st.subheader(f"Flagged predictions ({len(flagged)})")
        if not flagged:
            st.caption("Nothing flagged — classify a batch to populate the review queue.")
        for row in flagged:
            with st.expander(f"{Path(row['image']).name} → {row['predicted_class']} "
                             f"({row['confidence']:.2f})"):
                st.caption(f"run `{row['run']}` · model `{row['model_name']}` · "
                           f"raw {row['raw_confidence']:.2f}")
                col1, col2, col3 = st.columns(3)
                action = st.segmented_control(
                    "Decision", ("accept", "correct", "reject"),
                    key=f"action_{row['prediction_id']}",
                )
                true_class = None
                if action == "correct":
                    options = [name for name, _ in (row["top_k"] or [])]
                    true_class = st.selectbox("True class", options,
                                              key=f"class_{row['prediction_id']}")
                note = st.text_input("Note (optional)", key=f"note_{row['prediction_id']}")
                if action is None:
                    st.caption("Choose accept, correct, or reject to record a decision.")
                elif col1.button("Record", key=f"save_{row['prediction_id']}"):
                    try:
                        project.add_correction(row["prediction_id"], action,
                                               true_class=true_class, note=note or None)
                        st.success("Recorded")
                    except ValueError as error:
                        st.error(str(error))

        st.subheader("Retraining manifest (corrected labels)")
        manifest = project.retraining_manifest()
        if manifest:
            st.dataframe(manifest, width="stretch", hide_index=True)
            st.download_button("Download JSON manifest",
                               json.dumps(manifest, indent=2).encode(),
                               "retraining_manifest.json", "application/json")
        else:
            st.caption("No corrected labels recorded yet.")


def _sidebar() -> str:
    """Claude-style sidebar: identity, primary action, nav, model, status."""
    pages = {
        "Dashboard": ("dashboard", page_dashboard),
        "Analysis (AOI)": ("map", page_map),
        "Batch": ("batch", page_batch),
        "Agent chat": ("chat", page_chat),
        "Review": ("review", page_review),
        "Project & data": ("project", page_project),
    }
    with st.sidebar:
        st.markdown("### :material/satellite_alt: SatScene")
        st.caption("Local scene-intelligence workbench")
        if st.button(":material/add: New analysis", width="stretch",
                     icon=":material/add:", type="primary"):
            for key in ("aoi_source", "aoi_key", "aoi_summary", "aoi_preview",
                        "aoi_change", "chat_key", "chat_history", "chat_session",
                            "advisor_result", "advisor_result_key", "advisor_trace"):
                st.session_state.pop(key, None)
            st.session_state["nav"] = "Analysis (AOI)"
            st.rerun()

        st.caption("WORKSPACES")
        selection = st.radio("Workspace", list(pages.keys()),
                             key="nav", label_visibility="collapsed")

        st.divider()
        st.caption("ANALYSIS MODEL")
        try:
            options, _mapping = _analysis_model_options()
            st.selectbox("Model", options, key="analysis_model",
                         label_visibility="collapsed")
            run_name, reason = _resolved_run()
            record = _registry_record(run_name)
            validation = (record or {}).get("validation") or {}
            st.caption(f":material/check_circle: **{run_name}**"
                       + (f"  \n:material/info: Auto: {reason}" if reason else "")
                       + (f"  \n:material/insights: val macro-F1 "
                          f"{validation.get('macro_f1'):.3f}"
                          if validation.get("macro_f1") else ""))
        except Exception as error:
            st.caption(f":material/warning: {error}")

        st.divider()
        st.caption("SYSTEM")
        try:
            from satscene.agentic import load_local_config, model_status

            local = model_status(load_local_config())
            agent_state = (f"{local['runtime']} · model "
                           + ("ready" if local["model_downloaded"]
                              else "not downloaded"))
        except Exception:
            agent_state = "unavailable"
        st.caption(f":material/psychology: Agent: {agent_state}")
        usage = workbench_usage()
        st.caption(f":material/database: Scratch: {usage['total_mb']} MB "
                   f"({usage['files']} files)")
        st.caption("v0.1.0 · fully local · models/ + runs/")
    return selection


def _registry_record(run_name: str) -> dict | None:
    try:
        from satscene.registry import inspect_run

        return inspect_run(Path("runs") / run_name)
    except Exception:
        return None


def main() -> None:
    if "nav" not in st.session_state:
        st.session_state["nav"] = "Dashboard"
    pages = {
        "Dashboard": page_dashboard,
        "Analysis (AOI)": page_map,
        "Batch": page_batch,
        "Agent chat": page_chat,
        "Review": page_review,
        "Project & data": page_project,
    }
    selection = _sidebar()
    _hero()
    pages[selection]()


def _launch() -> None:
    """Start the Streamlit server for this module (python -m satscene.workbench)."""
    script = Path(__file__).resolve()
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(script),
                    "--server.headless=false", "--browser.gatherUsageStats=false"])


def _running_inside_streamlit() -> bool:
    """True when the current script execution belongs to a Streamlit run."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:  # pragma: no cover - streamlit always present here
        return False
    return get_script_run_ctx() is not None


if __name__ == "__main__":
    # Streamlit executes the script with __name__ == "__main__" too; only
    # spawn a server when this module was invoked directly from the CLI.
    if _running_inside_streamlit():
        main()
    else:
        _launch()

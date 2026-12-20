# SatScene Workbench

The Workbench is the product layer on top of the SatScene engine: a local
analyst GUI for **batch inference, georeferenced AOI mapping, and human
review**. It packages four capabilities that previously existed only as
separate diagnostics into one workflow.

## Launch

```bash
python -m satscene.workbench          # starts the Streamlit server and opens a browser
```

or directly: `streamlit run src/satscene/workbench.py`.

## Architecture

```
workbench.py (UI shell)
  ├─ satscene.registry   discover runs/ and resolve checkpoints + metadata
  ├─ satscene.engine     ScenePredictor: single/batch inference, temperature
  │                      calibration, low-confidence flagging, CSV export
  ├─ satscene.geo        tile-grid inference over GeoTIFF; writes thematic
  │                      classes GeoTIFF, confidence GeoTIFF, tile CSV, preview PNG
  └─ satscene.project    SceneProject (.satproj, SQLite): images, predictions,
                         analyst corrections, retraining manifest
CLI companions:
  python -m satscene.batch --images <dir|glob> --run <run> [--project x.satproj]
  python -m satscene.tiles --image <aoi.tif> --run <run> --output-dir <dir>
```

The GUI stores no model logic; every command above is scriptable without it.

## Workspaces

1. **Project** — open or create a `.satproj` file; inspect prediction counts,
   sessions per run, and the predicted class mix.
2. **Batch** — upload images (or point at a dataset directory), classify with
   any registered run, review ranked predictions with raw vs calibrated
   confidence, flag low-confidence items, export CSV, and persist the session.
3. **Map (AOI)** — upload a RGB GeoTIFF; the engine tiles it (configurable
   tile size/stride), classifies every window, and overlays the thematic
   class layer on a Leaflet map (EPSG:4326 rasters). Outputs are GIS-ready:
   the thematic and confidence GeoTIFFs keep the source CRS/transform and
   drop into QGIS/ArcGIS directly.
4. **Review** — accept / correct / reject flagged predictions. Corrections
   never modify predictions (the model record stays auditable) and the
   corrected-label manifest exports as JSON for future retraining.

## Conventions

- Runs are discovered from `runs/<name>/best_model.pth`; the checkpoint's own
  metadata (class order, model name, input size) always wins over config files.
- Calibrated confidence applies the mean cross-fitted validation temperature
  recorded in each run's `validation/metrics.json`, when present.
- Thematic class IDs in `*_classes.tif` follow the checkpoint's class order;
  255 is an explicit "no prediction" nodata value.

## Phase 5 capabilities: online AOI acquisition + AI analyst

- **Pick on map** — draw a rectangle anywhere on Earth (Leaflet draw tools) or
  enter coordinates / drop a GeoJSON AOI; the workbench fetches real satellite
  tiles (Esri World Imagery by default, OSM available), mosaics them in Web
  Mercator, reprojects to EPSG:4326, and classifies them with the existing
  pipeline. No local data required.
- **Multispectral band picker** — rasters with more than three bands expose a
  red/green/blue band selector passed through to tiled classification.
- **Change screening** — upload a second-date GeoTIFF of the same area and get
  per-class share deltas (percentage points), with a comparability warning
  when tiling settings differ.
- **GeoJSON export** — per-tile predictions as a point FeatureCollection
  (class, confidence, flagged) for direct QGIS/ArcGIS import.
- **AI analyst** (`satscene.advisor`) — sends an aggregate, privacy-safe JSON
  context (class mix, confidence stats, flag rules, most-uncertain tiles —
  never imagery) to a user-configured LLM and renders a markdown scene
  report. Providers: OpenAI (`OPENAI_API_KEY`), Anthropic
  (`ANTHROPIC_API_KEY`), or any OpenAI-compatible endpoint
  (`CUSTOM_AI_BASE_URL` + `CUSTOM_AI_API_KEY`; covers OpenRouter, DeepSeek,
  local servers). Without keys, a deterministic rule-based report keeps the
  workflow offline-capable. Keys live in the environment or
  `.streamlit/secrets.toml` and are never stored or logged by the app.

## Phase 9: SatScene Studio (FastAPI + SPA), detection, geo database

- **SatScene Studio** — a modern single-page application served by FastAPI
  (`python -m uvicorn satscene.webserver:app --port 8766`): custom dark
  glassmorphism UI with Chart.js dashboards, drag-and-drop upload zones,
  and canvas-drawn detection results. Endpoints call the same engine as the
  Streamlit workbench.
- **Visual follow-up chat** — attach an image in Studio or select “Ask” on a
  classified image. The visible active-image indicator means subsequent chat
  questions send the same image to the local VLM; remove it with the adjacent
  button or start a new chat to stop. A new attachment replaces the active
  image. Uploaded files remain in `runs/studio/uploads` until housekeeping
  removes them; clearing chat does not delete them. The image reference is
  held in browser memory, not persisted as a conversation. A missing file or
  text-only model produces an error. Visual observations and classifier
  predictions are advisory and require human review. Follow-up VLM answers
  can contradict earlier observations even when the same image is sent again;
  independently verify important conclusions against the imagery.
- **Inspect an AOI tile** — select a tile in the Studio analysis map and ask
  the agent about it. Studio extracts that saved session's pixel window from
  its source raster and sends it to the local VLM; later questions reuse the
  image and session until the attachment is removed. For date comparisons the
  image is from the later date only, not a visual comparison of both dates.
  The PNG uses bands 1–3, clipped to 8-bit values without a multispectral
  stretch; edge windows exclude the classifier's zero padding, and large
  images may be reduced for the VLM. This rendering may differ from the model
  input and is not a calibrated visualization. Saved raster files must remain
  under Studio's managed uploads or fetched-AOI directories; if removed, the
  request fails. Generated tile images remain in Studio uploads until removed
  by housekeeping. Existing chat history may still influence VLM responses;
  independently check all observations.
- **Local VLM setup** — on Apple Silicon, install the Studio, Workbench, and
  local-AI extras with `pip install -e '.[studio,workbench,local-ai]'` and set
  `model_path` in `configs/local_ai.yaml` to the local MLX-format weights. The
  MLX VLM runs natively on macOS, not in the Linux Docker container.
- **Object detection** (`satscene.detection`) — the project-specific YOLO
  detector is fine-tuned on the project's own 14-class YOLO annotations via
  `train_scene_detector()` → `runs/detector/scene/`). Boxes are drawn on a
  canvas in the browser; detection is decision support, not a survey product.
- **Geospatial database** (`satscene.geodb`) — DuckDB file
  `runs/geo.duckdb` storing sessions, per-tile predictions with
  EPSG:4326 point geometry, and analyst corrections; the dashboard reads
  its SQL aggregates and every session exports as GeoJSON. The DuckDB
  `spatial` extension is used when installable; without it the same tables
  work on lon/lat columns (the UI shows which mode is active).

## Phase 8: Claude-style interface, dashboard, auto model switching

- **Professional sidebar** — primary "New analysis" action (resets sessions),
  WORKSPACES navigation (Dashboard · Analysis · Batch · Agent chat · Review ·
  Project & data), an ANALYSIS MODEL card, and SYSTEM status (agent runtime,
  scratch size).
- **Dashboard** — the default landing page: KPI cards (runs, predictions,
  corrections, scratch), a quick-start upload zone routing GeoTIFF → Analysis,
  GeoJSON → auto AOI fetch, and images → Batch; project class mix and
  cross-run validation charts; latest-session card.
- **Auto model switching** — `registry.auto_select_run` ranks recorded runs by
  validation macro-F1 (balanced accuracy/accuracy tie-breakers) and states the
  reason ("highest validation macro-F1 (0.799), +0.018 over …"); the sidebar
  choice applies to Analysis, Batch, and chat context everywhere.
- **Geoanalysis panels** — on the Analysis page: risk–coverage (abstention),
  calibration (recorded reliability bins), run comparison, dataset audit, and
  McNemar pairs, each rendered from recorded artifacts.

## Phase 7: agent chat + cache housekeeping

- **💬 Agent chat** — a conversational workspace tab: ask questions about the
  current analysis ("Which tiles should I verify?", "What dominates the
  scene?") and the agent answers with real numbers, calling its lookup tools
  as needed. Runs the local Qwen model by default; cloud backends activate
  when their keys are present. Conversation history, per-answer tool traces,
  and a clear-conversation control are built in.
- **Session persistence** — the latest classification is snapshotted to
  `runs/workbench/last_session.json` and restored automatically after a
  server restart, so the AI analyst and chat remain available without
  re-classifying.
- **Cache housekeeping** (`satscene.housekeeping`) — tiling outputs now reuse
  one stable directory per configuration instead of timestamped copies; a
  retention policy prunes old tiling dirs, briefs, AOI fetches, uploads, and
  Grad-CAM overlays (newest kept). Managed from the Project page
  ("Storage & cache") or the `satscene-clean` CLI (`--keep N --dry-run`).

## Phase 6 capability: on-device agentic AI (Qwen via MLX)

`satscene.agentic` runs a Qwen-class language model **entirely on this Mac**
through Apple's MLX runtime — no API calls, no data leaves the machine.

- **Model in the project**: weights live in `models/<name>/` (git-ignored) and
  the pointer is kept in `configs/local_ai.yaml` (`model_path` field, default
  `models/qwen2.5-vl-7b-instruct-4bit`; download it into the project through
  the local-model panel before first use).
  Editable from the Workbench AI-analyst panel, with a one-click download
  from the Hugging Face repo into that path.
- **Tool-calling agent**: `run_agent` gives the model five analysis tools —
  `class_mix`, `tile_details`, `confidence_stats`, `program_flags`,
  `change` — and a strict one-JSON-object-per-turn protocol. The loop forces
  a final answer on the last step, deduplicates repeated calls, tolerates
  unescaped-JSON envelopes from small models, and falls back to the rule-based
  report if the budget is exhausted. Every decision is recorded in an
  inspectable trace shown under the report.
- **Privacy**: analysis lookup tools return aggregates and tile coordinates;
  Studio visual chat also sends selected imagery to the local vision model.

## Phase 2/3 capabilities

- **Use-case programs** (`satscene.usecases`): the 14 classes map onto four
  analyst programs — coastal & hydro, urban & infrastructure, agriculture &
  vegetation, hazard screening. Each program defines flag rules evaluated
  against the class mix of a session (tile shares, per-class mean confidence,
  low-confidence share) and reuses the knowledge-table follow-ups.
- **AOI brief** (`satscene.report`): self-contained HTML decision-support
  report — provenance, class mix with palette, flags, follow-ups, flagged
  tiles, embedded preview, and standing limitations. Downloadable from the
  Map workspace.
- **Grad-CAM explanations** (`satscene.explain`): class-activation overlays
  for conv (`ConvNeXtV2`), channels-last (`SwinV2`), and token (`DINOv2`)
  feature layouts; CLI via `python -m satscene.explain` and on-demand in the
  Batch workspace.
- **Selective prediction** (`satscene.engine.risk_coverage_rows`):
  coverage/accuracy operating points when the lowest-confidence predictions
  are deferred for review instead of accepted.
- **Model cards** (`python -m satscene.modelcard <run>`): generated markdown
  cards describing a run's recipe, recorded metrics, and caveats.
- **Container** (`Dockerfile` and `compose.yaml`): CPU-only Docker deployment
  for FastAPI Studio, not the Streamlit Workbench. It mounts `runs/` and
  `data/`; MLX local AI is unavailable in the Linux container, and object
  detection needs the optional `detection` extra.

## Status

- Covered by `tests/test_engine_stack.py` (registry, engine, project, geo
  end-to-end with a deterministic stub model).
- Depends on `rasterio` (geo layer) and `streamlit`/`folium`/
  `streamlit-folium` (GUI); install with
  `pip install -e '.[workbench]'` or install those packages directly.

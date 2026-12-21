# SatScene Technical Guide

This companion document contains the research, architecture, model, data, deployment,
and reproducibility details for SatScene. For the concise project overview and quick
start, see the [GitHub README](../README.md).

## Guide contents

- [Project scope and architecture](#1-project-scope)
- [Dataset and methods](#2-dataset-and-label-construction)
- [Experimental results and limitations](#5-results)
- [Installation, operation, and deployment](#8-reproducibility-and-use)
- [Software map, documentation, and references](#9-software-and-archive-contents)

---

## Abstract

SatScene is research software for understanding overhead imagery, built in two stages.
**HW1** converts object-detection annotations into image-level scene labels for a
1,000-image, 14-class dataset and compares three pretrained classifiers: ConvNeXtV2-Tiny,
SwinV2-Tiny and DINOv2 ViT-S/14. ConvNeXtV2-Tiny leads the recorded runs with 80.0%
validation accuracy and 0.799 macro-F1, and 88.0% test accuracy. **HW2** turns that
classifier into **SatScene Studio**, a local geospatial workspace. An analyst can draw
any area on a satellite map and get its place name, land-cover profile, object counts and
severity-ranked flags; compare two dated imagery releases with pixel-level change
measured in km²; inspect GeoJSON, Shapefile, KML, GPX, CSV and GeoTIFF files; and ask
ten AI agent roles to explain the results. All ten roles are served by one
Qwen2.5-VL-7B vision-language model running on Apple silicon through MLX, and each role
answers only from the evidence it is allowed to see. Each HW1 backbone was trained once
with one seed, so the results do not establish a stable ranking or geographic
generalization, and Studio outputs are screening evidence for an analyst, not verified
ground truth.

**Keywords —** remote sensing; satellite imagery; scene classification; transfer
learning; ConvNeXt; Swin Transformer; DINOv2; change detection; object detection;
vision-language models; on-device AI agents; decision support

**Dataset provenance:** [source and export details](../resources/README.md) ·
**Software citation:** [CITATION.cff](../CITATION.cff) ·
**Slides:** [HW1 → HW2 presentation](../presentation/presentation.tex)

## Contents

- [Project status: what is done so far](#project-status-what-is-done-so-far)
- [1. Project scope](#1-project-scope)
  - [1.1 Solution architecture](#11-solution-architecture)
  - [1.2 End-to-end pipeline](#12-end-to-end-pipeline)
  - [1.3 AI agent architecture](#13-ai-agent-architecture)
  - [1.4 How the agents think and run locally](#14-how-the-agents-think-and-run-locally)
  - [1.5 Studio interface design system](#15-studio-interface-design-system)
  - [1.6 Map workspace and geospatial data pipeline](#16-map-workspace-and-geospatial-data-pipeline)
- [2. Dataset and label construction](#2-dataset-and-label-construction)
- [3. Methods](#3-methods)
  - [3.4 Algorithm pseudocode and implementation correspondence](#34-algorithm-pseudocode-and-implementation-correspondence)
- [4. Experimental protocol](#4-experimental-protocol)
- [5. Results](#5-results)
  - [5.6 HW2 system demonstration](#56-hw2-system-demonstration)
- [6. Discussion](#6-discussion)
- [7. Limitations](#7-limitations)
- [8. Reproducibility and use](#8-reproducibility-and-use)
  - [8.1 Environment](#81-environment)
  - [8.5 Run the applications and tests](#85-run-the-applications-and-tests)
  - [8.6 Docker deployment](#86-docker-deployment)
- [9. Software and archive contents](#9-software-and-archive-contents)
- [References and licenses](#references-and-licenses)

## Project status: what is done so far

The project is complete through HW2. Every item below is implemented, runs locally and
is covered by the automated test suite (274 Python tests plus a JavaScript frontend
test, all passing).

| Stage | Deliverable | Status | Where |
|---|---|---|---|
| HW1 | Dataset download, split audit and duplicate check | Done | [`scripts/`](../scripts/), `runs/comparison/dataset_audit/` |
| HW1 | YOLO annotations → one scene label per image (dominant object) | Done | [`labels.py`](../src/satscene/labels.py), [§2](#2-dataset-and-label-construction) |
| HW1 | Fine-tuning and comparison of ConvNeXtV2-Tiny, SwinV2-Tiny, DINOv2 ViT-S/14 | Done | [`notebooks/`](../notebooks/), [`configs/comparison/`](../configs/comparison/), `runs/<model>/` |
| HW1 | Validation and test evaluation, calibration, per-class diagnostics, McNemar | Done | [§5](#5-results), `runs/comparison/` |
| HW1 | Shared inference engine, batch/tiles CLIs, Grad-CAM, model cards, Gradio app | Done | [`engine.py`](../src/satscene/engine.py), [`registry.py`](../src/satscene/registry.py) |
| HW2 | SatScene Studio: FastAPI backend, Vue single-page app, enterprise UI, light/dark themes | Done | [`webserver.py`](../src/satscene/webserver.py), [`src/webapp/static/`](../src/webapp/static/) |
| HW2 | **Map area**: analyse any area drawn on a satellite map | Done | [`areaintel.py`](../src/satscene/areaintel.py), [`geo.py`](../src/satscene/geo.py) |
| HW2 | **Date compare**: pixel change in km² between two dated imagery releases | Done | [`areaintel.py`](../src/satscene/areaintel.py) |
| HW2 | **Object counts**: vehicles, aircraft, ships, storage tanks, courts and pools (YOLO26x-OBB) | Done | [`areaintel.py`](../src/satscene/areaintel.py), `models/detectors/` |
| HW2 | **Geodata**: GeoJSON, Shapefile, KML, GPX, CSV, GeoTIFF/COG; NDVI, NDWI, NDBI | Done | [`geodata.py`](../src/satscene/geodata.py) |
| HW2 | **Flags**: urban, water, vegetation, agriculture, hazard, change and data-quality screening | Done | [`areaintel.py`](../src/satscene/areaintel.py) |
| HW2 | **Ten local AI agents** on Qwen2.5-VL with a deterministic router and grounded tools | Done | [`agents.py`](../src/satscene/agents.py), [`agentic.py`](../src/satscene/agentic.py) |
| HW2 | Live classify review queue; dataset eval with κ, ECE, reliability and confusion heatmap | Done | [`app.js`](../src/webapp/static/app.js) |
| HW2 | Presentation of the HW1 → HW2 work | Done | [`presentation/`](../presentation/) |
| Next | Repeated seeds, georeferenced retraining with a water class, agent-answer benchmark | Planned | [§7](#7-limitations) |

### From HW1 to HW2 at a glance

| HW1 limitation | HW2 capability |
|---|---|
| One label per image, no location | Classify every tile of a real map area and draw the result on the map |
| No notion of time | Compare two dated satellite releases and measure pixel change in km² |
| Scene classes only | Count objects: ships, planes, vehicles, storage tanks, pools and courts |
| JPEG input only | Read GeoJSON, Shapefile, KML, GPX, CSV and GeoTIFF/COG files |
| Numbers need an expert to interpret | Ten local agents explain the recorded results in plain language |
| Accuracy only | Calibration, Cohen's κ, review queue, selective accuracy and confusion heatmap |

## 1. Project scope

SatScene has two layers, built in two stages:

- **Model layer (HW1).** Image-level land-use scene classification on a small
  remote-sensing dataset: obtain and inspect the data; derive single-image targets from
  YOLO annotations; prepare RGB inputs; fine-tune and select models on validation data;
  evaluate the selected checkpoints; and serve ranked, calibrated predictions through a
  shared inference engine. The repository has two training workflows, the notebook's
  three-backbone scientific comparison and the configurable package trainer. Their
  settings and checkpoints are separate and should not be confused.
- **System layer (HW2).** SatScene Studio puts the selected classifier to work on real
  geography: areas drawn on a satellite map, dated imagery releases, uploaded GIS files
  and object detection. Ten local AI agent roles explain the results
  ([§1.3](#13-ai-agent-architecture)–[§1.4](#14-how-the-agents-think-and-run-locally)).

The HW1 benchmark images are ordinary JPEGs without coordinates, a coordinate reference
system, geotransforms or multispectral bands. The benchmark experiments therefore
analyse image appearance only and cannot evaluate geographic generalization. Studio's
geospatial features work on georeferenced inputs instead: fetched map imagery, uploaded
GeoTIFFs (including NDVI, NDWI and NDBI when the bands exist) and vector layers. These
are product capabilities demonstrated in [§5.6](#56-hw2-system-demonstration), not
results measured by the HW1 benchmark.

### Project contributions and scope

This repository's contribution is an integrated, inspectable workflow rather than a
new neural-network architecture or a new satellite dataset:

1. It documents the conversion from object-level YOLO labels to one image-level target,
   including the tie and missing-label rules.
2. It provides one comparable fine-tuning protocol for three pretrained backbones,
   plus a distinct configurable package trainer.
3. It records validation and test metrics, class-level diagnostics, and implementation
   references, while stating the limits of one-seed evaluation on proxy labels.
4. It connects trained classifiers to a shared inference engine, browser applications,
   command-line tools, geospatial workflows, and auditable analyst review.
5. It adds a local geospatial analysis layer: area profiling, two-date pixel change with
   confirmed class transitions, object counting at checked ground resolution, readers
   for common GIS formats, and severity-ranked screening flags.
6. It designs a multi-agent layer in which one local vision-language model takes ten
   roles, each limited to the evidence it needs. Answers are grounded in recorded
   numbers, and nothing the analyst asks or uploads leaves the computer.

The results are a project-scale baseline, not a claim of state-of-the-art performance.
Suggestions, flags and AI-generated answers are advisory, not automated GIS actions.
The benchmark dataset and pretrained weights are third-party resources; this project
does not claim ownership of them.

### 1.1 Solution architecture

SatScene has two model-development paths, one shared inference layer, three application
interfaces, and an on-device multi-agent AI layer built on one local vision-language
model. The diagram shows how imagery and model evidence move through the system, from
dataset preparation to human review. [§1.2](#12-end-to-end-pipeline) walks through the
pipeline stage by stage, [§1.3](#13-ai-agent-architecture) details the agent layer,
[§1.4](#14-how-the-agents-think-and-run-locally) explains how the agents reason and run
on the local computer, [§1.5](#15-studio-interface-design-system) covers the Studio
interface and [§1.6](#16-map-workspace-and-geospatial-data-pipeline) the map workspace
and geospatial data pipeline.

```mermaid
flowchart TB
    %% ── 01. Data and model development ────────────────────────────
    subgraph TRAIN["01  DATA & MODEL DEVELOPMENT"]
        direction LR
        DATA["YOLO dataset export<br/>RGB imagery + bounding boxes"]
        LABELS["Dominant-object<br/>proxy labels"]
        SPLITS["Train / validation /<br/>test splits"]
        CLASSIFIERS["Scene classifiers<br/>ConvNeXtV2 · SwinV2 · DINOv2"]
        CLS_CKPT["Selected classifier<br/>checkpoints + metrics"]
        DET_TRAIN["YOLO detector training<br/>original box annotations"]
        DET_CKPT["Detector checkpoint"]

        DATA --> LABELS --> SPLITS --> CLASSIFIERS --> CLS_CKPT
        DATA --> DET_TRAIN --> DET_CKPT
    end

    %% ── 02. Runtime inference ──────────────────────────────────────
    subgraph INFERENCE["02  RUNTIME MODEL SERVICES"]
        direction LR
        REGISTRY["Model registry<br/>explicit run or auto-selection"]
        PREDICTOR["ScenePredictor<br/>preprocess · infer · calibrate"]
        REPORT["Prediction report<br/>top-3 scores · confidence · review flag"]
        DETECTOR["YOLO scene detector<br/>candidate boxes + labels"]
        OBJECTS["YOLO11 OBB object counter<br/>DOTA: vehicles · aircraft · ships<br/>tanks · courts · pools"]

        REGISTRY --> PREDICTOR --> REPORT
        DETECTOR
        OBJECTS
    end

    CLS_CKPT --> REGISTRY
    DET_CKPT --> DETECTOR

    %% ── 03. Product interfaces and data ────────────────────────────
    subgraph APPS["03  APPLICATION & DATA LAYER"]
        direction LR
        CLI["CLI / batch<br/>inference"]
        WORKBENCH["Streamlit Workbench<br/>batch · GeoTIFF · maps · review"]
        STUDIO["FastAPI Studio<br/>classification · map areas · date compare<br/>geodata · detection"]
        INTEL["Area intelligence<br/>land-cover profile · pixel change<br/>programme flags · reverse geocode"]
        GEODATA["Geodata readers<br/>GeoJSON · Shapefile · KML · GPX<br/>CSV · GeoTIFF/COG"]
        IMAGERY[("Esri World Imagery<br/>+ dated Wayback releases")]
        WEBUI["Studio web interface<br/>analysis · dashboard · analyst chat"]
        GEODB[("DuckDB<br/>sessions · tile predictions<br/>analyst corrections")]
        GEO["Geospatial outputs<br/>GeoJSON · map layers · AOI summaries"]

        STUDIO --> WEBUI
        STUDIO <--> GEODB
        STUDIO --> GEO
        WORKBENCH --> GEO
        IMAGERY --> STUDIO
        STUDIO --> INTEL
        STUDIO --> GEODATA
    end

    PREDICTOR --> CLI
    PREDICTOR --> WORKBENCH
    PREDICTOR --> STUDIO
    DETECTOR --> STUDIO
    OBJECTS --> STUDIO
    REPORT --> STUDIO

    %% ── 04. On-device multi-agent AI ───────────────────────────────
    subgraph ANALYST["04  ON-DEVICE MULTI-AGENT AI"]
        direction LR
        QUESTION["User message<br/>optional image · optional pinned agent"]
        ROUTER["Agent router<br/>deterministic intent scoring"]
        AGENTS["Ten agent roles<br/>assistant · area · change · detection<br/>raster · vector · risk · model · vision · report"]
        TOOLKIT["Analysis toolkit<br/>role-scoped tool allow-lists"]
        RESOLVER["Managed image resolver<br/>server-side image reference"]
        CLASS_EVIDENCE["Classifier evidence<br/>predicted class + top-k scores"]
        DET_EVIDENCE["Detection evidence<br/>YOLO labels + pixel boxes"]
        AOI_EVIDENCE["Session & run evidence<br/>class mix · flags · change<br/>recipes · metrics · audit"]
        AREA_EVIDENCE["Area & data evidence<br/>place · objects · pixel change<br/>flags · raster/vector summaries"]
        QWEN["Qwen2.5-VL-7B-Instruct<br/>local MLX model, one worker thread"]
        ANSWER["Streamed Markdown answer<br/>agent · routing reason · tool trace"]
        HUMAN["Human verification<br/>and decision"]

        QUESTION --> ROUTER --> AGENTS
        AGENTS --> TOOLKIT
        RESOLVER --> QWEN
        CLASS_EVIDENCE --> TOOLKIT
        DET_EVIDENCE --> TOOLKIT
        AOI_EVIDENCE --> TOOLKIT
        AREA_EVIDENCE --> TOOLKIT
        TOOLKIT --> QWEN
        AGENTS --> QWEN --> ANSWER --> HUMAN
    end

    WEBUI --> QUESTION
    STUDIO --> RESOLVER
    REPORT --> CLASS_EVIDENCE
    DETECTOR --> DET_EVIDENCE
    GEODB --> AOI_EVIDENCE
    INTEL --> AREA_EVIDENCE
    GEODATA --> AREA_EVIDENCE

    %% ── Visual grouping ────────────────────────────────────────────
    classDef data fill:#e8f1ff,stroke:#4779b8,color:#142b45,stroke-width:1.2px
    classDef model fill:#eee9ff,stroke:#8065c5,color:#2b2046,stroke-width:1.2px
    classDef service fill:#e4f5ef,stroke:#409579,color:#15392f,stroke-width:1.2px
    classDef analyst fill:#fff1dc,stroke:#c58a38,color:#4a2d0b,stroke-width:1.2px
    classDef human fill:#fce8ec,stroke:#c65d73,color:#4b1f2a,stroke-width:1.2px

    class DATA,LABELS,SPLITS,CLS_CKPT,DET_CKPT data
    class CLASSIFIERS,REGISTRY,PREDICTOR,REPORT,DETECTOR,DET_TRAIN,OBJECTS model
    class CLI,WORKBENCH,STUDIO,WEBUI,GEODB,GEO,INTEL,GEODATA,IMAGERY service
    class QUESTION,ROUTER,AGENTS,TOOLKIT,RESOLVER,CLASS_EVIDENCE,DET_EVIDENCE,AOI_EVIDENCE,AREA_EVIDENCE,QWEN,ANSWER analyst
    class HUMAN human
```

**Deployment boundary**

| Runtime | What runs there | Limitation |
|---|---|---|
| Native Apple Silicon macOS | FastAPI Studio, local MLX runtime, Qwen2.5-VL multi-agent chat | Requires the `[local-ai]` extra (`mlx-lm`, `mlx-vlm`) and local model weights in `models/`. |
| Any Studio runtime with internet | Map basemaps, Esri World Imagery and Wayback fetches, Nominatim place search and reverse geocoding | Imagery and place names come from public services; analysis, models and agents still run locally. |
| Docker Compose | CPU-based FastAPI Studio and shared application APIs | MLX/Qwen is not included in the Linux container. |

**How the agents assemble evidence:** every chat message is first routed to one agent
role (§1.3). The general assistant receives only the conversation, so it can answer any
question directly. The analyst roles receive only the evidence their role allows:
classifier scores, detector outputs, a compact snapshot of the active session, or the
recorded run artifacts. An attached image is resolved through a managed server-side
reference and seen by the model in the same generation. These are kept as distinct
evidence types. Aggregate AOI statistics are not assumed to describe an individual
image, and model predictions are not treated as ground truth. Every response is
advisory and the analyst remains responsible for verification.

**Dataset and model distinction:** The image-level classifier is trained using
dominant-object proxy labels derived from YOLO annotations. The separately trained
YOLO detector predicts annotated regions. Detector boxes are not a complete inventory
of physical objects, and neither model output is verified ground truth.

### 1.2 End-to-end pipeline

The current pipeline has four stages. Stage 1 is the HW1 model work. Stages 2–4 are the
HW2 system that runs inside Studio on the analyst's computer.

```mermaid
flowchart LR
    subgraph S1["1 · Build the models (HW1)"]
        direction TB
        A1["Kaggle / Roboflow<br/>YOLO export"] --> A2["Dominant-object<br/>scene labels"] --> A3["Fine-tune three<br/>backbones"] --> A4["Select on val macro-F1<br/>+ temperature calibration"]
    end
    subgraph S2["2 · Bring in data (HW2)"]
        direction TB
        B1["Map area<br/>drawn or searched"]
        B2["Dated Wayback<br/>release"]
        B3["GIS file<br/>vector or raster"]
        B4["Images or a<br/>labelled split"]
    end
    subgraph S3["3 · Analyse locally"]
        direction TB
        C1["Tile classification<br/>ConvNeXtV2-Tiny"]
        C2["Object counts<br/>YOLO26x-OBB"]
        C3["Pixel change +<br/>confirmed transitions"]
        C4["Raster / vector<br/>summaries, indices"]
        C5["Area profile<br/>+ severity-ranked flags"]
    end
    subgraph S4["4 · Store and explain"]
        direction TB
        D1[("DuckDB<br/>session")] --> D2["Agent router<br/>→ one of ten roles"] --> D3["Qwen2.5-VL<br/>on MLX"] --> D4["Analyst review,<br/>exports, reports"]
    end
    A4 --> C1
    B1 --> C1
    B1 --> C2
    B2 --> C3
    B3 --> C4
    B4 --> C1
    C1 --> C5
    C2 --> C5
    C3 --> C5
    C4 --> D1
    C5 --> D1
```

| # | Stage | What happens | Code | Output |
|---|---|---|---|---|
| 1 | Data and labels | Parse YOLO boxes and polygons, assign the dominant class, audit splits and duplicates | [`labels.py`](../src/satscene/labels.py), [`data.py`](../src/satscene/data.py), [`audit_split_duplicates.py`](../scripts/audit_split_duplicates.py) | Train / valid / test image lists |
| 2 | Training | Fine-tune each backbone and select on validation macro-F1; run diagnostics record a calibration temperature | [`train.py`](../src/satscene/train.py), [notebook](../notebooks/GIS_project_original.ipynb) | `runs/<model>/best_model.pth` + metrics |
| 3 | Inference engine | Discover runs, preprocess, predict top-3, apply the recorded temperature, flag low confidence | [`registry.py`](../src/satscene/registry.py), [`engine.py`](../src/satscene/engine.py) | Prediction report per image or tile |
| 4 | Imagery and data intake | Fetch Esri tiles in parallel and clip them to the drawn box; read vector and raster files and reproject them to WGS84 | [`geo.py`](../src/satscene/geo.py), [`geodata.py`](../src/satscene/geodata.py) | Clipped GeoTIFF, WGS84 layers |
| 5 | Area intelligence | Classify tiles, count objects, profile land cover, measure change, raise flags | [`areaintel.py`](../src/satscene/areaintel.py) | Area profile, object counts, change map, flags |
| 6 | Persistence | Store sessions, tile predictions and analyst corrections | [`geodb.py`](../src/satscene/geodb.py) | `runs/geo.duckdb` |
| 7 | Agents | Route the question, gather the role's evidence, generate with Qwen | [`agents.py`](../src/satscene/agents.py), [`agentic.py`](../src/satscene/agentic.py) | Streamed, grounded answer with a tool trace |
| 8 | Interface | Serve the Studio pages, map, charts and downloads | [`webserver.py`](../src/satscene/webserver.py), [`src/webapp/static/`](../src/webapp/static/) | Studio in a browser or native window |

### 1.3 AI agent architecture

Studio runs **one** local model — Qwen2.5-VL-7B-Instruct (4-bit, MLX) — but gives it
one of ten **agent roles** per message. A role fixes the system prompt, which tools
may supply evidence, whether the active session is visible, how much history is kept,
and the answer budget. Six roles are *data agents* that each own one kind of
geospatial evidence (map areas, change, objects, rasters, vectors, flags). This keeps
general questions fast and unconstrained while project questions stay grounded in
recorded numbers. The registry and router live in
[`src/satscene/agents.py`](../src/satscene/agents.py); the conversation loop and tools in
[`src/satscene/agentic.py`](../src/satscene/agentic.py).

```mermaid
flowchart LR
    MSG["User message<br/>+ optional image<br/>+ optional pinned agent"] --> PIN{"Agent pinned<br/>in the chat?"}
    CTX[("Loaded data context<br/>area · change · objects<br/>raster/vector + field names")] -.-> SCORE
    PIN -- yes --> ROLE
    PIN -- no --> IMG{"Image<br/>attached?"}
    IMG -- yes --> VISION
    IMG -- no --> REP{"Report<br/>requested?"}
    REP -- yes --> REPORTER
    REP -- no --> SCORE["Score every analyst<br/>specific phrases ×2 · generic words ×1<br/>only with a data reference or loaded data"]
    SCORE -- "no signal" --> ASSIST
    SCORE -- "highest score" --> DATA

    subgraph ROLE["Agent roles"]
        ASSIST["General assistant<br/>question only"]
        subgraph DATA["Data & analysis agents"]
            AREA["Area & scene analyst"]
            CHANGE["Change detection analyst"]
            DETECT["Object detection analyst"]
            RASTER["Raster data analyst"]
            VECTOR["Vector data analyst"]
            RISK["Risk & flags officer"]
            MODEL["Model & data analyst"]
        end
        VISION["Vision analyst<br/>image + session context"]
        REPORTER["Report writer<br/>all core tools"]
    end

    ROLE --> QWEN["Qwen2.5-VL · MLX<br/>single owner thread"] --> OUT["Streamed answer<br/>agent badge · routing reason · tool trace"]

    classDef agent fill:#eef4ff,stroke:#1f6feb,color:#0f1a2b
    classDef ai fill:#f1ecff,stroke:#6d4fd8,color:#21124a
    class ASSIST,AREA,CHANGE,DETECT,RASTER,VECTOR,RISK,MODEL,VISION,REPORTER agent
    class QWEN,OUT,CTX ai
```

| Agent | Answers | Evidence it may receive | Budget |
|---|---|---|---|
| **General assistant** | Any question: code, maths, science, writing, GIS and ML concepts | None — only the question and recent conversation | 1,200 |
| **Area & scene analyst** | *What is this area?* Place, size, land-cover groups, scene classes, confidence, tiles to verify | Session digest; `area_profile`, `overview`, `class_mix`, `tile_details`, `verify_candidates`, `confidence_stats`, `object_counts`, `area_flags`; **the area preview image** (Qwen looks at the area itself) | 420 |
| **Change detection analyst** | What changed between two dates and where | `pixel_change` (changed share and km², change types, hotspots, capture dates), `change`, `object_changes`, `area_flags` | 450 |
| **Object detection analyst** | How many vehicles, aircraft, ships, storage tanks, courts or pools; density per km² | `object_counts` (counts, densities, ground resolution check, example locations), `object_changes` | 380 |
| **Raster data analyst** | Any loaded GeoTIFF/COG: CRS, footprint, pixel size, bands, statistics, NDVI/NDWI/NDBI | `dataset_info`, `band_stats`, `spectral_index` | 450 |
| **Vector data analyst** | Any loaded GeoJSON, Shapefile, KML, GPX or CSV layer: features, areas, lengths, attributes | `dataset_info`, `attribute_profile` (field named in the question), `feature_lookup` | 450 |
| **Risk & flags officer** | Which programme flags need attention first, and how to verify them | `area_flags`, `program_flags`, `area_profile`, `object_counts`, `pixel_change`, `verify_candidates` | 450 |
| **Model & data analyst** | Training recipes and history, validation/test metrics, per-class scores, confusions, run comparisons, McNemar, dataset audit | `run_recipe`, `per_class_performance`, `class_confusion`, `compare_runs`, `training_history`, `dataset_audit`, `mcnemar_pairs`, `evaluation_metrics` | 450 |
| **Vision analyst** | An attached satellite/aerial image, kept separate from classifier and detector output | The image; session digest; scene tools; the selected checkpoint's prediction when asked | 400 |
| **Report writer** | A structured report of the whole session | Always pre-fetches `overview`, `area_profile`, `area_flags`, `confidence_stats`, `run_recipe`, `per_class_performance`, `change` | 900 |

**Request lifecycle.** The browser streams Server-Sent Events from `POST /api/chat/stream`
(form fields `message`, `history`, `run`, optional `image`/`image_ref`/`session_id`, and
`agent` = `auto` or an agent id). `GET /api/agents` lists the roles for the UI.

```mermaid
sequenceDiagram
    autonumber
    participant UI as Studio chat
    participant API as FastAPI /api/chat/stream
    participant CS as ChatSession
    participant R as Agent router
    participant T as AnalysisToolkit
    participant Q as Qwen (MLX worker)
    UI->>API: message, history, agent=auto|id, image?
    API->>CS: send_stream(...)
    CS->>R: route_question(text, has_image, override, loaded-data context)
    R-->>CS: agent + reason
    CS-->>UI: event "agent" (badge + reason)
    alt general assistant
        CS->>Q: system prompt + recent turns + question
    else data / analyst / vision / report
        CS->>T: role-allowed tools (arguments filled from the question)
        T-->>CS: recorded numbers with units, or "unavailable"
        alt every lookup unavailable
            CS-->>UI: direct answer naming the Studio step that produces the data
        else evidence available
            CS-->>UI: events "status", "trace"
            CS->>Q: role prompt + evidence + rules + question (+ image / area preview)
        end
    end
    Q-->>UI: event "token" × n (streamed)
    CS-->>UI: event "done" (answer, trace, agent, elapsed)
```

**Design principles**

- **Route before prompting.** A deterministic router (no extra model call) is fast,
  testable ([`tests/test_agents.py`](../tests/test_agents.py)) and conservative. Specific
  phrases (*"before and after"*, *"attribute table"*, *"how many ships"*) always count.
  Generic words (*model*, *bands*, *polygons*, *flag*, *YOLO*, *shapefile*) count only
  when the question points at the user's data ("this area", "the layer", "my raster")
  or when matching data is loaded. *"How do cars work?"* or *"What is a good library
  for shapefiles?"* go to the general assistant; *"how many vehicles?"* goes to the
  detection analyst once objects have been counted. The loaded layer's own field names
  route to the vector analyst (*"average number of floors?"*).
- **Least evidence per role.** Each role sees only the tools it needs; the general
  assistant sees none. Smaller prompts give the 7B model better focus and faster prefill.
- **Numbers with units.** Tools hand the model pre-formatted values ("2.85% of the area
  = 0.0280 km²", "30 (27.4 per km²)", explicit `requested_class_count`), which stops a
  small model from confusing shares, areas and totals.
- **No data is not zero.** When every lookup reports that its analysis has not been run,
  the agent answers directly with the step to run (*"Analyze a map area with Count
  objects enabled"*) instead of letting the model say "nothing was found".
- **Grounded where it matters.** Analyst roles must quote recorded numbers, keep visual
  observations, classifier predictions and detector outputs separate, distinguish
  imagery release dates from capture dates, and treat flags as advisory.
- **Transparent.** Every answer shows which agent replied, why it was chosen, and which
  lookups informed it; the analyst can pin an agent from the chat or the agent roster.
- **One model, one thread.** All MLX work runs on a single worker thread
  (`MlxWorker`), so the roles never compete for GPU memory.

### 1.4 How the agents think and run locally

Everything in this section runs on the analyst's own Mac. Questions, uploaded files,
analysis results, prompts and answers never leave it. The only network requests Studio
makes are for map tiles, Wayback imagery and capture metadata, and place names
([§1.6](#16-map-workspace-and-geospatial-data-pipeline)).

#### The model on the computer

| Item | Value |
|---|---|
| Model | Qwen2.5-VL-7B-Instruct, 4-bit MLX conversion (`mlx-community/Qwen2.5-VL-7B-Instruct-4bit`) |
| Location | `models/qwen2.5-vl-7b-instruct-4bit/` (about 5.6 GB), set in [`configs/local_ai.yaml`](../configs/local_ai.yaml) |
| Runtime | Apple MLX through `mlx-vlm`, on the Mac's GPU and unified memory; tested on an Apple M4 Pro with 24 GB |
| Generation | Temperature 0.3; each role has its own answer budget of 380–1,200 tokens, under a configured ceiling of 1,500 |
| Concurrency | One `MlxWorker` thread owns every MLX call, so the ten roles never compete for GPU memory |
| Load time | About 6 s, once, in a background warm-up when Studio starts |

#### What happens at startup

1. `satscene.webserver` creates the `MlxWorker` thread. MLX GPU streams are
   thread-local, so a model must be used from the thread that loaded it; every
   generation request is queued to this one thread.
2. A background warm-up loads the selected scene classifier, the scene detector and the
   local model, so the first question does not wait for loading. `LocalModelRunner`
   refuses to start if the model folder has no `.safetensors` weights, and the error says
   how to download them.
3. Once the model is loaded, the sidebar shows **On-device AI · 10 agents ready**.

#### How one message is answered

```mermaid
flowchart TB
    Q["1 · Question<br/>+ optional image or pinned agent"] --> C["2 · Read the loaded context<br/>area · change · objects · raster/vector fields"]
    C --> R["3 · Route to one role<br/>deterministic scoring, no model call"]
    R --> P["4 · Plan the lookups<br/>role allow-list + question keywords<br/>arguments filled from the question"]
    P --> E["5 · Gather evidence<br/>DuckDB session · area and compare results · loaded file<br/>numbers already formatted with units"]
    E --> M{"6 · Any evidence?"}
    M -- "all unavailable" --> S["Answer directly:<br/>which Studio step produces the data"]
    M -- "yes" --> B["7 · Build the prompt<br/>role instruction + grounding rules + evidence<br/>+ recent turns (+ image or area preview)"]
    B --> G["8 · Generate on the MLX thread<br/>Qwen2.5-VL streams tokens"]
    G --> O["9 · Show the work<br/>agent badge · routing reason · tool trace"]
```

1. **Question.** The chat sends the message, the recent history, an optional image and
   the agent choice (`auto` or a pinned role) to `POST /api/chat/stream`.
2. **Read the context.** `AnalysisToolkit.routing_context()` reports what is loaded: an
   analysed map area, a date comparison, object counts, and a raster or vector layer
   with its field names.
3. **Route.** `route_question()` picks one role without calling the model, in this
   order: a pinned agent; the vision analyst when an image is attached; the report
   writer for an explicit report request; the highest-scoring data agent; and otherwise
   the general assistant. Specific phrases score double. Generic words count only when
   the question points at the user's data, or when matching data is loaded. The routing
   reason is shown in the chat.
4. **Plan the lookups.** `suggest_tools()` matches the question against keyword rules
   and keeps only the tools in the role's allow-list (at most two). Raster and vector
   questions also get `dataset_info`, and a count question that mentions time also gets
   the before/after counts. Arguments are filled from the question: a vector field name,
   or an object class such as *ship*.
5. **Gather evidence.** Each tool reads the DuckDB session, the area or comparison
   result, or the loaded file. It returns compact JSON with units already applied, for
   example `"total_changed": "6.79% of the area = 0.4332 km²"`. A 7B model then never
   has to convert shares, areas or totals itself.
6. **Missing data is not zero.** If every lookup reports that its analysis has not
   been run, the agent answers at once with the Studio step that produces the data,
   for example *Use Analysis → Date compare on a drawn area*. The model is not asked to
   guess.
7. **Build the prompt.** The system message holds the role instruction and the shared
   grounding rules: use only the supplied numbers, never report "unavailable" as zero,
   and lead with the direct answer. The prompt then adds the evidence (capped at about
   3,000 characters for data agents), the last 0–6 conversation turns depending on the
   role, and the question. The vision analyst receives the attached image, and the area
   analyst receives the area preview, so Qwen can look at the place itself.
8. **Generate.** Qwen2.5-VL generates on the MLX thread within the role's token budget.
   Tokens stream to the browser as Server-Sent Events, and if the browser disconnects,
   generation stops.
9. **Show the work.** The answer arrives with the agent badge, the routing reason and
   the list of lookups that informed it. The session keeps the last 16 messages, so
   follow-up questions have context.

#### Worked example (real run)

This is a real run on Dubai Marina, comparing the 2021-12-21 Wayback release with
current imagery, after **Detect change** in *Date compare*:
This recorded run used the earlier YOLO11s-OBB checkpoint; the current default is
YOLO26x-OBB.

```text
Question  How many ships are there now, and how did that change since the earlier date?
Agent     Object detection analyst (reason: mentions "how many ship", "how many")
Lookups   object_counts  → ship: 112 detected (17.6 per km²), resolution sufficient
          object_changes → ship: 205 → 112 (−93, −45.4%)
Answer    There are now 112 ships, a decrease of 93 from the previous count of 205.
          - The imagery resolution is sufficient for small objects.
          - The model used is "yolo11s-obb.pt".
          - The counts are model detections, not a verified census.
Time      5.0 s on an Apple M4 Pro, fully local
```

This example also shows why step 4 matters. Before the planner added the before/after
counts to count questions that mention time, the same question fetched only the current
count, and the model guessed the direction of the change. The behaviour is now covered
by [`tests/test_agents.py`](../tests/test_agents.py).

#### Changing the local model

The model is configured in [`configs/local_ai.yaml`](../configs/local_ai.yaml):
`model_type` (`vlm` for Qwen2.5-VL through `mlx-vlm`, `text` for an `mlx-lm` text
model), `model_path`, `hf_repo`, `max_tokens` and `temperature`. A vision-language model
answers from the pre-fetched evidence. A text-only model uses the full tool-calling loop
for the analyst roles, but cannot look at images. To download the configured model into
`model_path`:

```bash
python -c "from satscene.agentic import load_local_config, download_local_model; download_local_model(load_local_config())"
```

### 1.5 Studio interface design system

The Studio web interface ([`src/webapp/static/`](../src/webapp/static/)) uses an enterprise
layout and a token-based theme with complete dark and light modes:

- **Layout.** A grouped navigation rail (*Workspace*, *Models*, *AI agents*) with nested
  lists: *Analysis* expands to its seven tools, each marked while it runs or once it has
  results, and *GeoStudio Agent* expands to the agent roster, where one click opens the
  chat with that agent pinned. Open and closed lists are remembered, and the active
  entry scrolls into view. A sticky top bar holds the breadcrumb, classifier selector and
  theme switch; page headers have a title, one-line description and right-aligned actions.
- **Colour roles.** `--accent` (blue) marks primary actions, focus and selection;
  `--violet` is reserved for AI/agent surfaces; `--mint`, `--amber` and `--red` are used
  only for success, warning and danger states. Neutral slate surfaces (`--surface`,
  `--surface-2`, `--surface-3`) and hairlines (`--line-*`) carry the structure. The 14
  scene classes have distinct, semantically motivated colours (vegetation greens, water
  blues, built-up reds) shared by maps, charts and legends.
- **Typography.** Sans-serif, sentence-case labels; monospace only for data such as
  identifiers, coordinates and file names; uppercase only for table headers and section
  eyebrows.
- **GeoStudio Agent.** A chat workspace with starter prompts per agent, an agent picker in
  the composer, an agent sidebar with the active session, and answers rendered as safe
  Markdown (headings, lists, tables, code blocks). The *Agents & context* page lists the
  agent roster, each role's evidence and budget, and the exact session rows the analyst
  agents see.
- **Analysis workspaces.** *Live classify* ranks images by uncertainty (calibrated
  threshold or a top-2 margin under 15 points), filters a review queue, shows a
  confidence histogram and exports CSV. *Dataset eval* adds macro/weighted F1, balanced
  accuracy, Cohen's κ, expected calibration error with a reliability diagram,
  correct-vs-wrong confidence histograms, selective accuracy without flagged images,
  per-class precision/recall/F1 and a confusion-matrix heatmap. *Map area*, *Date
  compare* and *Geodata* share one interactive map (§1.6).
- **Imagery catalog.** Search Sentinel-2 Collection 1 Level-2A and Landsat Collection 2
  Level-2 through [Earth Search](https://earth-search.aws.element84.com/v1) by map extent, dates and maximum cloud cover. Searches
  are user-triggered and send those filters to the public catalog; results include
  scene metadata, quicklook thumbnails, map footprints and a two-scene side-by-side
  quicklook comparison. Quicklooks are for browsing, not full-resolution analysis.

### 1.6 Map workspace and geospatial data pipeline

The *Map area*, *Date compare* and *Geodata* tabs share one Leaflet map
([`geo-workspace.js`](../src/webapp/static/geo-workspace.js)) with satellite and street
basemaps, place search and a **Draw area** rectangle tool that reports the selection's
geodesic area and size. The backend lives in
[`src/satscene/areaintel.py`](../src/satscene/areaintel.py) (area intelligence) and
[`src/satscene/geodata.py`](../src/satscene/geodata.py) (file readers).

```mermaid
flowchart LR
    DRAW["Drawn area<br/>WGS84 bbox ≤ 2,500 km²"] --> FETCH["Tile fetch (8 parallel)<br/>Esri World Imagery or a dated<br/>Wayback release · clipped to bbox"]
    FETCH --> CLS["Tile classification<br/>selected checkpoint"]
    FETCH --> OBJ["Object counting<br/>YOLO11-OBB (DOTA) · re-fetched<br/>up to zoom 19 for ≤0.3 m pixels"]
    DRAW --> GEO["Reverse geocode<br/>OpenStreetMap Nominatim"]
    CLS --> PROF["Land-cover profile<br/>groups · Shannon diversity<br/>plain-language description"]
    OBJ --> PROF
    GEO --> PROF
    PROF --> FLAGS["Programme flags<br/>critical · high · medium · info"]
    subgraph COMPARE["Date compare (two releases, same zoom → pixel-aligned)"]
        PIX["Pixel change<br/>robust radiometric normalisation<br/>Otsu threshold · change types"]
        TRANS["Confirmed class transitions<br/>both dates confident + pixels changed"]
        DELTA["Object-count deltas"]
    end
    FETCH --> COMPARE --> FLAGS
    FILES["Uploaded data<br/>GeoJSON · Shapefile · KML · GPX<br/>CSV points · GeoTIFF/COG"] --> READ["Readers → WGS84<br/>geodesic areas · attributes<br/>band stats · NDVI/NDWI/NDBI"]
    FLAGS --> AGENTS["Data agents (§1.3)"]
    PROF --> AGENTS
    READ --> AGENTS
```

| Workflow | What it produces | Endpoint |
|---|---|---|
| **Map area** — draw any area and press *Analyze area* | Place name and address; area, width and height; tile-based land-cover groups and scene-class shares; general, urban, coastal, agriculture or hazard profile; source date, sensor and native resolution; source tile-fetch success; classifier confidence summary and low-confidence tile share; accept/correct/reject tile review with notes; reopen recent AOI sessions; object counts and densities; class tiles and object outlines; severity-ranked flags; class and confidence GeoTIFFs, tiles CSV, GeoJSON review history, HTML briefing and JSON run manifest | `POST /api/area/analyze`, `POST /api/sessions/{id}/corrections`, `GET /api/sessions/{id}`, `GET /api/sessions/{id}/geojson` |
| **Date compare** — pick two Esri Wayback dates for the drawn area | Real acquisition date, sensor and resolution of each image; changed share and km²; change types; candidate bright surfaces and vegetation loss; confirmed transitions into City with confidence and pixel-change evidence; locatable candidate regions and transition tiles; before/after/change views; object-count deltas; run/checkpoint provenance and caveats | `GET /api/wayback/releases`, `POST /api/area/compare` |
| **Geodata** — drop any vector or raster file | Vector: format, source CRS, feature and geometry counts, total geodesic area and length, largest features, attribute profile, map overlay with popups. Raster: CRS, footprint, pixel size in metres, band roles and statistics, NDVI/NDWI/NDBI or custom index overlay, optional tile classification; *Analyse imagery in this extent* sends the layer's extent to *Map area* | `POST /api/geodata/inspect`, `/api/geodata/index`, `/api/geodata/classify` |

**Method notes and limits**

- *Change detection.* The later image is matched to the earlier one per band using only
  the 60 % most stable pixels (bounded gain 0.5–2), so real change cannot distort the
  normalisation. The colour-difference magnitude is smoothed (5×5) and thresholded with
  Otsu, floored at median + 3·MAD. Vegetation loss/gain requires pixels that actually
  look green (VARI plus a green-dominance test). Identical imagery on both dates is
  detected and reported, because Wayback releases often repeat the same capture.
- *Class transitions.* Tile labels can flip between two renderings of the same place, so
  a transition only counts as confirmed when both dates are above the calibrated
  confidence threshold **and** the configured minimum share of the tile's pixels changed
  (5 % by default; adjustable per comparison). Urban growth screening reports confirmed
  transitions into City separately from candidate bright surfaces and vegetation loss.
  Brightening may also be bare soil, sand, concrete, a lighter roof or illumination
  change; it is not proof of construction. These are tile-level screening signals, not
  parcel or building verification.
- *Objects.* The detector is a pretrained YOLO26x-OBB model on the DOTA aerial dataset
  ([`models/detectors/yolo26x-obb.pt`](../models/detectors/), AGPL-3.0, downloaded from the
  Ultralytics releases). Counts are model detections, not a verified census; small
  vehicles need ≤1.6 m pixels, so the tool re-fetches small areas at up to zoom 19 and
  flags coarse imagery.
- *Flags* cover urban & infrastructure, water & flood, forest & vegetation, agriculture,
  hazard & terrain, change monitoring and data quality. They are advisory screening
  results that point the analyst at coordinates to verify.
- *Services.* Map tiles, Wayback releases, capture metadata and place names come from
  public Esri and OpenStreetMap services; respect their terms and attribution.

## 2. Dataset and label construction

The source is the [Remote Sensing Satellite Images dataset on Kaggle](https://www.kaggle.com/datasets/umeradnaan/remote-sensing-satellite-images),
distributed in a [Roboflow YOLOv8 export](https://universe.roboflow.com/image-captioning-for-remote-sensingdata-0zids/remote-sensing-data/dataset/2).
The export contains 1,000 images in supplied train, validation, and test splits
(700/200/100) and 14 classes:

> Agriculture · Airport · Beach · City · Desert · Forest · Grassland · Highway · Lake ·
> Mountain · Parking · Port · Railway · River

The export annotations are object detections rather than scene labels [20]. For each image,
the implementation chooses the most frequent class ID in its YOLO annotation file;
ties go to the class appearing first. Images with missing or empty annotation files are
skipped. This provides a single-label classification target, but the dominant detected
object is only a proxy for the overall scene.

The training split is imbalanced: the recorded distribution ranges from 118 City images
to 17 River images (6.9:1). The dataset is not included in Git. Roboflow export metadata
reports CC BY 4.0, but the provenance and license of the underlying imagery have not
been independently verified. Check source records and permissions before reuse or
redistribution at the [dataset export](https://universe.roboflow.com/image-captioning-for-remote-sensingdata-0zids/remote-sensing-data/dataset/2).
Dataset provenance is also recorded in
[`resources/dataset_source.txt`](../resources/dataset_source.txt).

An automatic audit of the supplied labels found multiple object classes in 101
training, 27 validation, and 6 test images. The most frequent class count tied in
94, 26, and 6 images, respectively, so the first-annotation tie rule determines
many image-level targets. No image was skipped for a missing or empty label file.
A SHA-256 check found no byte-identical image files shared across the splits; it
does not rule out resized, recompressed, or geographically adjacent near-duplicates.
No manual scene-label audit has been conducted.

## 3. Methods

### 3.1 Image preparation

Images are read as RGB, resized to the model's configured square input size, and
normalized using ImageNet channel statistics. Training augmentation applies horizontal
flip, vertical flip, and random 90-degree rotation, each with probability 0.5. Validation
and evaluation use resize and normalization without random augmentation.

### 3.2 Model comparison

The comparison notebook uses the same supervised image-classification task and
fine-tuning recipe for three pretrained `timm` backbones. A fresh classification head
maps each backbone's image features to the project's 14 scene classes; the optimizer
updates the head and the pretrained backbone.

| Model | Architecture and what it contributes here | `timm` model identifier | Input |
| --- | --- | --- | ---: |
| **ConvNeXtV2-Tiny** | Hierarchical convolutional stages combine local texture with progressively larger spatial features. ConvNeXtV2 adds Global Response Normalization (GRN) to ConvNeXt blocks [2]. | `convnextv2_tiny.fcmae_ft_in1k` | 224 × 224 |
| **SwinV2-Tiny** | Hierarchical vision Transformer with local-window attention, shifted windows, and patch merging [4]. | `swinv2_tiny_window8_256.ms_in1k` | 256 × 256 |
| **DINOv2 ViT-S/14** | Global self-attention over 14 × 14-pixel patch tokens, initialized from self-supervised DINOv2 features (`lvd142m`; [6]). | `vit_small_patch14_dinov2.lvd142m` | 224 × 224 |

The DINOv2 pretrained configuration declares a 518-pixel input. The comparison
notebook constructs this model with a 224-pixel input. In the inspected `timm` 1.0.30
installation, the DINOv2 checkpoint filter resamples the learned positional embeddings
to the resulting 16 × 16 patch grid. The archived run configuration does not record
the `timm` version, so this inspection cannot establish which precise loader version
was used for that run. The input-resolution change was not evaluated as a separate
factor, so its effect on the DINOv2 result is unknown.

The recorded comparison gives each backbone its own optimizer settings rather than one
common learning rate; no systematic per-model sweep was performed. Each run used
seed 42 and a 25-epoch budget, and its exact settings are archived in the run's
`config.json`:

| Run | Backbone LR | Head LR | Weight decay | Warm-up | Early stopping | Beyond the shared flips/rot90 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| ConvNeXtV2-Tiny | `1e-4` | `1e-4` | `1e-3` | 3 epochs | patience 4 (stopped at epoch 11) | color jitter 0.3, blur 0.2 |
| SwinV2-Tiny | `3e-4` | `3e-4` | `1e-4` | 0 | none (25 epochs) | — |
| DINOv2 ViT-S/14 | `1e-5` | `3e-4` | `0.05` | 1 epoch | none (25 epochs) | rot90 p=0.75, color jitter 0.5, blur 0.2, class-weighted loss |

All three runs share the task, splits, batch size 16, and best-checkpoint selection by
validation macro-F1. The DINOv2 learning-rate split matters: an earlier run of the same
backbone with one uniform `3e-4` rate reached only 38.0% validation accuracy, which is
why per-backbone rates are now recorded with each run. The notebook also includes
expanded dataset diagnostics, validation saliency panels, and a test-split report.

#### Architecture overview

**ConvNeXtV2-Tiny [2]** — hierarchical convolutional stages with GRN in the
ConvNeXtV2 blocks. The architecture builds on ConvNeXt [1].

**Swin Transformer V2-Tiny [4]** — hierarchical shifted-window attention, with
patch merging between stages; its shifted-window design follows Swin Transformer [3].

**DINOv2 ViT-S/14 [6]** — global self-attention over patch tokens, initialized
from self-supervised DINOv2 features. The Transformer patch-token formulation is
introduced in ViT [5].

#### Comparison training pipeline

```text
YOLO export + image files
  → one image label: most frequent annotated class (ties: first class encountered)
  → train/validation loaders; RGB resize + ImageNet normalization
  → train-only random horizontal/vertical flips and 90° rotations (p = 0.5 each)
  → pretrained backbone + new 14-class head
  → cross-entropy fine-tuning (AdamW, per-run rates; see the table above)
  → validation after each epoch; cosine learning-rate schedule
  → save the checkpoint with the highest validation macro-F1
  → compare accuracy, macro-F1, balanced accuracy, top-3 accuracy,
    calibration, and per-class errors
```

The recorded run configurations specify seed 42, batch size 16, and a 25-epoch
budget; the ConvNeXtV2-Tiny run stopped early at epoch 11 under patience 4. Each run
uses validation macro-F1 only to select the best checkpoint.
The input is 224 × 224 for ConvNeXtV2 and DINOv2, and 256 × 256 for SwinV2. The
augmentation and ImageNet-normalization pipeline is shared; only resize dimensions vary. Training uses
the 700-image train split and model selection uses the 200-image validation split. The
100-image test split was not used to select these comparison checkpoints and has since
been evaluated for each saved checkpoint. See
[`src/satscene/data.py`](../src/satscene/data.py) for transforms and loaders and
[`notebooks/GIS_project_original.ipynb`](../notebooks/GIS_project_original.ipynb) for the
comparison training code. The notebook reports 700 labeled training images, 200 labeled
validation images, and no skipped images for those splits. The saved configurations and
epoch histories document one run per model; repeat seeds before claiming a dependable
ranking.

ConvNeXtV2 extends the modernized ConvNet design of ConvNeXt [1,2], using local
convolutions and hierarchical feature maps. SwinV2 [3,4] uses shifted-window attention
to communicate spatial context with fewer pairwise interactions than global attention
at high token counts. ViT introduced the patch-token Transformer formulation [5], and
DINOv2 supplies self-supervised visual representations [6]. These are different
inductive biases for aerial scenes, not guarantees of performance: the results below
measure these exact pretrained checkpoints under this small-data fine-tuning setup.

### 3.3 Mathematical formulation

All three comparison systems implement an image-to-class mapping. Given normalized
image $\mathbf{x}$, pretrained backbone $f_{\boldsymbol{\theta}}$, and a 14-class
linear head, the model produces logits $\mathbf{z}$ and class probabilities $\mathbf{p}$:

$$
\mathbf{h}=f_{\boldsymbol{\theta}}(\mathbf{x}),\qquad
\mathbf{z}=\mathbf{W}\mathbf{h}+\mathbf{b}\in\mathbb{R}^{14},
$$

$$
p_c=\frac{\exp(z_c)}{\sum_{j=0}^{13}\exp(z_j)},\qquad
\hat{y}=\arg\max_{c\in\{0,\ldots,13\}}p_c.
$$

For a batch of `B` labeled images, fine-tuning minimizes multiclass cross-entropy:

$$
\mathcal{L}_{\mathrm{CE}}
=-\frac{1}{B}\sum_{i=1}^{B}\log p_{i,y_i}
=\frac{1}{B}\sum_{i=1}^{B}\left[-z_{i,y_i}
+\log\!\left(\sum_{c=0}^{13}\exp(z_{i,c})\right)\right].
$$

The comparison uses AdamW [7] with the per-run learning rates and weight decay
recorded in each run's `config.json`, and cosine annealing [8] over the epoch budget.
The per-epoch learning rate follows

$$
\eta_t=\eta_{\min}+\frac{\eta_0-\eta_{\min}}{2}
\left[1+\cos\!\left(\frac{\pi(t-1)}{T_{\max}}\right)\right],\qquad
t=1,\ldots,E,\quad T_{\max}=E,\quad \eta_{\min}=0,
$$

where $E$ is the run's epoch budget; recorded warm-up epochs precede the cosine decay.
Thus each run starts epoch 1 at $\eta_0$ and advances the scheduler after each
epoch. The checkpoint rule is
$t^\star=\arg\max_{t\in\{1,\ldots,E\}}\mathrm{F1}_{\rm macro}
(\mathcal{D}_{\rm val};\theta_t)$; ties retain the earlier checkpoint because
the implementation saves only on a strict improvement. This is model selection
on validation data, not an unbiased estimate of generalization.

The architectures have different feature interaction costs. ConvNeXtV2 uses local
convolutions in four hierarchical stages (Tiny depths `3, 3, 9, 3`) and global
channel response normalization. SwinV2 uses self-attention within windows of $M\times M$
tokens [3,4], alternates shifted windows, and merges patches between stages. At a stage
with $N$ tokens and feature width $d$, window attention has pairwise-attention cost
approximately $\mathcal{O}(NM^2d)$, while global attention has $\mathcal{O}(N^2d)$.
DINOv2 ViT-S/14 [6] uses global attention over patch tokens: a $224\times224$
input gives $(224/14)^2=256$ patch tokens, plus one class token, for sequence
length $N=257$. Its attention interaction term scales as $\mathcal{O}(N^2d)$ per
block. These costs describe attention
interactions, not full end-to-end FLOPs; projections, MLPs, convolution, and feature
width also contribute. Full block equations, metric definitions, and derivations are
in [Mathematical foundations](MATHEMATICAL_METHODS.md).

For class $c$, precision is $\mathrm{TP}_c/(\mathrm{TP}_c+\mathrm{FP}_c)$, recall is
$\mathrm{TP}_c/(\mathrm{TP}_c+\mathrm{FN}_c)$, and
$\mathrm{F1}_c=2\,\mathrm{precision}_c\,\mathrm{recall}_c/(\mathrm{precision}_c+\mathrm{recall}_c)$.
Macro-F1 is the unweighted mean of the 14 class F1 scores; balanced accuracy is the
mean class recall. The accuracy interval uses the Wilson score method [11,12]. For example,
the latest saved validation reports give ConvNeXtV2-Tiny $160/200=0.800$ accuracy
(95% Wilson CI $[0.739,0.850]$), macro-F1 $0.7990$, and balanced accuracy $0.8183$;
SwinV2-Tiny $157/200=0.785$ accuracy (CI $[0.723,0.836]$), macro-F1 $0.7809$, and
balanced accuracy $0.7817$; and DINOv2 ViT-S/14 $156/200=0.780$ accuracy
(CI $[0.718,0.832]$), macro-F1 $0.7725$, and balanced accuracy $0.7907$. ConvNeXtV2
leads SwinV2 by three validation images ($0.015$ accuracy) and $0.018$ macro-F1, and
DINOv2 trails the leader by $0.027$ macro-F1 while recording the second-highest
balanced accuracy. These single-run results do not establish a stable ranking. Values are from
the per-model reports in [`runs/convnextv2_tiny/validation/metrics.json`](../runs/convnextv2_tiny/validation/metrics.json),
[`runs/swinv2_tiny_window8/validation/metrics.json`](../runs/swinv2_tiny_window8/validation/metrics.json),
and [`runs/dinov2_vit_small/validation/metrics.json`](../runs/dinov2_vit_small/validation/metrics.json).

### 3.4 Algorithm pseudocode and implementation correspondence

These five algorithms summarize the research and runtime procedures shown in the
paper. Algorithm 2 describes the archived notebook comparison; the command-line
trainer is a related but separate configurable implementation. Each algorithm was
checked against its source implementation as listed in the code-correspondence table below.
The pseudocode is set in display mathematics so subscripts, superscripts, fractions,
summations, and square roots render in GitHub's math view. The complete algorithms
are also described in [`docs/MATHEMATICAL_METHODS.md`](MATHEMATICAL_METHODS.md).

#### Algorithm 1 — Convert object annotations to image labels

$$
\begin{aligned}
\textbf{Input:}\quad
  &\mathcal{X}_s,\ \text{same-stem YOLO labels},\
    \mathcal{C}=\{0,\ldots,13\}.\\
\textbf{Output:}\quad
  &\mathcal{D}_s,\ \mathcal{S}_s.\\
\textbf{1.}\quad
  &\mathcal{D}_s\gets\varnothing,\quad\mathcal{S}_s\gets\varnothing.\\
\textbf{2.}\quad
  &\textbf{for }x_i\in\mathrm{sort}_{\rm lex}(\mathcal{X}_s)\textbf{ do}\\
\textbf{3.}\quad
  &\quad a_i\gets(a_{i1},\ldots,a_{iJ_i})
    \quad\text{from the matching label file}.\\
\textbf{4.}\quad
  &\quad\textbf{if the file is absent or }J_i=0\textbf{ then}\\
\textbf{5.}\quad
  &\qquad\mathcal{S}_s\gets\mathcal{S}_s\cup\{x_i\};
    \quad\textbf{continue}.\\
\textbf{6.}\quad
  &\quad n_{ic}\gets\sum_{j=1}^{J_i}\mathbb{1}[a_{ij}=c],
    \quad\forall c\in\mathcal{C}.\\
\textbf{7.}\quad
  &\quad m_i\gets\max_{c\in\mathcal{C}}n_{ic}.\\
\textbf{8.}\quad
  &\quad j_i^\star\gets
    \min\{j\in\{1,\ldots,J_i\}:n_{i,a_{ij}}=m_i\}.\\
\textbf{9.}\quad
  &\quad y_i\gets a_{i,j_i^\star},\quad
    \mathcal{D}_s\gets\mathcal{D}_s\cup\{(x_i,y_i)\}.\\
\textbf{10.}\quad
  &\textbf{return }(\mathcal{D}_s,\mathcal{S}_s).
\end{aligned}
$$

The tie rule is order-sensitive by design: among equally frequent labels, the
first class encountered in the annotation file wins. Box coordinates are parsed
as part of the YOLO row but are not used in the image-level target.

#### Algorithm 2 — Fine-tune and select a checkpoint

$$
\begin{aligned}
\textbf{Input:}\quad
  &\mathcal{D}_{\rm tr},\mathcal{D}_{\rm va},\
    \text{pretrained backbone }m,\ E=25,\ B=16,\ \text{seed}=42.\\
\textbf{Output:}\quad
  &\theta^\star,\ t^\star,\ \mathcal{H}.\\
\textbf{1.}\quad
  &\text{Set Python, NumPy, and PyTorch seeds to }42;\
    \theta\gets(\theta_m,\theta_{\rm head})\text{ from pretrained }m
    \text{ and a 14-class head};\quad\mathcal{H}\gets\varnothing.\\
\textbf{2.}\quad
  &\text{Initialize cross-entropy loss and AdamW with }
    (\eta_0,\lambda)\text{ from the run configuration};
    \quad F^\star\gets-\infty.\\
\textbf{3.}\quad
  &\textbf{for }t=1,\ldots,E\textbf{ do}\\
\textbf{4.}\quad
  &\quad\eta_t\gets\eta_{\min}
    +\frac{\eta_0-\eta_{\min}}{2}
      \left[1+\cos\left(\frac{\pi(t-1)}{E}\right)\right],
    \quad\eta_{\min}=0.\\
\textbf{5.}\quad
  &\quad\text{Shuffle }\mathcal{D}_{\rm tr}\text{ and partition into batches }
    \mathcal{B}_t\text{ of size }B.\\
\textbf{6.}\quad
  &\quad\textbf{for }(X,Y)\in\mathcal{B}_t\textbf{ do}\\
\textbf{7.}\quad
  &\qquad\widetilde X\gets\mathcal{A}(X);
    \ \mathcal{A}\text{ applies horizontal flip, vertical flip, and }90^\circ
    \text{ rotation independently with probability }0.5.\\
\textbf{8.}\quad
  &\qquad\text{Resize to }224,\ 256,\text{ or }224
    \text{ pixels for ConvNeXtV2, SwinV2, or DINOv2; ImageNet-normalize}.\\
\textbf{9.}\quad
  &\qquad p_{ic}\gets\mathrm{softmax}(f_\theta(\widetilde x_i))_c,
    \quad
    \mathcal{L}\gets-\frac{1}{|Y|}
      \sum_{i=1}^{|Y|}\log p_{i,y_i}.\\
\textbf{10.}\quad
  &\qquad\theta\gets
    \mathrm{AdamWStep}(\theta,\nabla_\theta\mathcal{L},
      \eta_t,\lambda).\\
\textbf{11.}\quad
  &\quad\textbf{end for}.\\
\textbf{12.}\quad
  &\quad\text{Evaluate }\mathcal{D}_{\rm va}\text{ without augmentation};
    \quad
    F_t\gets\frac{1}{14}\sum_{c=0}^{13}
      \frac{2P_{t,c}R_{t,c}}{P_{t,c}+R_{t,c}},\\
  &\qquad\text{where }P_{t,c},R_{t,c}\text{ are validation precision and recall
    (zero if the denominator is zero).}\\
\textbf{13.}\quad
  &\quad\textbf{if }F_t>F^\star\textbf{ then }
    (F^\star,\theta^\star,t^\star)\gets
      (F_t,\mathrm{copy}(\theta),t);
    \quad\text{save }\theta^\star.\\
\textbf{14.}\quad
  &\quad\mathcal{H}\gets\mathcal{H}\cup
    \{\text{epoch losses and validation metrics}\};
    \quad\text{advance cosine scheduler}.\\
\textbf{15.}\quad
  &\textbf{end for}.\\
\textbf{16.}\quad
  &\textbf{return }(\theta^\star,t^\star,\mathcal{H}).
\end{aligned}
$$

For optimizer step $r$, the AdamW state and decoupled weight-decay update are

$$
\begin{aligned}
g_r&=\nabla_\theta\mathcal{L}_r,&
m_r&=\beta_1m_{r-1}+(1-\beta_1)g_r,&
v_r&=\beta_2v_{r-1}+(1-\beta_2)g_r^{\odot2},\\
\widehat m_r&=\frac{m_r}{1-\beta_1^r},&
\widehat v_r&=\frac{v_r}{1-\beta_2^r},&
\theta_r&=(1-\eta_t\lambda)\theta_{r-1}
-\eta_t\frac{\widehat m_r}{\sqrt{\widehat v_r}+\epsilon}.
\end{aligned}
$$

The notebook uses PyTorch AdamW defaults
$(\beta_1,\beta_2,\epsilon)=(0.9,0.999,10^{-8})$. It resets the random seed
for each model and fine-tunes the complete backbone and classification head.
The best observed epochs are 7 for ConvNeXtV2-Tiny (early-stopped at epoch 11 of 25
under patience 4), 18 for SwinV2-Tiny, and 7 for DINOv2 ViT-S/14. Per-run warm-up
epochs and early stopping are recorded in each run's `config.json`; the cosine
schedule above describes the epochs after any warm-up.

#### Algorithm 3 — Evaluate a selected checkpoint

$$
\begin{aligned}
\textbf{Input:}\quad
  &\theta^\star,\quad
    \mathcal{D}_{\rm te}=\{(x_i,y_i)\}_{i=1}^{N},\quad C=14.\\
\textbf{Output:}\quad
  &\text{predictions, metrics, and diagnostic artifacts}.\\
\textbf{1.}\quad
  &\textbf{for }(x_i,y_i)\in\mathcal{D}_{\rm te}\textbf{ do, without gradients}\\
\textbf{2.}\quad
  &\quad p_i\gets\mathrm{softmax}(f_{\theta^\star}(x_i)),\quad
    \widehat y_i\gets\arg\max_c p_{ic}.\\
\textbf{3.}\quad
  &\quad T_i\gets\mathrm{Top3}(p_i),\quad
    q_i\gets\max_c p_{ic},\quad
    r_i\gets\mathbb{1}[\widehat y_i=y_i].\\
\textbf{4.}\quad
  &\textbf{end for}.\\
\textbf{5.}\quad
  &M_{ab}\gets\sum_{i=1}^{N}
    \mathbb{1}[y_i=a,\widehat y_i=b],\quad
    A\gets\frac{1}{N}\sum_{i=1}^{N}r_i.\\
\textbf{6.}\quad
  &\text{Compute per-class precision, recall, F1, and support; macro-F1,
    balanced accuracy, and }\mathrm{Acc}@3.\\
\textbf{7.}\quad
  &\text{Compute NLL, multiclass Brier score, and ten-bin top-label ECE
    from }\{p_i,y_i\}_{i=1}^{N}.\\
\textbf{8.}\quad
  &\text{Compute the 95\% Wilson score interval for }A.\\
\textbf{9.}\quad
  &\text{Save per-image predictions, JSON metrics, and confusion/reliability
    diagnostics}.\\
\textbf{10.}\quad
  &\textbf{return evaluation outputs; do not use test results to select or tune }
    \theta^\star.
\end{aligned}
$$

The implemented probability metrics are

$$
\begin{aligned}
\mathrm{NLL}
&=-\frac1N\sum_{i=1}^N\log p_{i,y_i},\\
\mathrm{Brier}
&=\frac1N\sum_{i=1}^N\sum_{c=1}^{C}
\left(p_{ic}-\mathbb{1}[y_i=c]\right)^2,\\
\mathrm{ECE}
&=\sum_{m=1}^{10}\frac{|B_m|}{N}
\left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right|.
\end{aligned}
$$

Here $B_m$ are ten equal-width bins of top-label confidence; empty bins are
omitted. For observed accuracy $\widehat p=k/N$, $z=1.96$, and
$d=1+z^2/N$, the Wilson interval is

$$
\frac{\widehat p+z^2/(2N)}{d}
\ \pm\
\frac{z}{d}\sqrt{\frac{\widehat p(1-\widehat p)}{N}
+\frac{z^2}{4N^2}}.
$$

#### Algorithm 4 — Shared inference through the model registry

$$
\begin{aligned}
\textbf{Input:}\quad
  &\text{image }x,\ \text{run reference }r\text{ or auto},\
    \text{low-confidence threshold }\tau=0.5.\\
\textbf{Output:}\quad
  &\text{serializable prediction report }R.\\
\textbf{1.}\quad
  &\textbf{if }r=\text{auto}\textbf{ then choose the registered run with the
    highest validation macro-F1}\\
  &\qquad\text{(balanced accuracy and accuracy break ties); otherwise resolve }r.\\
\textbf{2.}\quad
  &\text{Read model name, class order, and input size from checkpoint metadata;}\\
  &\qquad\text{load/cache the matching predictor and validation calibration }T.\\
\textbf{3.}\quad
  &\widetilde x\gets\mathrm{Normalize}(\mathrm{Resize}(\mathrm{RGB}(x)));
    \quad z\gets f_\theta(\widetilde x).\\
\textbf{4.}\quad
  &p^{\rm raw}\gets\mathrm{softmax}(z),\quad
    p^{\rm cal}\gets\mathrm{softmax}(z/T);
    \quad T=1\text{ if no calibration is recorded}.\\
\textbf{5.}\quad
  &\widehat c\gets\arg\max_c p^{\rm cal}_c,\quad
    q\gets p^{\rm cal}_{\widehat c};\\
  &\qquad\mathcal{T}_3\gets\mathrm{Top3}(p^{\rm cal}),\quad
    b\gets\mathbb{1}[q<\tau].\\
\textbf{6.}\quad
  &R\gets(\widehat c,q,\max_c p^{\rm raw}_c,\mathcal{T}_3,b,
    \text{run},\text{model});\\
  &\qquad\textbf{return }R\text{ without hiding low-confidence predictions}.
\end{aligned}
$$

The same predictor is used for individual images, batches, and raster tiles. A
client may persist the report; prediction and analyst correction are separate
records, so review never silently rewrites a model output.

#### Algorithm 5 — Geospatial inference and review

$$
\begin{aligned}
\textbf{Input:}\quad
  &\text{GeoTIFF }G\text{ or fetched RGB AOI},\ r,\ \text{tile size }s,
    \text{stride }d,\ \text{RGB bands }b.\\
\textbf{Output:}\quad
  &\text{class/confidence rasters, tile table, session identifier}.\\
\textbf{1.}\quad
  &\text{Resolve }r\text{ and initialize the shared calibrated predictor}.\\
\textbf{2.}\quad
  &\textbf{if an AOI is supplied without a raster, fetch and mosaic RGB map tiles}.\\
\textbf{3.}\quad
  &\text{Read }G\text{ with its CRS and affine transform; select three available bands}.\\
\textbf{4.}\quad
  &\textbf{for each window on the }(s,d)\text{ grid, including clipped edge windows do}\\
  &\qquad\text{convert to normalized model input; batch and classify with Algorithm 4}.\\
\textbf{5.}\quad
  &\qquad\text{write class ID and calibrated confidence over the window; record}\\
  &\qquad\text{class, raw/calibrated confidence, review flag, and center in source CRS}.\\
\textbf{6.}\quad
  &\text{Write GeoTIFF products with the source CRS/transform, tile CSV, preview,}\\
  &\qquad\text{and GeoJSON-ready tile records}.\\
\textbf{7.}\quad
  &\text{Persist Studio session/predictions in DuckDB, or Workbench facts in}\\
  &\qquad\text{the selected SQLite project file}.\\
\textbf{8.}\quad
  &\text{Append accept/correct/reject actions separately; never overwrite predictions}.\\
\textbf{9.}\quad
  &\textbf{return outputs and session identifier}.\\
\end{aligned}
$$

Studio calls these services through FastAPI and returns JSON, GeoJSON, and download
links to the single-page client. The Workbench calls the same inference/geospatial
code from Streamlit or the CLI. The optional Qwen agent uses bounded tool calls over
session summaries; visual chat sends only the explicitly selected image to the local
vision-language model. Neither the assistant nor classifier automatically retrains
from analyst corrections.

#### Does the code implement these algorithms?

| Algorithm | Implementation evidence | Verified behavior |
| --- | --- | --- |
| 1. Image-label construction | [`src/satscene/labels.py`](../src/satscene/labels.py): `parse_yolo_label`, `collect_split` | Counts object class IDs, selects the most frequent, breaks ties by first occurrence, sorts image paths, and records missing/empty labels as skipped. |
| 2. Three-model comparison | [`notebooks/GIS_project_original.ipynb`](../notebooks/GIS_project_original.ipynb): `train_one_model`, `evaluate_epoch` | Seeds each run; uses cross-entropy, AdamW, cosine scheduling, validation macro-F1 selection, and saves the best checkpoint. Saved configs confirm the three model names, image sizes, seed, batch size, epoch count, and optimizer settings. |
| 2. Packaged trainer (separate workflow) | [`src/satscene/train.py`](../src/satscene/train.py): `main`, `evaluate_loader`, `build_lr_scheduler` | Implements the separate configuration-driven trainer; supports optional focal/class-weighted loss, separate backbone/head learning rates, warm-up, and early stopping. These options are not the archived three-model protocol. |
| 3. Checkpoint evaluation | [`src/satscene/evaluate.py`](../src/satscene/evaluate.py): `_evaluate_checkpoint` | Calculates confusion counts, class and aggregate scores, top-3, NLL, Brier, ECE, Wilson interval; writes per-image CSV, JSON metrics, and diagnostics. |
| 4. Shared inference | [`src/satscene/registry.py`](../src/satscene/registry.py), [`src/satscene/engine.py`](../src/satscene/engine.py): `auto_select_run`, `ScenePredictor` | Resolves metadata and optional validation-based auto-selection; returns raw/calibrated probabilities, top-3, and a low-confidence flag for the CLI and application backends. |
| 5. Geospatial inference and review | [`src/satscene/geo.py`](../src/satscene/geo.py), [`src/satscene/webserver.py`](../src/satscene/webserver.py), [`src/satscene/geodb.py`](../src/satscene/geodb.py), [`src/satscene/project.py`](../src/satscene/project.py) | Tiles GeoTIFFs, preserves source georeferencing in outputs, and stores prediction sessions and separate analyst corrections in DuckDB or `.satproj` SQLite. |

This correspondence was verified by reading these functions and comparing their
behavior and archived run settings with the pseudocode above. The package trainer
and the notebook experiment share components such as the label parser and model
factory, but they are not the same training run.

#### Additional model mathematics

The following integrals are continuous-field analogies; the implemented networks
operate on sampled image tensors, finite kernels, and finite token sequences.
For a normalized RGB field $X_i:\Omega\to\mathbb{R}^3$, a convolutional
operator can be written

$$
H_c(\mathbf{u})=b_c+\sum_{q=1}^3
\int_{\mathbb{R}^2}K_{cq}(\boldsymbol\delta)
X_{i,q}(\mathbf{u}-\boldsymbol\delta)\,d\boldsymbol\delta,
\qquad
H_{c,r,s}=b_c+\sum_q\sum_{a,b}K_{cq,a,b}X_{q,r-a,s-b}.
$$

For layer $\ell$, receptive-field width $R_\ell$ and input-pixel jump $j_\ell$
obey
$j_\ell=j_{\ell-1}s_\ell$ and
$R_\ell=R_{\ell-1}+(k_\ell-1)j_{\ell-1}$, with
$R_0=j_0=1$, kernel width $k_\ell$, and stride $s_\ell$. ConvNeXtV2's
global-response normalization uses feature-map sums in code; its continuous
analogue is

$$
G_c=\left(\int_{\Omega}|H_c(\mathbf{u})|^2\,d\mathbf{u}\right)^{1/2},
\quad n_c=\frac{G_c}{D^{-1}\sum_{d=1}^{D}G_d+\epsilon},
\quad \widetilde H_{c,r,s}=H_{c,r,s}+\gamma_cH_{c,r,s}n_c+\beta_c,
\quad D=\text{number of feature channels}.
$$

Likewise, global average pooling is the grid approximation to
$h_c=|\Omega|^{-1}\int_\Omega H_c(\mathbf{u})\,d\mathbf{u}$.
For Transformer tokens $X\in\mathbb{R}^{N\times d}$, attention is a finite
weighted sum:

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\quad
\alpha_{ij}=\frac{\exp(q_i^\top k_j/\sqrt{d_k})}
{\sum_{r=1}^N\exp(q_i^\top k_r/\sqrt{d_k})},\quad
o_i=\sum_{j=1}^{N}\alpha_{ij}v_j.
$$

Its continuous interpretation is
$o(\mathbf{u})=\int_\Omega a(\mathbf{u},\mathbf{v})V(\mathbf{v})\,d\mathbf{v}$,
where $\int_\Omega a(\mathbf{u},\mathbf{v})\,d\mathbf{v}=1$; this integral is
an analogy, not a numerical operation in the implementation. For a class logit
$z_{ij}$ and one-hot target $y_{ij}=\mathbb{1}[y_i=j]$, cross-entropy gives

$$
\frac{\partial \ell_i}{\partial z_{ij}}=p_{ij}-y_{ij},\qquad
\nabla_W\mathcal{L}=\frac1B\sum_{i=1}^{B}
(\mathbf{p}_i-\mathbf{y}_i)\mathbf{h}_i^\top.
$$

Further block-level derivations for GELU, SwinV2 scaled-cosine attention,
Transformer residual blocks, empirical risk, optimization, and evaluation are
in [`docs/MATHEMATICAL_METHODS.md`](MATHEMATICAL_METHODS.md).

### 3.5 Improving the method for this task

The current experiment is a useful baseline, but the dataset size and label construction
limit what can be learned reliably. The next improvements should target those constraints:

1. **Audit the scene labels.** The dominant YOLO object is an imperfect proxy for the
   whole image. Review ambiguous and multi-class scenes, correct noisy labels, and record
   label confidence before spending compute on larger models.
2. **Measure variance.** Repeat training with several seeds and report mean and spread
   for macro-F1 and balanced accuracy. The one-image difference between ConvNeXtV2 and
   SwinV2 on this validation set is too small to establish a dependable winner.
3. **Address minority classes with training-only methods.** Compare class-weighted loss
   or a balanced sampler, and use label-preserving rotations/crops suited to overhead
   imagery. Select settings on validation data and report per-class recall to check that
   gains are not limited to frequent classes.
4. **Use spatially independent evaluation when locations are available.** Random image
   splits can place nearby or near-duplicate scenes in both training and validation.
   Group by location, source tile, or acquisition where metadata permits, then keep a
   final test set untouched until model selection is complete.
5. **Tune the strongest candidates consistently.** Compare frozen-backbone warm-up,
   discriminative learning rates, weight decay, and input resolution for ConvNeXtV2 and
   SwinV2 under the same repeated-seed protocol. Add DINOv2 back only after verifying
   its optimization and input pipeline; its current run is much weaker, but one run
   does not diagnose the cause.
6. **Calibrate and review errors.** Fit a calibration method on validation predictions,
   inspect confusion pairs such as Forest/Grassland/River, and use an abstain/review
   threshold when confidence is low. The current softmax score is not a guarantee of
   correctness.

These are proposed experiments, not implemented capabilities or measured improvements.
Because the supplied JPEGs lack coordinates and acquisition metadata, spatial validation
and geospatial measurements require a better documented dataset.

### 3.6 Prediction and decision support

The runtime classifier is separate from the training notebooks. The registry resolves
checkpoint metadata and can choose the run with the best recorded validation macro-F1;
the shared engine applies the checkpoint's preprocessing and any recorded temperature,
then returns ranked classes, both raw and calibrated confidence, and a review flag.
The registry's selection is a deployment convenience, not new model evaluation.

The application backend has separate inference branches: RGB image batches use the
classifier; GeoTIFF AOIs are tiled and written as georeferenced class/confidence
products; a YOLO detector returns object boxes from its own checkpoint; and optional
Qwen visual chat produces a narrative rather than a class prediction. Studio uses
FastAPI plus a single-page client and DuckDB; the Streamlit Workbench and CLI reuse
the same engine and geospatial functions, with optional `.satproj` SQLite persistence.
Analyst corrections remain separate from predictions. Outputs are decision support:
the model, agent narrative, and screening comparisons are not verified GIS
measurements.

## 4. Experimental protocol

The saved architecture-comparison artifacts use the validation split ($n=200$) for
model selection and comparison. Each model has one recorded run and no estimate of
variation across random seeds. Accuracy intervals below are 95% Wilson score intervals; they
describe binomial sampling uncertainty for the validation sample, not variation from
retraining. The intervals overlap, so the small lead between the top two models should
not be treated as evidence of a statistically reliable difference. The notebook's
maintained label parser and saved class-distribution output agree; the main uncertainty
is the one-seed experiment and small validation sample.

Each comparison checkpoint was selected using validation data and then evaluated on
the 100-image test split. These per-model test results are reported separately below;
the test split was not used for checkpoint selection, but is no longer an unseen set and
must not be used for further model selection or tuning.

## 5. Results

### 5.1 Validation comparison

| Model | Accuracy (95% Wilson CI) | Macro-F1 | Balanced accuracy | Weighted F1 | Top-3 | NLL | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ConvNeXtV2-Tiny** | **80.0% (73.9–85.0%)** | **0.799** | **0.818** | **0.798** | **93.5%** | **0.837** | 0.345 | 0.095 |
| SwinV2-Tiny | 78.5% (72.3–83.6%) | 0.781 | 0.782 | 0.779 | 93.0% | 1.286 | 0.366 | 0.170 |
| DINOv2 ViT-S/14 | 78.0% (71.8–83.2%) | 0.772 | 0.791 | 0.776 | 92.0% | 0.812 | **0.326** | **0.091** |

ECE is expected calibration error [10] (lower is better, but it does not measure
classification quality by itself). ConvNeXtV2 is the best choice **among these three
recorded validation runs**: it has the highest macro-F1, accuracy, balanced accuracy,
weighted F1, top-3 accuracy, and NLL. Its margins are small — three validation images
and 0.018 macro-F1 over SwinV2 — and the accuracy intervals overlap. With the
discriminative learning-rate setup recorded for this run, DINOv2 ViT-S/14 is
competitive (within 0.027 macro-F1 of the leader) and has the lowest Brier score and
ECE; its earlier uniform-learning-rate run that reached 38.0% accuracy is superseded.
A validation-fitted temperature further reduces every model's ECE (ConvNeXtV2 0.072,
SwinV2 0.051, DINOv2 0.063); SwinV2's raw confidences are the least calibrated.

The complete aggregate validation metrics are in
[`runs/comparison/validation/metrics.csv`](../runs/comparison/validation/metrics.csv). Each
model folder keeps its configuration and checkpoint at the run root, with epoch history
in `training/`, validation reports in `validation/`, and held-out evaluation in `test/`.

### 5.2 Model-level diagnostics

<details>
<summary><strong>SwinV2-Tiny</strong> — close second on validation macro-F1</summary>

![SwinV2-Tiny validation diagnostics: confusion matrices, per-class F1, and calibration](../runs/swinv2_tiny_window8/validation/diagnostics.png)

[Full metrics](../runs/swinv2_tiny_window8/validation/metrics.json) ·
[Per-image predictions](../runs/swinv2_tiny_window8/validation/predictions.csv) ·
[Run configuration](../runs/swinv2_tiny_window8/config.json)

</details>

<details>
<summary><strong>ConvNeXtV2-Tiny</strong> — best overall validation scores</summary>

![ConvNeXtV2-Tiny validation diagnostics: confusion matrices, per-class F1, and calibration](../runs/convnextv2_tiny/validation/diagnostics.png)

[Full metrics](../runs/convnextv2_tiny/validation/metrics.json) ·
[Per-image predictions](../runs/convnextv2_tiny/validation/predictions.csv) ·
[Run configuration](../runs/convnextv2_tiny/config.json)

</details>

<details>
<summary><strong>DINOv2 ViT-S/14</strong></summary>

![DINOv2 ViT-S/14 validation diagnostics: confusion matrices, per-class F1, and calibration](../runs/dinov2_vit_small/validation/diagnostics.png)

[Full metrics](../runs/dinov2_vit_small/validation/metrics.json) ·
[Per-image predictions](../runs/dinov2_vit_small/validation/predictions.csv) ·
[Run configuration](../runs/dinov2_vit_small/config.json)

</details>

### 5.3 Per-class performance of SwinV2-Tiny

The per-class F1 results show why the macro-average and class support matter. SwinV2
performed strongly on several classes, while Grassland, Forest, and River remained
difficult.

| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Agriculture | 15 | 0.824 | 0.933 | 0.875 |
| Airport | 12 | 0.615 | 0.667 | 0.640 |
| Beach | 9 | 0.889 | 0.889 | 0.889 |
| City | 37 | 0.780 | 0.865 | 0.821 |
| Desert | 16 | 0.846 | 0.688 | 0.759 |
| Forest | 10 | 0.667 | 0.600 | 0.632 |
| Grassland | 21 | 0.625 | 0.476 | 0.541 |
| Highway | 11 | 0.900 | 0.818 | 0.857 |
| Lake | 10 | 0.833 | 1.000 | 0.909 |
| Mountain | 19 | 0.762 | 0.842 | 0.800 |
| Parking | 14 | 0.933 | 1.000 | 0.966 |
| Port | 9 | 0.889 | 0.889 | 0.889 |
| Railway | 9 | 0.875 | 0.778 | 0.824 |
| River | 8 | 0.571 | 0.500 | 0.533 |

Values are transcribed from
[`runs/swinv2_tiny_window8/validation/metrics.json`](../runs/swinv2_tiny_window8/validation/metrics.json);
per-class scores are sensitive to the small number of examples in each class.

### 5.4 Comparison figures

![Validation metrics for the best checkpoint from each model](../runs/figures/model_comparison_score_metrics.png)

![Validation accuracy over the comparison training epochs](../runs/figures/model_comparison_validation_accuracy.png)

![Training loss over the comparison training epochs](../runs/figures/model_comparison_training_loss.png)

Only PNG files from `runs/figures/` are included in GitHub; generated PDF/SVG versions
and intermediate summaries in that directory remain local.

The saved training losses fall from epoch 1 to the final epoch for all three models:
ConvNeXtV2-Tiny $2.520\to0.077$ over its 11 early-stopped epochs, SwinV2-Tiny
$1.933\to0.005$ over 25 epochs, and DINOv2 ViT-S/14 $2.537\to0.012$ over 25 epochs.
At the validation-selected checkpoints, the
training/validation cross-entropies are $0.258/0.837$, $0.028/1.286$, and
$0.297/0.812$, respectively. The loss gap for the two stronger runs is
consistent with a train--validation disparity; these curves do not
show that further training would improve held-out performance. Recorded run
durations depend on the machine and should not be read as a hardware-independent
speed benchmark.

### 5.5 Held-out test evaluation

Each checkpoint was selected on validation data, then evaluated on the same 100-image
test split. These are one-run results; the test split has now been inspected and is not
a blind set for further model selection.

| Model | Accuracy (95% Wilson CI) | Macro-F1 | Balanced accuracy | Weighted F1 | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXtV2-Tiny | **88.0% (80.2–93.0%)** | **0.803** | **0.812** | **0.885** | **0.049** | **0.223** |
| SwinV2-Tiny | 80.0% (71.1–86.7%) | 0.694 | 0.704 | 0.798 | 0.166 | 0.335 |
| DINOv2 ViT-S/14 | 80.0% (71.1–86.7%) | 0.737 | 0.733 | 0.808 | 0.067 | 0.286 |

On the same test images, ConvNeXtV2 was correct where SwinV2 was wrong on 10
images, while SwinV2 was correct where ConvNeXtV2 was wrong on 2; the exact
two-sided McNemar test gives $p=0.039$ for these 12 discordant pairs. Against
DINOv2 the discordant split is 8 versus 0 ($p=0.008$), and SwinV2 versus DINOv2
is 6 versus 6 ($p=1.0$). These paired results describe this one already-inspected
test split; they do not measure variability across training seeds.

The aggregate test metrics are in
[`runs/comparison/test_diagnostics/metrics.csv`](../runs/comparison/test_diagnostics/metrics.csv),
and the paired McNemar comparisons are in
[`runs/comparison/test_diagnostics/mcnemar_exploratory.json`](../runs/comparison/test_diagnostics/mcnemar_exploratory.json).
Full test metrics, per-image predictions, and confusion counts for the recorded runs
are under [`runs/comparison/test_diagnostics/`](../runs/comparison/test_diagnostics/) in
each model's folder. The historical sample evaluation in
[`iodata/sample_output/`](../iodata/sample_output/) reflects an earlier checkpoint and
does not match the current test metrics.

### 5.6 HW2 system demonstration

These are single demonstration runs of Studio on live imagery, not benchmark results.
They show what the system produces end to end, and where it fails. All of them ran
locally on an Apple M4 Pro with the ConvNeXtV2-Tiny classifier and the YOLO11s-OBB
detector.

**Map area: Dubai Marina** (bounding box 55.12222–55.14824 E, 25.06767–25.08961 N)

| Output | Value |
|---|---|
| Place (reverse geocoded) | Al Thanyah 5, Dubai Emirate, United Arab Emirates |
| Area and size | 6.38 km² · 2.63 km × 2.43 km |
| Tiles classified | 80 (224 px), imagery at zoom 16 |
| Land-cover groups | Built-up 63.8% · Vegetation 28.8% · Water & coast 7.5% |
| Top scene classes | City 43.8% · Forest 26.3% · Port 7.5% · Railway 7.5% |
| Objects (1.08 m pixels) | 152: 112 ships, 13 harbours, 11 storage tanks, 9 swimming pools, 5 bridges, 1 roundabout, 1 soccer field |
| Flags | High: industrial storage tanks · Medium: low classifier confidence (39 of 80 tiles), maritime activity, transport infrastructure · Info: urban-dominated area |

**Date compare: Dubai Marina, Wayback 2021-12-21 vs current imagery**

| Output | Value |
|---|---|
| Earlier image | Captured 2021-04-20 by WorldView-2 (WV02), 0.5 m |
| Changed area | 6.79% of the area = 0.433 km² |
| Change types | Darkening (water, shadow, new roofs) 4.42% · vegetation gain 1.33% · brightening (construction, bare soil) 0.74% · vegetation loss 0.31% |
| Tile label flips | 35 raw → **5 confirmed** (Airport → City 2, Beach → City 1, Highway → City 1, Highway → Railway 1) |
| Object changes | Ships 205 → 112 · harbours 21 → 13 · storage tanks 9 → 11 · swimming pools 5 → 9 |
| Flags | 8 (1 high, 6 medium, 1 info), including localised surface change and a rise in the swimming-pool count |
| Run time | About 45 s, including object counting on both dates at 1.08 m pixels (zoom 17; the 256-tile cap keeps larger areas below zoom 19) |

**Other runs.** At Moscow Sheremetyevo airport, the detector counted 42 planes.

**What these runs show**

- **The confirmation rule matters.** Of 35 tiles whose label flipped between the two
  dates, only 5 also had real pixel change on two confident predictions. The other 30
  stay unconfirmed: they are more likely to be classifier instability between two
  renderings of the same place than change on the ground.
- **The classifier's domain gap is visible.** Most of the open sea is labelled *Forest* (21 Forest
  tiles in total), because the HW1 dataset has no sea class and was not captured from web map tiles. The
  data-quality flag catches this, because 39 of 80 tiles fall below the review
  threshold.
- **Counts are detections, not a census.** The drop in ships is plausible for marina
  occupancy, but it has not been verified against ground truth.
- **The agents stay grounded.** Asked about ships, the object detection analyst
  reported "112 ships, a decrease of 93 from the previous count of 205", using only the
  recorded counts ([§1.4](#14-how-the-agents-think-and-run-locally)).

## 6. Discussion

Within this single comparison, ConvNeXtV2-Tiny ranked first on validation macro-F1,
top-1 accuracy, balanced accuracy, weighted F1, top-3 accuracy, and NLL, and it kept
that lead on the test split (88.0% versus 80.0% for the other two). SwinV2-Tiny and
DINOv2 ViT-S/14 finished close behind on validation. The practical choice for this
project is therefore ConvNeXtV2-Tiny if choosing only from these recorded runs. This
is a provisional model-selection result, not a claim that ConvNeXtV2 is inherently
superior: the runs share one seed, the validation sample is small, and no
repeated-seed uncertainty is available. DINOv2's earlier run with a single uniform
learning rate collapsed to 38.0% validation accuracy; with the discriminative
backbone/head rates recorded for the current run it is competitive, indicating that
the optimization setup — not the backbone itself — caused the earlier failure.

The archived per-class report shows high validation F1 for Parking, Port, Beach, and
Mountain, but lower F1 for Grassland, Forest, and River. Small class supports make these
estimates uncertain. The archived comparison should be interpreted as one run per model,
not as a stable ranking. The test results likewise cover one run per model and one
100-image split; repeated seeds and evaluation on a new independent test set are needed
before making broader performance claims.

Related EuroSAT studies examine deep-learning classifiers and compare pretrained
ResNet and GoogLeNet variants [21], [22]. They provide useful context for satellite
scene classification, but their ten-class EuroSAT data, label definitions, and
evaluation protocols differ from SatScene's 14-class, proxy-labeled RGB dataset.
Their reported results therefore should not be compared numerically with the
validation results in this repository.

### HW2: from a classifier to a geospatial system

HW2 changes what the project can answer. HW1 answers *"what class is this image?"*;
Studio answers *"what is this place, what changed, and what needs attention?"* on any
area an analyst draws. Three design choices made that possible with a small model on
a laptop. First, the measurements (areas, counts, change in km²) come from deterministic
code and pretrained detectors, not from the language model. Second, a deterministic
router gives each question to a role that sees only its own evidence, so a 7B model is
never asked to read the whole session. Third, a confirmation rule and data-quality flags
keep weak signals, such as unconfirmed tile flips and low-confidence tiles, visible as
uncertain rather than hiding them. The demonstration in [§5.6](#56-hw2-system-demonstration)
also shows the main weakness: the HW1 classifier does not transfer cleanly to web map
imagery, so area-level class shares are indicative, and the pixel-change and
object-count layers carry more of the evidence.

### Conclusion

SatScene demonstrates a complete, inspectable path from annotations to decisions. HW1
converts object annotations into scene-classification targets, compares three
pretrained models and selects ConvNeXtV2-Tiny. HW2 places that classifier inside a
local geospatial system that measures areas, objects and change on real imagery and
explains them through grounded on-device agents. A single seed, a small proxy-labelled
dataset and the domain gap to web imagery still limit how far the numbers can be
trusted. The most useful next steps are label auditing, repeated-seed experiments,
retraining on georeferenced data with a water class, validating change results on
known sites and benchmarking agent answers against reviewed examples.

## 7. Limitations

**HW1 model limitations**

- **Single comparison run:** there are no repeated seeds or variance estimates.
- **Small, imbalanced dataset:** 1,000 images are few for a 14-class task, and class
  supports range from 8 to 37 in validation.
- **Proxy labels:** assigning the most frequent detection class as the scene label can
  misrepresent mixed or multi-object scenes.
- **No geospatial metadata:** spatial splits, geographic generalization, and actual GIS
  measurements cannot be evaluated with these JPEGs.
- **Dataset and model provenance:** dataset redistribution and pretrained-weight terms
  are external to this code license and must be checked independently.
- **Single test evaluation:** all three checkpoints have test metrics, but the supplied
  test split has now been evaluated and must not be used for further tuning or treated
  as an unseen final assessment.

The validation split is small and is reused for checkpoint and model selection. The
comparison has one recorded seed per model, so it does not quantify run-to-run variation.
The test reports are available for each comparison checkpoint under `runs/`; evaluate
future model changes on a fresh, independent test set.

**HW2 system limitations**

- **Domain shift:** the scene classifier was trained on 1,000 dataset images. On web map
  imagery it mislabels some scenes (open sea as *Forest*), so area class shares are
  indicative and are flagged when confidence is low.
- **Object counts:** the YOLO26x-OBB detector is pretrained on DOTA, not fine-tuned for
  this project. Its counts are detections, not a census; small vehicles need pixels of
  1.6 m or finer, and larger areas are counted at coarser resolution.
- **Change detection:** two Wayback releases can differ in sensor, season, sun angle and
  processing. Robust normalisation and the confirmation rule reduce false change but do
  not remove it, and the method has not yet been validated against ground truth.
- **Public services:** imagery, capture dates and place names depend on the availability
  and terms of Esri World Imagery, Esri Wayback and OpenStreetMap Nominatim.
- **Agents:** routing is keyword-based, and a 7B model can still misread evidence or
  phrase an answer badly. Answers show their evidence trace and are advisory.
- **Platform:** the local agents need Apple silicon (MLX). The Docker image runs Studio
  without them.
- **Licences:** the object-detector weights are AGPL-3.0; check that this fits any
  redistribution.

## 8. Reproducibility and use

### 8.1 Environment

Requires Python 3.10 or later; Python 3.11 is recommended. On a Mac without a suitable
Python, [uv](https://docs.astral.sh/uv/) can install one without administrator rights:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # installs uv to ~/.local/bin
~/.local/bin/uv python install 3.11
PY311="$(~/.local/bin/uv python find 3.11)"
```

From the repository root, create the environment and install the core package:

```bash
"${PY311:-python3}" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
```

Then add the extras for the parts you want to run:

| Extra | Adds | Needed for |
|---|---|---|
| `studio` | FastAPI, Uvicorn, DuckDB, rasterio, pyproj, pyshp, requests | SatScene Studio, the map workspace and geodata readers |
| `studio-desktop` | pywebview | The native macOS or Windows Studio window |
| `studio-macos` | pywebview on macOS | Compatibility alias for existing macOS installs |
| `detection` | ultralytics | Object counting and the Detection workspace |
| `local-ai` | mlx-lm, mlx-vlm (Apple silicon only) | The ten local Qwen agents |
| `workbench` | rasterio, pyproj, Streamlit, Folium | The Streamlit Workbench |
| `data` | kaggle | The dataset download script |
| `dev` | pytest | The test suite |

```bash
python -m pip install -e '.[studio,studio-desktop,detection,local-ai]'
```

#### macOS DMG installer

Download the [SatScene Studio macOS DMG](https://github.com/neuralnishann/SatScene/releases/latest)
for your Mac's processor (**arm64** for Apple Silicon or **x86_64** for Intel), open it,
and double-click the single **Install SatScene Studio.app** icon. Its graphical installer
creates a private Python 3.12 environment (using an installed runtime or downloading
one if needed) and installs Studio packages, then launches **SatScene Studio.app** from
`~/Applications`. No Python installation or
administrator access is required; an internet connection is required. The installer
downloads and verifies all three Model Lab classifiers. On Apple Silicon it also
downloads the Qwen2.5-VL model (about 5.6 GB); allow at least 7 GB of free disk space.
The installer shows per-model progress and green verification results, and stops if a
download or checkpoint load fails. Qwen loads into memory the first time the local AI
agent is used. Intel Macs skip Qwen because MLX is Apple-Silicon-only. The installer is
currently unsigned, so macOS may require Control-click → **Open**. The installer
animates the SatScene globe and streams live package-install details in its activity
panel.

To build a DMG locally on macOS, run `bash scripts/build_macos_dmg.sh`; it targets the
current Mac's processor. Publishing a GitHub release automatically builds and attaches
separate Apple Silicon and Intel DMGs.

#### Windows EXE installer

Download and run the latest [SatScene Studio Windows installer](https://github.com/neuralnishann/SatScene/releases/latest).
The x64 installer downloads a private Python runtime and application packages during
setup; an internet connection is required. Launch SatScene Studio from the Start Menu.
Windows WebView2 Runtime is required if it is not already installed. The installer is
not Authenticode-signed, so SmartScreen may show a warning. Model checkpoints and local
Qwen weights are not included; MLX-based local agents are Apple-Silicon-only.

To build the installer on Windows, install Python and Inno Setup 6, then install the
verified `uv` build tool with
`python -m pip install --require-hashes --no-deps -r requirements-uv.lock` and run
`.\scripts\build_windows_installer.ps1`. Publishing a GitHub release automatically
builds and attaches the versioned Windows EXE.

The editable install exposes the `satscene` package to Python. `requirements.txt` also
includes the Kaggle CLI used by the optional dataset-download script.

`requirements.txt` specifies portable minimum versions, not a fully locked
environment. [`requirements-py314-macos.lock`](../requirements-py314-macos.lock) records
the exact package versions tested in the local Python 3.14 macOS environment; it is
platform-specific and is not the recommended install file for other Python versions
or operating systems. To recreate that environment on the same platform, install the
lock and then the editable project with its test and dataset-download extras:

```bash
python -m pip install -r requirements-py314-macos.lock
python -m pip install -e '.[dev,data]'
```

Using the portable requirements instead allows dependency resolution and downloaded
pretrained weights to change over time. For new experiments, record the exact Python,
PyTorch, `timm`, and accelerator versions with the run configuration.

### 8.2 Dataset setup

The dataset is not tracked in the repository. Configure Kaggle CLI credentials, then
download and extract it. The script expects `~/.kaggle/kaggle.json` or
`KAGGLE_USERNAME` and `KAGGLE_KEY`:

```bash
bash scripts/download_data.sh
```

The configured directory is `data/Remote Sensing Data.v2i.yolov8`, containing
`data.yaml` and `train`, `valid`, and `test` subdirectories, each with matching
`images/` and `labels/` folders. Check the extracted path before training; change
`data.root` in the selected model configuration under [`configs/comparison/`](../configs/comparison/)
if it differs.
The label reader reports and skips images with missing or empty YOLO files.

The unit tests use temporary files and synthetic inputs, so they can be run before
downloading the dataset.

### 8.3 Train and evaluate a model

Choose the model-specific YAML from `configs/comparison/`. Each configuration specifies
its architecture, optimizer rates, dataset settings, and output directory. The CLI
requires an explicit `--config`; there is no shared default model configuration.

```bash
python -m satscene.train --config configs/comparison/convnextv2_tiny.yaml
python -m satscene.train --config configs/comparison/swinv2_tiny_window8.yaml
python -m satscene.train --config configs/comparison/dinov2_vit_small_patch14.yaml
```

Each command trains only the model named in its YAML. Evaluate with the same model
configuration; use validation first and the test split only after model selection:

```bash
python -m satscene.evaluate --config configs/comparison/convnextv2_tiny.yaml --split valid
python -m satscene.evaluate --config configs/comparison/convnextv2_tiny.yaml --split test
```

Evaluation writes `metrics.json`, `predictions.csv`, and `confusion.png` under the
selected run's `validation/` or `test/` directory. Prediction CSV image paths are
relative to the configured dataset root, so they do not disclose the machine's
local directory structure. The reported comparison test split
has already been inspected; do not use it to tune the package model or other future
candidates. For final assessment of new work, collect a fresh independent test set.

### 8.4 Reproduce the three-model comparison

The comparison notebook is in
[`notebooks/GIS_project_original.ipynb`](../notebooks/GIS_project_original.ipynb). Run it
with a Jupyter kernel using the activated project environment, after setting its project
root and data path to the local checkout. It audits both YOLO boxes and segmentation
polygons, compares ConvNeXtV2-Tiny and SwinV2-Tiny with one DINOv2 configuration,
and selects checkpoints by validation macro-F1. Each model trains for up to 25
epochs; the recorded ConvNeXtV2-Tiny run stopped early at epoch 11 under patience 4.
The test-split report is
descriptive only: that split has already been evaluated in prior runs, so it is not
fresh confirmatory evidence. Use a new independent test set for final claims. The
notebook imports the maintained parser from `src/satscene/labels.py`.
The comparison checkpoints are stored under their respective `runs/` folders locally
but are excluded from Git due to file size. Running the notebook again writes to those
run folders; preserve or back up archived artifacts first if you need them.

To assess variability, repeat all backbones over several seeds and report means and
spread. Do not select or tune a model on the already-inspected test predictions.

### 8.5 Run the applications and tests

SatScene Studio is the main application. Its pages are:

- **Overview:** sessions, KPIs and recorded model runs.
- **Analysis:** seven tabs.
  - *Live classify* and *Dataset eval* for images and labelled splits.
  - *Map area*, *Date compare* and *Geodata* on the interactive map
    ([§1.6](#16-map-workspace-and-geospatial-data-pipeline)).
  - *GeoTIFF AOI* and *GeoTIFF compare* for fixed-width square areas and uploaded
    rasters.
- **Detection:** YOLO boxes on a selected image.
- **Model lab:** validation scores, per-class metrics, confusion matrices and training
  curves for each run.
- **GeoStudio Agent:** chat with the ten agents ([§1.3](#13-ai-agent-architecture)).
- **Agents & context:** the agent roster, and the exact session data the analyst
  agents see.

Analyst reviews (accept, correct, reject) are stored in DuckDB; they do not
automatically retrain a model. *Dataset eval* streams a selected checkpoint over the
built-in validation or test split and reports progress, aggregate and per-class scores,
calibration and misclassified examples. It is an evaluation workflow, not model training.

Every agent answer shows which agent replied, why it was chosen, and the lookups that
informed it. Visual interpretations by Qwen are advisory. Chat can also run the selected
scene checkpoint on an attached image when asked, then compare that prediction with the
visible evidence.

#### Studio quick workflows

1. **What is this place?** Open *Analysis → Map area*, search for a place or drag a box
   on the map (0.005–2,500 km²), keep *Count objects* on, and press **Analyze area**.
   Read the *What is this area* card and the flags, then press **Ask the area agent**.
2. **What changed?** In *Date compare*, pick a *Before* Wayback date and *Current
   imagery*, then press **Detect change**. Switch between *Before*, *After* and *Change*,
   adjust the overlay opacity, and press **Ask the change agent**.
3. **What is in this file?** In *Geodata*, drop a GeoJSON, zipped Shapefile, KML, GPX,
   CSV or GeoTIFF. Inspect the summary and the map overlay, compute an index for a
   raster, or press **Analyse imagery in this extent**.
4. **Which predictions need review?** In *Live classify*, upload images, sort by
   margin, filter the review queue and export CSV. In *Dataset eval*, read κ, ECE and the
   reliability diagram before trusting accuracy.
5. **Ask anything.** In *GeoStudio Agent*, keep *Auto-route* or pin an agent. General
   questions about code, maths or GIS go to the general assistant.

Studio keeps temporary outputs under `runs/studio/`. On startup and after
generated outputs are created, it retains the newest three AOI result sets and
five CSV exports per type, and removes older generated outputs after 14 days.
Uploaded images remain until explicitly
cleared. **Clear Studio cache** removes temporary AOI files, previews, reports,
CSV exports, cached demo imagery, GeoData files, and uploaded files (including
nested uploads); saved database sessions and model runs remain. Demo imagery is
regenerated when requested again, while links to removed files stop working.
The Analysis workspace shows current Studio scratch usage and the retention
policy.

#### GeoTIFF AOI tab: classify a fixed-width square

1. In **Analysis → GeoTIFF AOI**, search for a city or place (for
   example, `Analyze Paris, France`) and choose the matching result. Search
   requests go to OpenStreetMap Nominatim and are limited to one request per
   second.
2. Choose a square AOI width (1, 2, 5, or 10 km). The workspace shows the
   center and exact bounding coordinates before analysis. You can instead
   enter a bounding box or upload a georeferenced GeoTIFF; for uploaded
   rasters, bands 1–3 are treated as RGB.
3. **Fetch imagery & classify** downloads a small Esri World Imagery mosaic,
   writes a WGS84 GeoTIFF, then classifies each tile using the selected local
   checkpoint. Imagery dates and resolution vary by location; the fetch is
   capped at 24 map tiles and requires internet access.
4. Read the AOI briefing for the most frequent scene label, tile-share
   distribution, mean confidence, and low-confidence tiles to review. Inspect
   the class/confidence grid and click cells for individual predictions.
   Download the source GeoTIFF, thematic class and confidence GeoTIFFs, tile
   CSV, tile-centre GeoJSON, or a self-contained HTML briefing. The completed
   AOI is also made available to the Studio agent.

The model assigns one scene-level label to each tile; the thematic GeoTIFF
paints that label across the tile. Class shares are fractions of tile
predictions, not pixel-level land-cover or ground-area measurements.
Confidence is a model score, not measured accuracy; review flagged tiles and
verify predictions before using them to make decisions.

The **Demo** mode runs the project's small Moscow AOI GeoTIFF when it is
available. On a clean checkout, it creates a synthetic georeferenced raster so
the upload, tiling, classification, persistence, and export pipeline can still
be smoke-tested offline; synthetic results are not evidence of model accuracy.
Both modes require a registered classifier checkpoint under `runs/`. This
workspace performs scene classification, not per-object detection. The separate
Detection workspace requires the optional YOLO runtime and detector weights.

### Runtime model assets

The project contains models for different tasks; do not treat every weight file as
one classifier:

| Role | Current model/artifact | Location and use |
| --- | --- | --- |
| Scene classification | ConvNeXtV2-Tiny, SwinV2-Tiny, DINOv2 ViT-S/14 | Checkpoints under `runs/<run>/best_model.pth`; the registry exposes these runs to Studio, Workbench, and CLI. |
| Object detection | Project-trained YOLO scene detector | `runs/detector/scene/weights/best.pt`; separate from image-level classification and requires the `detection` extra. |
| Object counting on map areas | YOLO26x-OBB pretrained on DOTA (AGPL-3.0) | `models/detectors/yolo26x-obb.pt`; counts vehicles, aircraft, ships, storage tanks, courts and pools in Map area and Date compare. Requires the `detection` extra. |
| Local vision-language assistant | Qwen2.5-VL-7B-Instruct, 4-bit MLX format | `models/qwen2.5-vl-7b-instruct-4bit/`; serves all ten agent roles (§1.3–§1.4) on Apple Silicon. It is not a classifier or a validated segmentation model. |

`docker compose up --build` builds a Linux/Python 3.12 CPU image, starts the
FastAPI Studio backend on localhost port 8000, and serves the bundled single-page frontend.
Compose bind-mounts `./runs` and `./data` so checkpoints, DuckDB, and runtime outputs
persist on the host; place the required classifier checkpoints in `runs/` before
using model endpoints. The image installs the `studio` extra only: it does not
include the Apple-Silicon MLX runtime or mount `models/`, and object detection
requires adding the optional `detection` dependency. Docker is an application
runtime, not a model-training environment.

The application backend is split into reusable services and presentation layers.
`satscene.registry` discovers checkpoints and their recorded metadata;
`satscene.engine.ScenePredictor` provides shared single-image and batch inference,
temperature-calibrated confidence, and low-confidence flags. The FastAPI service
(`satscene.webserver`) serves the Studio frontend and JSON endpoints for classification,
AOI analysis, date comparison, detection, chat, dashboard data, GeoJSON, and analyst
corrections. Automatic run selection ranks recorded validation macro-F1 and reports
the selection reason; checkpoint metadata supplies the class order and input size.
The frontend does not implement its own model inference. Studio keeps
session summaries, tile predictions, and review corrections in DuckDB
(`runs/geo.duckdb`); `satscene.geodb` uses DuckDB's spatial extension when available
and falls back to longitude/latitude columns when it is not. The Streamlit Workbench
is a distinct UI over the same prediction and geospatial services; its optional
`.satproj` SQLite file is not the Studio database.

Download the local model assets once (both go under the Git-ignored `models/` folder):

```bash
# Local Qwen agent weights (about 5.6 GB) into models/qwen2.5-vl-7b-instruct-4bit/
python -c "from satscene.agentic import load_local_config, download_local_model; download_local_model(load_local_config())"

# Object-counting detector (YOLO26x-OBB, DOTA, AGPL-3.0) into models/detectors/
mkdir -p models/detectors
curl -L --fail -o models/detectors/yolo26x-obb.pt \
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-obb.pt
```

Install the optional application dependencies before launching locally:

```bash
python -m pip install -e '.[studio,studio-desktop,workbench,detection]'
# Optional local Qwen / MLX assistant on Apple Silicon:
python -m pip install -e '.[local-ai]'
```

```bash
# Native Studio desktop window (no browser window)
.venv/bin/satscene-studio-desktop
# or: .venv/bin/python -m satscene.studio_desktop

# Studio in an external browser, if preferred
.venv/bin/python -m uvicorn satscene.webserver:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000

# Docker Studio (MLX/Qwen chat is not available inside Linux containers)
APP_UID="$(id -u)" docker compose up --build
# Open http://127.0.0.1:8000

# Analyst Workbench: pick any place on Earth (satellite tile fetch), upload
# GeoTIFF/GeoJSON, classify, compare dates, and get AI narratives
python -m satscene.workbench

# Batch classification CLI (CSV + optional .satproj session record)
python -m satscene.batch --images data/Remote\ Sensing\ Data.v2i.yolov8/test/images \
  --run convnextv2_tiny --output runs/batch_test.csv --project workbench.satproj

# Tiled georeferenced classification of a GeoTIFF AOI (thematic GeoTIFF + confidence)
python -m satscene.tiles --image aoi.tif --run convnextv2_tiny --output-dir runs/tiles_aoi

# Grad-CAM explanation overlay for one image
python -m satscene.explain --image tile.jpg --run convnextv2_tiny --output runs/cam.png

# Markdown model card for a run
python -m satscene.modelcard convnextv2_tiny

# Local browser interface; open http://127.0.0.1:7860
python -m satscene.app --config configs/comparison/convnextv2_tiny.yaml

# Optional: compare three locally available checkpoints in one image upload UI
python -m satscene.app --config configs/comparison/convnextv2_tiny.yaml \
  --compare-checkpoints \
  runs/convnextv2_tiny/best_model.pth \
  runs/swinv2_tiny_window8/best_model.pth \
  runs/dinov2_vit_small/best_model.pth

# Optional native macOS interface
python -m satscene.desktop --config configs/comparison/convnextv2_tiny.yaml \
  --compare-checkpoints \
  runs/convnextv2_tiny/best_model.pth \
  runs/swinv2_tiny_window8/best_model.pth \
  runs/dinov2_vit_small/best_model.pth

# Complete unit test suite
python -m pytest -q

# Frontend chat and evaluation logic (macOS JavaScriptCore, no browser needed)
/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc \
  --test262-async tests/test_visual_chat.js

# One test module or verbose test names
python -m pytest -q tests/test_labels.py
python -m pytest -v
```

The macOS and Windows desktop windows include native File/Edit/View menus and a
Preferences panel for appearance, scratch storage, and shortcuts. Use `⌘/Ctrl+K`
for the command palette, `⌘/Ctrl+,` for Preferences, and `⌘/Ctrl` with `+`, `−`,
or `0` to zoom the active map in, out, or back to its starting zoom.

The tests cover training/evaluation utilities, the shared model registry and inference
engine, geospatial processing and persistence, Studio endpoints, Workbench behavior,
and browser/native interfaces. The suite uses synthetic inputs and does not require the
training dataset or model weights. Run it from the repository root with the project
environment activated; a system Python without the development extra will report that
`pytest` is unavailable.

On Apple Silicon, PyTorch uses MPS when available and otherwise falls back to CPU.
CUDA is used when available. Pretrained weights are downloaded on the first run, so
initial training requires internet access. Unless `--checkpoint` is supplied, the
legacy Gradio and macOS applications load `runs/convnext_tiny/best_model.pth` from the
separate package-training workflow and exit with an error if that file is absent; they
do not automatically use the evaluated ConvNeXtV2-Tiny comparison checkpoint. Studio
and Workbench discover registered runs and can select a run from its checkpoint
metadata and validation metrics. The three-model legacy UI loads only checkpoints
explicitly supplied with `--compare-checkpoints`. Checkpoints are ignored by Git
because of their size.

### 8.6 Docker deployment

Start Docker Desktop or the Docker Engine, then run this from the repository root:

```bash
APP_UID="$(id -u)" docker compose up --build
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Compose binds the port to
localhost only, so other machines cannot access it by default. Press `Ctrl+C` to
stop the foreground service, or use `docker compose down` from another terminal.
The Docker container requires HTTP Basic authentication for all requests, including
local browser access. When credentials are not supplied, it generates a random login
at startup; get it from the `docker compose up` output or `docker compose logs satscene`.
To configure stable credentials, set `SATSCENE_STUDIO_USERNAME` and
`SATSCENE_STUDIO_PASSWORD` in the shell before starting Compose. The published port
remains localhost-only by default. Do not expose plain HTTP to an untrusted network:
Basic credentials are not encrypted in transit. Remote access should go through a
trusted HTTPS reverse proxy or VPN. Native Studio launched on the same machine remains
loopback-only and passwordless.
The image runs as a non-root user; `APP_UID` lets it write to the host-mounted
`runs/` directory. The `data/` mount is read-only. The container filesystem is
read-only except for `/tmp` and the `runs/` mount.
The container serves CPU-based Studio; put at least one classifier checkpoint
under `runs/` before using model inference. The default Linux image does not
include MLX/Qwen chat or the optional YOLO detection dependency.

The base image is pinned by digest and Python dependencies are hash-locked in
`requirements-docker.lock`. Regenerate the dependency lock after editing
`requirements-docker.in` or `pyproject.toml`:

```bash
uv pip compile pyproject.toml requirements-docker.in --extra studio \
  --python-version 3.12 --universal --generate-hashes --torch-backend cpu \
  --output-file requirements-docker.lock
```

The macOS and Windows desktop installers also install from the cross-platform,
hash-pinned `requirements-installer.lock`. Their build-time `uv` executable is
version-pinned and hash-verified in `requirements-uv.lock`. Refresh the installer
dependency lock after editing `pyproject.toml`:

```bash
uv pip compile pyproject.toml requirements-installer.in \
  --extra studio --extra studio-desktop --extra detection --extra local-ai \
  --no-emit-package satscene --python-version 3.12 --universal \
  --generate-hashes --output-file requirements-installer.lock
```

### 8.7 Troubleshooting

- **"Local Qwen agent unavailable: mlx-vlm is not installed".** Install the
  `local-ai` extra in the Studio environment, then restart Studio.
- **"No model weights at models/…".** Download the Qwen weights (see *Runtime model
  assets*).
- **"object-detection weights not found".** Download `yolo26x-obb.pt` into
  `models/detectors/`, or turn off *Count objects*.
- **The page still shows an old interface after an update.** Static assets are
  versioned, so a reload is enough; restart the Studio server after code changes.
- **Odd import, font or test errors on an external drive.** exFAT and FAT drives make
  macOS write hidden `._*` metadata files beside real ones (for example
  `._model.safetensors`). Remove them with `dot_clean -m .venv models src tests` and
  restart.
- **Port 8000 is busy.** Another Studio is already running; use it, stop it, or start
  this one with `--port 8001`.

## 9. Software and archive contents

| Path | Contents |
| --- | --- |
| `src/satscene/labels.py` | YOLO label parsing and class utilities |
| `src/satscene/data.py` | Image transforms and data loaders |
| `src/satscene/model.py` | Model construction and checkpoint utilities |
| `src/satscene/train.py` | Configurable training pipeline |
| `src/satscene/evaluate.py` | Evaluation metrics, predictions, and diagnostic plots |
| `src/satscene/registry.py`, `engine.py` | Checkpoint discovery and UI-independent prediction engine |
| `src/satscene/webserver.py`, `src/webapp/static/` | FastAPI Studio service and single-page frontend |
| `src/satscene/geodb.py` | DuckDB persistence for Studio sessions, predictions, and corrections |
| `src/satscene/workbench.py`, `geo.py`, `project.py` | Streamlit Workbench, geospatial inference, and `.satproj` persistence |
| `src/satscene/agents.py` | Ten agent roles, their prompts and evidence allow-lists, and the deterministic router |
| `src/satscene/agentic.py`, `advisor.py` | Local MLX runtime (`MlxWorker`, `LocalModelRunner`), analysis toolkit, chat session and analyst narratives |
| `src/satscene/areaintel.py` | Area profile, Wayback releases and capture metadata, object counting, pixel change and flags |
| `src/satscene/geodata.py` | GeoJSON, Shapefile, KML, GPX, CSV and GeoTIFF readers, spectral indices and quicklooks |
| `src/webapp/static/geo-workspace.js` | Leaflet map workspace for Map area, Date compare and Geodata |
| `src/satscene/detection.py` | Separate YOLO scene-object detection and optional segmentation |
| `src/satscene/app.py`, `desktop.py` | Legacy Gradio and optional macOS interfaces |
| `configs/` | Package-training configurations; see [`configs/README.md`](../configs/README.md) |
| `configs/local_ai.yaml` | Local Qwen model type, path, Hugging Face source, and generation settings |
| `Dockerfile`, `compose.yaml` | CPU Studio image and host-mounted `runs/`/`data/` deployment |
| `notebooks/` | Three-model comparison workflow |
| `runs/` | Classifier runs, separate YOLO detector weights, diagnostics, Studio database, and local outputs; see [`runs/README.md`](../runs/README.md) |
| `data/` | Downloaded dataset, kept locally and ignored by Git |
| `models/` | Local Qwen2.5-VL-7B 4-bit MLX agent weights and `detectors/yolo26x-obb.pt`; ignored by Git and not used as classifiers |
| `scripts/figures/` | Reproducible plotting and figure-generation utilities |
| `results/legacy/` | Older unseeded notebook run; see [`results/README.md`](../results/README.md) |
| `iodata/` | Sample input and historical test-output example |
| `docs/` | Mathematical methods, experiment plan, setup, and Workbench guides |
| `presentation/` | HW1 → HW2 project slides (LaTeX beamer, black and white) and their figures |
| `tests/` | Automated tests |
| `resources/` | Dataset provenance and references |

The research manuscript and its publication-specific files are kept locally in
`paper/` and are intentionally excluded from GitHub. This README and the project
documentation are the public-facing project description.

The comparison summaries and diagnostics are available under `runs/`; model-comparison
figures in `runs/figures/` are published as PNG only. The manuscript under `paper/` and
its PDFs are local-only. The three comparison checkpoints are present in the local
workspace but ignored by Git due to their size.
The separate packaged `runs/convnext_tiny/` artifacts are absent from this workspace.

### Project documentation

- [Training configuration guide](../configs/README.md)
- [Run artifacts and result structure](../runs/README.md)
- [Historical results archive](../results/README.md)
- [Mathematical methods and full bibliography](MATHEMATICAL_METHODS.md)
- [Experiment plan](EXPERIMENT_PLAN.md)
- [macOS setup](MAC_SETUP.md)
- [Workbench architecture and usage](WORKBENCH.md)
- [Sample input and output](../iodata/README.md)
- [Project presentation, HW1 → HW2](../presentation/presentation.tex)
- [Dataset provenance](../resources/README.md)

## References and licenses

[1] Z. Liu et al., “A ConvNet for the 2020s,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022. [Online]. Available: [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html).

[2] S. Woo et al., “ConvNeXt V2: Co-designing and scaling ConvNets with masked autoencoders,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023. [Online]. Available: [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Woo_ConvNeXt_V2_Co-Designing_and_Scaling_ConvNets_With_Masked_Autoencoders_CVPR_2023_paper.html).

[3] Z. Liu et al., “Swin Transformer: Hierarchical vision Transformer using shifted windows,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021. [Online]. Available: [CVF](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html).

[4] Z. Liu et al., “Swin Transformer V2: Scaling up capacity and resolution,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022. [Online]. Available: [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Swin_Transformer_V2_Scaling_Up_Capacity_and_Resolution_CVPR_2022_paper.html).

[5] A. Dosovitskiy et al., “An image is worth 16×16 words: Transformers for image recognition at scale,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021. [Online]. Available: [OpenReview](https://openreview.net/forum?id=YicbFdNTTy).

[6] M. Oquab et al., “DINOv2: Learning robust visual features without supervision,” arXiv:2304.07193, 2023. [Online]. Available: [arXiv](https://arxiv.org/abs/2304.07193).

[7] I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019. [Online]. Available: [OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7).

[8] I. Loshchilov and F. Hutter, “SGDR: Stochastic gradient descent with warm restarts,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2017. [Online]. Available: [arXiv](https://arxiv.org/abs/1608.03983).

[9] G. W. Brier, “Verification of forecasts expressed in terms of probability,” *Mon. Weather Rev.*, vol. 78, no. 1, pp. 1–3, Jan. 1950, doi: `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2`.

[10] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 70, 2017, pp. 1321–1330. [Online]. Available: [PMLR](https://proceedings.mlr.press/v70/guo17a.html).

[11] E. B. Wilson, “Probable inference, the law of succession, and statistical inference,” *J. Amer. Stat. Assoc.*, vol. 22, no. 158, pp. 209–212, Jun. 1927, doi: `10.1080/01621459.1927.10502953`.

[12] R. G. Newcombe, “Two-sided confidence intervals for the single proportion: Comparison of seven methods,” *Stat. Med.*, vol. 17, no. 8, pp. 857–872, Apr. 1998, doi: `10.1002/(SICI)1097-0258(19980430)17:8<857::AID-SIM777>3.0.CO;2-E`.

[13] S. Dutta and M. Das, “Remote sensing scene classification under scarcity of labelled samples—A survey of the state-of-the-arts,” *Comput. Geosci.*, vol. 171, Art. no. 105295, 2023, doi: [10.1016/j.cageo.2022.105295](https://doi.org/10.1016/j.cageo.2022.105295).

[14] G.-S. Xia et al., “AID: A benchmark data set for performance evaluation of aerial scene classification,” *IEEE Trans. Geosci. Remote Sens.*, vol. 55, no. 7, pp. 3965–3981, Jul. 2017, doi: 10.1109/TGRS.2017.2685945.

[15] G. Cheng, J. Han, and X. Lu, “Remote sensing image scene classification: Benchmark and state of the art,” *Proc. IEEE*, vol. 105, no. 10, pp. 1865–1883, Oct. 2017. [Online]. Available: [arXiv](https://arxiv.org/abs/1703.00121).

[16] P. Helber et al., “EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification,” *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, vol. 12, 2019. [Online]. Available: [arXiv](https://arxiv.org/abs/1709.00029).

[17] G. Sumbul, M. Charfuelan, B. Demir, and V. Markl, “BigEarthNet: A large-scale benchmark archive for remote sensing image understanding,” in *Proc. IEEE Int. Geosci. Remote Sens. Symp. (IGARSS)*, 2019, pp. 5901–5904. [Online]. Available: [arXiv](https://arxiv.org/abs/1902.06148).

[18] PyTorch, “CrossEntropyLoss,” “AdamW,” and “CosineAnnealingLR,” *PyTorch Documentation*. [Online]. Available: [PyTorch](https://docs.pytorch.org/docs/stable/).

[19] R. Wightman et al., “PyTorch Image Models (timm),” *timm Documentation*. [Online]. Available: [timm](https://huggingface.co/docs/timm/reference/models).

[20] “Remote Sensing Satellite Images,” Kaggle dataset; Roboflow, “Remote Sensing Data,” YOLOv8 export. [Online]. Available: [Kaggle](https://www.kaggle.com/datasets/umeradnaan/remote-sensing-satellite-images) and [Roboflow Universe](https://universe.roboflow.com/image-captioning-for-remote-sensingdata-0zids/remote-sensing-data/dataset/2).

[21] G. V. Lakshmi, P. Prathik, and G. Geetha, “Satellite Image Classification Using Deep Learning,” in *Proc. 2024 2nd International Conference on Signal Processing, Communication, Power and Embedded System (SCOPES)*, Paralakhemundi Campus, Centurion University of Technology and Management, Odisha, India, 2024, pp. 1–5, doi: [10.1109/SCOPES64467.2024.10990975](https://doi.org/10.1109/SCOPES64467.2024.10990975).

[22] D. Yadav, K. Kapoor, A. K. Yadav, M. Kumar, A. Jain, and J. Morato Lara, “Satellite image classification using deep learning approach,” *Earth Sci. Inform.*, vol. 17, no. 3, pp. 2495–2508, 2024, doi: [10.1007/s12145-024-01301-x](https://doi.org/10.1007/s12145-024-01301-x).

The mathematical methods note contains references **[7–20]** for optimization,
statistical intervals, probability scoring, remote-sensing datasets, and implementation
documentation. [Open the complete bibliography and derivations](MATHEMATICAL_METHODS.md#references).
Dataset provenance and export details are in [`resources/README.md`](../resources/README.md).

Citation metadata is provided in [`CITATION.cff`](../CITATION.cff). The software is
licensed under the [MIT License](../LICENSE). Dataset and pretrained-model licenses are
separate; consult their original sources before redistribution. For the equations
implemented by the training and evaluation code, model-specific complexity, worked
confidence-interval calculations, and extended bibliography, see
[`docs/MATHEMATICAL_METHODS.md`](MATHEMATICAL_METHODS.md).

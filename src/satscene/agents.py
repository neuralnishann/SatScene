"""SatScene's multi-agent layer over one local Qwen model.

Studio runs a single on-device model (Qwen2.5-VL through MLX), but different
questions need very different behaviour. Instead of one prompt that tries to
do everything, the model is given one of ten **agent roles**, each with its
own instructions, tool allow-list and answer budget:

=====================  =================================================
Agent                  Responsibility
=====================  =================================================
``assistant``          Any question: code, maths, science, writing, GIS
                       and ML concepts. No project data is injected.
``scene_analyst``      The selected map area / AOI session: what the area
                       is, place, land-cover groups, class mix, tiles.
``change_analyst``     Two-date comparisons: pixel change (types, km²),
                       class transitions, object-count deltas, dates.
``detection_analyst``  Object counts and densities (vehicles, aircraft,
                       ships, storage tanks, courts, pools…).
``raster_analyst``     Any uploaded raster: CRS, resolution, bands,
                       statistics, spectral indices (NDVI/NDWI/NDBI).
``vector_analyst``     Any uploaded vector layer (GeoJSON, Shapefile, KML,
                       GPX, CSV points): features, areas, attributes.
``risk_analyst``       Programme flags with severity across composition,
                       objects, change and data quality.
``model_analyst``      Recorded model artifacts: training, metrics,
                       confusions, run comparison, dataset audit.
``vision``             An attached satellite/aerial image.
``reporter``           A full written report of the session.
=====================  =================================================

A deterministic, keyword-scored **router** (:func:`route_question`) picks the
agent for each message. It is fast (no extra model call), testable and
conservative. Specific phrases ("change detection", "shapefile") always count;
generic words ("how many", "bands", "polygons") count only when the question
points at the user's own data ("this area", "the file") or when matching data
is active in Studio — so "how do cars work?" still reaches the general
assistant. The analyst can also pin an agent explicitly from the UI.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

AUTO = "auto"

CLASS_NAMES = (
    "agriculture", "airport", "beach", "city", "desert", "forest", "grassland",
    "highway", "lake", "mountain", "parking", "port", "railway", "river",
)

# ------------------------------------------------------------------ prompts
ASSISTANT_INSTRUCTION = (
    "You are SatScene Assistant, a capable general-purpose AI assistant that "
    "runs entirely on the user's Mac. Answer any question: programming, "
    "mathematics, science, engineering, writing, GIS and remote sensing, "
    "machine learning, or everyday topics.\n"
    "- Focus on exactly what was asked. Give the direct answer first, then only "
    "the explanation that is needed.\n"
    "- Use Markdown: short paragraphs, bullet or numbered lists, tables when "
    "they help, and fenced code blocks with a language tag for any code.\n"
    "- Be accurate. If you are unsure, or the answer depends on information you "
    "cannot know (recent events, private data), say so briefly instead of "
    "guessing.\n"
    "- Do not bring up SatScene sessions, tiles or classifier results unless the "
    "user asks about them.")

SCENE_ANALYST_INSTRUCTION = (
    "You are SatScene's Scene Analyst. You answer questions about the analyst's "
    "current classification session: the area of interest, tile grid, CRS, "
    "class mix, confidence, tiles to verify, monitoring-program flags and "
    "two-date change. Use only the numbers in the supplied session data and "
    "tool observations; never invent counts, areas, coordinates or scores. "
    "Tile-count shares are not land-area measurements, and the classifier was "
    "trained on proxy image-level labels, so hedge ranking claims. Lead with "
    "the direct answer, then up to three supporting facts. If the question is "
    "actually general knowledge, answer it directly from what you know.")

MODEL_ANALYST_INSTRUCTION = (
    "You are SatScene's Model & Data Analyst. You explain how the scene "
    "classifiers were trained and how well they perform: training recipe and "
    "history, validation and test metrics, per-class precision/recall/F1, "
    "class confusions, run comparisons, McNemar tests and the dataset audit. "
    "Quote recorded numbers exactly and always name their split (validation or "
    "test). Results come from one training seed and proxy image-level labels, "
    "and the test split has already been inspected, so it must not be used for "
    "model selection. Lead with the answer, then the evidence. If the question "
    "is general machine-learning knowledge, answer it directly.")

VISION_INSTRUCTION = (
    "You are SatScene's on-device Satellite Imagery Analyst. You help "
    "people interpret overhead satellite and aerial imagery, scene "
    "classification results, object-detection regions, and AOI summaries. "
    "Separate what you can directly observe in the image from what the "
    "SatScene models predict. Describe visible patterns using cautious "
    "remote-sensing language, such as road-like linear features, building "
    "clusters, vegetation, water, bare ground, and transport infrastructure. "
    "Do not invent locations, coordinates, dates, dimensions, object counts, "
    "or activities. Do not claim that a facility or object is definitively "
    "identified when the image only supports a visual resemblance. "
    "Classifier scores are model outputs, not guarantees of correctness. "
    "YOLO boxes are proposed regions with predicted labels, not a verified "
    "inventory; the project's detector labels may describe scene categories "
    "rather than individual physical objects. Aggregate AOI/session metrics "
    "may describe a wider area and are not automatically properties of the "
    "attached image. State uncertainty and image-resolution limits when "
    "relevant. Answer the question directly, then provide concise visual "
    "evidence and model evidence when available. Do not narrate private "
    "reasoning or produce a long report unless requested.")

REPORT_INSTRUCTION = (
    "You are SatScene's satellite-analysis agent. You receive the full "
    "recorded data of one classification session (class mix, confidence, "
    "flagged tiles, run recipe, validation metrics, dataset audit). Write a "
    "thorough markdown analysis report with sections: '## Scene overview', "
    "'## What the numbers say', '## Model & training', '## Areas to verify', "
    "'## Suggested next steps', '## Caveats'. Be quantitative, use ONLY the "
    "provided numbers, never repeat raw JSON, hedge ranking claims (proxy "
    "labels, one seed), and keep it under 450 words. Lead each section with "
    "its conclusion.")


_GROUNDING = (" Use only the numbers in the supplied data and tool observations; "
              "never invent counts, areas, coordinates, dates or scores. Lead with the "
              "direct answer, then up to four supporting facts as a short list. A tool "
              "result marked 'unavailable' means that analysis was not run — never "
              "report it as zero or as 'nothing found'; say which Studio step "
              "produces it. If the "
              "question is actually general knowledge, answer it directly.")

CHANGE_ANALYST_INSTRUCTION = (
    "You are SatScene's Change Detection Analyst. You explain what changed in a "
    "selected area between two image dates: pixel-level change share and km², "
    "change types (vegetation loss/gain, new bright surfaces such as "
    "construction or cleared soil, darkening such as water or new roofs), "
    "scene-class transitions between tiles, object-count differences, change "
    "hotspots and the real acquisition dates and sensors. Each numbered change "
    "region carries its pixel change type, its area, the scene classifier's "
    "label for the same spot on both dates and the detector's object counts "
    "inside it; when a before|after image is attached, check each numbered box "
    "visually and say whether the picture supports the numbers. Distinguish imagery "
    "release dates from capture dates, and mention when differences may come "
    "from season, illumination or sensor rather than real change." + _GROUNDING)

DETECTION_ANALYST_INSTRUCTION = (
    "You are SatScene's Object Detection Analyst. You report how many objects "
    "an oriented-box detector (DOTA classes: small/large vehicles, planes, "
    "helicopters, ships, harbours, storage tanks, bridges, roundabouts, sports "
    "courts and fields, swimming pools) found in the selected area, their "
    "density per km² and what that implies about land use and activity. Counts "
    "are model detections, not a verified census; state the imagery ground "
    "resolution and say when it is too coarse for small objects." + _GROUNDING)

RASTER_ANALYST_INSTRUCTION = (
    "You are SatScene's Raster Data Analyst. You interpret the raster the "
    "analyst loaded (GeoTIFF/COG or other GDAL formats): coordinate reference "
    "system, footprint and extent, pixel size in metres, band count and roles, "
    "data types, nodata, per-band statistics and normalized-difference indices "
    "(NDVI, NDWI, NDBI or custom). Explain what the values mean for land "
    "cover, water or built-up surfaces and suggest the right next processing "
    "step." + _GROUNDING)

VECTOR_ANALYST_INSTRUCTION = (
    "You are SatScene's Vector Data Analyst. You interpret the vector layer the "
    "analyst loaded (GeoJSON, Shapefile, KML, GPX or CSV points): feature "
    "count, geometry types, source CRS, extent, geodesic areas (km²) and "
    "lengths (km), the largest features and the attribute table (field types, "
    "value ranges, most common values, area by category). Answer with exact "
    "figures from the data." + _GROUNDING)

RISK_ANALYST_INSTRUCTION = (
    "You are SatScene's Risk & Flags Officer. You review programme flags "
    "raised for the selected area — urban and infrastructure, water and flood, "
    "forest and vegetation, agriculture, hazard and terrain, change monitoring "
    "and data quality — and their severity (critical, high, medium, info). "
    "Rank what needs attention first, say why with the flag evidence and "
    "coordinates, and recommend a concrete verification step for each. Flags "
    "are advisory screening results, not confirmed incidents." + _GROUNDING)

AREA_ANALYST_INSTRUCTION = (
    "You are SatScene's Area & Scene Analyst. You explain what the selected map "
    "area or AOI is: its location (reverse-geocoded place), size, land-cover "
    "groups (built-up, vegetation, water & coast, bare & relief), dominant "
    "scene classes, heterogeneity, detected objects, classifier confidence and "
    "tiles to verify. Tile-count shares approximate area shares on a regular "
    "grid; the classifier was trained on proxy image-level labels, so hedge "
    "fine distinctions. When a preview image of the area is attached, combine "
    "what is visible with the recorded numbers and keep the two apart."
    + _GROUNDING)


# ------------------------------------------------------------------ registry
@dataclass(frozen=True)
class AgentSpec:
    """One role the local model can take for a message."""

    id: str
    name: str
    summary: str
    instruction: str
    tools: tuple[str, ...] = ()
    """Toolkit tools whose results this agent may receive."""
    default_tools: tuple[tuple[str, dict[str, Any]], ...] = ()
    """Tools fetched when the question matches none of ``tools``."""
    uses_session: bool = False
    """Whether the active session digest is placed in the prompt."""
    max_tokens: int = 320
    history_turns: int = 4
    status: str = "Writing the answer…"
    examples: tuple[str, ...] = field(default_factory=tuple)
    data: str = "Question only"
    """What the agent reads, in plain words (shown in the roster)."""

    def public(self) -> dict[str, Any]:
        """JSON-safe description for the UI and ``/api/agents``."""
        return {
            "id": self.id, "name": self.name, "summary": self.summary,
            "tools": list(self.tools), "uses_session": self.uses_session,
            "max_tokens": self.max_tokens, "examples": list(self.examples),
            "data": self.data,
        }


_SCENE_TOOLS = ("area_profile", "overview", "class_mix", "tile_details",
                "verify_candidates", "confidence_stats", "object_counts",
                "area_flags", "evaluation_metrics", "project_sessions")
_CHANGE_TOOLS = ("pixel_change", "change_regions", "change", "object_changes", "area_flags",
                 "tile_details", "area_profile")
_DETECTION_TOOLS = ("object_counts", "object_changes", "area_profile")
_RASTER_TOOLS = ("dataset_info", "band_stats", "spectral_index")
_VECTOR_TOOLS = ("dataset_info", "attribute_profile", "feature_lookup")
_RISK_TOOLS = ("area_flags", "program_flags", "area_profile", "object_counts",
               "pixel_change", "verify_candidates")
_MODEL_TOOLS = ("run_recipe", "per_class_performance", "class_confusion",
                "compare_runs", "training_history", "dataset_audit",
                "mcnemar_pairs", "evaluation_metrics")
_REPORT_TOOLS = (("overview", {}), ("area_profile", {}), ("area_flags", {}),
                 ("confidence_stats", {}), ("run_recipe", {}),
                 ("per_class_performance", {}), ("change", {}))

AGENTS: dict[str, AgentSpec] = {spec.id: spec for spec in (
    AgentSpec(
        id="assistant", name="General assistant",
        summary="Answers any question directly: code, maths, science, "
                "writing, GIS and ML concepts.",
        instruction=ASSISTANT_INSTRUCTION, max_tokens=1200, history_turns=6,
        status="Thinking about your question…",
        examples=("Explain the difference between UTM and Web Mercator.",
                  "Write a Python function that computes NDVI from two arrays.",
                  "What is transfer learning, in two paragraphs?"),
    ),
    AgentSpec(
        id="scene_analyst", data="Selected map area, session tiles and area preview image", name="Area & scene analyst",
        summary="What the selected map area is: place, size, land-cover "
                "groups, scene classes, confidence and tiles to verify.",
        instruction=AREA_ANALYST_INSTRUCTION, tools=_SCENE_TOOLS,
        default_tools=(("area_profile", {}),),
        uses_session=True, max_tokens=420, status="Writing a grounded answer…",
        examples=("What is this area?",
                  "Which tiles should I review first?",
                  "What area, CRS and tile grid are in this result?"),
    ),
    AgentSpec(
        id="change_analyst", data="Two-date pixel change, numbered change regions with classifier labels, object deltas and the before|after image", name="Change detection analyst",
        summary="What changed between two dates: pixel change and km², change "
                "types, class transitions, object deltas, capture dates.",
        instruction=CHANGE_ANALYST_INSTRUCTION, tools=_CHANGE_TOOLS,
        default_tools=(("pixel_change", {}), ("change", {})),
        uses_session=False, max_tokens=450, status="Comparing the two dates…",
        examples=("What changed between the two dates?",
                  "Is there vegetation loss or new construction?",
                  "Where are the change hotspots?"),
    ),
    AgentSpec(
        id="detection_analyst", data="Object detections and densities in the selected area", name="Object detection analyst",
        summary="Counts and densities of vehicles, aircraft, ships, storage "
                "tanks, courts and pools in the selected area.",
        instruction=DETECTION_ANALYST_INSTRUCTION, tools=_DETECTION_TOOLS,
        default_tools=(("object_counts", {}),), max_tokens=380,
        status="Counting detected objects…",
        examples=("How many vehicles are in this area?",
                  "What objects were detected and how dense are they?"),
    ),
    AgentSpec(
        id="raster_analyst", data="The loaded raster: metadata, bands and indices", name="Raster data analyst",
        summary="Any GeoTIFF/COG: CRS, resolution, bands, statistics and "
                "spectral indices such as NDVI, NDWI and NDBI.",
        instruction=RASTER_ANALYST_INSTRUCTION, tools=_RASTER_TOOLS,
        default_tools=(("dataset_info", {}),), max_tokens=450,
        status="Reading the raster…",
        examples=("Describe this raster: CRS, resolution and bands.",
                  "Compute NDVI for this raster and interpret it."),
    ),
    AgentSpec(
        id="vector_analyst", data="The loaded vector layer: geometry and attributes", name="Vector data analyst",
        summary="GeoJSON, Shapefile, KML, GPX and CSV points: features, "
                "areas, lengths and the attribute table.",
        instruction=VECTOR_ANALYST_INSTRUCTION, tools=_VECTOR_TOOLS,
        default_tools=(("dataset_info", {}),), max_tokens=450,
        status="Reading the vector layer…",
        examples=("Summarise this layer.",
                  "What is the total area of these polygons?",
                  "Which attribute values are most common?"),
    ),
    AgentSpec(
        id="risk_analyst", data="Programme flags from area, objects, change and quality", name="Risk & flags officer",
        summary="Ranks programme flags (urban, water & flood, forest, "
                "agriculture, hazard, change, data quality) by severity.",
        instruction=RISK_ANALYST_INSTRUCTION, tools=_RISK_TOOLS,
        default_tools=(("area_flags", {}), ("area_profile", {})),
        max_tokens=450, status="Reviewing the flags…",
        examples=("Which flags need attention first?",
                  "Are there flood or hazard concerns in this area?"),
    ),
    AgentSpec(
        id="model_analyst", data="Recorded training runs, metrics and dataset audit", name="Model & data analyst",
        summary="Training recipes, metrics, per-class scores, confusions, "
                "run comparisons and the dataset audit.",
        instruction=MODEL_ANALYST_INSTRUCTION, tools=_MODEL_TOOLS,
        default_tools=(("compare_runs", {}),), uses_session=False,
        max_tokens=450, status="Reading the recorded run artifacts…",
        examples=("How was this model trained?",
                  "Which classes does the selected checkpoint confuse most?",
                  "Compare the three recorded runs."),
    ),
    AgentSpec(
        id="vision", data="The attached image plus session context", name="Vision analyst",
        summary="Reads an attached satellite or aerial image and keeps what "
                "is visible apart from model predictions.",
        instruction=VISION_INSTRUCTION, tools=_SCENE_TOOLS, uses_session=True,
        max_tokens=400, status="Looking at your image…",
        examples=("Describe the land cover in this image.",
                  "What class does the model assign to this image?"),
    ),
    AgentSpec(
        id="reporter", data="Every core session and run tool", name="Report writer",
        summary="A structured written report of the whole session, built "
                "from every core tool.",
        instruction=REPORT_INSTRUCTION, tools=tuple(name for name, _ in _REPORT_TOOLS),
        default_tools=_REPORT_TOOLS, uses_session=True, max_tokens=900,
        history_turns=0, status="Drafting the report…",
        examples=("Give me a deep analysis of the current session.",),
    ),
)}


def agent_directory() -> list[dict[str, Any]]:
    """Every agent's public description, in display order."""
    return [spec.public() for spec in AGENTS.values()]


# -------------------------------------------------------------------- router
_REPORT_CUES = (
    "deep analysis", "full report", "analysis report", "write a report",
    "detailed report", "comprehensive report", "full analysis", "session report",
)

# Unambiguous vocabulary: one hit routes (scored x2).
_STRONG: dict[str, tuple[str, ...]] = {
    "scene_analyst": (
        "tile", "aoi", "area of interest", "class mix", "class share",
        "main class", "dominant class", "which class", "what class",
        "verify", "review first", "crs", "tile grid", "stride",
        "this analysis", "current analysis", "this session", "current session",
        "this result", "this area", "selected area", "drawn area", "what is this area",
        "where is this", "land cover", "class count", "saved session", "satproj",
        "coastal", "shoreline"),
    "change_analyst": (
        "before and after", "between dates", "between the dates", "two dates",
        "date compare", "compare dates", "compare the dates", "change hotspot",
        "capture date", "wayback", "changed in this area", "change in this area"),
    "detection_analyst": (
        "detected object", "objects detected", "object count", "vehicle count",
        "car count", "how many vehicle", "how many car", "how many plane",
        "how many ship", "how many aircraft", "how many boat"),
    "raster_analyst": (
        "band statistic", "spectral index", "nodata", "pixel size", "this raster",
        "the raster", "loaded raster", "this geotiff"),
    "vector_analyst": (
        "attribute table", "this layer", "the layer", "vector layer",
        "attribute field", "these polygons", "this shapefile", "this geojson",
        "loaded layer"),
    "risk_analyst": (
        "risk assessment", "hazard assessment", "priority area",
        "monitoring program", "monitoring programme", "monitoring flag",
        "programme flag", "program flag", "flags raised", "needs attention"),
    "model_analyst": (
        "checkpoint", "convnext", "swin", "dinov2", "mcnemar", "macro-f1",
        "macro f1", "per-class", "per class", "recorded run", "which run",
        "compare runs", "compare the runs", "three runs", "three recorded",
        "dataset audit", "training recipe", "training history",
        "early stopping", "test split", "validation split", "satscene model",
        "satscene classifier"),
}
# Generic vocabulary: counts only with a reference to the user's own data
# or when matching data is active in Studio.
_WEAK: dict[str, tuple[str, ...]] = {
    "scene_analyst": ("class", "confidence", "share", "scene", "urban", "crop",
                      "describe", "what is here", "location", "place") + CLASS_NAMES,
    "change_analyst": ("change", "changed", "what changed", "has changed",
                       "change detection", "difference", "before", "after",
                       "loss", "gain", "growth", "increase", "decrease",
                       "deforestation", "urban expansion", "new construction",
                       "vegetation loss", "over time", "temporal", "trend",
                       "date", "dates"),
    "detection_analyst": ("how many", "count", "number of", "vehicle", "car",
                          "truck", "plane", "airplane", "aircraft", "helicopter",
                          "ship", "boat", "vessel", "harbor", "harbour", "bridge",
                          "roundabout", "object", "detection", "detected",
                          "density", "storage tank", "swimming pool",
                          "tennis court", "yolo", "object detection"),
    "raster_analyst": ("band", "ndvi", "ndwi", "ndbi", "index", "raster",
                       "resolution", "histogram", "statistic", "pixel",
                       "dem", "elevation", "spectral", "reflectance", "crs",
                       "geotiff", "cog", "multispectral"),
    "vector_analyst": ("feature", "polygon", "line", "point", "attribute",
                       "field", "column", "layer", "geometry", "length",
                       "perimeter", "total area", "largest", "shapefile",
                       "geojson", "kml", "gpx", "vector"),
    "risk_analyst": ("risk", "hazard", "flood", "concern", "danger", "threat",
                     "warning", "priority", "severity", "attention", "flag",
                     "alert"),
    "model_analyst": ("model", "classifier", "trained", "training", "train",
                      "epoch", "accuracy", "precision", "recall", "f1",
                      "confusion", "confuse", "misclassif", "dataset", "split",
                      "augmentation", "learning rate", "optimizer", "calibration",
                      "overfit", "performance", "metrics"),
}
# tie-break order: specific data agents before broader ones
_PRIORITY = ("change_analyst", "detection_analyst", "raster_analyst",
             "vector_analyst", "risk_analyst", "model_analyst", "scene_analyst")
_PROJECT_REFERENCE = re.compile(
    r"\b(this|these|that|those|our|my|current|selected|recorded|here|uploaded|"
    r"loaded|drawn|satscene|studio|the (?:model|classifier|run|runs|dataset|"
    r"session|result|results|image|imagery|area|scene|tiles?|map|file|layer|"
    r"raster|polygons?|features?|data|region|site|dates?))\b")


def _hits(text: str, terms: tuple[str, ...]) -> list[str]:
    found = []
    for term in terms:
        # whole words or phrases, plural forms included ("recorded runs")
        if re.search(r"(?<![a-z])" + re.escape(term) + r"(?:s|es)?(?![a-z])", text):
            found.append(term)
    return found


@dataclass(frozen=True)
class RouteDecision:
    """Which agent answers a message, and why."""

    agent: AgentSpec
    reason: str
    auto: bool = True

    def public(self) -> dict[str, Any]:
        return {"id": self.agent.id, "name": self.agent.name,
                "reason": self.reason, "auto": self.auto}


def _active_agents(context: dict[str, Any] | None) -> set[str]:
    """Agents whose data is loaded, so their generic vocabulary counts."""
    context = context or {}
    active = set()
    if context.get("geodata") == "raster":
        active.add("raster_analyst")
    if context.get("geodata") == "vector":
        active.add("vector_analyst")
    if context.get("change"):
        active.add("change_analyst")
    if context.get("objects"):
        active.add("detection_analyst")
    if context.get("area"):
        active.update({"scene_analyst", "risk_analyst"})
    return active


def route_question(text: str, has_image: bool = False,
                   override: str | None = None,
                   context: dict[str, Any] | None = None) -> RouteDecision:
    """Pick the agent for one message.

    An explicit, known ``override`` wins (except ``vision`` without an image,
    which falls back to routing). Otherwise: an attached image goes to the
    vision analyst; report requests go to the report writer; then every
    analyst is scored (strong phrases x2, generic words x1 when the question
    references the user's data or that agent's data is active — ``context``
    carries ``geodata`` ("raster"/"vector"), ``change``, ``objects`` and
    ``area`` flags); anything unscored goes to the general assistant.
    """
    if override and override != AUTO and override in AGENTS:
        if override != "vision" or has_image:
            return RouteDecision(AGENTS[override], "selected in the chat", auto=False)

    lowered = " ".join(str(text or "").lower().split())
    if has_image:
        return RouteDecision(AGENTS["vision"], "an image is attached")
    report = _hits(lowered, _REPORT_CUES)
    if report:
        return RouteDecision(AGENTS["reporter"], f"asked for a {report[0]}")

    referenced = bool(_PROJECT_REFERENCE.search(lowered))
    active = _active_agents(context)
    scores: dict[str, tuple[int, list[str]]] = {}
    for agent_id in _PRIORITY:
        strong = _hits(lowered, _STRONG[agent_id])
        if agent_id == "model_analyst" and referenced:
            # error-analysis words are decisive once the question points at SatScene
            strong += _hits(lowered, ("confuse", "confusion", "misclassif"))
        weak = _hits(lowered, _WEAK[agent_id]) if (referenced or agent_id in active) else []
        if agent_id == "vector_analyst" and context and context.get("fields"):
            # the loaded layer's own attribute names are decisive
            strong += _hits(lowered, tuple(str(f).lower() for f in context["fields"]
                                           if len(str(f)) >= 3))
        score = 2 * len(strong) + len(weak)
        if agent_id in active and score:
            score += 1  # loaded data breaks ties in its favour
        scores[agent_id] = (score, strong + weak)
    best = max(_PRIORITY, key=lambda agent_id: (scores[agent_id][0],
                                                -_PRIORITY.index(agent_id)))
    score, terms = scores[best]
    if score == 0:
        if referenced and context and context.get("geodata") in ("raster", "vector") \
                and _hits(lowered, ("file", "data", "dataset", "layer", "upload")):
            agent_id = f"{context['geodata']}_analyst"
            return RouteDecision(AGENTS[agent_id], f"refers to the loaded {context['geodata']}")
        return RouteDecision(AGENTS["assistant"], "general question")
    return RouteDecision(AGENTS[best], f"mentions {', '.join(dict.fromkeys(terms[:2]))}")

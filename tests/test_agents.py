"""Multi-agent routing: the right role answers each chat message."""
import pytest

from satscene.agentic import AnalysisToolkit, ChatSession
from satscene.agents import AGENTS, agent_directory, route_question


@pytest.mark.parametrize(("question", "agent"), [
    # general questions go straight to the assistant, never to project data
    ("How do I train a model in PyTorch?", "assistant"),
    ("Write a Python function to compute NDVI", "assistant"),
    ("What is a Python class?", "assistant"),
    ("Explain precision vs recall", "assistant"),
    ("What is the capital city of France?", "assistant"),
    ("hello", "assistant"),
    # the active session
    ("Which tiles should I verify?", "scene_analyst"),
    ("What is the main class?", "scene_analyst"),
    ("What area, CRS, and tile grid are in this result?", "scene_analyst"),
    ("What is this area?", "scene_analyst"),
    # specialised data agents
    ("What changed between dates?", "change_analyst"),
    ("Is there vegetation loss in this area?", "change_analyst"),
    ("How many cars are in this area?", "detection_analyst"),
    ("Compute NDVI for this raster", "raster_analyst"),
    ("What is the total area of these polygons?", "vector_analyst"),
    ("Summarise the attribute table of this shapefile", "vector_analyst"),
    ("Check crop and agriculture monitoring flags", "risk_analyst"),
    ("Any flood risk in the selected area?", "risk_analyst"),
    # generic words alone stay with the assistant
    ("How do cars work?", "assistant"),
    ("How many planets are in the solar system?", "assistant"),
    ("What is NDVI?", "assistant"),
    ("What is the risk of overfitting?", "assistant"),
    ("What is a good Python library for reading shapefiles?", "assistant"),
    ("How does YOLO work?", "assistant"),
    ("What changed in Python 3.12?", "assistant"),
    # recorded model artifacts
    ("How was this model trained?", "model_analyst"),
    ("Compare the three recorded runs", "model_analyst"),
    ("Which classes does the model confuse most?", "model_analyst"),
    ("What is the precision of the selected classifier?", "model_analyst"),
    # full report
    ("Give me a deep analysis of the current session", "reporter"),
])
def test_router_picks_the_agent_for_the_question(question, agent):
    assert route_question(question).agent.id == agent


@pytest.mark.parametrize(("question", "context", "agent"), [
    ("how many vehicles?", {"objects": True}, "detection_analyst"),
    ("count the objects", {}, "assistant"),
    ("count the objects", {"objects": True}, "detection_analyst"),
    ("compute ndvi", {"geodata": "raster"}, "raster_analyst"),
    ("which field has the most values?", {"geodata": "vector"}, "vector_analyst"),
    ("tell me about the uploaded file", {"geodata": "vector"}, "vector_analyst"),
    ("what changed?", {"change": True}, "change_analyst"),
    ("Is there vegetation loss or new construction?", {}, "assistant"),
    ("Is there vegetation loss or new construction?", {"change": True}, "change_analyst"),
    ("What is the average number of floors?", {"geodata": "vector", "fields": ["floors"]},
     "vector_analyst"),
    ("which areas need attention?", {"area": True}, "risk_analyst"),
])
def test_router_uses_the_loaded_data_as_context(question, context, agent):
    assert route_question(question, context=context).agent.id == agent


def test_image_routes_to_vision_and_overrides_are_respected():
    assert route_question("anything", has_image=True).agent.id == "vision"
    pinned = route_question("hello", override="model_analyst")
    assert pinned.agent.id == "model_analyst" and pinned.auto is False
    # vision without an image is meaningless: fall back to routing
    assert route_question("hello", override="vision").agent.id == "assistant"
    assert route_question("hello", override="unknown").agent.id == "assistant"
    assert route_question("hello", override="auto").auto is True


def test_agent_directory_lists_every_agent_once():
    directory = agent_directory()
    assert [entry["id"] for entry in directory] == list(AGENTS)
    assert all(entry["name"] and entry["summary"] for entry in directory)


def _summary():
    return {
        "run": "tinynet_run", "model_name": "tinynet", "crs": "EPSG:4326",
        "tiles": 2, "per_class": {"Forest": 2},
        "tile_rows": [
            {"col": 0, "row": 0, "predicted_class": "Forest", "confidence": 0.55,
             "low_confidence": True},
            {"col": 1, "row": 0, "predicted_class": "Forest", "confidence": 0.9,
             "low_confidence": False},
        ],
    }


def test_general_questions_reach_the_model_without_project_data():
    seen = {}

    def stream_fn(messages, max_tokens=None, images=None):
        seen.update(messages=messages, max_tokens=max_tokens)
        return iter(["def ndvi(nir, red):", " ..."])

    session = ChatSession(lambda _messages: "", AnalysisToolkit(_summary()),
                          stream_fn=stream_fn, is_vlm=True)
    events = list(session.send_stream("Write a Python function to compute NDVI"))

    assert events[0] == {"type": "agent", "agent": {
        "id": "assistant", "name": "General assistant",
        "reason": "general question", "auto": True}}
    assert events[-1]["type"] == "done" and events[-1]["trace"] == []
    assert seen["max_tokens"] == AGENTS["assistant"].max_tokens
    system, question = seen["messages"][0], seen["messages"][-1]
    assert system["content"] == AGENTS["assistant"].instruction
    assert question == {"role": "user",
                        "content": "Write a Python function to compute NDVI"}
    prompt = "\n".join(message["content"] for message in seen["messages"])
    assert "tinynet" not in prompt and "session context" not in prompt


def test_assistant_keeps_conversation_but_not_tool_protocol():
    replies = iter(['{"tool": "class_mix", "args": {}}', '{"answer": "Two Forest tiles."}',
                    "Paris."])
    calls = []

    def chat_fn(messages):
        calls.append(messages)
        return next(replies)

    session = ChatSession(chat_fn, AnalysisToolkit(_summary()))
    session.send("What is the class mix?")
    outcome = session.send("What is the capital of France?")

    assert outcome["answer"] == "Paris."
    assert outcome["agent"]["id"] == "assistant"
    contents = [message["content"] for message in calls[-1]]
    assert "What is the class mix?" in contents and "Two Forest tiles." in contents
    assert not any(str(content).startswith(('{"tool"', "Tool '", "Pre-fetched"))
                   for content in contents)


def test_model_analyst_only_receives_model_tools():
    seen = {}

    def stream_fn(messages, max_tokens=None, images=None):
        seen.update(messages=messages, max_tokens=max_tokens)
        return iter(["ok"])

    session = ChatSession(lambda _messages: "", AnalysisToolkit(_summary()),
                          stream_fn=stream_fn, is_vlm=True)
    events = list(session.send_stream("Compare the three recorded runs"))
    trace = next(event["trace"] for event in events if event["type"] == "trace")
    assert [step["tool"] for step in trace] == ["compare_runs"]
    assert seen["max_tokens"] == AGENTS["model_analyst"].max_tokens
    # the model analyst does not receive the AOI session digest
    assert "Current SatScene session context" not in seen["messages"][-1]["content"]


def test_reporter_prefetches_every_core_tool():
    seen = {}

    def stream_fn(messages, max_tokens=None, images=None):
        seen.update(messages=messages, max_tokens=max_tokens)
        return iter(["## Scene overview"])

    session = ChatSession(lambda _messages: "", AnalysisToolkit(_summary()),
                          stream_fn=stream_fn, is_vlm=True)
    events = list(session.send_stream("Write a full report"))
    trace = next(event["trace"] for event in events if event["type"] == "trace")
    assert [step["tool"] for step in trace] == [
        name for name, _args in AGENTS["reporter"].default_tools]
    assert seen["messages"][0]["content"] == AGENTS["reporter"].instruction
    assert seen["max_tokens"] == AGENTS["reporter"].max_tokens


def _area():
    return {
        "bbox": [37.0, 55.0, 37.01, 55.01],
        "measures": {"area_km2": 0.71, "width_km": 0.64, "height_km": 1.11,
                     "centroid": [37.005, 55.005]},
        "place": {"display_name": "Somewhere, Russia", "name": "Somewhere"},
        "profile": {"group_shares": {"Vegetation": 1.0}, "class_shares": {"Forest": 1.0},
                    "dominant_class": "Forest", "dominant_group": "Vegetation",
                    "diversity_shannon": 0.0, "evenness": 0.0, "classes_present": 1},
        "description": "The selected area is predominantly vegetated land (100%).",
        "objects": {"count": 3, "class_counts": {"small vehicle": 3},
                    "group_counts": {"Vehicles": 3}, "gsd_m": 0.5,
                    "reliable_resolution": True,
                    "detections": [{"class": "small vehicle", "confidence": 0.8,
                                    "center": [37.004, 55.004]}]},
        "flags": [{"id": "forest_cover", "level": "info", "programme": "Forest",
                   "title": "Substantial forest cover", "detail": "100%", "value": 1.0,
                   "tiles": []}],
    }


def test_area_agents_receive_area_tools_and_the_area_preview(tmp_path):
    preview = tmp_path / "area.jpg"
    preview.write_bytes(b"jpeg")
    seen = {}

    def stream_fn(messages, max_tokens=None, images=None):
        seen.update(messages=messages, images=images)
        return iter(["A forest."])

    toolkit = AnalysisToolkit(_summary(), area=_area(), context_image=str(preview))
    session = ChatSession(lambda _m: "", toolkit, stream_fn=stream_fn, is_vlm=True)
    events = list(session.send_stream("What is this area?"))
    assert events[0]["agent"]["id"] == "scene_analyst"
    trace = next(e for e in events if e["type"] == "trace")["trace"]
    assert {"tool": "area_profile", "prefetched": True} in trace
    assert seen["images"] == [str(preview)]
    assert "Somewhere" in seen["messages"][-1]["content"]

    seen.clear()
    events = list(session.send_stream("How many small vehicles were detected?"))
    assert events[0]["agent"]["id"] == "detection_analyst"
    assert seen["images"] is None
    assert '"requested_class_count": 3' in seen["messages"][-1]["content"]


def test_count_questions_about_time_also_fetch_both_dates_counts():
    seen = {}

    def stream_fn(messages, max_tokens=None, images=None):
        seen.update(messages=messages)
        return iter(["112 ships, down from 205."])

    area = {**_area(), "object_changes": [
        {"class": "ship", "before": 205, "after": 112, "change": -93, "change_pct": -45.4}]}
    session = ChatSession(lambda _m: "", AnalysisToolkit(_summary(), area=area),
                          stream_fn=stream_fn, is_vlm=True)
    events = list(session.send_stream(
        "How many ships are there now, and how did that change since the earlier date?"))
    assert events[0]["agent"]["id"] == "detection_analyst"
    tools = [step["tool"] for step in next(e for e in events if e["type"] == "trace")["trace"]]
    assert tools[:1] == ["object_counts"] and "object_changes" in tools
    assert "205" in seen["messages"][-1]["content"]

    # a single-date count question keeps its focused lookup
    events = list(session.send_stream("How many ships were detected?"))
    tools = [step["tool"] for step in next(e for e in events if e["type"] == "trace")["trace"]]
    assert tools == ["object_counts"]


def _regions_area():
    region = {"id": 1, "type": "brightening", "label": "New bright surface",
              "meaning": "construction, bare soil, concrete, sand or a lighter roof",
              "color": "#f5a623", "area_m2": 5400.0, "lon": 37.004, "lat": 55.006,
              "bbox": [37.003, 55.005, 37.005, 55.007], "polygon": [],
              "before_class": "Forest", "before_confidence": 0.91,
              "after_class": "Residential", "after_confidence": 0.84,
              "class_changed": True, "class_change_confident": True,
              "objects": [{"class": "small vehicle", "before": 0, "after": 6, "change": 6}]}
    pixel = {"changed_share": 0.08, "changed_km2": 0.057, "identical_imagery": False,
             "types": {"brightening (construction / bare soil)": 0.06},
             "regions": [region], "region_stats": {"regions_found": 1, "min_area_m2": 120}}
    return {**_area(), "pixel_change": pixel,
            "dates": {"before": {"release_date": "2018-01-01"},
                      "after": {"release_date": "2024-06-01"}}}


def test_change_agent_lists_numbered_regions_and_looks_at_both_dates(tmp_path):
    composite = tmp_path / "change_composite.jpg"
    composite.write_bytes(b"jpeg")
    seen = {}

    def stream_fn(messages, max_tokens=None, images=None):
        seen.update(messages=messages, images=images)
        return iter(["#1 is new construction."])

    toolkit = AnalysisToolkit(_summary(), area=_regions_area(),
                              context_image=str(tmp_path / "area.jpg"),
                              change_image=str(composite))
    session = ChatSession(lambda _m: "", toolkit, stream_fn=stream_fn, is_vlm=True)
    events = list(session.send_stream("What changed between the two dates?"))
    assert events[0]["agent"]["id"] == "change_analyst"
    tools = [step["tool"] for step in next(e for e in events if e["type"] == "trace")["trace"]]
    assert "pixel_change" in tools and "change_regions" in tools
    assert "before_after_composite" in tools
    assert seen["images"] == [str(composite)]
    prompt = seen["messages"][-1]["content"]
    assert "Forest (91%) → Residential (84%)" in prompt
    assert "small vehicle: 0 → 6" in prompt
    assert "left = before, right = after" in prompt
    assert "agree or disagree" in prompt

    # the text model path gets the same regions through the tool
    listed = toolkit.call("change_regions", {"type": "darkening"})
    assert listed["regions_listed"] == 0
    assert toolkit.call("change_regions", {})["regions_largest_first"][0]["id"] == 1


def test_attached_images_always_get_the_scene_classifier(tmp_path):
    image = tmp_path / "tile.jpg"
    image.write_bytes(b"jpeg")
    calls = []
    seen = {}

    def classifier(path):
        calls.append(path)
        return {"predicted_class": "Harbor", "confidence_score": 0.88}

    def stream_fn(messages, max_tokens=None, images=None):
        seen.update(messages=messages, images=images)
        return iter(["A harbour."])

    toolkit = AnalysisToolkit(_summary(), image_classifier_fn=classifier)
    session = ChatSession(lambda _m: "", toolkit, stream_fn=stream_fn, is_vlm=True)
    events = list(session.send_stream("Describe this image.", images=[str(image)]))
    assert events[0]["agent"]["id"] == "vision"
    assert calls == [str(image)]
    assert "Harbor" in seen["messages"][-1]["content"]


def test_data_tools_explain_what_is_missing():
    toolkit = AnalysisToolkit(_summary())
    assert "unavailable" in toolkit.call("area_profile", {})
    assert "unavailable" in toolkit.call("pixel_change", {})
    assert "unavailable" in toolkit.call("dataset_info", {})
    assert toolkit.routing_context()["geodata"] is None


def test_vector_agent_profiles_the_field_named_in_the_question(tmp_path):
    import json

    from satscene.geodata import inspect_files

    path = tmp_path / "parcels.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"landuse": "park"},
         "geometry": {"type": "Point", "coordinates": [37.0, 55.0]}},
        {"type": "Feature", "properties": {"landuse": "farm"},
         "geometry": {"type": "Point", "coordinates": [37.1, 55.1]}}]}))
    seen = {}

    def stream_fn(messages, max_tokens=None, images=None):
        seen.update(messages=messages)
        return iter(["ok"])

    toolkit = AnalysisToolkit(_summary(), geodata=inspect_files([path]))
    session = ChatSession(lambda _m: "", toolkit, stream_fn=stream_fn, is_vlm=True)
    events = list(session.send_stream("What are the most common landuse values?"))
    assert events[0]["agent"]["id"] == "vector_analyst"
    assert '"field": "landuse"' in seen["messages"][-1]["content"]

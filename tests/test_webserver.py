"""Tests for the Studio web server (no MLX model is loaded).

Model access goes through small fakes patched into ``webserver``: a fake
predictor for classification/evaluation, a fake runner for the agent. The
real request parsing, session bookkeeping, context tracking, image handling
and Server-Sent Events formatting are exercised.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.datastructures import Headers, UploadFile

from satscene import webserver


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Keep server state, generated files, and sessions isolated per test."""
    monkeypatch.delenv("SATSCENE_STUDIO_REMOTE_AUTH", raising=False)
    monkeypatch.delenv("SATSCENE_STUDIO_USERNAME", raising=False)
    monkeypatch.delenv("SATSCENE_STUDIO_PASSWORD", raising=False)
    saved = dict(webserver._cache)
    webserver._cache.pop("studio_projects", None)
    work_dir = tmp_path / "studio"
    work_dir.mkdir()
    monkeypatch.setattr(webserver, "WORK_DIR", work_dir)
    monkeypatch.setattr(webserver, "DB_PATH", tmp_path / "geo.duckdb")
    projects_dir = tmp_path / "studio_projects"
    monkeypatch.setattr(webserver, "PROJECTS_DIR", projects_dir)
    monkeypatch.setattr(webserver, "PROJECTS_DB_PATH", projects_dir / "projects.sqlite3")
    yield
    webserver._cache.clear()
    webserver._cache.update(saved)


@pytest.fixture()
def client():
    return TestClient(
        webserver.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    )


def test_webserver_rejects_non_local_host(client):
    response = client.get("/", headers={"host": "studio.example"})
    assert response.status_code == 400


def test_remote_studio_requires_basic_auth(monkeypatch):
    monkeypatch.setenv("SATSCENE_STUDIO_USERNAME", "studio-user")
    monkeypatch.setenv("SATSCENE_STUDIO_PASSWORD", "long-test-password")
    remote_client = TestClient(
        webserver.app,
        base_url="http://127.0.0.1",
        client=("203.0.113.10", 50000),
    )

    unauthorized = remote_client.get("/api/agent/status")
    wrong_password = remote_client.get(
        "/api/agent/status",
        auth=("studio-user", "wrong-password"),
    )
    authorized = remote_client.get(
        "/api/agent/status",
        auth=("studio-user", "long-test-password"),
    )

    assert unauthorized.status_code == 401
    assert unauthorized.headers["www-authenticate"].startswith("Basic")
    assert wrong_password.status_code == 401
    assert authorized.status_code == 200


def test_remote_studio_fails_closed_without_auth_configuration(monkeypatch):
    monkeypatch.delenv("SATSCENE_STUDIO_USERNAME", raising=False)
    monkeypatch.delenv("SATSCENE_STUDIO_PASSWORD", raising=False)
    remote_client = TestClient(
        webserver.app,
        base_url="http://127.0.0.1",
        client=("203.0.113.10", 50000),
    )

    response = remote_client.get("/api/agent/status")

    assert response.status_code == 503
    assert "SATSCENE_STUDIO_USERNAME" in response.json()["detail"]


def test_network_mode_authenticates_loopback_proxy_requests(monkeypatch, client):
    monkeypatch.setenv("SATSCENE_STUDIO_REMOTE_AUTH", "1")
    monkeypatch.setenv("SATSCENE_STUDIO_USERNAME", "studio-user")
    monkeypatch.setenv("SATSCENE_STUDIO_PASSWORD", "long-test-password")

    unauthorized = client.get("/api/agent/status")
    authorized = client.get(
        "/api/agent/status",
        auth=("studio-user", "long-test-password"),
    )

    assert unauthorized.status_code == 401
    assert authorized.status_code == 200


def test_studio_entrypoint_binds_loopback(monkeypatch):
    import uvicorn

    monkeypatch.delenv("SATSCENE_STUDIO_HOST", raising=False)
    calls = {}
    monkeypatch.setattr(
        uvicorn, "run", lambda app, **kwargs: calls.update(app=app, **kwargs))

    webserver.main()

    assert calls["app"] is webserver.app
    assert calls["host"] == "127.0.0.1"
    assert calls["port"] == 8000


def test_network_entrypoint_generates_credentials(monkeypatch, capsys):
    import uvicorn

    monkeypatch.setenv("SATSCENE_STUDIO_HOST", "0.0.0.0")
    monkeypatch.setenv("SATSCENE_STUDIO_REMOTE_AUTH", "1")
    monkeypatch.delenv("SATSCENE_STUDIO_USERNAME", raising=False)
    monkeypatch.delenv("SATSCENE_STUDIO_PASSWORD", raising=False)
    calls = {}
    monkeypatch.setattr(
        uvicorn, "run", lambda app, **kwargs: calls.update(app=app, **kwargs))

    webserver.main()

    password = os.environ["SATSCENE_STUDIO_PASSWORD"]
    assert calls["host"] == "0.0.0.0"
    assert calls["port"] == 8000
    assert len(password) >= 40
    assert password in capsys.readouterr().out


def test_network_entrypoint_rejects_partial_credentials(monkeypatch):
    import uvicorn

    monkeypatch.setenv("SATSCENE_STUDIO_HOST", "0.0.0.0")
    monkeypatch.setenv("SATSCENE_STUDIO_USERNAME", "studio-user")
    monkeypatch.delenv("SATSCENE_STUDIO_PASSWORD", raising=False)
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **_kwargs: None)

    with pytest.raises(RuntimeError, match="Set both SATSCENE_STUDIO_USERNAME"):
        webserver.main()


def test_place_search_endpoint_returns_selectable_results(monkeypatch, client):
    results = [{
        "place_id": 7, "display_name": "Paris, France",
        "latitude": 48.8566, "longitude": 2.3522, "type": "city",
    }]
    monkeypatch.setattr("satscene.geo.geocode_place", lambda _query: results)

    response = client.post(
        "/api/geocode_place", json={"query": "Analyze Paris, France"})

    assert response.status_code == 200
    assert response.json()["results"] == results
    assert "OpenStreetMap" in response.json()["attribution"]


def test_demo_aoi_runs_geospatial_pipeline_and_downloads_outputs(
        monkeypatch, client, tmp_path):
    import rasterio
    import torch
    from satscene.geodb import GeoDatabase

    class DemoPredictor:
        record = {"model_name": "demo-fake"}
        class_names = ["City", "Forest"]
        low_confidence = 0.5

        def probabilities_from_tensor(self, batch):
            probabilities = torch.tensor([0.8, 0.2]).repeat(len(batch), 1)
            return probabilities, probabilities

    work_dir = tmp_path / "runs" / "studio"
    database = GeoDatabase(tmp_path / "geo.duckdb")
    monkeypatch.setattr(webserver, "ROOT", tmp_path)
    monkeypatch.setattr(webserver, "WORK_DIR", work_dir)
    monkeypatch.setattr(webserver, "_resolve_run", lambda _run: "demo-run")
    monkeypatch.setattr(webserver, "_predictor", lambda _run: DemoPredictor())
    monkeypatch.setattr(webserver, "_db", lambda: database)

    try:
        response = client.post(
            "/api/analyze_aoi",
            data={"demo": "true", "tile_size": "224", "stride": "224"},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["summary"]["tiles"] == 4
        assert payload["summary"]["crs"] == "EPSG:4326"
        assert payload["provenance"]["synthetic"] is True
        assert payload["briefing"]["tile_count"] == 4
        assert payload["briefing"]["dominant_class"] == {
            "name": "City", "tiles": 4, "share": 1.0,
        }
        assert set(payload["downloads"]) == {
            "source_geotiff", "classes", "confidence", "tiles_csv",
            "briefing_html",
        }
        source = client.get(payload["downloads"]["source_geotiff"])
        assert source.status_code == 200
        with rasterio.MemoryFile(source.content) as memory_file:
            with memory_file.open() as raster:
                assert raster.count == 3
                assert str(raster.crs) == "EPSG:4326"
        for key in ("classes", "confidence", "tiles_csv"):
            assert client.get(payload["downloads"][key]).status_code == 200
        briefing = client.get(payload["downloads"]["briefing_html"])
        assert briefing.status_code == 200
        assert "Class shares are based on tile predictions" in briefing.text
        assert "not pixel-level segmentation" in briefing.text
    finally:
        database.close()


def test_aoi_upload_rejects_raster_without_crs(monkeypatch, client):
    class Predictor:
        record = {"model_name": "fake-model"}
        class_names = ["City"]

    monkeypatch.setattr(webserver, "_resolve_run", lambda _run: "fake-run")
    monkeypatch.setattr(webserver, "_predictor", lambda _run: Predictor())
    response = client.post(
        "/api/analyze_aoi",
        data={"tile_size": "4", "stride": "4"},
        files={"raster": ("unreferenced.tif", geotiff_bytes(crs=None), "image/tiff")},
    )
    assert response.status_code == 422
    assert "no CRS" in response.json()["detail"]


def test_place_center_fetches_configured_square_aoi(
        monkeypatch, client, tmp_path):
    import torch
    from satscene.geo import create_demo_aoi_raster
    from satscene.geodb import GeoDatabase

    class DemoPredictor:
        record = {"model_name": "demo-fake"}
        class_names = ["City", "Forest"]
        low_confidence = 0.5

        def probabilities_from_tensor(self, batch):
            probabilities = torch.tensor([0.8, 0.2]).repeat(len(batch), 1)
            return probabilities, probabilities

    fetched = {}

    def fake_fetch(west, south, east, north, output_path, max_tiles):
        fetched.update(bounds=(west, south, east, north), max_tiles=max_tiles)
        path = create_demo_aoi_raster(output_path)
        return {
            "path": str(path), "bounds": [west, south, east, north],
            "source": "fake imagery", "attribution": "test attribution",
            "tiles_fetched": 1, "tiles_failed": 0,
        }

    database = GeoDatabase(tmp_path / "geo.duckdb")
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path / "runs" / "studio")
    monkeypatch.setattr(webserver, "_resolve_run", lambda _run: "demo-run")
    monkeypatch.setattr(webserver, "_predictor", lambda _run: DemoPredictor())
    monkeypatch.setattr(webserver, "_db", lambda: database)
    monkeypatch.setattr("satscene.geo.fetch_aoi_raster", fake_fetch)

    try:
        response = client.post(
            "/api/analyze_aoi",
            data={
                "fetch": "true", "location": "Paris, France",
                "place_lat": "48.8566", "place_lon": "2.3522",
                "area_km": "2", "tile_size": "224", "stride": "224",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        west, south, east, north = fetched["bounds"]
        assert fetched["max_tiles"] == 24
        assert (west + east) / 2 == pytest.approx(2.3522)
        assert (south + north) / 2 == pytest.approx(48.8566)
        assert payload["summary"]["location"] == "Paris, France"
        assert payload["provenance"]["bounds"] == [west, south, east, north]
        assert payload["summary"]["tiles"] == 4
    finally:
        database.close()


class FakePredictor:
    record = {"name": "fake_run", "model_name": "fake-model"}
    temperature = 1.1
    class_names = ["Forest", "Desert"]

    def __init__(self):
        self.batches: list[list[str]] = []

    def predict_batch(self, paths):
        self.batches.append(list(paths))
        return [
            {"image": path, "predicted_class": "Forest", "confidence": 0.6,
             "raw_confidence": 0.7, "low_confidence": False,
             "top_k": [["Forest", 0.6], ["Desert", 0.4]],
             "run": "fake_run", "model_name": "fake-model"}
            for path in paths
        ]


class FakeRunner:
    """Stands in for the local multimodal model."""

    model_type = "vlm"

    def __init__(self, chunks=("Ready", ".")):
        self.chunks = list(chunks)
        self.seen: list[dict] = []

    def stream_chat(self, messages, images=None, max_tokens=None, cancel=None):
        self.seen.append({"messages": messages, "images": images,
                          "max_tokens": max_tokens})
        return iter(self.chunks)

    def chat(self, messages, images=None, max_tokens=None):
        return "".join(self.chunks)


def sse_events(text: str) -> list[dict]:
    return [json.loads(line[len("data: "):])
            for line in text.splitlines() if line.startswith("data: ")]


def upload(name: str = "tile.jpg", content: bytes = b"image-bytes") -> UploadFile:
    return UploadFile(file=io.BytesIO(content), size=len(content), filename=name,
                      headers=Headers({"content-type": "image/jpeg"}))


def encoded_image(image_format: str = "JPEG") -> bytes:
    from PIL import Image

    output = io.BytesIO()
    Image.new("RGB", (4, 4), (12, 34, 56)).save(output, format=image_format)
    return output.getvalue()


def geotiff_bytes(origin_x: float = 0.0, value: int = 0,
                  crs: str | None = "EPSG:4326") -> bytes:
    import numpy as np
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    with MemoryFile() as memory_file:
        with memory_file.open(
                driver="GTiff", width=4, height=4, count=3, dtype="uint8",
                crs=crs, transform=from_origin(origin_x, 4, 1, 1)) as dataset:
            dataset.write(np.full((3, 4, 4), value, dtype=np.uint8))
        return memory_file.read()


def comparison_files(after_origin_x: float = 0.0):
    return {
        "before": ("before.tif", geotiff_bytes(), "image/tiff"),
        "after": ("after.tif", geotiff_bytes(after_origin_x), "image/tiff"),
    }


# -------------------------------------------------------------- agent chat
def test_chat_stream_reports_unavailable_agent_in_stream(
        monkeypatch, client):
    def unavailable():
        raise HTTPException(503, "Local Qwen agent unavailable")

    monkeypatch.setattr(webserver, "_local_runner_or_503", unavailable)
    response = client.post("/api/chat/stream",
                           data={"message": "Hello", "history": "[]"})
    assert response.status_code == 200
    events = sse_events(response.text)
    assert events[0] == {"type": "status", "phase": "starting"}
    assert events[-1] == {
        "type": "error",
        "error": "Local Qwen agent unavailable",
    }


def test_chat_stream_emits_tokens_and_done_event(monkeypatch, client):
    runner = FakeRunner()
    monkeypatch.setattr(webserver, "_local_runner", lambda: runner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    webserver._cache["active_session"] = {
        "run": "fake_run", "model_name": "fake-model", "raster": "uploaded images",
        "tiles": 0, "per_class": {}, "tile_rows": []}

    response = client.post("/api/chat/stream",
                           data={"message": "Reply briefly", "history": "[]"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert response.headers["x-accel-buffering"] == "no"
    events = sse_events(response.text)
    # a general request is answered by the general assistant, with no lookups
    assert [event["type"] for event in events] == [
        "status", "agent", "trace", "status", "token", "token", "done"]
    assert events[0] == {"type": "status", "phase": "starting"}
    assert events[1]["agent"]["id"] == "assistant"
    assert events[-1]["agent"]["id"] == "assistant"
    assert "".join(event["text"] for event in events
                   if event["type"] == "token") == "Ready."
    assert events[-1]["answer"] == "Ready."
    assert "elapsed_s" in events[-1]


def test_chat_stream_passes_referenced_image_to_the_model(monkeypatch, client,
                                                          tmp_path):
    runner = FakeRunner()
    monkeypatch.setattr(webserver, "_local_runner", lambda: runner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    webserver._cache["active_session"] = {
        "run": "fake_run", "tiles": 0, "per_class": {}, "tile_rows": []}
    (tmp_path / "uploads").mkdir()
    (tmp_path / "uploads" / "kept.jpg").write_bytes(b"\xff\xd8jpeg")
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)

    response = client.post("/api/chat/stream",
                           data={"message": "What is in this image?",
                                 "history": "[]", "image_ref": "upload:kept.jpg"})

    events = sse_events(response.text)
    assert events[-1]["type"] == "done"
    # one generation carries the image and the question together
    assert runner.seen[0]["images"] == [str(tmp_path / "uploads" / "kept.jpg")]
    trace = next(event["trace"] for event in events
                 if event["type"] == "trace")
    assert {"tool": "visual_inspection", "prefetched": True} in trace


def test_chat_stream_reuses_uploaded_image_for_followup(monkeypatch, client, tmp_path):
    runner = FakeRunner()
    monkeypatch.setattr(webserver, "_local_runner", lambda: runner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    webserver._cache["active_session"] = {
        "run": "fake_run", "tiles": 0, "per_class": {}, "tile_rows": []}

    first = client.post(
        "/api/chat/stream", data={"message": "Describe this", "history": "[]"},
        files={"image": ("tile.jpg", b"image-bytes", "image/jpeg")},
    )
    events = sse_events(first.text)
    image_ref = next(event["image_ref"] for event in events if event["type"] == "image")
    assert image_ref.startswith("upload:")
    original_path = runner.seen[-1]["images"][0]

    second = client.post(
        "/api/chat/stream",
        data={"message": "What else?", "history": "[]", "image_ref": image_ref},
    )
    assert sse_events(second.text)[-1]["type"] == "done"
    assert runner.seen[-1]["images"] == [original_path]
    assert len(list((tmp_path / "uploads").iterdir())) == 1


def test_chat_stream_rejects_missing_image_reference(monkeypatch, client, tmp_path):
    monkeypatch.setattr(webserver, "_local_runner", FakeRunner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    response = client.post(
        "/api/chat/stream",
        data={"message": "Describe this", "image_ref": "upload:missing.jpg"},
    )
    events = sse_events(response.text)
    assert events[-1]["type"] == "error"
    assert "not found" in events[-1]["error"]
    assert not any(event["type"] == "image" for event in events)


def test_chat_stream_rejects_images_with_text_only_model(monkeypatch, client):
    runner = FakeRunner()
    runner.model_type = "llm"
    monkeypatch.setattr(webserver, "_local_runner", lambda: runner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    response = client.post(
        "/api/chat/stream", data={"message": "Describe this"},
        files={"image": ("tile.jpg", b"image-bytes", "image/jpeg")},
    )
    events = sse_events(response.text)
    assert events[-1]["type"] == "error"
    assert "multimodal" in events[-1]["error"]
    assert not runner.seen


def test_chat_stream_uses_the_active_analysis_for_verify_questions(
        monkeypatch, client):
    runner = FakeRunner()
    monkeypatch.setattr(webserver, "_local_runner", lambda: runner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    webserver._cache["active_session"] = {
        "run": "fake_run", "tiles": 2, "per_class": {"Forest": 2},
        "tile_rows": [
            {"col": index, "row": 0, "image": f"tile{index}.jpg",
             "predicted_class": "Forest", "confidence": 0.4 + index / 10,
             "low_confidence": index == 0}
            for index in range(2)
        ]}

    response = client.post("/api/chat/stream",
                           data={"message": "Which tiles should I verify?",
                                 "history": "[]"})

    events = sse_events(response.text)
    trace = next(event["trace"] for event in events
                 if event["type"] == "trace")
    assert [tool["tool"] for tool in trace] == ["verify_candidates"]
    question = runner.seen[0]["messages"][-1]["content"]
    assert "tile0.jpg" in question and "Analyst question" in question


def test_chat_stream_rejects_malformed_history(monkeypatch, client):
    monkeypatch.setattr(webserver, "_local_runner", FakeRunner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    response = client.post("/api/chat/stream",
                           data={"message": "Hello", "history": "not json"})
    assert response.status_code == 400


def test_chat_history_keeps_only_user_and_assistant_text():
    turns = webserver._chat_history(json.dumps([
        {"role": "user", "content": "first"},
        {"role": "system", "content": "ignored"},
        {"role": "assistant", "content": "second"},
        {"role": "tool", "content": "ignored"},
        "junk",
    ]))
    assert turns == [{"role": "user", "content": "first"},
                     {"role": "assistant", "content": "second"}]


def test_blocking_chat_answers_in_one_response(monkeypatch, client):
    monkeypatch.setattr(webserver, "_local_runner", FakeRunner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    webserver._cache["active_session"] = {
        "run": "fake_run", "tiles": 0, "per_class": {}, "tile_rows": []}
    response = client.post("/api/chat", data={"message": "Hello", "history": "[]"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Ready."
    assert response.json()["multimodal"] is True
    assert response.json()["agent"]["id"] == "assistant"


def test_agents_endpoint_lists_the_agent_roles(client):
    response = client.get("/api/agents")
    assert response.status_code == 200
    ids = [agent["id"] for agent in response.json()["agents"]]
    assert ids == ["assistant", "scene_analyst", "change_analyst", "detection_analyst",
                   "raster_analyst", "vector_analyst", "risk_analyst", "model_analyst",
                   "vision", "reporter"]


def test_chat_stream_honours_a_pinned_agent(monkeypatch, client):
    runner = FakeRunner()
    monkeypatch.setattr(webserver, "_local_runner", lambda: runner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    webserver._cache["active_session"] = {
        "run": "fake_run", "tiles": 0, "per_class": {}, "tile_rows": []}
    response = client.post("/api/chat/stream", data={
        "message": "Hello", "history": "[]", "agent": "model_analyst"})
    events = sse_events(response.text)
    agent = next(event["agent"] for event in events if event["type"] == "agent")
    assert agent == {"id": "model_analyst", "name": "Model & data analyst",
                     "reason": "selected in the chat", "auto": False}
    assert events[-1]["type"] == "done"


def test_local_runner_error_explains_docker_mlx_limitation(monkeypatch):
    def unavailable():
        raise RuntimeError("No model weights")

    monkeypatch.setattr(webserver, "_local_runner", unavailable)
    monkeypatch.setattr(webserver.platform, "system", lambda: "Linux")
    monkeypatch.setattr(webserver.platform, "machine", lambda: "aarch64")

    with pytest.raises(HTTPException) as exc_info:
        webserver._local_runner_or_503()
    assert exc_info.value.status_code == 503
    assert "native macOS on Apple Silicon" in exc_info.value.detail


def test_upload_names_are_safe_and_same_names_do_not_overwrite(
        monkeypatch, tmp_path):
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    first = webserver._save_upload(upload("../same.tif", b"before"))
    second = webserver._save_upload(upload("../same.tif", b"after"))

    assert first.parent == second.parent == tmp_path / "uploads"
    assert first != second
    assert first.read_bytes() == b"before"
    assert second.read_bytes() == b"after"


def test_detect_api_returns_real_region_counts_and_image_reference(
        monkeypatch, client, tmp_path):
    class FakeDetector:
        def detect(self, path, confidence):
            assert Path(path).is_file()
            assert confidence == 0.35
            return {
                "count": 3,
                "class_counts": {"Airport": 2, "River": 1},
                "detections": [],
                "model": "scene.pt",
                "segmentation_supported": False,
                "segmentation_available": False,
            }

    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    monkeypatch.setattr(webserver, "_detector", lambda _kind: FakeDetector())

    response = client.post(
        "/api/detect",
        data={"kind": "scene", "confidence": "0.35"},
        files={"image": ("satellite.jpg", b"image-bytes", "image/jpeg")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["count"] == 3
    assert result["class_counts"] == {"Airport": 2, "River": 1}
    assert result["image_url"].startswith("/api/upload_file?name=")
    assert result["segmentation_supported"] is False


def test_detect_api_rejects_out_of_range_confidence(monkeypatch, client):
    monkeypatch.setattr(
        webserver, "_detector",
        lambda _kind: pytest.fail("invalid confidence must fail before model loading"))
    response = client.post(
        "/api/detect",
        data={"kind": "scene", "confidence": "1.5"},
        files={"image": ("satellite.jpg", b"image-bytes", "image/jpeg")},
    )
    assert response.status_code == 422


def test_detect_api_creates_browser_preview_for_geotiff(
        monkeypatch, client, tmp_path):
    class FakeDetector:
        def detect(self, _path, confidence):
            return {
                "count": 0, "class_counts": {}, "detections": [],
                "model": "scene.pt", "segmentation_supported": False,
                "segmentation_available": False,
                "image_size": {"width": 4, "height": 4},
            }

    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    monkeypatch.setattr(webserver, "_detector", lambda _kind: FakeDetector())

    response = client.post(
        "/api/detect",
        data={"kind": "scene", "confidence": "0.25"},
        files={"image": ("satellite.tif", geotiff_bytes(), "image/tiff")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["image_url"].endswith("_preview.png")
    assert result["image_ref"].startswith("upload:")
    preview = client.get(result["image_url"])
    assert preview.status_code == 200
    assert preview.headers["content-type"].startswith("image/png")
    assert preview.content.startswith(b"\x89PNG")


def test_compare_aoi_rejects_misaligned_dates_before_loading_model(
        monkeypatch, client, tmp_path):
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    monkeypatch.setattr(
        webserver, "_predictor",
        lambda _run: pytest.fail("misaligned rasters must be rejected before inference"))

    response = client.post(
        "/api/compare_aoi",
        data={"run": "fake_run"},
        files=comparison_files(after_origin_x=1.0),
    )

    assert response.status_code == 422
    assert "not pixel-aligned" in response.json()["detail"]


def test_compare_aoi_shares_change_results_with_agent(
        monkeypatch, client, tmp_path):
    from satscene.geodb import GeoDatabase

    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    db = GeoDatabase(tmp_path / "geo.duckdb")
    monkeypatch.setattr(webserver, "_db", lambda: db)
    monkeypatch.setattr(webserver, "_resolve_run", lambda _run: "fake_run")
    monkeypatch.setattr(webserver, "_predictor", lambda _run: FakePredictor())

    def classify(path, _predictor, tile_size=224, stride=None, **_kwargs):
        is_before = "before" in Path(path).name
        per_class = {"Forest": 4} if is_before else {"Forest": 2, "Desert": 2}
        tile_rows = []
        for index, (col, row) in enumerate(
                ((0, 0), (tile_size, 0), (0, tile_size), (tile_size, tile_size))):
            predicted_class = (
                "Forest" if is_before or index < 2 else "Desert")
            tile_rows.append({
                "col": col, "row": row, "width": tile_size, "height": tile_size,
                "center_x": 2.0 + index / 1000, "center_y": 2.0,
                "crs": "EPSG:4326", "predicted_class": predicted_class,
                "confidence": 0.72, "low_confidence": False,
            })
        return {
            "tiles": 4, "crs": "EPSG:4326", "raster": str(path),
            "tile_size": tile_size, "stride": stride or tile_size,
            "class_names": ["Forest", "Desert"], "per_class": per_class,
            "tile_rows": tile_rows,
        }

    monkeypatch.setattr("satscene.geo.classify_raster", classify)
    response = client.post(
        "/api/compare_aoi",
        data={"run": "fake_run", "before_label": "2022", "after_label": "2025",
              "tile_size": 2, "stride": 2},
        files={"before": ("before.tif", geotiff_bytes(value=20), "image/tiff"),
               "after": ("after.tif", geotiff_bytes(value=180), "image/tiff")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["comparison"]["before_label"] == "2022"
    assert payload["comparison"]["after_label"] == "2025"
    assert payload["comparison"]["largest_change"]["class"] == "Forest"
    assert payload["comparison"]["largest_change"]["change_pp"] == -50.0
    assert payload["comparison"]["tile_changes"] == 2
    assert payload["comparison"]["tile_transitions"] == [{
        "before_class": "Forest", "after_class": "Desert", "tiles": 2,
    }]
    assert sum(row["class_changed"] for row in payload["tile_rows"]) == 2
    assert payload["session_id"] == 1
    assert webserver._toolkit(FakeRunner()).change["after_label"] == "2025"
    tile = client.post(f"/api/sessions/{payload['session_id']}/tile-image",
                       json={"col": 0, "row": 0})
    assert tile.status_code == 200
    from PIL import Image
    with Image.open(webserver._resolve_image_ref(tile.json()["image_ref"])) as image:
        assert image.getpixel((0, 0)) == (180, 180, 180)
    db.close()


def test_model_diagnostics_returns_saved_run_artifacts(monkeypatch, client, tmp_path):
    run_dir = tmp_path / "runs" / "fixture"
    validation_dir = run_dir / "validation"
    training_dir = run_dir / "training"
    validation_dir.mkdir(parents=True)
    training_dir.mkdir()
    (training_dir / "history.json").write_text(json.dumps({
        "history": [{"epoch": 1, "train_loss": 1.2, "val_loss": 1.0,
                     "val_acc": 75.0, "val_macro_f1": 0.7}],
        "best_epoch": 1,
        "epochs_completed": 1,
    }))
    (validation_dir / "per_class_metrics.csv").write_text(
        "class,precision,recall,f1-score,support\nForest,0.8,0.7,0.75,10\n")
    (validation_dir / "confusion_normalized.csv").write_text(
        "Forest,Desert\n0.7,0.3\n0.1,0.9\n")
    monkeypatch.setattr(webserver, "ROOT", tmp_path)
    monkeypatch.setattr(webserver, "list_models", lambda _path: [{
        "name": "fixture", "model_name": "fixture-model", "img_size": 224,
        "class_names": ["Forest", "Desert"], "config": {"epochs": 1},
        "validation": {"macro_f1": 0.8, "accuracy": 0.85},
    }])

    response = client.get("/api/runs/fixture/diagnostics")

    assert response.status_code == 200
    payload = response.json()
    assert payload["training"]["best_epoch"] == 1
    assert payload["training"]["history"][0]["val_macro_f1"] == 0.7
    assert payload["per_class"][0]["class"] == "Forest"
    assert payload["confusion"]["classes"] == ["Forest", "Desert"]
    assert payload["confusion"]["rows"] == [[0.7, 0.3], [0.1, 0.9]]


@pytest.mark.parametrize(
    ("crs", "center_x", "center_y"),
    [
        ("EPSG:4326", 12.5, 45.25),
        ("EPSG:3857", 1391493.6349159195, 5660965.110251664),
    ],
)
def test_session_geojson_exports_wgs84_tile_centres(
        monkeypatch, client, tmp_path, crs, center_x, center_y):
    from satscene.geodb import GeoDatabase

    db = GeoDatabase(tmp_path / "geo.duckdb")
    session_id = db.save_session({
        "run": "fixture", "model_name": "fixture-model",
        "raster": "fixture.tif", "crs": crs, "tiles": 1,
        "tile_rows": [{
            "col": 0, "row": 0, "predicted_class": "Forest",
            "confidence": 0.91, "low_confidence": False,
            "center_x": center_x, "center_y": center_y,
        }],
    })
    monkeypatch.setattr(webserver, "_db", lambda: db)

    response = client.get(f"/api/sessions/{session_id}/geojson")

    assert response.status_code == 200
    feature = response.json()["features"][0]
    assert feature["geometry"]["coordinates"] == pytest.approx([12.5, 45.25])
    assert feature["properties"]["predicted_class"] == "Forest"
    db.close()


def test_tile_correction_is_persisted_and_class_checked(monkeypatch, client, tmp_path):
    from satscene.geodb import GeoDatabase

    db = GeoDatabase(tmp_path / "geo.duckdb")
    session_id = db.save_session({
        "run": "fixture", "model_name": "fixture-model",
        "raster": "fixture.tif", "crs": "EPSG:4326",
        "class_names": ["Forest", "Desert"], "tiles": 1,
        "tile_rows": [{
            "col": 0, "row": 0, "predicted_class": "Forest",
            "confidence": 0.91, "low_confidence": False,
            "center_x": 12.5, "center_y": 45.25,
        }],
    })
    monkeypatch.setattr(webserver, "_db", lambda: db)

    response = client.post(
        f"/api/sessions/{session_id}/corrections",
        json={"tile_col": 0, "tile_row": 0, "action": "correct",
              "true_class": "Desert", "note": "analyst review"},
    )
    invalid = client.post(
        f"/api/sessions/{session_id}/corrections",
        json={"tile_col": 0, "tile_row": 0, "action": "correct",
              "true_class": "Unknown"},
    )

    assert response.status_code == 200
    assert response.json()["predicted_class"] == "Forest"
    assert db.stats()["corrections"] == 1
    assert invalid.status_code == 422
    db.close()


def test_session_tile_image_extracts_saved_windows_and_reuses_in_chat(
        monkeypatch, client, tmp_path):
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.transform import from_origin
    from satscene.geodb import GeoDatabase

    work = tmp_path / "studio"
    (work / "uploads").mkdir(parents=True)
    raster = work / "uploads" / "after.tif"
    pixels = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5)
    with rasterio.open(raster, "w", driver="GTiff", width=5, height=4,
                       count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(0, 4, 1, 1)) as source:
        source.write(pixels)
    db = GeoDatabase(tmp_path / "geo.duckdb")
    session_id = db.save_session({
        "run": "fake_run", "model_name": "fixture", "raster": str(raster),
        "tiles": 2, "tile_rows": [
            {"col": 0, "row": 0, "width": 3, "height": 3,
             "predicted_class": "Forest", "confidence": 0.9},
            {"col": 3, "row": 3, "width": 2, "height": 1,
             "predicted_class": "Desert", "confidence": 0.8},
        ],
    })
    monkeypatch.setattr(webserver, "WORK_DIR", work)
    monkeypatch.setattr(webserver, "_db", lambda: db)
    runner = FakeRunner()
    monkeypatch.setattr(webserver, "_local_runner", lambda: runner)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    webserver._cache["active_session"] = {
        "run": "another", "raster": "unrelated", "tiles": 0, "tile_rows": []}
    for col, row, expected in ((0, 0, pixels[:, :3, :3]),
                               (3, 3, pixels[:, 3:4, 3:5])):
        response = client.post(f"/api/sessions/{session_id}/tile-image",
                               json={"col": col, "row": row})
        assert response.status_code == 200, response.text
        ref = response.json()["image_ref"]
        assert ref.startswith("upload:")
        with Image.open(webserver._resolve_image_ref(ref)) as image:
            np.testing.assert_array_equal(np.asarray(image), expected.transpose(1, 2, 0))
        first = client.post("/api/chat/stream", data={
            "message": "Inspect this tile", "image_ref": ref, "run": "fake_run",
            "session_id": str(session_id),
        })
        second = client.post("/api/chat/stream", data={
            "message": "Look again", "image_ref": ref, "run": "fake_run",
            "session_id": str(session_id),
        })
        assert sse_events(first.text)[-1]["type"] == "done"
        assert sse_events(second.text)[-1]["type"] == "done"
        assert sse_events(first.text)[-1]["context"]["source"] == str(raster)
        assert runner.seen[-1]["images"] == runner.seen[-2]["images"]
    db.close()


def test_session_tile_image_rejects_bad_sessions_windows_and_paths(
        monkeypatch, client, tmp_path):
    from satscene.geodb import GeoDatabase

    work = tmp_path / "studio"
    (work / "uploads").mkdir(parents=True)
    raster = work / "uploads" / "missing.tif"
    summary = {"run": "fake_run", "model_name": "fixture", "raster": str(raster),
               "tiles": 1, "tile_rows": [{"col": 0, "row": 0, "width": 4,
               "height": 4, "predicted_class": "Forest", "confidence": 0.9}]}
    db = GeoDatabase(tmp_path / "geo.duckdb")
    session_id = db.save_session(summary)
    monkeypatch.setattr(webserver, "WORK_DIR", work)
    monkeypatch.setattr(webserver, "_db", lambda: db)
    def request(session, col=0, row=0):
        return client.post(f"/api/sessions/{session}/tile-image", json={"col": col, "row": row})

    assert request(99999).status_code == 404
    assert request(session_id, 9, 9).status_code == 404
    assert request(session_id).status_code == 404
    outside = tmp_path / "outside.tif"
    outside.write_bytes(geotiff_bytes())
    summary["raster"] = str(outside)
    outside_id = db.save_session(summary)
    assert request(outside_id).status_code == 403
    raster.symlink_to(outside)
    assert request(session_id).status_code == 403
    summary["raster"] = str(work / "uploads" / "invalid.tif")
    (work / "uploads" / "invalid.tif").write_bytes(geotiff_bytes())
    summary["tile_rows"][0]["width"] = 5
    invalid_id = db.save_session(summary)
    assert request(invalid_id).status_code == 422
    db.close()


def test_session_tile_image_clips_high_bit_depth(monkeypatch, client, tmp_path):
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.transform import from_origin
    from satscene.geodb import GeoDatabase

    work = tmp_path / "studio"
    (work / "aoi").mkdir(parents=True)
    raster = work / "aoi" / "source.tif"
    with rasterio.open(raster, "w", driver="GTiff", width=1, height=1,
                       count=3, dtype="uint16", crs="EPSG:4326",
                       transform=from_origin(0, 1, 1, 1)) as source:
        source.write(np.array([[[10]], [[256]], [[1000]]], dtype=np.uint16))
    db = GeoDatabase(tmp_path / "geo.duckdb")
    session_id = db.save_session({"raster": str(raster), "tiles": 1,
        "tile_rows": [{"col": 0, "row": 0, "width": 1, "height": 1,
                       "predicted_class": "Forest", "confidence": 0.9}]})
    monkeypatch.setattr(webserver, "WORK_DIR", work)
    monkeypatch.setattr(webserver, "_db", lambda: db)
    response = client.post(f"/api/sessions/{session_id}/tile-image", json={"col": 0, "row": 0})
    assert response.status_code == 200
    with Image.open(webserver._resolve_image_ref(response.json()["image_ref"])) as image:
        assert image.getpixel((0, 0)) == (10, 255, 255)
    db.close()


# ------------------------------------------------------- live classification
@pytest.fixture()
def fake_predictor(monkeypatch):
    predictor = FakePredictor()
    monkeypatch.setattr(webserver, "_predictor", lambda run_name: predictor)
    monkeypatch.setattr(webserver, "_resolve_run", lambda reference: reference)
    return predictor


def classify(client, names, batch_id=""):
    content = encoded_image()
    return client.post("/api/classify",
                       data={"run": "fake_run", "persist": "false",
                             "batch_id": batch_id},
                       files=[("files", (name, content, "image/jpeg"))
                              for name in names])


def test_classify_accumulates_the_agents_context_per_batch(fake_predictor,
                                                           client):
    first = classify(client, ["a.jpg", "b.jpg"], "batch-1").json()
    classify(client, ["c.jpg"], "batch-1")
    classify(client, ["d.jpg"], "batch-2")

    assert first["session_id"] is None and first["csv_url"] is None
    assert len(first["image_refs"]) == 2
    assert first["image_refs"][0].startswith("upload:")
    # the agent follows the batch it belongs to, not every request
    assert len(webserver._cache["batches"]["batch-1"]) == 3
    active = webserver._cache["active_session"]
    stored = active["tile_rows"][0]["image"]
    assert stored.endswith("d.jpg")  # uniqueness prefix kept on disk
    label = webserver.AnalysisToolkit._row_label(active["tile_rows"][0])
    assert label == "d.jpg"         # display label strips it


def test_classify_without_batch_keeps_only_that_request(fake_predictor, client):
    classify(client, ["a.jpg"])
    classify(client, ["b.jpg"])
    assert webserver._cache["active_session"]["tiles"] == 1


@pytest.mark.parametrize(
    ("filename", "image_format", "content_type"),
    [
        ("tile.jpg", "JPEG", "image/jpeg"),
        ("tile.png", "PNG", "image/png"),
        ("tile.bmp", "BMP", "image/bmp"),
        ("tile.gif", "GIF", "image/gif"),
        ("tile.tiff", "TIFF", "image/tiff"),
    ],
)
def test_classify_normalizes_common_raster_formats(
        fake_predictor, client, monkeypatch, tmp_path,
        filename, image_format, content_type):
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    normalized_paths = []

    def inspect_normalized(predictor, paths):
        from PIL import Image

        for path in paths:
            with Image.open(path) as image:
                assert image.format == "PNG"
                assert image.mode == "RGB"
            normalized_paths.append(Path(path))
        return predictor.predict_batch(paths)

    monkeypatch.setattr(webserver, "_predict_batch", inspect_normalized)
    response = client.post(
        "/api/classify",
        data={"run": "fake_run", "persist": "false"},
        files=[("files", (filename, encoded_image(image_format), content_type))],
    )

    assert response.status_code == 200
    assert response.json()["reports"][0]["image"].endswith(filename)
    assert normalized_paths and all(not path.exists() for path in normalized_paths)


def test_classify_reports_unsupported_upload_as_client_error(
        fake_predictor, client, monkeypatch, tmp_path):
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    response = client.post(
        "/api/classify",
        data={"run": "fake_run", "persist": "false"},
        files=[("files", ("broken.png", b"not an image", "image/png"))],
    )

    assert response.status_code == 422
    assert "supported raster image" in response.json()["detail"]
    assert not fake_predictor.batches


def test_clear_agent_context_forgets_the_analysis(
        fake_predictor, client, monkeypatch, tmp_path):
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    classify(client, ["a.jpg"], "b")
    assert client.delete("/api/agent/context").json() == {"ok": True}
    assert "active_session" not in webserver._cache
    assert "batches" not in webserver._cache


def test_clear_cache_removes_uploads_and_agent_state(client, monkeypatch, tmp_path):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    image = upload_dir / "image.png"
    image.write_bytes(b"image")
    finder_metadata = upload_dir / ".DS_Store"
    finder_metadata.write_bytes(b"metadata")
    nested_dir = upload_dir / "nested"
    nested_dir.mkdir()
    nested_file = nested_dir / "keep.png"
    nested_file.write_bytes(b"nested")
    predictor = object()
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    webserver._cache.update({
        "active_session": {"tiles": 1},
        "batches": {"batch": []},
        "active_change": {},
        "active_area": {},
        "area_preview": "preview.png",
        "change_composite": "change.png",
        "active_geodata": {"kind": "raster"},
        "predictor:keep": predictor,
    })

    response = client.delete("/api/cache")

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["deleted_files"] == 2
    assert payload["deleted_uploads"] == 2
    assert payload["freed_mb"] == 0.0
    assert payload["storage"]["files"] == 1
    assert not image.exists()
    assert finder_metadata.exists()
    assert not nested_file.exists()
    assert "active_session" not in webserver._cache
    assert "batches" not in webserver._cache
    assert "active_change" not in webserver._cache
    assert "active_area" not in webserver._cache
    assert "area_preview" not in webserver._cache
    assert "change_composite" not in webserver._cache
    assert "active_geodata" not in webserver._cache
    assert webserver._cache["predictor:keep"] is predictor


def test_studio_storage_reports_usage_and_retention_policy(
        client, monkeypatch, tmp_path):
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    (tmp_path / "eval_test_123.csv").write_text("a,b\n1,2\n")
    (tmp_path / "uploads").mkdir()
    (tmp_path / "uploads" / "image.png").write_bytes(b"image")

    response = client.get("/api/storage")

    assert response.status_code == 200
    payload = response.json()
    assert payload["files"] == 2
    assert payload["total_bytes"] == 13
    assert payload["retention"] == {
        "aoi_runs": 3, "exports_per_type": 5, "max_age_days": 14,
    }


# ------------------------------------------------------------- evaluation
def test_evaluation_metrics_reports_weakest_classes_first():
    rows = [
        {"predicted_class": "Forest", "confidence": 0.9, "low_confidence": False,
         "true_class": "Forest"},
        {"predicted_class": "Forest", "confidence": 0.5, "low_confidence": True,
         "true_class": "Desert"},
        {"predicted_class": "Desert", "confidence": 0.8, "low_confidence": False,
         "true_class": "Desert"},
    ]
    metrics = webserver._evaluation_metrics(rows)
    assert metrics["n"] == 3 and metrics["correct"] == 2
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert list(metrics["per_class"]) == ["Desert", "Forest"]
    assert metrics["per_class"]["Desert"]["accuracy"] == 0.5
    assert metrics["confusions"] == [
        {"true": "Desert", "predicted_as": "Forest", "count": 1}]
    assert metrics["flagged"] == 1


def test_eval_stream_emits_live_batches_then_metrics(
        fake_predictor, monkeypatch, client, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for name in ("one.jpg", "two.jpg"):
        (images / name).write_bytes(b"jpeg")
    # labels: Forest (correct) then Desert (the fake always predicts Forest)
    monkeypatch.setattr(
        webserver, "_split_paths",
        lambda split, limit: ([images / "one.jpg", images / "two.jpg"], [0, 1]))

    response = client.post("/api/eval_stream",
                           data={"split": "test", "run": "fake_run", "limit": "2"})

    assert response.status_code == 200
    events = sse_events(response.text)
    assert [event["type"] for event in events] == ["start", "batch", "done"]
    assert events[0]["total"] == 2
    assert [item["correct"] for item in events[1]["items"]] == [True, False]
    assert events[1]["items"][1]["true_class"] == "Desert"
    assert events[2]["summary"]["accuracy"] == 0.5
    # the evaluation becomes what the agent answers about, with true labels
    active = webserver._cache["active_session"]
    assert active["tiles"] == 2 and active["tile_rows"][1]["true_class"] == "Desert"


def test_eval_stream_reports_an_unknown_split_as_400(client):
    response = client.post("/api/eval_stream", data={"split": "nope"})
    assert response.status_code == 400


# ------------------------------------------------------------------ images
def test_prepare_image_for_agent_downscales_large_images(tmp_path):
    from PIL import Image

    big = tmp_path / "big.png"
    Image.new("RGB", (2400, 1200), (20, 90, 140)).save(big)
    prepared = webserver._prepare_image_for_agent(big)
    assert prepared != big and prepared.suffix == ".jpg"
    with Image.open(prepared) as image:
        assert max(image.size) == webserver._AGENT_MAX_IMAGE_PX

    small = tmp_path / "small.jpg"
    Image.new("RGB", (640, 640), (20, 90, 140)).save(small)
    assert webserver._prepare_image_for_agent(small) == small


def test_resolve_image_ref_validates_kind_split_and_file(tmp_path, monkeypatch):
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    monkeypatch.setattr(webserver, "_DATASET_ROOT", tmp_path / "data")
    (tmp_path / "uploads").mkdir()
    (tmp_path / "uploads" / "kept.jpg").write_bytes(b"x")
    assert webserver._resolve_image_ref(
        "upload:kept.jpg") == tmp_path / "uploads" / "kept.jpg"

    with pytest.raises(HTTPException) as bad_kind:
        webserver._resolve_image_ref("elsewhere:kept.jpg")
    assert bad_kind.value.status_code == 400
    with pytest.raises(HTTPException) as missing:
        webserver._resolve_image_ref("upload:absent.jpg")
    assert missing.value.status_code == 404
    with pytest.raises(HTTPException) as bad_split:
        webserver._resolve_image_ref("dataset:nope:kept.jpg")
    assert bad_split.value.status_code == 400


def test_artifact_route_stays_inside_the_studio_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(webserver, "WORK_DIR", tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "preview.png").write_bytes(b"png")
    assert webserver.api_artifact(
        "runs/preview.png").path == tmp_path / "runs" / "preview.png"
    with pytest.raises(HTTPException) as outside:
        webserver.api_artifact("../../etc/hosts")
    assert outside.value.status_code == 404


# ------------------------------------------------------------------ status
def test_agent_status_reports_connection_and_context(monkeypatch):
    monkeypatch.setattr(webserver, "_last_session_summary", lambda: None)
    status = webserver.api_agent_status()
    assert status["agent_loaded"] is False and status["context"] is None

    webserver._cache["local_runner"] = FakeRunner()
    webserver._cache["active_session"] = {
        "tiles": 3, "run": "fake_run", "raster": "test split evaluation",
        "tile_rows": [{"predicted_class": "Forest", "true_class": "Forest"}]}
    from pathlib import Path as _Path

    from satscene.agentic import load_local_config

    status = webserver.api_agent_status()
    assert status["agent_loaded"] and status["multimodal"]
    assert status["model_name"] == _Path(
        load_local_config()["model_path"]).name
    assert status["context"] == {"tiles": 3, "run": "fake_run",
                                 "source": "test split evaluation",
                                 "labeled": True,
                                 "crs": None, "location": None,
                                 "tile_size": None, "stride": None,
                                 "change_available": False}
    assert status["busy"] is False


def test_agent_status_reports_a_busy_model():
    import threading
    import time

    release = threading.Event()
    webserver._agent_worker.submit(release.wait)
    assert webserver.api_agent_status()["busy"] is True
    release.set()
    for _ in range(200):
        if not webserver._agent_worker.busy:
            break
        time.sleep(0.01)
    assert webserver.api_agent_status()["busy"] is False


def test_index_page_is_always_revalidated(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"
    assert "chat-layout" in response.text


# ------------------------------------------------------ map areas & geodata
def _demo_predictor():
    import torch

    class DemoPredictor:
        record = {"model_name": "demo-fake"}
        class_names = ["City", "Forest"]
        low_confidence = 0.5

        def probabilities_from_tensor(self, batch):
            probabilities = torch.tensor([0.8, 0.2]).repeat(len(batch), 1)
            return probabilities, probabilities

    return DemoPredictor()


def _fake_area_backend(monkeypatch, tmp_path, darker_after=False):
    """Offline stand-ins for tile fetching, geocoding and the predictor."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    from satscene.geodb import GeoDatabase

    calls = []

    def fake_fetch(west, south, east, north, output_path, zoom=None, max_tiles=36,
                   clip=False, max_side=1100, tile_url=None, attribution=None, timeout=20.0,
                   source="esri_world_imagery"):
        calls.append({"tile_url": tile_url, "zoom": zoom, "clip": clip})
        data = np.full((3, 448, 448), 120, dtype="uint8")
        data[1] = 160
        if darker_after and tile_url is None:
            data[:, 100:250, 100:250] = 240  # new bright surface on the later date
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", driver="GTiff", width=448, height=448, count=3,
                           dtype="uint8", crs="EPSG:4326",
                           transform=from_bounds(west, south, east, north, 448, 448)) as target:
            target.write(data)
        return {"path": str(output_path), "zoom": zoom or 16, "native_gsd_m": 2.0,
                "tiles_fetched": 4, "tiles_failed": 0, "bounds": [west, south, east, north],
                "source": "fake", "attribution": "test"}

    database = GeoDatabase(tmp_path / "geo.duckdb")
    monkeypatch.setattr("satscene.geo.fetch_aoi_raster", fake_fetch)
    monkeypatch.setattr("satscene.areaintel.reverse_geocode",
                        lambda lat, lon, **_: {"display_name": "Testville, Nowhere",
                                               "name": "Testville"})
    monkeypatch.setattr("satscene.areaintel.wayback_release",
                        lambda rid: {"id": int(rid), "date": "2018-01-01", "label": "Wayback 2018-01-01",
                                     "tile_url": "https://example/{z}/{y}/{x}", "metadata_url": None})
    monkeypatch.setattr(webserver, "_resolve_run", lambda _run: "demo-run")
    monkeypatch.setattr(webserver, "_predictor", lambda _run: _demo_predictor())
    monkeypatch.setattr(webserver, "_db", lambda: database)
    return calls, database


AREA = {"west": "37.60", "south": "55.70", "east": "37.61", "north": "55.71"}


def test_area_analyze_describes_and_flags_a_drawn_area(monkeypatch, tmp_path, client):
    calls, database = _fake_area_backend(monkeypatch, tmp_path)
    def reject_unrequested_object_count(*args, **kwargs):
        pytest.fail("object counting should be opt-in for map area analysis")

    monkeypatch.setattr(webserver, "_count_objects", reject_unrequested_object_count)
    try:
        response = client.post("/api/area/analyze",
                               data={**AREA, "tile_size": "224"})
        assert response.status_code == 200, response.text
        payload = response.json()
        area = payload["area"]
        assert calls[0]["clip"] is True and calls[0]["tile_url"] is None
        assert area["place"]["name"] == "Testville"
        assert area["measures"]["area_km2"] == pytest.approx(0.70, rel=0.05)
        assert area["profile"]["dominant_class"] == "City"
        assert "Testville" in area["description"]
        assert any(flag["id"] == "urban_dominant" for flag in area["flags"])
        assert all(len(row["bbox"]) == 4 for row in payload["tile_rows"])
        # the agent now sees the area
        toolkit = webserver._toolkit(type("R", (), {"model_type": "text"})())
        assert toolkit.call("area_profile", {})["location"]["name"] == "Testville"
        assert toolkit.routing_context()["area"] is True
    finally:
        database.close()


def test_area_analyze_rejects_oversized_or_inverted_areas(monkeypatch, tmp_path, client):
    _calls, database = _fake_area_backend(monkeypatch, tmp_path)
    try:
        huge = client.post("/api/area/analyze",
                           data={"west": "30", "south": "50", "east": "40", "north": "60"})
        assert huge.status_code == 422 and "under" in huge.json()["detail"]
        inverted = client.post("/api/area/analyze", data={**AREA, "east": "37.5"})
        assert inverted.status_code == 422
    finally:
        database.close()


def test_area_compare_measures_pixel_change_between_dates(monkeypatch, tmp_path, client):
    calls, database = _fake_area_backend(monkeypatch, tmp_path, darker_after=True)
    def reject_unrequested_object_count(*args, **kwargs):
        pytest.fail("object counting should be opt-in for date comparisons")

    monkeypatch.setattr(webserver, "_count_objects", reject_unrequested_object_count)
    try:
        response = client.post("/api/area/compare", data={
            **AREA, "before_release": "123", "after_release": "latest"})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert [c["tile_url"] is None for c in calls] == [False, True]
        assert calls[0]["zoom"] == calls[1]["zoom"]  # same grid on both dates
        pixel = payload["pixel_change"]
        assert 0.05 < pixel["changed_share"] < 0.2
        assert pixel["types"]["vegetation_loss"] > 0  # green replaced by a bright surface
        assert payload["dates"]["before"]["release_date"] == "2018-01-01"
        assert payload["comparison"]["confirmed_tile_changes"] == 0  # same labels
        assert set(payload["images"]) == {"before", "after", "change", "composite"}
        # the changed block becomes a numbered region with an outline and both
        # dates' classifier labels; local file paths are not sent to the page
        region = pixel["regions"][0]
        assert region["id"] == 1 and len(region["polygon"]) >= 4
        assert region["before_class"] and region["after_class"]
        assert region["thumbnail_url"].startswith("/api/artifact?path=")
        assert region["summary"].startswith("#1 ")
        assert "thumbnail" not in region and "pixel_box" not in region
        toolkit = webserver._toolkit(type("R", (), {"model_type": "text"})())
        assert "total_changed" in toolkit.call("pixel_change", {})
        listed = toolkit.call("change_regions", {})["regions_largest_first"]
        assert listed[0]["id"] == 1 and "→" in listed[0]["classifier_before_to_after"]
        assert toolkit.change_image and toolkit.change_image.endswith("change_composite.jpg")
        same = client.post("/api/area/compare", data={
            **AREA, "before_release": "latest", "after_release": "latest"})
        assert same.status_code == 422
    finally:
        database.close()


def test_geodata_inspect_index_and_classify(monkeypatch, tmp_path, client):
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    geojson = json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "A", "use": "park"},
         "geometry": {"type": "Polygon", "coordinates": [[[37.6, 55.7], [37.61, 55.7],
                                                          [37.61, 55.71], [37.6, 55.7]]]}}]})
    response = client.post("/api/geodata/inspect",
                           files={"files": ("parks.geojson", geojson, "application/geo+json")})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["kind"] == "vector" and payload["summary"]["feature_count"] == 1
    assert payload["geojson"]["features"][0]["properties"]["use"] == "park"
    toolkit = webserver._toolkit(type("R", (), {"model_type": "text"})())
    assert toolkit.routing_context()["geodata"] == "vector"

    path = tmp_path / "ms.tif"
    data = np.zeros((4, 64, 64), dtype="uint16")
    data[0], data[1], data[2], data[3] = 80, 90, 100, 300
    with rasterio.open(path, "w", driver="GTiff", width=64, height=64, count=4, dtype="uint16",
                       crs="EPSG:4326", transform=from_bounds(37.6, 55.7, 37.61, 55.71, 64, 64)) as dst:
        dst.write(data)
        dst.descriptions = ("blue", "green", "red", "nir")
    response = client.post("/api/geodata/inspect",
                           files={"files": ("ms.tif", path.read_bytes(), "image/tiff")})
    assert response.status_code == 200, response.text
    assert response.json()["summary"]["band_roles"] == {"blue": 1, "green": 2, "red": 3, "nir": 4}
    index = client.post("/api/geodata/index", data={"preset": "ndvi"})
    assert index.status_code == 200, index.text
    assert index.json()["mean"] == pytest.approx(0.5)

    monkeypatch.setattr(webserver, "_resolve_run", lambda _run: "demo-run")
    monkeypatch.setattr(webserver, "_predictor", lambda _run: _demo_predictor())
    classified = client.post("/api/geodata/classify",
                             data={"tile_size": "32", "red": "3", "green": "2", "blue": "1"})
    assert classified.status_code == 200, classified.text
    assert classified.json()["tiles"] == 4

    bad = client.post("/api/geodata/inspect", files={"files": ("notes.txt", b"hi", "text/plain")})
    assert bad.status_code == 422


def test_geodata_vector_search_pagination_and_filtered_exports(client):
    import csv

    geojson = json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "North Park", "zone": "green"},
         "geometry": {"type": "Polygon", "coordinates": [[[1, 1], [1.01, 1],
                                                            [1.01, 1.01], [1, 1]]]}},
        {"type": "Feature", "properties": {"name": "Main Road", "zone": "transport"},
         "geometry": {"type": "LineString", "coordinates": [[1, 1], [1.01, 1.01]]}},
        {"type": "Feature", "properties": {
            "name": "South Park", "zone": "green", "note": "=1+1"},
         "geometry": {"type": "Point", "coordinates": [1.02, 1.02]}},
    ]})
    loaded = client.post(
        "/api/geodata/inspect",
        files={"files": ("places.geojson", geojson, "application/geo+json")})
    assert loaded.status_code == 200, loaded.text

    page = client.get("/api/geodata/features", params={
        "search": "park", "offset": 1, "limit": 1})
    assert page.status_code == 200, page.text
    assert page.json()["total"] == 2
    assert page.json()["features"][0]["label"] == "South Park"

    by_type = client.get("/api/geodata/features", params={
        "geometry_type": "LineString"})
    assert by_type.json()["total"] == 1
    assert by_type.json()["features"][0]["label"] == "Main Road"
    assert client.get("/api/geodata/features", params={"limit": 101}).status_code == 422

    geojson_export = client.get("/api/geodata/export", params={"search": "park"})
    assert geojson_export.status_code == 200
    exported_features = geojson_export.json()["features"]
    assert [feature["properties"]["name"] for feature in exported_features] == [
        "North Park", "South Park"]
    assert all("_area_km2" not in feature["properties"] for feature in exported_features)

    csv_export = client.get("/api/geodata/export", params={
        "format": "csv", "geometry_type": "Point"})
    rows = list(csv.DictReader(io.StringIO(csv_export.text)))
    assert len(rows) == 1
    assert rows[0]["label"] == "South Park"
    assert rows[0]["attr:zone"] == "green"
    assert rows[0]["attr:note"] == "'=1+1"


def test_studio_projects_persist_layers_and_map_preferences(client, tmp_path):
    created = client.post("/api/projects", json={
        "name": "Coastal survey", "description": "Review shoreline change"})
    assert created.status_code == 200, created.text
    project = created.json()
    project_id = project["id"]
    assert project["layers"] == []

    updated = client.put(f"/api/projects/{project_id}", json={
        "name": "Coastal survey 2026",
        "description": "Baseline shoreline",
        "map_state": {"center": [55.7, 37.6], "zoom": 12, "basemap": "streets"},
    })
    assert updated.status_code == 200, updated.text
    assert updated.json()["map_state"]["basemap"] == "streets"

    source = json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"name": "Harbor"},
        "geometry": {"type": "Point", "coordinates": [37.6, 55.7]},
    }]})
    too_many_files = client.post(
        f"/api/projects/{project_id}/layers",
        files=[("files", (f"layer-{index}.geojson", source, "application/geo+json"))
               for index in range(13)])
    assert too_many_files.status_code == 413

    layer_response = client.post(
        f"/api/projects/{project_id}/layers",
        files={"files": ("harbor.geojson", source, "application/geo+json")})
    assert layer_response.status_code == 200, layer_response.text
    layer = layer_response.json()
    assert layer["kind"] == "vector" and layer["visible"] is True
    assert layer["summary"]["feature_count"] == 1

    layer_data = client.get(
        f"/api/projects/{project_id}/layers/{layer['id']}/data")
    assert layer_data.status_code == 200, layer_data.text
    assert layer_data.json()["geojson"]["features"][0]["properties"]["name"] == "Harbor"

    layer_update = client.put(
        f"/api/projects/{project_id}/layers/{layer['id']}",
        json={"visible": False, "opacity": 0.4, "position": 0})
    assert layer_update.status_code == 200
    assert layer_update.json()["visible"] is False
    assert layer_update.json()["opacity"] == pytest.approx(0.4)
    assert client.put(
        f"/api/projects/{project_id}/layers/{layer['id']}",
        json={"visible": False, "opacity": 2, "position": 0},
    ).status_code == 422

    persisted = client.get(f"/api/projects/{project_id}").json()
    assert persisted["name"] == "Coastal survey 2026"
    assert persisted["layers"][0]["id"] == layer["id"]
    assert "files" not in persisted["layers"][0]

    projects_dir = webserver.PROJECTS_DIR
    layer_dir = projects_dir / project_id / layer["id"]
    assert (layer_dir / "harbor.geojson").is_file()
    assert client.delete(
        f"/api/projects/{project_id}/layers/{layer['id']}").status_code == 200
    assert not layer_dir.exists()
    assert client.delete(f"/api/projects/{project_id}").status_code == 200
    assert client.get("/api/projects").json()["projects"] == []
    assert not (projects_dir / project_id).exists()


def test_satellite_catalog_search_filters_and_simplifies_stac_items(client, monkeypatch):
    request = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "numberMatched": 2,
                "features": [
                    {
                        "id": "scene-clear",
                        "properties": {
                            "datetime": "2025-01-28T19:04:37Z",
                            "platform": "sentinel-2c",
                            "instruments": ["msi"],
                            "eo:cloud_cover": 3.2,
                            "gsd": 10,
                        },
                        "bbox": [-123, 36, -121, 38],
                        "assets": {
                            "thumbnail": {"href": "https://data.example/preview.jpg"},
                            "visual": {"href": "https://data.example/visual.tif"},
                        },
                    },
                    {
                        "id": "scene-cloudy",
                        "properties": {"datetime": "2025-01-27T19:00:00Z",
                                       "eo:cloud_cover": 70},
                        "bbox": [-123, 36, -121, 38],
                        "assets": {},
                    },
                ],
            }

    def fake_post(url, *, json, timeout):
        request.update(url=url, body=json, timeout=timeout)
        return Response()

    monkeypatch.setattr(webserver.requests, "post", fake_post)
    response = client.post("/api/catalog/search", json={
        "bbox": [-122.5, 37.5, -122.3, 37.8],
        "collection": "sentinel-2-c1-l2a",
        "start_date": "2025-01-01",
        "end_date": "2025-01-31",
        "max_cloud": 30,
        "limit": 10,
    })

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["matched"] == 2 and result["returned"] == 1
    assert result["items"][0]["id"] == "scene-clear"
    assert result["items"][0]["thumbnail_url"] == "https://data.example/preview.jpg"
    assert result["items"][0]["visual_url"] == "https://data.example/visual.tif"
    assert request["url"] == webserver._EARTH_SEARCH_SEARCH_URL
    assert request["timeout"] == (5, 25)
    assert request["body"]["datetime"] == "2025-01-01T00:00:00Z/2025-01-31T23:59:59Z"
    assert request["body"]["query"] == {"eo:cloud_cover": {"lte": 30.0}}


def test_satellite_catalog_rejects_invalid_extent_before_network_call(client, monkeypatch):
    def unexpected_request(*_args, **_kwargs):
        raise AssertionError("Invalid catalog search must not call Earth Search.")

    monkeypatch.setattr(webserver.requests, "post", unexpected_request)
    response = client.post("/api/catalog/search", json={
        "bbox": [-122.5, 37.5, -122.5, 37.8],
        "collection": "sentinel-2-c1-l2a",
        "start_date": "2025-01-01",
        "end_date": "2025-01-31",
    })
    assert response.status_code == 422


def test_satellite_catalog_reports_upstream_timeout(client, monkeypatch):
    def timeout_request(*_args, **_kwargs):
        raise webserver.requests.Timeout("catalog timed out")

    monkeypatch.setattr(webserver.requests, "post", timeout_request)
    response = client.post("/api/catalog/search", json={
        "bbox": [-122.5, 37.5, -122.3, 37.8],
        "collection": "landsat-c2-l2",
        "start_date": "2025-01-01",
        "end_date": "2025-01-31",
    })
    assert response.status_code == 504
    assert response.json()["detail"] == "Earth Search did not respond in time."

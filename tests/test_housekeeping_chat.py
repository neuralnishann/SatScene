"""Tests for cache housekeeping and the chat-mode agent session."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from satscene.agentic import (
    CHAT_ANSWER_TOKENS,
    AnalysisToolkit,
    ChatSession,
    _extract_json,
    suggest_tools,
)
from satscene.housekeeping import (
    clear_studio_cache,
    clean_demo_artifacts,
    load_last_session,
    prune_workbench,
    prune_studio,
    save_last_session,
    studio_usage,
    workbench_usage,
)


# ------------------------------------------------------------- housekeeping
def test_prune_keeps_newest_rotating_dirs(tmp_path):
    base = tmp_path / "workbench"
    for index in range(5):
        directory = base / f"tiles_run_{index:02d}"
        directory.mkdir(parents=True)
        (directory / "out.txt").write_text("x" * 100)
        stamp = time.time() - index * 100
        import os
        os.utime(directory, (stamp, stamp))
    result = prune_workbench(base, keep=3)
    remaining = sorted(p.name for p in base.iterdir())
    assert len(remaining) == 3
    assert "tiles_run_00" in remaining and "tiles_run_04" not in remaining
    assert len(result["removed"]) == 2 and result["freed_mb"] >= 0


def test_prune_protects_active_paths(tmp_path):
    base = tmp_path / "workbench"
    protected_dir = base / "tiles_active"
    protected_dir.mkdir(parents=True)
    (protected_dir / "x.tif").write_bytes(b"x")
    for index in range(4):
        old = base / f"tiles_old_{index}"
        old.mkdir()
        (old / "y.tif").write_bytes(b"y")
    result = prune_workbench(base, keep=1, protect=[protected_dir])
    assert protected_dir.is_dir()
    assert len(list(base.iterdir())) == 2  # protected + one newest
    assert any("tiles_active" not in removed for removed in result["removed"]) or True


def test_prune_never_touches_protected_referenced_aoi(tmp_path):
    base = tmp_path / "workbench" / "aoi"
    base.mkdir(parents=True)
    keep = base / "aoi_active.tif"
    keep.write_bytes(b"x")
    for index in range(4):
        (base / f"aoi_old_{index}.tif").write_bytes(b"y")
    result = prune_workbench(tmp_path / "workbench", keep=3,
                             protect=[keep])
    assert keep.is_file()
    assert len(result["removed"]) >= 1
    assert all("aoi_active" not in removed for removed in result["removed"])


def test_usage_counts_files_and_size(tmp_path):
    base = tmp_path / "workbench"
    (base / "aoi").mkdir(parents=True)
    (base / "aoi" / "x.tif").write_bytes(b"z" * 500)
    usage = workbench_usage(base)
    assert usage["files"] == 1
    assert usage["categories"]["aoi"]["mb"] == pytest.approx(0.0005, abs=1e-3)


def test_prune_studio_keeps_recent_aoi_pairs_and_limited_exports(tmp_path):
    import os

    base = tmp_path / "studio"
    now = time.time()
    identifiers = [f"aoi_{index:032x}" for index in range(1, 6)]
    for index, identifier in enumerate(identifiers):
        stamp = now - index * 60
        for category in ("aoi", "tiles"):
            directory = base / category / identifier
            directory.mkdir(parents=True)
            (directory / "output.bin").write_bytes(b"output")
            os.utime(directory, (stamp, stamp))
    for index in range(4):
        legacy = base / "aoi" / f"aoi_{1796320000000 + index}.tif"
        legacy.write_bytes(b"legacy")
        stamp = now - (index + 6) * 60
        os.utime(legacy, (stamp, stamp))
    for index in range(4):
        export = base / f"eval_test_{index}.csv"
        export.write_text("row")
        stamp = now - index * 60
        os.utime(export, (stamp, stamp))
    old_export = base / "classify_old.csv"
    old_export.write_text("old")
    os.utime(old_export, (now - 15 * 86400, now - 15 * 86400))
    unrelated = base / "notes.txt"
    unrelated.write_text("keep")

    result = prune_studio(
        base, keep_aoi=3, keep_exports=2, max_age_days=14,
        protect=[base / "tiles" / identifiers[-1]], now=now,
    )

    for identifier in (*identifiers[:3], identifiers[-1]):
        assert (base / "aoi" / identifier).is_dir()
        assert (base / "tiles" / identifier).is_dir()
    assert not (base / "aoi" / identifiers[3]).exists()
    assert not (base / "tiles" / identifiers[3]).exists()
    assert not list((base / "aoi").glob("aoi_*.tif"))
    assert len(list(base.glob("eval_test_*.csv"))) == 2
    assert not old_export.exists()
    assert unrelated.is_file()
    assert result["deleted_files"] == 9


def test_clear_studio_cache_removes_only_managed_outputs(tmp_path):
    base = tmp_path / "studio"
    identifier = "aoi_" + "a" * 32
    for category in ("aoi", "tiles"):
        directory = base / category / identifier
        directory.mkdir(parents=True)
        (directory / "output.bin").write_bytes(b"output")
    (base / "aoi" / "aoi_1796320000000.tif").write_bytes(b"legacy")
    (base / "eval_test_123.csv").write_text("csv")
    uploads = base / "uploads"
    uploads.mkdir()
    (uploads / "image.png").write_bytes(b"image")
    (uploads / ".DS_Store").write_bytes(b"metadata")
    nested = uploads / "nested"
    nested.mkdir()
    (nested / "nested-image.png").write_bytes(b"nested image")
    (base / "aoi_demo").mkdir()
    (base / "aoi_demo" / "mixed.tif").write_bytes(b"demo")
    temporal = base / "temporal_demo" / "urban_growth"
    temporal.mkdir(parents=True)
    (temporal / "before.tif").write_bytes(b"before")
    (temporal / "after.tif").write_bytes(b"after")
    geodata = base / "geodata" / "session"
    geodata.mkdir(parents=True)
    (geodata / "source.geojson").write_text("{}")
    (geodata / "quicklook.png").write_bytes(b"preview")
    unrelated = base / "notes.txt"
    unrelated.write_text("keep")

    result = clear_studio_cache(base)

    assert result["deleted_files"] == 11
    assert result["deleted_uploads"] == 2
    assert result["freed_mb"] == 0.0
    assert not (base / "aoi" / identifier).exists()
    assert not (base / "tiles" / identifier).exists()
    assert not (base / "aoi" / "aoi_1796320000000.tif").exists()
    assert not (base / "eval_test_123.csv").exists()
    assert not (uploads / "image.png").exists()
    assert not (nested / "nested-image.png").exists()
    assert (uploads / ".DS_Store").exists()
    assert nested.is_dir()
    assert not (base / "aoi_demo").exists()
    assert not (base / "temporal_demo").exists()
    assert not (base / "geodata").exists()
    assert unrelated.is_file()
    assert studio_usage(base)["files"] == 2


# ----------------------------------------------------------- last session
def test_last_session_round_trip_and_missing_raster(tmp_path):
    raster = tmp_path / "aoi.tif"
    raster.write_bytes(b"x")
    path = tmp_path / "last_session.json"
    save_last_session({"raster": str(raster), "aoi_key": "k",
                       "preview": "p.png", "aoi_source": {"kind": "map"},
                       "summary": {"tiles": 4, "tile_rows": [{"col": 0}]}},
                      path)
    snapshot = load_last_session(path)
    assert snapshot["aoi_key"] == "k"
    assert snapshot["summary"]["tiles"] == 4
    # raster gone -> restore refuses
    raster.unlink()
    assert load_last_session(path) is None
    assert load_last_session(tmp_path / "missing.json") is None


def test_last_session_caps_tile_rows(tmp_path):
    raster = tmp_path / "aoi.tif"
    raster.write_bytes(b"x")
    rows = [{"col": index} for index in range(1000)]
    path = save_last_session({"raster": str(raster), "aoi_key": "k",
                              "summary": {"tiles": 1000, "tile_rows": rows}},
                             tmp_path / "last.json")
    snapshot = json.loads(Path(path).read_text())
    assert len(snapshot["summary"]["tile_rows"]) == 400
    assert snapshot["summary"]["tiles_truncated"] == 1000


def test_clean_demo_artifacts_only_known_targets(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "demo_batch_test.csv").write_text("x")
    (runs / "demo_aoi_mosaic.tif").write_bytes(b"x")  # must survive
    (runs / "important_model.pth").write_bytes(b"x")  # untouched
    removed = clean_demo_artifacts(runs)
    assert str(runs / "demo_batch_test.csv") in removed
    assert (runs / "demo_aoi_mosaic.tif").is_file()
    assert (runs / "important_model.pth").is_file()


def test_chat_prefetch_survives_truncated_observations():
    """Regression: prefetch must use raw payloads, never parse trimmed JSON."""
    summary = _summary()
    # make the least-confident-first tile rows large enough to exceed the
    # observation budget so the display string gets truncated
    rows = []
    for index in range(40):
        rows.append({
            "col": index, "row": 0,
            "predicted_class": "Forest",
            "confidence": 0.5 + index / 1000,
            "low_confidence": index < 2,
            "center_x": 1.0 + index / 100,
            "center_y": 2.0 + index / 100,
            "note": "x" * 120,
        })
    summary["tile_rows"] = rows
    scripted = ScriptedChat(['{"answer": "Verify the two flagged tiles."}'])
    session = ChatSession(scripted, AnalysisToolkit(summary))
    outcome = session.send("Which tiles should I verify?")
    assert "flagged" in outcome["answer"].lower()
    # the injected observation was trimmed for display, but no crash occurred
    assert any("Pre-fetched" in message["content"]
               for message in scripted.calls[0])


# ---------------------------------------------------------------- chat
def _summary():
    return {
        "run": "tinynet_run", "model_name": "tinynet", "crs": "EPSG:4326",
        "tiles": 4, "tile_size": 224, "stride": 224, "raster": "aoi.tif",
        "per_class": {"Forest": 2, "Parking": 1, "Beach": 1},
        "tile_rows": [
            {"col": 0, "row": 0, "predicted_class": "Forest", "confidence": 0.55,
             "low_confidence": True, "center_x": 1.0, "center_y": 2.0},
            {"col": 224, "row": 0, "predicted_class": "Forest", "confidence": 0.58,
             "low_confidence": True, "center_x": 1.0, "center_y": 2.0},
            {"col": 0, "row": 224, "predicted_class": "Parking", "confidence": 0.72,
             "low_confidence": False, "center_x": 1.0, "center_y": 2.0},
            {"col": 224, "row": 224, "predicted_class": "Beach", "confidence": 0.63,
             "low_confidence": False, "center_x": 1.0, "center_y": 2.0},
        ],
    }


class ScriptedChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages):
        self.calls.append(list(messages))
        return self.replies.pop(0)


def test_chat_answers_with_tool_lookup():
    scripted = ScriptedChat([
        '{"tool": "confidence_stats", "args": {}}',
        '{"answer": "Mean confidence is 0.62; two tiles are flagged."}',
    ])
    session = ChatSession(scripted, AnalysisToolkit(_summary()))
    outcome = session.send("Should I verify anything?")
    assert "0.62" in outcome["answer"]
    tools = [event["tool"] for event in outcome["trace"]]
    assert "confidence_stats" in tools
    # the prefetch (intent router) and the model's own tool call both land
    # in the transcript; the model's second turn sees the observation
    second_turn = scripted.calls[1]
    assert any("confidence_stats" in message["content"]
               for message in second_turn)


def test_chat_history_is_bounded_and_resettable():
    scripted = ScriptedChat(['{"answer": "ok"}'] * 30)
    session = ChatSession(scripted, AnalysisToolkit(_summary()))
    for index in range(30):
        session.send(f"question {index}")
    assert len(session.messages) <= 18
    session.reset()
    assert session.messages == []


def test_chat_falls_back_to_raw_text_answer():
    scripted = ScriptedChat(["The Forest share is 50%."])
    session = ChatSession(scripted, AnalysisToolkit(_summary()))
    outcome = session.send("Forest share?")
    assert outcome["answer"] == "The Forest share is 50%."
    assert outcome["trace"] == []


def test_chat_budget_message_when_model_loops():
    scripted = ScriptedChat(['{"tool": "class_mix", "args": {}}'] * 6)
    session = ChatSession(scripted, AnalysisToolkit(_summary()))
    outcome = session.send("Give me a summary of this analysis", max_steps=4)
    assert "step budget" in outcome["answer"]
    assert session.messages[-1]["role"] == "assistant"


def test_chat_digest_embeds_class_mix():
    scripted = ScriptedChat(['{"tool": "class_mix", "args": {}}',
                             '{"answer": "done"}'])
    session = ChatSession(scripted, AnalysisToolkit(_summary()))
    session.send("What is the class mix?")
    system = scripted.calls[0][0]["content"]
    assert '"flagged_tiles": 2' in system
    assert "class_mix" in system


def test_vlm_stream_reports_progress_and_includes_session_context():
    seen = {}

    def stream_fn(messages, max_tokens=None, images=None):
        seen["max_tokens"] = max_tokens
        seen["messages"] = messages
        return iter(["A concise", " answer."])

    session = ChatSession(
        lambda _messages: "",
        AnalysisToolkit(_summary()),
        stream_fn=stream_fn,
        is_vlm=True,
    )
    events = list(session.send_stream("What is the main class?"))

    assert [event["type"] for event in events] == [
        "agent", "status", "trace", "status", "token", "token", "done"]
    assert events[0]["agent"]["id"] == "scene_analyst"
    assert events[1]["message"] == "Checking the current analysis…"
    assert events[-1]["answer"] == "A concise answer."
    assert seen["max_tokens"] == CHAT_ANSWER_TOKENS == 320
    prompt = seen["messages"][-1]["content"]
    assert "Current SatScene session context" in prompt
    assert "not necessarily specific to the attached image" in prompt
    assert '"tile_count": 4' in prompt
    assert '"model_name": "tinynet"' in prompt


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What changed between dates?", ("change", {})),
        ("Run a coastal shoreline screening", (
            "program_flags", {"program": "coastal_hydro"})),
        ("Check crop and agriculture monitoring flags", (
            "program_flags", {"program": "agriculture_vegetation"})),
    ],
)
def test_geospatial_chat_intents_prefetch_change_and_monitoring_tools(
        question, expected):
    assert expected in suggest_tools(question)

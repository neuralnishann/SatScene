"""Tests for the local agentic analyst: toolkit, parsing, loop, config."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from satscene.agentic import (
    AnalysisToolkit,
    _extract_final_field,
    _extract_json,
    load_local_config,
    model_status,
    run_agent,
    save_local_config,
)


@pytest.fixture()
def summary():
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


# ------------------------------------------------------------------ toolkit
def test_toolkit_class_mix_and_stats(summary):
    toolkit = AnalysisToolkit(summary)
    mix = json.loads(toolkit.dispatch("class_mix", {}))
    assert mix["per_class"]["Forest"]["tiles"] == 2
    stats = json.loads(toolkit.dispatch("confidence_stats", {}))
    assert stats["n"] == 4 and stats["flagged_below_threshold"] == 2
    assert stats["mean"] == pytest.approx(0.62)


def test_toolkit_tile_details_filters_and_limits(summary):
    toolkit = AnalysisToolkit(summary)
    rows = json.loads(toolkit.dispatch("tile_details", {"class": "Forest", "limit": 1}))
    assert len(rows) == 1 and rows[0]["class"] == "Forest"
    assert rows[0]["confidence"] == 0.55  # least confident first


def test_toolkit_program_flags_and_unknown_tool(summary):
    toolkit = AnalysisToolkit(summary)
    flags = json.loads(toolkit.dispatch("program_flags", {"program": "hazard"}))
    assert flags["title"] == "Hazard screening"
    bad = json.loads(toolkit.dispatch("program_flags", {"program": "nope"}))
    assert "error" in bad and "hazard" in bad["available"]
    unknown = json.loads(toolkit.dispatch("does_not_exist", {}))
    assert "unknown tool" in unknown["error"]


def test_toolkit_change_present_and_absent(summary):
    change = {"rows": [{"class": "Forest", "change_pp": 10.0}]}
    assert json.loads(AnalysisToolkit(summary, change).dispatch("change", {})) == change
    assert json.loads(AnalysisToolkit(summary).dispatch("change", {})) == {
        "change_available": False}


def test_toolkit_observations_are_trimmed(summary):
    toolkit = AnalysisToolkit(summary, observation_budget=100)
    raw = toolkit.dispatch("tile_details", {})
    assert raw.endswith("… (truncated)") and len(raw) < 140


# ------------------------------------------------------------------ parsing
def test_extract_json_plain_fenced_and_malformed():
    assert _extract_json('{"tool": "change", "args": {}}') == {
        "tool": "change", "args": {}}
    fenced = 'Here you go:\n```json\n{"tool": "class_mix", "args": {}}\n```'
    assert _extract_json(fenced)["tool"] == "class_mix"
    assert _extract_json("no json at all") is None


def test_extract_final_field_tolerates_raw_newlines():
    envelope = '{"final": "## Scene overview\nnumbers 50%\n"}'
    assert _extract_final_field(envelope).startswith("## Scene overview")
    assert _extract_final_field('{"tool": "class_mix"}') is None


# --------------------------------------------------------------------- loop
class StubRunner:
    """Scripted stand-in for LocalModelRunner in the loop test."""

    def __init__(self, replies, config=None):
        self.replies = list(replies)
        self.config = config or {"agent_max_steps": 5}

    def chat(self, messages):
        return self.replies.pop(0)


def test_run_agent_executes_tools_then_final(summary):
    runner = StubRunner([
        '{"tool": "class_mix", "args": {}}',
        '{"tool": "confidence_stats", "args": {}}',
        '{"final": "## Scene overview\\nForest dominates."}',
    ])
    outcome = run_agent(runner, AnalysisToolkit(summary), max_steps=5)
    assert outcome["fallback"] is False
    assert [step["action"] for step in outcome["trace"]] == [
        "tool:class_mix", "tool:confidence_stats", "final"]
    assert outcome["report"].startswith("## Scene overview")


def test_run_agent_deduplicates_repeated_calls(summary):
    runner = StubRunner([
        '{"tool": "class_mix", "args": {}}',
        '{"tool": "class_mix", "args": {}}',
        '{"final": "## Done"}',
    ])
    outcome = run_agent(runner, AnalysisToolkit(summary), max_steps=4)
    actions = [step["action"] for step in outcome["trace"]]
    assert "duplicate:class_mix" in actions and outcome["fallback"] is False


def test_run_agent_forces_final_on_last_step(summary):
    # A model that only ever calls tools gets a forced-final turn on the
    # last step; the loop must not exceed the budget.
    runner = StubRunner(['{"tool": "change", "args": {}}'] * 10,
                        config={"agent_max_steps": 3})
    outcome = run_agent(runner, AnalysisToolkit(summary), max_steps=3)
    assert outcome["steps_used"] == 3
    actions = [step["action"] for step in outcome["trace"]]
    assert actions[-1] in ("final", "final (raw markdown)", "unparseable",
                           "budget_exhausted")


def test_run_agent_falls_back_after_budget(summary):
    runner = StubRunner(['{"tool": "change", "args": {}}'] * 10,
                        config={"agent_max_steps": 2})
    outcome = run_agent(runner, AnalysisToolkit(summary), max_steps=2)
    # the forced-final turn yields either a final or the rule-based fallback
    assert "report" in outcome and outcome["steps_used"] <= 2


# ------------------------------------------------------------------- config
def test_local_config_defaults_and_round_trip(tmp_path):
    defaults = load_local_config(tmp_path / "missing.yaml")
    assert defaults["provider"] == "local_mlx"
    assert defaults["model_type"] == "vlm"
    assert "7b" in defaults["model_path"]
    assert "7B" in defaults["hf_repo"]
    assert "models/" in defaults["model_path"]
    path = tmp_path / "configs" / "local_ai.yaml"
    saved = save_local_config({**defaults, "model_path": "models/custom"}, path)
    reloaded = load_local_config(saved)
    assert reloaded["model_path"] == "models/custom"
    with open(saved) as fh:
        assert yaml.safe_load(fh)["provider"] == "local_mlx"


def test_model_status_reports_weights(tmp_path):
    config = {"model_path": str(tmp_path / "model"), "hf_repo": "org/repo"}
    assert model_status(config)["model_downloaded"] is False
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "model.safetensors").write_bytes(b"x" * 2048)
    status = model_status(config)
    assert status["model_downloaded"] is True
    assert status["size_mb"] == pytest.approx(0.0, abs=0.1)
    assert status["weight_files"] == ["model.safetensors"]


def test_model_status_reports_the_correct_runtime_hint(tmp_path):
    config = {"model_path": str(tmp_path), "model_type": "vlm"}
    assert model_status(config)["runtime_missing_hint"] == "pip install mlx-vlm"
    config["model_type"] = "text"
    assert model_status(config)["runtime_missing_hint"] == "pip install mlx-lm"

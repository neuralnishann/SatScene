"""Model-card generator: one markdown card per recorded run.

Summarizes a run for consumers of the workbench and CLI tools: what the
model is, how it was trained (per the run's own ``config.json``), what it
scores on the recorded validation/test artifacts, where the outputs live,
and what the numbers do not tell you. Generated on demand so the card never
drifts from the artifacts.

Example:
    python -m satscene.modelcard convnextv2_tiny
    python -m satscene.modelcard convnextv2_tiny --output docs/cards/convnextv2.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .registry import inspect_run

_RECIPE_FIELDS = (
    "seed", "img_size", "epochs", "batch_size", "learning_rate",
    "backbone_lr", "head_lr", "weight_decay", "warmup_epochs",
    "early_stopping", "early_stopping_patience", "class_weighted_loss",
)
_METRIC_FIELDS = (
    "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
    "top_3_accuracy", "cross_entropy_loss", "ece_top_label",
    "multiclass_brier_score",
)


def _load(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def build_card(reference: str, runs_dir: str = "runs") -> str:
    """Render the markdown model card for one run reference."""
    record = inspect_run(Path(runs_dir) / reference if not reference.endswith(".pth") else reference)
    config = _load(Path(record["run_dir"]) / "config.json") or {}
    history = _load(Path(record["run_dir"]) / "training" / "history.json") or {}

    lines = [
        f"# Model card — {record['name']}",
        "",
        f"**Architecture:** `{record['model_name']}` · input {record['img_size']} px · "
        f"{record['num_classes']} classes · checkpoint `{record['checkpoint']}`",
        "",
        "## Intended task",
        "",
        "Image-level scene classification of overhead RGB imagery into the 14 "
        "SatScene land-use classes. Outputs are decision support with explicit "
        "confidence; they are not measurements and not a substitute for labels.",
        "",
        "## Recorded training recipe",
        "",
    ]
    if config:
        for field in _RECIPE_FIELDS:
            if field in config:
                lines.append(f"- `{field}`: {config[field]}")
    else:
        lines.append("- (run folder does not record a config.json)")
    if history.get("best_epoch") is not None:
        lines.append(f"- best epoch: {history['best_epoch']} "
                     f"({history.get('epochs_completed')} epochs completed)")
    lines += ["", "## Recorded validation metrics", ""]
    validation = record.get("validation") or {}
    if validation:
        lines += ["| Metric | Value |", "| --- | --- |"]
        for field in _METRIC_FIELDS:
            if field in validation:
                value = validation[field]
                value = f"{value:.4f}" if isinstance(value, float) else value
                lines.append(f"| {field} | {value} |")
    else:
        lines.append("_No validation/metrics.json found for this run._")

    test = _load(Path(record["run_dir"]) / "test" / "metrics.json")
    if test is None:
        diagnostics = _load(Path("runs/comparison/test_diagnostics")
                            / record["name"] / "metrics.json")
        if diagnostics and diagnostics.get("run") == record["name"]:
            test = diagnostics
    if test:
        lines += ["", "## Recorded held-out test metrics", "", "| Metric | Value |", "| --- | --- |"]
        for field in _METRIC_FIELDS:
            key = "cross_entropy_loss" if field == "cross_entropy_loss" else field
            if key in test:
                value = test[key]
                value = f"{value:.4f}" if isinstance(value, float) else value
                lines.append(f"| {key} | {value} |")
        lines.append(f"_Source: `{test.get('run', record['name'])}` test metrics._")

    lines += [
        "",
        "## Out-of-scope uses and caveats",
        "",
        "- One training seed with proxy image-level labels; metrics do not quantify "
        "run-to-run variance or label quality.",
        "- Imagery has no geospatial provenance; geographic generalization is unmeasured.",
        "- Softmax/temperature-adjusted confidences are not calibrated probabilities "
        "for individual decisions.",
        "- The supplied test split has been inspected and must not be used for further "
        "model selection.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print or save a markdown model card")
    parser.add_argument("run", help="run name under runs/ (e.g. convnextv2_tiny)")
    parser.add_argument("--output", default=None, help="write the card to this file")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args(argv)

    card = build_card(args.run, args.runs_dir)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(card, encoding="utf-8")
        print(f"Model card written to {path}")
    else:
        print(card, end="")


if __name__ == "__main__":
    main()

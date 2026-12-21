"""Model registry: discover recorded runs and resolve them to loadable checkpoints.

A *run* is a directory under ``runs/`` containing ``best_model.pth``. Inference
metadata comes from the checkpoint itself (``class_names``, ``model_name``,
``img_size`` as written by :func:`satscene.model.save_checkpoint`); run-level
configuration and validation metrics are attached when present so the
workbench can show what produced a checkpoint.

The registry is read-only and depends on the standard library plus the
checkpoint reader; it never loads model weights.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .model import checkpoint_metadata

RUNS_DIRNAME = "runs"
CHECKPOINT_NAME = "best_model.pth"
_VALIDATION_SUMMARY_FIELDS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "top_3_accuracy",
    "ece_top_label",
    "multiclass_brier_score",
    "ece_cross_fitted_temperature",
)
_CONFIG_SUMMARY_FIELDS = (
    "seed",
    "img_size",
    "epochs",
    "batch_size",
    "learning_rate",
    "backbone_lr",
    "head_lr",
    "weight_decay",
    "class_weighted_loss",
)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _summarize(data: dict[str, Any] | None, fields: tuple[str, ...]) -> dict[str, Any] | None:
    if not data:
        return None
    summary = {field: data[field] for field in fields if field in data}
    return summary or None


def inspect_run(run_dir: str | Path) -> dict[str, Any]:
    """Describe one run directory without loading weights.

    Raises ``FileNotFoundError`` when the run has no ``best_model.pth`` and
    ``ValueError`` when the checkpoint and its configuration disagree on the
    architecture or input size (the checkpoint wins for class names, the
    configuration is reported for provenance).
    """
    run_dir = Path(run_dir)
    checkpoint = run_dir / CHECKPOINT_NAME
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No {CHECKPOINT_NAME} in run directory: {run_dir}")

    try:
        metadata = checkpoint_metadata(str(checkpoint))
    except Exception as error:  # unreadable or truncated checkpoint files
        raise ValueError(f"{checkpoint}: unreadable checkpoint ({error.__class__.__name__})") from error
    config = _read_json(run_dir / "config.json")
    validation = _read_json(run_dir / "validation" / "metrics.json")

    model_name = metadata.get("model_name") or (config or {}).get("model_name")
    if not model_name:
        raise ValueError(
            f"{checkpoint}: checkpoint metadata and config.json do not record a model name"
        )
    class_names = metadata.get("class_names") or (config or {}).get("class_names")
    if not class_names:
        raise ValueError(f"{checkpoint}: no class order recorded; cannot map outputs safely")
    img_size = metadata.get("img_size") or (config or {}).get("img_size")
    if not img_size:
        raise ValueError(f"{checkpoint}: no input size recorded; cannot build the model")

    temperatures = validation.get("temperature_by_calibration_fold") if validation else None
    temperature = (
        sum(float(t) for t in temperatures) / len(temperatures) if temperatures else None
    )

    return {
        "name": run_dir.name,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "model_name": model_name,
        "img_size": int(img_size),
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "config": _summarize(config, _CONFIG_SUMMARY_FIELDS),
        "validation": _summarize(validation, _VALIDATION_SUMMARY_FIELDS),
        "calibration_temperature": temperature,
    }


def list_models(runs_dir: str | Path = RUNS_DIRNAME) -> list[dict[str, Any]]:
    """List every inspectable run under ``runs_dir`` sorted by name.

    Directories whose checkpoint cannot be read are reported in the
    ``errors`` list instead of aborting the scan, so one broken run does not
    hide the others.
    """
    runs_dir = Path(runs_dir)
    models: list[dict[str, Any]] = []
    for run_dir in sorted(runs_dir.glob("*/")):
        if not (run_dir / CHECKPOINT_NAME).is_file():
            continue
        try:
            models.append(inspect_run(run_dir))
        except (FileNotFoundError, ValueError) as error:
            models.append({"name": run_dir.name, "run_dir": str(run_dir), "error": str(error)})
    return models


def auto_select_run(runs_dir: str | Path = RUNS_DIRNAME,
                    purpose: str = "general") -> tuple[dict[str, Any], str]:
    """Pick the strongest recorded run for a purpose, with a stated reason.

    Ranking uses recorded validation macro-F1 (balanced accuracy and accuracy
    as tie-breakers) — the same metric the comparison used for checkpoint
    selection. ``purpose`` currently accepts "general"; the reason string is
    shown in the UI so the auto switch is inspectable, not magical.
    """
    candidates = [record for record in list_models(runs_dir)
                  if "error" not in record and record.get("validation")]
    if not candidates:
        raise FileNotFoundError(
            f"No usable model checkpoints found under {runs_dir}; each run needs "
            f"a {CHECKPOINT_NAME} file alongside its recorded validation metrics"
        )
    if purpose != "general":
        raise ValueError(f"Unknown auto-selection purpose: {purpose!r}")

    def _score(record: dict[str, Any]) -> tuple[float, float, float]:
        validation = record["validation"]
        return (float(validation.get("macro_f1") or 0),
                float(validation.get("balanced_accuracy") or 0),
                float(validation.get("accuracy") or 0))

    best = max(candidates, key=_score)
    others = sorted((_score(record)[0], record["name"]) for record in candidates
                    if record is not best)
    runner_up = others[-1] if others else None
    margin = (round(_score(best)[0] - runner_up[0], 4) if runner_up else None)
    reason = (f"highest validation macro-F1 ({_score(best)[0]:.3f})"
              + (f", {margin:+.3f} over {runner_up[1]}" if runner_up else ""))
    return best, reason


def resolve(reference: str, runs_dir: str | Path = RUNS_DIRNAME) -> dict[str, Any]:
    """Resolve a run name, run directory, or explicit checkpoint path.

    An explicit ``.pth`` path is inspected through its parent directory so a
    checkpoint outside ``runs/`` still carries its metadata.
    """
    reference_path = Path(reference)
    if reference_path.suffix == ".pth":
        return inspect_run(reference_path.parent if reference_path.name == CHECKPOINT_NAME else reference_path)
    candidate = Path(runs_dir) / reference
    if (candidate / CHECKPOINT_NAME).is_file():
        return inspect_run(candidate)
    if reference_path.is_dir():
        return inspect_run(reference_path)
    available = [record["name"] for record in list_models(runs_dir) if "error" not in record]
    raise FileNotFoundError(
        f"Unknown run or checkpoint: {reference!r}. Available runs: {available or 'none'}"
    )

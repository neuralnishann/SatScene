"""Prediction engine: single-image and batch inference with calibration and abstention.

The engine wraps one registered checkpoint (see :mod:`satscene.registry`) and
returns structured, serializable reports. When a run's validation metrics
record cross-fitted calibration temperatures, the mean temperature is applied
as ``softmax(logits / T)``; raw and calibrated probabilities are both
reported. A confidence threshold flags low-confidence predictions for
analyst review instead of hiding them.

This module is UI-agnostic: the Gradio app, the batch CLI, and the tiled
geospatial pipeline all call the same functions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

from .data import build_transforms, read_rgb
from .model import build_model, load_checkpoint
from .registry import resolve
from .runtime import best_device

DEFAULT_LOW_CONFIDENCE = 0.5


def _mean_calibration_temperature(record: dict[str, Any]) -> float | None:
    """Mean of the cross-fitted temperature folds, or ``None`` when absent."""
    temperature = record.get("calibration_temperature")
    if temperature is None:
        return None
    value = float(temperature)
    return value if 0.999 < value < 1.001 or value > 0 else None


class ScenePredictor:
    """Load one run's checkpoint and predict on images or raw tensors."""

    def __init__(
        self,
        run: str | dict[str, Any],
        device: str | torch.device | None = None,
        low_confidence: float = DEFAULT_LOW_CONFIDENCE,
        use_calibration: bool = True,
        runs_dir: str = "runs",
    ):
        record = run if isinstance(run, dict) else resolve(run, runs_dir)
        if "error" in record:
            raise ValueError(f"Run {record.get('name')!r} cannot be loaded: {record['error']}")
        self.record = record
        self.class_names: list[str] = record["class_names"]
        self.device = torch.device(device) if isinstance(device, str) else (device or best_device())
        self.low_confidence = float(low_confidence)
        self.temperature = (
            _mean_calibration_temperature(record) if use_calibration else None
        )
        model = build_model(
            record["num_classes"], record["model_name"], pretrained=False,
            img_size=record["img_size"],
        )
        self.model = load_checkpoint(model, record["checkpoint"], self.device)
        self.transform = build_transforms(record["img_size"], train=False)

    # ------------------------------------------------------------------ core
    @torch.no_grad()
    def probabilities_from_tensor(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Softmax probabilities for a normalized ``NCHW`` batch.

        Returns ``(raw, calibrated)``; when no temperature is recorded the two
        are the same tensor. This is the entry point reused by the tiled
        geospatial pipeline, which builds tensors itself.
        """
        batch = batch.to(self.device)
        logits = self.model(batch)
        raw = F.softmax(logits, dim=1)
        if self.temperature is not None:
            calibrated = F.softmax(logits / self.temperature, dim=1)
        else:
            calibrated = raw
        return raw, calibrated

    @torch.no_grad()
    def probabilities_from_paths(self, paths: Sequence[str], batch_size: int = 16) -> list[dict[str, Any]]:
        """Probability rows for image files, preserving input order."""
        tensors = [self.transform(image=read_rgb(path))["image"] for path in paths]
        raw_rows, cal_rows = [], []
        for start in range(0, len(tensors), batch_size):
            raw, cal = self.probabilities_from_tensor(torch.stack(tensors[start:start + batch_size]))
            raw_rows.extend(raw.cpu())
            cal_rows.extend(cal.cpu())
        return [
            {"raw": raw_row, "calibrated": cal_row}
            for raw_row, cal_row in zip(raw_rows, cal_rows)
        ]

    # ----------------------------------------------------------------- report
    def report_for(self, image_path: str, probs: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Build the serializable single-image decision report.

        The report contains the predicted class with raw and calibrated
        confidence, the full probability vectors, the ranked top-3, and the
        low-confidence flag. Abstention is advisory: nothing is hidden.
        """
        raw, calibrated = probs["raw"], probs["calibrated"]
        raw_confidence, raw_index = raw.max(0)
        cal_confidence, cal_index = calibrated.max(0)
        confidence_index = int(cal_index.item())
        confidence_value = float(cal_confidence.item())
        k = min(3, len(self.class_names))
        top_values, top_indices = calibrated.topk(k)
        top_k = [
            (self.class_names[int(i)], float(v))
            for v, i in zip(top_values.tolist(), top_indices.tolist())
        ]
        return {
            "image": str(image_path),
            "predicted_class": self.class_names[confidence_index],
            "confidence": confidence_value,
            "raw_confidence": float(raw_confidence.item()),
            "low_confidence": confidence_value < self.low_confidence,
            "top_k": top_k,
            "probabilities": {
                name: float(p) for name, p in zip(self.class_names, raw.tolist())
            },
            "calibrated_probabilities": {
                name: float(p) for name, p in zip(self.class_names, calibrated.tolist())
            },
            "temperature": self.temperature,
            "run": self.record["name"],
            "model_name": self.record["model_name"],
        }

    def predict(self, image_path: str) -> dict[str, Any]:
        """Classify one image file and return its decision report."""
        probs = self.probabilities_from_paths([image_path])[0]
        return self.report_for(image_path, probs)

    def predict_batch(
        self, image_paths: Sequence[str], batch_size: int = 16,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Classify many image files, preserving order and reporting progress."""
        reports: list[dict[str, Any]] = []
        done = 0
        for start in range(0, len(image_paths), batch_size):
            chunk = list(image_paths[start:start + batch_size])
            for path, probs in zip(chunk, self.probabilities_from_paths(chunk, batch_size)):
                reports.append(self.report_for(path, probs))
            done += len(chunk)
            if progress is not None:
                progress(done, len(image_paths))
        return reports


def reports_to_csv(reports: Iterable[dict[str, Any]], output_path: str | Path,
                   true_class_of=None) -> dict[str, Any]:
    """Write decision reports to CSV and return a small summary.

    ``true_class_of`` maps an image path to a ground-truth label when known
    (for example from class-named folders); when provided, per-image
    correctness is written and accuracy is summarized.
    """
    import csv

    rows = list(reports)
    fields = [
        "image", "predicted_class", "confidence", "raw_confidence",
        "low_confidence", "temperature", "run", "top1", "top2", "top3", "true_class", "correct",
    ]
    correct = 0
    labeled = 0
    with Path(output_path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for report in rows:
            true_class = true_class_of(report["image"]) if true_class_of else None
            row = {
                "image": report["image"],
                "predicted_class": report["predicted_class"],
                "confidence": f"{report['confidence']:.6f}",
                "raw_confidence": f"{report['raw_confidence']:.6f}",
                "low_confidence": report["low_confidence"],
                "temperature": report["temperature"],
                "run": report["run"],
                "true_class": true_class or "",
                "correct": "",
            }
            for slot, (name, probability) in enumerate(report["top_k"], start=1):
                row[f"top{slot}"] = f"{name} ({probability:.3f})"
            if true_class:
                labeled += 1
                is_correct = true_class == report["predicted_class"]
                row["correct"] = is_correct
                correct += is_correct
            writer.writerow(row)
    accuracy = correct / labeled if labeled else None
    return {
        "rows": len(rows),
        "labeled": labeled,
        "correct": correct,
        "accuracy": accuracy,
        "low_confidence": sum(bool(r["low_confidence"]) for r in rows),
        "output": str(output_path),
    }


def report_to_json(report: dict[str, Any]) -> str:
    """JSON dump helper that keeps the report schema stable for consumers."""
    return json.dumps(report, sort_keys=True)


def risk_coverage_rows(reports: Sequence[dict[str, Any]],
                       levels: int = 20) -> list[dict[str, float]]:
    """Coverage/accuracy operating points from ranked decision reports.

    Reports are sorted by calibrated confidence; at each retention level the
    lowest-confidence ``1 - coverage`` share is *abstained* (deferred for
    review) and the accuracy of the retained share is computed. This
    describes the selective-prediction behavior of the single recorded run
    on the supplied images — it is not an estimate of performance on new
    data.
    """
    if not reports:
        return []
    ordered = sorted(reports, key=lambda report: report["confidence"], reverse=True)
    total = len(ordered)
    correct = [
        1 if report.get("true_class") else None for report in ordered
    ]
    has_labels = any(value is not None for value in correct)
    rows = []
    for level in range(1, levels + 1):
        retained = max(1, round(total * level / levels))
        coverage = retained / total
        kept = ordered[:retained]
        if has_labels:
            accuracy = (
                sum(1 for report in kept
                    if report.get("true_class") == report["predicted_class"])
                / sum(1 for report in kept if report.get("true_class"))
                if any(report.get("true_class") for report in kept)
                else None
            )
        else:
            accuracy = None
        rows.append({
            "coverage": round(coverage, 4),
            "retained": retained,
            "abstained": total - retained,
            "accuracy": accuracy,
            "mean_confidence": (
                sum(report["confidence"] for report in kept) / retained
            ),
        })
    return rows

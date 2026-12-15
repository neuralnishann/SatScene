"""Generate publication-ready comparisons from the recorded model runs.

Run from the repository root with:
    python -m scripts.figures.make_paper_figures

Validation artifacts come from each run folder (``runs/<model>/validation``),
held-out test artifacts from the aggregate diagnostics directory
(``runs/comparison/test_diagnostics/<model>``). Per-class test metrics and
reliability bins are recomputed from the stored per-image predictions; the
recomputed ECE is checked against the recorded value.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report

from satscene.plot_style import (
    GRAY,
    METRIC_COLORS,
    MODEL_COLORS,
    WHITE,
    configure_plot_style,
    save_rgb_png,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "runs" / "figures"
TEST_DIAGNOSTICS = ROOT / "runs" / "comparison" / "test_diagnostics"
SUMMARY = OUTPUT / "model_comparison_summary.csv"
PAPER_FIGURES = ROOT / "paper" / "figures"
RUNS = (
    ("ConvNeXtV2-Tiny", "convnextv2_tiny", MODEL_COLORS["ConvNeXtV2-Tiny"], "o"),
    ("SwinV2-Tiny", "swinv2_tiny_window8", MODEL_COLORS["SwinV2-Tiny"], "s"),
    ("DINOv2 ViT-S/14", "dinov2_vit_small", MODEL_COLORS["DINOv2 ViT-S/14"], "^"),
)

configure_plot_style()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_predictions(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def reliability_bins(
    rows: list[dict[str, str]], bins: int = 10
) -> tuple[list[dict[str, float]], float]:
    """Top-label reliability bins from stored (confidence, correct) pairs.

    Uses the same convention as ``satscene.metrics.calibration_summary``:
    ten equal-width bins with the upper endpoint included in the final bin,
    and empty bins omitted from the returned curve.
    """
    confidence = np.array([float(row["confidence"]) for row in rows])
    correct = np.array([row["correct"].strip().lower() == "true" for row in rows], dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    curve, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        last = np.isclose(hi, 1.0)
        mask = ((confidence >= lo) & (confidence < hi)) | (last & np.isclose(confidence, hi))
        count = int(mask.sum())
        if count == 0:
            continue
        mean_confidence = float(confidence[mask].mean())
        mean_accuracy = float(correct[mask].mean())
        curve.append(
            {
                "confidence": mean_confidence,
                "accuracy": mean_accuracy,
                "count": count,
            }
        )
        ece += (count / len(rows)) * abs(mean_accuracy - mean_confidence)
    return curve, ece


def per_class_report(rows: list[dict[str, str]], classes: list[str]) -> dict[str, dict]:
    report = classification_report(
        [row["true_class"] for row in rows],
        [row["predicted_class"] for row in rows],
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    return {name: report[name] for name in classes}


def collect_runs() -> tuple[list[dict[str, Any]], list[str]]:
    reports = []
    predictions: dict[str, dict[str, str]] = {}
    classes: list[str] | None = None

    for label, folder, color, marker in RUNS:
        test = load_json(TEST_DIAGNOSTICS / folder / "metrics.json")
        valid = load_json(ROOT / "runs" / folder / "validation" / "metrics.json")
        history = load_json(ROOT / "runs" / folder / "training" / "history.json")
        validation_rows = load_predictions(ROOT / "runs" / folder / "validation" / "predictions.csv")
        test_rows = load_predictions(TEST_DIAGNOSTICS / folder / "predictions.csv")
        class_names = list(valid["per_class"])

        if valid["split"] != "valid":
            raise ValueError(f"Unexpected validation split for {label}")
        if len(test_rows) != int(test["n"]):
            raise ValueError(f"Prediction count does not match test metrics for {label}")
        if len(validation_rows) != int(valid["n"]):
            raise ValueError(f"Prediction count does not match validation metrics for {label}")

        test_per_class = per_class_report(test_rows, class_names)
        prediction_support = {
            name: sum(row["true_class"] == name for row in test_rows) for name in class_names
        }
        metric_support = {
            name: int(test_per_class[name]["support"]) for name in class_names
        }
        if sum(metric_support.values()) != int(test["n"]):
            raise ValueError(f"Per-class supports do not sum to test N for {label}")
        if len(history["history"]) == 0:
            raise ValueError(f"Training history is empty for {label}")

        test_bins, test_ece = reliability_bins(test_rows)
        if not np.isclose(test_ece, float(test["ece_top_label"]), atol=1e-6):
            raise ValueError(
                f"Recomputed test ECE {test_ece:.6f} does not match recorded "
                f"{float(test['ece_top_label']):.6f} for {label}"
            )

        test = {
            **test,
            "per_class": test_per_class,
            "calibration_bins": test_bins,
            "ece_top_label": float(test["ece_top_label"]),
            "accuracy_ci95": test["accuracy_ci95_wilson"],
        }

        reports.append(
            {
                "label": label,
                "folder": folder,
                "color": color,
                "marker": marker,
                "test": test,
                "valid": valid,
                "history": history,
                "validation_predictions": validation_rows,
                "test_predictions": test_rows,
            }
        )
        predictions[label] = {
            row["image_path"]: row["true_class"] for row in test_rows
        }

    assert classes is None
    reference = predictions[RUNS[0][0]]
    if len(reference) != int(reports[0]["test"]["n"]):
        raise ValueError("Duplicate image paths found in test predictions")
    for label, current in predictions.items():
        if current != reference:
            raise ValueError(f"Test images or labels differ for {label}")

    for report in reports:
        rows = report["test_predictions"]
        correct = sum(row["true_class"] == row["predicted_class"] for row in rows)
        if not np.isclose(correct / len(rows), report["test"]["accuracy"]):
            raise ValueError(f"Prediction accuracy does not match test metrics for {report['label']}")

    classes = class_names
    return reports, classes


def save_figure(fig: plt.Figure, stem: str, *, paper_copy: bool = True) -> None:
    for extension in ("png", "pdf", "svg"):
        output = OUTPUT / f"{stem}.{extension}"
        if extension == "png":
            save_rgb_png(fig, output, bbox_inches="tight", dpi=300)
        else:
            fig.savefig(
                output,
                bbox_inches="tight",
                facecolor=WHITE,
                edgecolor=WHITE,
                transparent=False,
            )
    if paper_copy:
        shutil.copy2(OUTPUT / f"{stem}.pdf", PAPER_FIGURES / f"{stem}.pdf")
    plt.close(fig)


def write_summary(reports: list[dict[str, Any]]) -> None:
    columns = (
        "model",
        "n_test",
        "accuracy",
        "accuracy_ci95_wilson_lower",
        "accuracy_ci95_wilson_upper",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "cross_entropy_loss",
        "ece_top_label",
        "multiclass_brier_score",
        "best_validation_epoch",
        "best_validation_macro_f1",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with SUMMARY.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for report in reports:
            test = report["test"]
            writer.writerow(
                {
                    "model": report["label"],
                    "n_test": test["n"],
                    "accuracy": test["accuracy"],
                    "accuracy_ci95_wilson_lower": test["accuracy_ci95"][0],
                    "accuracy_ci95_wilson_upper": test["accuracy_ci95"][1],
                    "balanced_accuracy": test["balanced_accuracy"],
                    "macro_f1": test["macro_f1"],
                    "weighted_f1": test["weighted_f1"],
                    "cross_entropy_loss": test["loss"],
                    "ece_top_label": test["ece_top_label"],
                    "multiclass_brier_score": test["multiclass_brier_score"],
                    "best_validation_epoch": report["history"]["best_epoch"],
                    "best_validation_macro_f1": report["history"]["best_score"],
                }
            )


def plot_test_overview(reports: list[dict[str, Any]]) -> None:
    fig, (accuracy_ax, score_ax) = plt.subplots(2, 1, figsize=(4.5, 5.8))
    y = np.arange(len(reports))

    for position, report in enumerate(reports):
        test = report["test"]
        lower, upper = test["accuracy_ci95"]
        accuracy_ax.errorbar(
            test["accuracy"],
            position,
            xerr=[[test["accuracy"] - lower], [upper - test["accuracy"]]],
            fmt=report["marker"],
            color=report["color"],
            markersize=7,
            capsize=3,
            linewidth=1.5,
        )
        score_ax.scatter(
            [test["balanced_accuracy"]],
            [position - 0.12],
            color=report["color"],
            marker="o",
            s=43,
            zorder=3,
        )
        score_ax.scatter(
            [test["macro_f1"]],
            [position + 0.12],
            color=report["color"],
            marker="s",
            s=43,
            zorder=4,
        )

    labels = [report["label"] for report in reports]
    for ax in (accuracy_ax, score_ax):
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6), [f"{value:.1f}" for value in np.linspace(0, 1, 6)])
        ax.set_axisbelow(True)

    accuracy_ax.set_title("(a) Test accuracy", loc="left")
    accuracy_ax.set_xlabel("Accuracy (95% Wilson CI)")
    score_ax.set_title("(b) Class-balanced scores", loc="left")
    score_ax.set_xlabel("Score")
    score_ax.set_ylabel("Model")
    score_ax.scatter([], [], color=GRAY, marker="o", label="Balanced accuracy")
    score_ax.scatter([], [], color=GRAY, marker="s", label="Macro-F1")
    fig.legend(
        *score_ax.get_legend_handles_labels(),
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=2,
        fontsize=7,
    )
    fig.suptitle("Held-out test performance (N = 100)", y=0.99, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96), h_pad=1.2)
    save_figure(fig, "figure_3_test_performance")


def plot_validation_score_comparison(reports: list[dict[str, Any]]) -> None:
    metric_fields = (
        ("Accuracy", "accuracy"),
        ("Macro-F1", "macro_f1"),
        ("Weighted F1", "weighted_f1"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("Top-3 accuracy", "top_3_accuracy"),
    )
    positions = np.arange(len(reports))
    width = 0.15
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for metric_index, (label, key) in enumerate(metric_fields):
        values = [report["valid"][key] for report in reports]
        ax.bar(
            positions + (metric_index - 2) * width,
            values,
            width,
            color=METRIC_COLORS[metric_index],
            label=label,
        )
    ax.set_xticks(positions, [report["label"] for report in reports], rotation=12, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Validation score")
    ax.set_title("Validation performance at the selected checkpoint")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    save_figure(fig, "model_comparison_score_metrics", paper_copy=False)


def _epoch_axis(ax: plt.Axes, reports: list[dict[str, Any]]) -> None:
    last_epoch = max(
        int(row["epoch"]) for report in reports for row in report["history"]["history"]
    )
    ax.set_xticks(range(1, last_epoch + 1))


def plot_validation_accuracy(reports: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for report in reports:
        history = report["history"]
        rows = history["history"]
        epochs = [int(row["epoch"]) for row in rows]
        values = [float(row["val_acc"]) for row in rows]
        color = report["color"]
        ax.plot(epochs, values, "o-", color=color, label=report["label"])
        best_epoch = int(history["best_epoch"])
        ax.scatter(
            [best_epoch],
            [values[best_epoch - 1]],
            marker="*",
            s=95,
            color=color,
            edgecolor=WHITE,
            linewidth=0.7,
            zorder=4,
        )
    ax.set(
        title="Validation accuracy by epoch",
        xlabel="Epoch",
        ylabel="Accuracy (%)",
    )
    _epoch_axis(ax, reports)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "model_comparison_validation_accuracy", paper_copy=False)


def plot_training_loss(reports: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for report in reports:
        rows = report["history"]["history"]
        epochs = [int(row["epoch"]) for row in rows]
        values = [float(row["train_loss"]) for row in rows]
        color = report["color"]
        ax.plot(epochs, values, "o-", color=color, label=report["label"])
    ax.set(title="Training loss by epoch", xlabel="Epoch", ylabel="Cross-entropy loss")
    _epoch_axis(ax, reports)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "model_comparison_training_loss", paper_copy=False)


def plot_training_curves(reports: list[dict[str, Any]]) -> None:
    fig, (f1_ax, loss_ax) = plt.subplots(2, 1, figsize=(4.5, 6.2))
    for report in reports:
        history = report["history"]
        rows = history["history"]
        epochs = [int(row["epoch"]) for row in rows]
        f1_ax.plot(
            epochs,
            [row["val_macro_f1"] for row in rows],
            marker=report["marker"],
            color=report["color"],
            linewidth=1.7,
            markersize=4,
            label=report["label"],
        )
        best_epoch = int(history["best_epoch"])
        best_score = float(history["best_score"])
        f1_ax.scatter(
            [best_epoch],
            [best_score],
            color=report["color"],
            marker="*",
            s=105,
            edgecolor=WHITE,
            linewidth=0.7,
            zorder=4,
        )
        loss_ax.plot(
            epochs,
            [row["train_loss"] for row in rows],
            color=report["color"],
            linewidth=1.5,
            label=f"{report['label']} train",
        )
        loss_ax.plot(
            epochs,
            [row["val_loss"] for row in rows],
            color=report["color"],
            linewidth=1.5,
            linestyle="--",
            label=f"{report['label']} validation",
        )
        loss_ax.axvline(best_epoch, color=GRAY, linestyle=":", linewidth=1)

    f1_ax.set(title="(a) Validation macro-F1", xlabel="Epoch", ylabel="Macro-F1", ylim=(0, 1))
    loss_ax.set(title="(b) Training and validation loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    _epoch_axis(f1_ax, reports)
    _epoch_axis(loss_ax, reports)
    f1_ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    loss_ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    fig.suptitle("Optimization trajectories", y=0.99, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.1)
    save_figure(fig, "figure_2_validation_learning_curves")


def plot_per_class_f1(reports: list[dict[str, Any]], classes: list[str]) -> None:
    reference = reports[0]["test"]["per_class"]
    supports = {name: int(reference[name]["support"]) for name in classes}
    fig, ax = plt.subplots(figsize=(4.5, 5.8))
    y = np.arange(len(classes))
    offsets = np.linspace(-0.2, 0.2, len(reports))

    for offset, report in zip(offsets, reports):
        scores = [report["test"]["per_class"][name]["f1-score"] for name in classes]
        ax.scatter(
            scores,
            y + offset,
            color=report["color"],
            marker=report["marker"],
            s=31,
            label=report["label"],
            zorder=3,
        )
    ax.set_yticks(y, [f"{name} (n={supports[name]})" for name in classes], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.03)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Test-set F1-score")
    ax.set_title("Per-class test F1 by model")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, "figure_5_test_per_class_f1")


def plot_calibration(reports: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color=GRAY, linewidth=1.2, label="Perfect calibration")
    for report in reports:
        bins = report["test"]["calibration_bins"]
        confidence = [float(item["confidence"]) for item in bins]
        accuracy = [float(item["accuracy"]) for item in bins]
        sizes = [22 + 3.2 * int(item["count"]) for item in bins]
        ax.plot(
            confidence,
            accuracy,
            color=report["color"],
            marker=report["marker"],
            markersize=4,
            linewidth=1.5,
            label=f"{report['label']} (ECE={report['test']['ece_top_label']:.3f})",
        )
        ax.scatter(
            confidence,
            accuracy,
            color=report["color"],
            s=sizes,
            edgecolor=WHITE,
            linewidth=0.5,
        )
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Empirical accuracy")
    ax.set_title("Test-set top-label reliability")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.text(
        0.02,
        -0.19,
        "Populated confidence bins; marker area increases with bin count.",
        transform=ax.transAxes,
        fontsize=7,
    )
    fig.tight_layout()
    save_figure(fig, "figure_4_test_calibration")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    reports, classes = collect_runs()
    write_summary(reports)
    plot_validation_score_comparison(reports)
    plot_validation_accuracy(reports)
    plot_training_loss(reports)
    plot_test_overview(reports)
    plot_training_curves(reports)
    plot_per_class_f1(reports, classes)
    plot_calibration(reports)
    print(f"Generated PNG, PDF, and SVG figures in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

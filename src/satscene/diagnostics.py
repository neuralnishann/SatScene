"""Dataset integrity and image-level exploratory diagnostics."""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .labels import IMAGE_EXTS


def _annotation_row(parts: list[str], num_classes: int) -> tuple[int | None, str]:
    """Return a usable class id and the row's YOLO format/validation status."""
    if not parts:
        return None, "malformed"

    try:
        raw_class_id = float(parts[0])
        if not math.isfinite(raw_class_id):
            return None, "invalid_class"
        class_id = int(raw_class_id)
    except (ValueError, OverflowError):
        return None, "invalid_class"

    if class_id < 0 or class_id >= num_classes or raw_class_id != class_id:
        return None, "invalid_class"

    try:
        values = np.asarray([float(value) for value in parts[1:]], dtype=float)
    except ValueError:
        return class_id, "malformed"
    if not np.isfinite(values).all():
        return class_id, "malformed"

    if len(parts) == 5:
        valid = (
            0 <= values[0] <= 1
            and 0 <= values[1] <= 1
            and 0 < values[2] <= 1
            and 0 < values[3] <= 1
        )
        return class_id, "box" if valid else "malformed"

    if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
        valid = np.all((values >= 0) & (values <= 1))
        return class_id, "polygon" if valid else "malformed"

    return class_id, "malformed"


def audit_dataset(
    root: str | Path,
    class_names: Sequence[str],
    splits: Sequence[str] = ("train", "valid", "test"),
) -> dict[str, Any]:
    """Inspect labels, image readability, image statistics, and exact duplicates.

    The dominant class and annotation ambiguity describe the existing YOLO
    object annotations; they are not a substitute for manually verified
    image-level scene labels.
    """
    root_path = Path(root)
    names = list(class_names)
    if not names:
        raise ValueError("class_names must contain at least one class")

    reports: dict[str, Any] = {}
    hashes: dict[str, list[str]] = defaultdict(list)

    for split in splits:
        image_dir = root_path / split / "images"
        label_dir = root_path / split / "labels"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")

        paths = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        )
        class_counts: Counter[int] = Counter()
        row_formats: Counter[str] = Counter()
        per_image: list[dict[str, Any]] = []
        malformed_rows: list[dict[str, Any]] = []
        missing_labels = 0
        empty_labels = 0
        invalid_class_rows = 0
        unreadable_images: list[str] = []

        for image_path in paths:
            label_path = label_dir / f"{image_path.stem}.txt"
            class_ids: list[int] = []
            if not label_path.is_file():
                missing_labels += 1
                label_status = "missing"
            else:
                text = label_path.read_text(encoding="utf-8")
                if not text.strip():
                    empty_labels += 1
                    label_status = "empty"
                else:
                    label_status = "annotated"
                    for line_number, line in enumerate(text.splitlines(), start=1):
                        parts = line.split()
                        if not parts:
                            continue
                        class_id, row_format = _annotation_row(parts, len(names))
                        row_formats[row_format] += 1
                        if row_format == "invalid_class":
                            invalid_class_rows += 1
                        elif row_format == "malformed":
                            malformed_rows.append({
                                "image": str(image_path.relative_to(root_path)),
                                "label": str(label_path.relative_to(root_path)),
                                "line": line_number,
                            })
                        if class_id is not None:
                            class_ids.append(class_id)

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                unreadable_images.append(str(image_path.relative_to(root_path)))
                per_image.append({
                    "path": str(image_path.relative_to(root_path)),
                    "dominant_class_id": None,
                    "dominant_class": None,
                    "label_status": label_status,
                    "width": None,
                    "height": None,
                    "aspect_ratio": None,
                    "brightness": None,
                    "contrast": None,
                    "sharpness": None,
                    "majority_ratio": None,
                    "label_entropy": None,
                    "annotation_count": 0,
                    "annotation_class_count": 0,
                    "majority_tied": False,
                    "annotation_distribution": [0.0] * len(names),
                    "annotation_distribution": [0.0] * len(names),
                })
                continue

            image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            hashes[image_hash].append(str(image_path.relative_to(root_path)))
            height, width = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            dominant_id = None
            majority_ratio = None
            label_entropy = None
            annotation_class_count = 0
            majority_tied = False
            annotation_distribution = np.zeros(len(names), dtype=float)
            if class_ids:
                counts = Counter(class_ids)
                dominant_id = max(class_ids, key=counts.__getitem__)
                class_counts[dominant_id] += 1
                annotation_distribution = np.zeros(len(names), dtype=float)
                for class_id, count in counts.items():
                    annotation_distribution[class_id] = count
                annotation_distribution /= annotation_distribution.sum()
                probabilities = annotation_distribution[annotation_distribution > 0]
                majority_ratio = float(probabilities.max())
                annotation_class_count = len(counts)
                majority_tied = sum(
                    count == max(counts.values()) for count in counts.values()
                ) > 1
                label_entropy = float(
                    -(probabilities * np.log(probabilities)).sum()
                )

            per_image.append({
                "path": str(image_path.relative_to(root_path)),
                "dominant_class_id": dominant_id,
                "dominant_class": (
                    names[dominant_id] if dominant_id is not None else None
                ),
                "label_status": label_status,
                "width": width,
                "height": height,
                "aspect_ratio": float(width / height),
                "brightness": float(rgb.mean()),
                "contrast": float(rgb.std()),
                "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                "majority_ratio": majority_ratio,
                "label_entropy": label_entropy,
                "annotation_count": len(class_ids),
                "annotation_class_count": annotation_class_count,
                "majority_tied": majority_tied,
                "annotation_distribution": annotation_distribution.tolist(),
            })

        image_stems = {path.stem for path in paths}
        unmatched_labels = (
            sorted(
                str(path.relative_to(root_path))
                for path in label_dir.glob("*.txt")
                if path.stem not in image_stems
            )
            if label_dir.is_dir()
            else []
        )
        total = len(paths)
        values = np.asarray(
            [class_counts.get(class_id, 0) for class_id in range(len(names))],
            dtype=float,
        )
        nonzero = values[values > 0]
        if nonzero.size:
            probabilities = nonzero / nonzero.sum()
            entropy = float(-(probabilities * np.log(probabilities)).sum())
            imbalance_ratio = float(nonzero.max() / nonzero.min())
        else:
            entropy = 0.0
            imbalance_ratio = None
        reports[split] = {
            "n_images": total,
            "n_labeled": sum(class_counts.values()),
            "missing_labels": missing_labels,
            "empty_labels": empty_labels,
            "unmatched_label_files": unmatched_labels,
            "unreadable_images": unreadable_images,
            "invalid_class_rows": invalid_class_rows,
            "malformed_rows": malformed_rows,
            "row_formats": dict(row_formats),
            "class_counts": {
                name: int(class_counts.get(class_id, 0))
                for class_id, name in enumerate(names)
            },
            "imbalance_ratio": imbalance_ratio,
            "shannon_evenness": (
                entropy / math.log(len(names)) if len(names) > 1 else 1.0
            ),
            "class_count_cv": (
                float(values.std() / values.mean()) if values.mean() else None
            ),
            "per_image": per_image,
        }

    return {
        "class_names": names,
        "splits": reports,
        "exact_duplicate_groups": [
            paths for paths in hashes.values() if len(paths) > 1
        ],
    }


def plot_dataset_audit(report: dict[str, Any]):
    """Plot class balance, training annotation ambiguity, and image statistics."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    names = report["class_names"]
    splits = report["splits"]
    train_images = [
        row for row in splits["train"]["per_image"]
        if row["dominant_class_id"] is not None
    ]
    figure, axes = plt.subplots(2, 2, figsize=(18, 12))

    x = np.arange(len(names))
    width = 0.25
    for offset, split in zip((-width, 0, width), ("train", "valid", "test")):
        counts = splits[split]["class_counts"]
        axes[0, 0].bar(
            x + offset, [counts[name] for name in names], width, label=split
        )
    axes[0, 0].set_xticks(x, names, rotation=60, ha="right")
    axes[0, 0].set_ylabel("Images")
    axes[0, 0].set_title("Dominant-label counts by supplied split")
    axes[0, 0].legend()

    for axis, key, title, ylabel in (
        (axes[0, 1], "majority_ratio", "Annotation majority ratio", "Ratio"),
        (axes[1, 0], "label_entropy", "Within-image annotation entropy", "Entropy"),
    ):
        data = [
            [
                row[key] for row in train_images
                if row["dominant_class"] == name and row[key] is not None
            ]
            for name in names
        ]
        rng = np.random.default_rng(42)
        axis.boxplot(data, showfliers=False)
        for position, values in enumerate(data, start=1):
            jitter = rng.uniform(-0.12, 0.12, size=len(values))
            axis.scatter(
                position + jitter, values, s=8, alpha=0.25, color="#345995"
            )
        axis.set_xticks(
            np.arange(1, len(names) + 1), names, rotation=60, ha="right"
        )
        axis.set_ylabel(ylabel)
        axis.set_title(f"Training {title} by dominant class")

    statistics = ("brightness", "contrast", "sharpness")
    means = []
    for name in names:
        class_means = []
        for key in statistics:
            values = [
                row[key] for row in train_images
                if row["dominant_class"] == name and row[key] is not None
            ]
            class_means.append(float(np.mean(values)) if values else np.nan)
        means.append(class_means)
    means = np.asarray(means)
    means[:, 2] = np.log1p(means[:, 2])
    centers = np.nanmean(means, axis=0)
    scales = np.nanstd(means, axis=0)
    scales[~np.isfinite(scales) | (scales == 0)] = 1.0
    standardized = (means - centers) / scales
    sns.heatmap(
        standardized,
        center=0,
        cmap="vlag",
        xticklabels=("Brightness", "Contrast", "log sharpness"),
        yticklabels=names,
        ax=axes[1, 1],
        cbar_kws={"label": "Standardized class mean"},
    )
    axes[1, 1].set_title("Exploratory image statistics by training class")

    figure.suptitle(
        "Dataset audit · image statistics are descriptive, not evidence of shortcuts"
    )
    figure.tight_layout()
    return figure

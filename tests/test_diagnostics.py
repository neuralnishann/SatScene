import cv2
import numpy as np

from satscene.diagnostics import audit_dataset


def _write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)


def test_audit_accepts_boxes_polygons_and_reports_missing_labels(tmp_path):
    image = np.full((12, 12, 3), 100, dtype=np.uint8)
    train_images = tmp_path / "train" / "images"
    train_labels = tmp_path / "train" / "labels"
    _write_image(train_images / "box.jpg", image)
    _write_image(train_images / "polygon.jpg", image + 1)
    _write_image(train_images / "unlabeled.jpg", image + 2)
    train_labels.mkdir(parents=True)
    (train_labels / "box.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "1 0.4 0.4 0.2 0.2\n"
    )
    (train_labels / "polygon.txt").write_text(
        "1 0.1 0.1 0.9 0.1 0.5 0.9\n"
    )

    report = audit_dataset(tmp_path, ["A", "B"], splits=("train",))["splits"]["train"]

    assert report["n_images"] == 3
    assert report["n_labeled"] == 2
    assert report["missing_labels"] == 1
    assert report["row_formats"] == {"box": 2, "polygon": 1}
    assert report["malformed_rows"] == []
    assert report["class_counts"] == {"A": 1, "B": 1}
    assert report["per_image"][0]["majority_ratio"] == 0.5
    assert report["per_image"][0]["majority_tied"] is True
    assert report["per_image"][1]["annotation_class_count"] == 1


def test_audit_reports_malformed_rows_and_exact_cross_split_duplicates(tmp_path):
    image = np.full((12, 12, 3), 100, dtype=np.uint8)
    for split in ("train", "valid"):
        _write_image(tmp_path / split / "images" / f"{split}.png", image)
        (tmp_path / split / "labels").mkdir(parents=True)
        (tmp_path / split / "labels" / f"{split}.txt").write_text(
            "0 0.5 0.5 0 0.2\n"
        )

    report = audit_dataset(
        tmp_path, ["A", "B"], splits=("train", "valid")
    )

    assert report["splits"]["train"]["malformed_rows"]
    assert report["splits"]["train"]["row_formats"] == {"malformed": 1}
    assert report["exact_duplicate_groups"] == [
        [
            "train/images/train.png",
            "valid/images/valid.png",
        ]
    ]

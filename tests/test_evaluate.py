import sys
from pathlib import Path

from satscene import evaluate


def test_dataset_relative_image_path_hides_local_dataset_root(tmp_path):
    dataset_root = tmp_path / "private user" / "dataset"
    image_path = dataset_root / "valid" / "images" / "scene.jpg"

    relative_path = evaluate._dataset_relative_image_path(
        str(image_path), str(dataset_root)
    )

    assert relative_path == "valid/images/scene.jpg"
    assert str(tmp_path) not in relative_path


def test_split_output_dir_uses_validation_folder_name(tmp_path):
    assert evaluate._split_output_dir(str(tmp_path), "valid") == tmp_path / "validation"
    assert evaluate._split_output_dir(str(tmp_path), "test") == tmp_path / "test"


def test_main_evaluates_three_checkpoints_to_their_run_roots(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(
        "seed: 42\n"
        "data:\n  root: data\n  img_size: 224\n"
        "model:\n  name: convnextv2_tiny.fcmae_ft_in1k\n"
        "train:\n  epochs: 1\n  batch_size: 16\n  num_workers: 0\n"
        "optim:\n  weight_decay: 0.0001\n"
        "output:\n  dir: runs/default\n",
        encoding="utf-8",
    )
    checkpoints = []
    for model in ("convnext", "swin", "dino"):
        directory = tmp_path / model
        directory.mkdir()
        checkpoint = directory / "best_model.pth"
        checkpoint.touch()
        checkpoints.append(str(checkpoint))

    calls = []
    monkeypatch.setattr(sys, "argv", [
        "satscene.evaluate",
        "--config", str(config),
        "--split", "test",
        "--checkpoints", *checkpoints,
    ])
    monkeypatch.setattr(evaluate, "best_device", lambda: "cpu")
    monkeypatch.setattr(
        evaluate,
        "_evaluate_checkpoint",
        lambda cfg, split, checkpoint, output_dir, device: calls.append(
            (split, checkpoint, output_dir, device)
        ),
    )

    evaluate.main()

    assert calls == [
        ("test", checkpoint, str(Path(checkpoint).resolve().parent), "cpu")
        for checkpoint in checkpoints
    ]

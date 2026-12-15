"""Schema checks for the shipped comparison presets and the config loader.

The presets under ``configs/comparison/`` are read by two trainers: the
comparison notebook and the package trainer. These tests pin the package
helpers to the notebook's reading of warm-up and early stopping, and fail when
a preset carries a key that one trainer would silently ignore.
"""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from satscene.config import early_stopping_patience, load_config, warmup_epochs

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "comparison"

MINIMAL = {
    "seed": 42,
    "data": {"root": "data/x", "img_size": 224},
    "model": {"name": "some-model"},
    "train": {"epochs": 1, "batch_size": 4, "num_workers": 0},
    "optim": {"weight_decay": 1.0e-4},
    "output": {"dir": "runs/x"},
}


def _presets():
    return sorted(CONFIG_DIR.glob("*.yaml"))


def _config(train=None, optim=None):
    """Minimal valid config with optional overrides for the two relevant sections."""
    cfg = deepcopy(MINIMAL)
    cfg["train"].update(train or {})
    cfg["optim"].update(optim or {})
    return cfg


def _write(tmp_path, cfg):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


def _notebook_reading(cfg):
    """How ``train_one_model`` in the comparison notebook reads a config.

    Copied from the notebook so the package helpers are pinned to it. Update
    this copy if the notebook's parsing changes.
    """
    train, optim = cfg["train"], cfg["optim"]
    warmup = int(train.get("warmup_epochs", optim.get("warmup_epochs", 0)))
    early = train.get("early_stopping", {})
    if isinstance(early, bool):
        enabled, patience = early, train.get("early_stopping_patience")
    else:
        enabled = bool(early.get("enabled", False))
        patience = early.get("patience", train.get("early_stopping_patience"))
    return warmup, (int(patience) if enabled else None)


def test_comparison_presets_exist():
    assert len(_presets()) == 3


@pytest.mark.parametrize("preset", _presets(), ids=lambda p: p.stem)
def test_every_preset_passes_schema_validation(preset):
    cfg = load_config(str(preset))
    assert cfg["output"]["dir"].startswith("runs/")
    assert int(cfg["train"]["epochs"]) >= 1
    assert float(cfg["optim"]["weight_decay"]) >= 0


@pytest.mark.parametrize("preset", _presets(), ids=lambda p: p.stem)
def test_preset_reads_the_same_for_both_trainers(preset):
    cfg = load_config(str(preset))
    assert warmup_epochs(cfg) == _notebook_reading(cfg)[0]
    assert early_stopping_patience(cfg) == _notebook_reading(cfg)[1]


@pytest.mark.parametrize(
    ("preset_name", "warmup", "patience"),
    [
        ("convnextv2_tiny", 3, 4),
        ("swinv2_tiny_window8", 3, 4),
        ("dinov2_vit_small_patch14", 1, None),
    ],
)
def test_preset_settings_match_their_documented_values(preset_name, warmup, patience):
    cfg = load_config(str(CONFIG_DIR / f"{preset_name}.yaml"))
    assert warmup_epochs(cfg) == warmup
    assert early_stopping_patience(cfg) == patience


def test_convnext_regularisation_preset_is_improved():
    cfg = load_config(str(CONFIG_DIR / "convnextv2_tiny.yaml"))
    assert cfg["train"]["balanced_sampling"] is True
    assert cfg["train"]["label_smoothing"] == 0.05
    assert float(cfg["optim"]["backbone_lr"]) == 5e-5
    assert float(cfg["optim"]["head_lr"]) == 5e-5
    assert float(cfg["optim"]["weight_decay"]) == 1e-2


def test_minimal_valid_config_loads(tmp_path):
    cfg = load_config(_write(tmp_path, _config()))
    assert cfg["seed"] == 42
    assert cfg["model"]["name"] == "some-model"


@pytest.mark.parametrize(
    ("train", "expected"),
    [
        ({"early_stopping": {"enabled": True, "patience": 4}}, 4),
        ({"early_stopping": {"enabled": True}, "early_stopping_patience": 4}, 4),
        ({"early_stopping": True, "early_stopping_patience": 2}, 2),
        ({"early_stopping": {"enabled": False, "patience": 4}}, None),
        ({"early_stopping": False}, None),
        ({}, None),
    ],
)
def test_early_stopping_forms_agree_with_the_notebook(tmp_path, train, expected):
    cfg = load_config(_write(tmp_path, _config(train=train)))
    assert early_stopping_patience(cfg) == expected == _notebook_reading(cfg)[1]


@pytest.mark.parametrize("optim", [{"warmup_epochs": 3}, {"warmup_epochs": 0}, {}])
def test_warmup_agrees_with_the_notebook(tmp_path, optim):
    cfg = load_config(_write(tmp_path, _config(optim=optim)))
    assert warmup_epochs(cfg) == _notebook_reading(cfg)[0]


def test_warmup_under_train_is_rejected_with_hint(tmp_path):
    with pytest.raises(ValueError, match="warmup_epochs belongs under 'optim:'"):
        load_config(_write(tmp_path, _config(train={"warmup_epochs": 3})))


def test_flat_patience_alone_is_rejected_with_hint(tmp_path):
    # The package trainer would stop early on this; the notebook would train on.
    with pytest.raises(ValueError, match=r"early_stopping: \{enabled: true"):
        load_config(_write(tmp_path, _config(train={"early_stopping_patience": 4})))


def test_enabled_early_stopping_requires_a_patience(tmp_path):
    with pytest.raises(ValueError, match="positive patience"):
        load_config(_write(tmp_path, _config(train={"early_stopping": {"enabled": True}})))


def test_unknown_key_inside_early_stopping_is_rejected(tmp_path):
    block = {"enabled": True, "patience": 3, "min_delta": 0.1}
    with pytest.raises(ValueError, match="train.early_stopping"):
        load_config(_write(tmp_path, _config(train={"early_stopping": block})))


@pytest.mark.parametrize(
    "augmentation",
    [{"colour_jitter_p": 0.3}, {"rotate90_p": 1.5}, {"blur_p": "low"}],
)
def test_bad_augmentation_is_rejected(tmp_path, augmentation):
    cfg = _config()
    cfg["data"]["augmentation"] = augmentation
    with pytest.raises(ValueError, match="data.augmentation"):
        load_config(_write(tmp_path, cfg))


def test_missing_required_key_is_rejected(tmp_path):
    cfg = _config()
    del cfg["output"]
    with pytest.raises(ValueError, match="output"):
        load_config(_write(tmp_path, cfg))

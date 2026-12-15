"""Configuration loading with schema validation for the CLI tools.

Two trainers read the presets under ``configs/``: the comparison notebook
(``train_one_model`` in ``notebooks/GIS_project_original.ipynb``) and the
package trainer (``train.py``). They disagreed on where some settings live, so
a key could be honoured by one trainer and silently ignored by the other:
``train.warmup_epochs`` versus ``optim.warmup_epochs``, and the nested
``train.early_stopping`` block versus the flat ``train.early_stopping_patience``.

This loader accepts one spelling per setting, the one both trainers read
identically, and rejects anything else with a targeted hint instead of
guessing. The package trainer reads the effective warm-up and early-stopping
values through :func:`warmup_epochs` and :func:`early_stopping_patience`, which
mirror the notebook, so both trainers stop and anneal the same way.

Keys read by the package trainer only (``focal_gamma``, ``label_smoothing``,
``early_stopping_min_delta``, ``optim.lr``) are still accepted; the notebook
does not use them.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import yaml

_AUGMENTATION_KEYS = ("blur_p", "color_jitter_p", "horizontal_flip_p", "rotate90_p", "vertical_flip_p")
_EARLY_STOPPING_KEYS = {"enabled", "patience"}

_ALLOWED_KEYS: Dict[str, Dict[str, set]] = {
    "data": {
        "required": {"root", "img_size"},
        "optional": {"val_split", "augmentation"},
    },
    "model": {
        "required": {"name"},
        "optional": {"pretrained"},
    },
    "train": {
        "required": {"epochs", "batch_size", "num_workers"},
        "optional": {
            "class_weighted_loss", "balanced_sampling", "loss", "selection_metric",
            "early_stopping", "early_stopping_patience", "early_stopping_min_delta",
            "focal_gamma", "label_smoothing",
        },
    },
    "optim": {
        "required": {"weight_decay"},
        "optional": {
            "lr", "backbone_lr", "head_lr", "warmup_epochs", "warmup_start_factor",
            "min_lr",
        },
    },
    "output": {
        "required": {"dir"},
        "optional": set(),
    },
}

_SECTION_HINTS = {
    ("train", "warmup_epochs"): "warmup_epochs belongs under 'optim:', not 'train:'",
    ("train", "warmup_start_factor"): "warmup_start_factor belongs under 'optim:'",
    ("train", "min_lr"): "min_lr belongs under 'optim:'",
    ("optim", "epochs"): "epochs belongs under 'train:'",
    ("optim", "batch_size"): "batch_size belongs under 'train:'",
}


def _resolve_early_stopping(train: Dict[str, Any]) -> Tuple[bool, Any]:
    """Return ``(enabled, patience)`` exactly as the comparison notebook does."""
    block = train.get("early_stopping", {})
    if isinstance(block, bool):
        return block, train.get("early_stopping_patience")
    if not isinstance(block, dict):
        raise ValueError("train.early_stopping must be a mapping or boolean")
    enabled = bool(block.get("enabled", False))
    return enabled, block.get("patience", train.get("early_stopping_patience"))


def _validate_augmentation(cfg: Dict[str, Any], path: str) -> None:
    augmentation = cfg["data"].get("augmentation")
    if augmentation is None:
        return
    if not isinstance(augmentation, dict):
        raise ValueError(f"{path}: data.augmentation must be a mapping")
    for key in sorted(augmentation):
        value = augmentation[key]
        if key not in _AUGMENTATION_KEYS:
            raise ValueError(
                f"{path}: unknown key 'data.augmentation.{key}'; "
                f"allowed keys are {list(_AUGMENTATION_KEYS)}"
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(
                f"{path}: data.augmentation.{key} must be a probability in [0, 1]; got {value!r}"
            )


def _validate_early_stopping(cfg: Dict[str, Any], path: str) -> None:
    train = cfg["train"]
    block = train.get("early_stopping", {})
    if isinstance(block, dict):
        unknown = sorted(set(block) - _EARLY_STOPPING_KEYS)
        if unknown:
            raise ValueError(
                f"{path}: unknown key(s) in 'train.early_stopping': {unknown}; "
                "allowed keys are ['enabled', 'patience']"
            )
    enabled, patience = _resolve_early_stopping(train)
    if train.get("early_stopping_patience") is not None and not enabled:
        raise ValueError(
            f"{path}: 'train.early_stopping_patience' on its own is read by the package "
            "trainer only; the comparison notebook enables early stopping solely through "
            "the 'train.early_stopping' block. Use early_stopping: {enabled: true, patience: N}."
        )
    if enabled and (patience is None or int(patience) < 1):
        raise ValueError(f"{path}: enabled early stopping requires a positive patience")


def _validate(cfg: Dict[str, Any], path: str) -> None:
    for section in ("data", "model", "train", "optim", "output"):
        if section not in cfg:
            raise ValueError(f"{path}: missing required section '{section}'")
        if not isinstance(cfg[section], dict):
            raise ValueError(f"{path}: section '{section}' must be a mapping")
    if "seed" not in cfg:
        raise ValueError(f"{path}: missing required key 'seed'")

    unknown_top = set(cfg) - {"seed", *_ALLOWED_KEYS}
    if unknown_top:
        raise ValueError(f"{path}: unknown top-level keys {sorted(unknown_top)}")

    for section, spec in _ALLOWED_KEYS.items():
        keys = set(cfg[section])
        missing = spec["required"] - keys
        if missing:
            raise ValueError(f"{path}: missing required key(s) in '{section}': {sorted(missing)}")
        unknown = keys - spec["required"] - spec["optional"]
        for key in sorted(unknown):
            hint = _SECTION_HINTS.get((section, key))
            message = f"{path}: unknown key '{section}.{key}'"
            if hint:
                message += f" -- {hint}"
            else:
                allowed = sorted(spec["required"] | spec["optional"])
                message += f"; allowed keys are {allowed}"
            raise ValueError(message)
    _validate_augmentation(cfg, path)
    _validate_early_stopping(cfg, path)


def load_config(path: str) -> Dict[str, Any]:
    """Load a training/evaluation YAML and validate its schema.

    Raises ``ValueError`` with a targeted hint for unknown or misplaced keys so
    that settings cannot be silently ignored by either trainer.
    """
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: configuration must be a YAML mapping")
    _validate(cfg, path)
    return cfg


def warmup_epochs(cfg: Dict[str, Any]) -> int:
    """Warm-up epochs from ``optim.warmup_epochs`` (``0`` when absent)."""
    return int(cfg.get("optim", {}).get("warmup_epochs", 0))


def early_stopping_patience(cfg: Dict[str, Any]) -> Optional[int]:
    """Patience of enabled early stopping, or ``None`` when it is disabled.

    Mirrors ``train_one_model`` in the comparison notebook so that both
    trainers stop at the same epoch for the same configuration. Pass a
    configuration returned by :func:`load_config`.
    """
    enabled, patience = _resolve_early_stopping(cfg["train"])
    return int(patience) if enabled else None

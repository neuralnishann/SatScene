"""Model factory and checkpoint helpers."""
from __future__ import annotations

from pathlib import Path

import torch
import timm


def checkpoint_not_found_message(path: str) -> str:
    """Explain the missing path and list checkpoints available in the local runs tree."""
    available = sorted(Path("runs").glob("*/best_model.pth"))
    lines = [f"Checkpoint not found: {path}"]
    if available:
        lines.append("Available checkpoints:")
        lines.extend(f"  - {candidate}" for candidate in available)
        lines.append("Pass one of these paths with --checkpoint.")
    else:
        lines.append(
            "No trained checkpoints were found under runs/. Train a model first, "
            "or restore its best_model.pth file."
        )
    return "\n".join(lines)


def build_model(num_classes: int, name: str = "convnext_tiny.fb_in22k_ft_in1k", pretrained: bool = True,
                img_size: int | None = None):
    """Create a pretrained feature extractor with a fresh scene-class head.

    For an image x, the backbone produces a feature vector h = f_theta(x).
    The replacement classifier maps it to K logits z = W h + b, where
    K=num_classes. Inference converts logits to class probabilities using
    softmax(z)_c = exp(z_c) / sum_j exp(z_j). ``timm.create_model`` handles the
    architecture-specific pooling and head construction; this factory does
    not implement alternate blocks or a custom mathematical approximation.
    See docs/MATHEMATICAL_METHODS.md for model-specific formulations.
    """
    kwargs = {}
    if img_size is not None and name.startswith("swinv2_"):
        # Four Swin stages reduce the input by 32. A window of 8 must divide
        # the final feature map, so window-8 models need a multiple of 256.
        if img_size % 256:
            raise ValueError(
                f"{name} requires img_size divisible by 256; got {img_size}. "
                "Use 256 for swinv2_tiny_window8_256."
            )
        kwargs["img_size"] = img_size
    elif img_size is not None and name.startswith("vit_small_patch14_dinov2"):
        kwargs["img_size"] = img_size
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes, **kwargs)


def count_params_m(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def finetuning_param_groups(
    model: torch.nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict]:
    """Split pretrained-body and classifier-head parameters for AdamW.

    Biases and one-dimensional parameters (including normalization scales) receive
    no weight decay. ``get_classifier`` is supplied by the ``timm`` model API, so
    this keeps the grouping independent of architecture-specific head names.
    """
    classifier = model.get_classifier()
    if isinstance(classifier, torch.nn.Module):
        head_ids = {id(param) for param in classifier.parameters()}
    elif isinstance(classifier, (tuple, list)):
        head_ids = {
            id(param)
            for module in classifier
            if isinstance(module, torch.nn.Module)
            for param in module.parameters()
        }
    else:
        head_ids = set()
    if not head_ids:
        raise ValueError("Could not identify classifier parameters for fine-tuning")

    buckets: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = id(param) in head_ids
        no_decay = param.ndim <= 1 or name.endswith(".bias")
        buckets.setdefault((is_head, no_decay), []).append(param)

    groups = []
    for is_head in (False, True):
        for no_decay in (False, True):
            params = buckets.get((is_head, no_decay), [])
            if not params:
                continue
            group = "head" if is_head else "backbone"
            group += "_no_decay" if no_decay else "_decay"
            groups.append({
                "params": params,
                "lr": head_lr if is_head else backbone_lr,
                "weight_decay": 0.0 if no_decay else weight_decay,
                "group_name": group,
            })
    return groups


def recipe_param_groups(
    model: torch.nn.Module,
    recipe: str,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict]:
    """Create optimizer groups for the notebook's architecture-specific ablations."""
    classifier = model.get_classifier()
    if not isinstance(classifier, torch.nn.Module):
        raise ValueError("Could not identify classifier module for the training recipe")
    head_ids = {id(parameter) for parameter in classifier.parameters()}

    if recipe == "standard":
        return finetuning_param_groups(model, backbone_lr, head_lr, weight_decay)
    if recipe == "dino_linear_probe":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in classifier.parameters():
            parameter.requires_grad_(True)
    elif recipe == "swin_partial_freeze":
        layers = getattr(model, "layers", None)
        if layers is None or len(layers) < 4:
            raise ValueError("swin_partial_freeze requires four Swin stages")
        for stage in layers[:2]:
            for parameter in stage.parameters():
                parameter.requires_grad_(False)
    elif recipe == "dino_last_blocks":
        blocks = getattr(model, "blocks", None)
        if blocks is None or len(blocks) < 2:
            raise ValueError("dino_last_blocks requires a transformer with at least two blocks")
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for block in blocks[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)
        for parameter in classifier.parameters():
            parameter.requires_grad_(True)
        for module_name in ("norm", "fc_norm"):
            module = getattr(model, module_name, None)
            if isinstance(module, torch.nn.Module):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
    elif recipe != "convnext_llrd":
        raise ValueError(f"Unknown optimizer recipe: {recipe}")

    groups: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
    rates: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in head_ids:
            group_name = "head"
            lr = head_lr
        elif recipe == "convnext_llrd":
            if name.startswith("stem."):
                group_name = "backbone_stem"
                lr = backbone_lr / 3
            elif name.startswith("stages.0."):
                group_name = "backbone_stage_0"
                lr = backbone_lr * (2 / 3)
            else:
                group_name = "backbone_body"
                lr = backbone_lr
        elif recipe == "swin_partial_freeze":
            group_name = "backbone_body"
            lr = backbone_lr
        elif recipe == "dino_last_blocks":
            group_name = "backbone_body"
            lr = backbone_lr
        else:
            group_name = "backbone_body"
            lr = backbone_lr
        no_decay = parameter.ndim <= 1 or name.endswith(".bias")
        groups.setdefault((group_name, no_decay), []).append(parameter)
        rates[group_name] = lr

    result = []
    for (group_name, no_decay), parameters in groups.items():
        result.append({
            "params": parameters,
            "lr": rates[group_name],
            "weight_decay": 0.0 if no_decay else weight_decay,
            "group_name": (
                f"{group_name}_no_decay" if no_decay else f"{group_name}_decay"
            ),
        })
    if not result:
        raise ValueError(f"Recipe {recipe!r} produced no trainable parameters")
    return result


def load_checkpoint(model: torch.nn.Module, path: str, device) -> torch.nn.Module:
    state = torch.load(path, map_location=device, weights_only=True)
    # New checkpoints include metadata; accept the original raw state dict too.
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    return model.to(device).eval()


def save_checkpoint(model: torch.nn.Module, path: str, class_names, model_name: str,
                    img_size: int) -> None:
    """Save portable weights together with the class order required at inference."""
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": list(class_names),
        "model_name": model_name,
        "img_size": int(img_size),
    }, path)


def checkpoint_metadata(path: str) -> dict:
    """Read inference metadata from a checkpoint, or return empty for legacy files."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        return {k: obj[k] for k in ("class_names", "model_name", "img_size") if k in obj}
    return {}

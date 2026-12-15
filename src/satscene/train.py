"""Training entry point requiring a model-specific configuration file.

For a minibatch of B logits z_i and class labels y_i, the default objective is
mean multiclass cross-entropy:
L = -(1/B) sum_i log softmax(z_i)[y_i]. Optional class weighting changes
each sample's contribution through its target-class weight. Validation scores
select the epoch to checkpoint; they do not estimate unseen-test performance.
See docs/MATHEMATICAL_METHODS.md for the complete objective and optimizer notes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
import timm
from torch import optim
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score, f1_score

from .config import early_stopping_patience, load_config, warmup_epochs
from .data import make_loader
from .labels import class_distribution, collect_split, inverse_frequency_weights, read_class_names
from .model import build_model, count_params_m, finetuning_param_groups, save_checkpoint
from .runtime import best_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class FocalLoss(nn.Module):
    """Multiclass focal loss; use only as a controlled imbalance experiment."""

    def __init__(self, gamma: float = 2.0, weight=None, label_smoothing: float = 0.0):
        super().__init__()
        if gamma < 0:
            raise ValueError("focal_gamma must be non-negative")
        self.gamma, self.weight, self.label_smoothing = gamma, weight, label_smoothing

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(
            logits, targets, weight=self.weight, reduction="none", label_smoothing=self.label_smoothing
        )
        return ((1 - torch.exp(-ce)).pow(self.gamma) * ce).mean()


@torch.no_grad()
def evaluate_loader(model, loader, device, criterion):
    model.eval()
    loss_sum = total = 0
    targets, predictions = [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss_sum += criterion(logits, labels).item() * labels.size(0)
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
        total += labels.size(0)
    if not total:
        raise ValueError("Validation loader is empty")
    return {
        "val_loss": loss_sum / total,
        "val_acc": 100.0 * sum(t == p for t, p in zip(targets, predictions)) / total,
        "val_macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "val_balanced_acc": balanced_accuracy_score(targets, predictions),
    }


def build_lr_scheduler(optimizer, epochs, warmup_epochs=0, warmup_start_factor=0.1, min_lr=0.0):
    """Optionally warm up, then cosine-decay over the remaining epochs."""
    if epochs < 1:
        raise ValueError("train.epochs must be at least 1")
    if warmup_epochs < 0 or warmup_epochs >= epochs:
        raise ValueError("optim.warmup_epochs must be non-negative and less than train.epochs")
    if not 0.0 < warmup_start_factor <= 1.0:
        raise ValueError("optim.warmup_start_factor must be in (0, 1]")
    if min_lr < 0:
        raise ValueError("optim.min_lr must be non-negative")

    decay_epochs = epochs - warmup_epochs
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=decay_epochs, eta_min=min_lr
    )
    if warmup_epochs == 0:
        return cosine
    warmup = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    return optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.getcwd(), stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def _dataset_digest(root: str) -> str:
    """Hash dataset label files and relative image paths, without loading images."""
    digest = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for filename in sorted(filenames):
            path = os.path.join(dirpath, filename)
            if filename.startswith("."):
                continue
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            digest.update(rel.encode("utf-8"))
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def run_environment(seed: int, cfg: dict) -> dict:
    """Compact provenance block retained in every history JSON."""
    return {
        "seed": seed,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "git_commit": _git_commit(),
        "dataset_digest_sha256": _dataset_digest(cfg["data"]["root"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="override the seed in the config")
    ap.add_argument("--output-dir", default=None, help="override the run output directory")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.output_dir is not None:
        cfg["output"]["dir"] = args.output_dir

    set_seed(cfg["seed"])
    device = best_device()
    use_amp = device.type == "cuda"
    root = cfg["data"]["root"]
    class_names = read_class_names(os.path.join(root, "data.yaml"))
    train_ix, val_ix = (collect_split(root, s) for s in ("train", cfg["data"].get("val_split", "valid")))
    if not train_ix.paths or not val_ix.paths:
        raise SystemExit(
            f"No labeled images found (train={len(train_ix.paths)}, val={len(val_ix.paths)}). "
            f"Check data.root={root!r}, split folders, and YOLO label files."
        )
    for name, ix in (("train", train_ix), ("val", val_ix)):
        if ix.skipped:
            print(f"[warn] {len(ix.skipped)} {name} images skipped (missing/empty label file)")
    print("Train class distribution:", class_distribution(train_ix.labels, class_names))

    tc, oc = cfg["train"], cfg["optim"]
    train_loader = make_loader(
        train_ix.paths, train_ix.labels, cfg["data"]["img_size"], tc["batch_size"], True,
        tc["num_workers"], augmentation=cfg["data"].get("augmentation"),
        balanced_sampling=bool(tc.get("balanced_sampling", False)), seed=cfg["seed"],
    )
    val_loader = make_loader(
        val_ix.paths, val_ix.labels, cfg["data"]["img_size"], tc["batch_size"], False,
        tc["num_workers"], seed=cfg["seed"],
    )

    model = build_model(len(class_names), cfg["model"]["name"], cfg["model"]["pretrained"],
                        img_size=cfg["data"]["img_size"]).to(device)
    print(f"Model on {device}: {count_params_m(model):.2f}M parameters")

    weight = None
    if tc.get("class_weighted_loss", False):
        weight = torch.tensor(inverse_frequency_weights(train_ix.labels, len(class_names)), dtype=torch.float, device=device)
    loss_name = tc.get("loss", "cross_entropy")
    loss_kwargs = {"weight": weight, "label_smoothing": float(tc.get("label_smoothing", 0.0))}
    if loss_name == "cross_entropy":
        criterion = nn.CrossEntropyLoss(**loss_kwargs)
    elif loss_name == "focal":
        criterion = FocalLoss(gamma=float(tc.get("focal_gamma", 2.0)), **loss_kwargs)
    else:
        raise ValueError("train.loss must be cross_entropy or focal")
    base_lr = float(oc.get("lr", 3.0e-4))
    backbone_lr = float(oc.get("backbone_lr", base_lr))
    head_lr = float(oc.get("head_lr", base_lr))
    weight_decay = float(oc["weight_decay"])
    print(
        f"Configured learning rates for {cfg['model']['name']}: "
        f"backbone={backbone_lr:.1e}, head={head_lr:.1e}"
    )
    optimizer = optim.AdamW(
        finetuning_param_groups(model, backbone_lr, head_lr, weight_decay)
    )
    scheduler = build_lr_scheduler(
        optimizer,
        epochs=int(tc["epochs"]),
        warmup_epochs=warmup_epochs(cfg),
        warmup_start_factor=float(oc.get("warmup_start_factor", 0.1)),
        min_lr=float(oc.get("min_lr", 0.0)),
    )
    scaler = GradScaler("cuda", enabled=use_amp)

    out_dir = cfg["output"]["dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    selection_metric = tc.get("selection_metric", "val_macro_f1")
    if selection_metric not in {"val_acc", "val_macro_f1", "val_balanced_acc"}:
        raise ValueError("train.selection_metric must be val_acc, val_macro_f1, or val_balanced_acc")
    stopping_patience = early_stopping_patience(cfg)
    if stopping_patience is not None and stopping_patience < 1:
        raise ValueError("train.early_stopping.patience must be positive when early stopping is enabled")
    early_stopping_min_delta = float(tc.get("early_stopping_min_delta", 0.0))
    if early_stopping_min_delta < 0:
        raise ValueError("train.early_stopping_min_delta must be non-negative")
    history, best_score, best_epoch, best_acc = [], float("-inf"), 0, 0.0
    epochs_without_improvement = 0
    epochs_completed = 0
    t0 = time.time()
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        loop = tqdm(train_loader, desc=f"epoch {epoch}/{tc['epochs']}")
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * imgs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
            loop.set_postfix(loss=f"{loss_sum/total:.4f}", acc=f"{100.*correct/total:.2f}")
        val_metrics = evaluate_loader(model, val_loader, device, criterion)
        group_lrs = {
            group["group_name"]: group["lr"] for group in optimizer.param_groups
        }
        scheduled_lrs = {}
        for group_name, group_lr in group_lrs.items():
            model_part = "head" if group_name.startswith("head_") else "backbone"
            scheduled_lrs.setdefault(model_part, group_lr)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / total,
            "train_acc": 100.0 * correct / total,
            "lr": scheduled_lrs.get("backbone", backbone_lr),
            "lr_backbone": scheduled_lrs.get("backbone", backbone_lr),
            "lr_head": scheduled_lrs.get("head", head_lr),
            "lr_groups": group_lrs,
            **val_metrics,
        }
        history.append(row)
        print(f"  val acc {row['val_acc']:.2f}% | macro-F1 {row['val_macro_f1']:.3f} "
              f"| val loss {row['val_loss']:.4f}")
        score = row[selection_metric]
        if score > best_score + early_stopping_min_delta:
            best_score, best_acc, best_epoch = score, row["val_acc"], epoch
            epochs_without_improvement = 0
            save_checkpoint(model, os.path.join(out_dir, "best_model.pth"), class_names,
                            cfg["model"]["name"], cfg["data"]["img_size"])
        else:
            epochs_without_improvement += 1
        scheduler.step()
        epochs_completed = epoch
        if stopping_patience is not None and epochs_without_improvement >= stopping_patience:
            print(
                f"Early stopping after {epoch} epochs: {selection_metric} did not "
                f"improve for {stopping_patience} consecutive epochs."
            )
            break

    training_dir = os.path.join(out_dir, "training")
    os.makedirs(training_dir, exist_ok=True)
    with open(os.path.join(training_dir, "history.json"), "w") as fh:
        json.dump({"history": history, "best_val_acc": best_acc, "best_score": best_score,
                   "selection_metric": selection_metric, "best_epoch": best_epoch,
                   "epochs_completed": epochs_completed,
                   "stopped_early": epochs_completed < int(tc["epochs"]),
                   "class_names": class_names, "seconds": time.time() - t0,
                   "environment": run_environment(cfg["seed"], cfg),
                   "config": cfg}, fh, indent=2)
    print(f"Best {selection_metric} {best_score:.4f} at epoch {best_epoch} (val acc {best_acc:.2f}%)")


if __name__ == "__main__":
    main()

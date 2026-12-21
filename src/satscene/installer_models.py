"""Download and verify the model assets required by the macOS installer."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

from huggingface_hub import hf_hub_download
from tqdm import tqdm

from .model import build_model, checkpoint_metadata, load_checkpoint

CLASSIFIER_REPO = "Zayn/SatScene"
CLASSIFIER_REVISION = "ea17f6a62533e2b1459766c8aaae704ddc44e7d6"
QWEN_REPO = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
QWEN_REVISION = "fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b"
QWEN_MODEL_DIRECTORY = Path("models/qwen2.5-vl-7b-instruct-4bit")

_DISK_RESERVE_BYTES = 512 * 1024**2
_HASH_CHUNK_BYTES = 8 * 1024**2


class ModelAssetError(RuntimeError):
    """An expected model asset could not be downloaded or verified."""


@dataclass(frozen=True)
class ModelAsset:
    label: str
    repo_id: str
    revision: str
    filename: str
    destination: Path
    size: int
    digest: str
    digest_kind: str


CLASSIFIER_ASSETS = (
    ModelAsset(
        "ConvNeXtV2-Tiny classifier",
        CLASSIFIER_REPO,
        CLASSIFIER_REVISION,
        "convnextv2_tiny/best_model.pth",
        Path("runs/convnextv2_tiny/best_model.pth"),
        111_583_257,
        "a0156a289296077a6c472917be71ceca945977b39b350151f5bb94a72f095961",
        "sha256",
    ),
    ModelAsset(
        "DINOv2 ViT-S/14 classifier",
        CLASSIFIER_REPO,
        CLASSIFIER_REVISION,
        "dinov2_vit_small/best_model.pth",
        Path("runs/dinov2_vit_small/best_model.pth"),
        86_601_537,
        "5fff9f95b48e7f2c9ce4d180dce24eaa35a1725120455fa90e8372ca8d85255b",
        "sha256",
    ),
    ModelAsset(
        "SwinV2-Tiny classifier",
        CLASSIFIER_REPO,
        CLASSIFIER_REVISION,
        "swinv2_tiny_window8/best_model.pth",
        Path("runs/swinv2_tiny_window8/best_model.pth"),
        110_439_342,
        "4ff21714c7f53e7e790d7c87fa067eced10b1cb1d2c64c1b4a870463aceb0054",
        "sha256",
    ),
)


def _qwen_asset(
    filename: str,
    size: int,
    digest: str,
    digest_kind: str = "git-sha1",
    label: str | None = None,
) -> ModelAsset:
    return ModelAsset(
        label or f"Qwen file {filename}",
        QWEN_REPO,
        QWEN_REVISION,
        filename,
        QWEN_MODEL_DIRECTORY / filename,
        size,
        digest,
        digest_kind,
    )


QWEN_ASSETS = (
    _qwen_asset("README.md", 671, "af83a30bd288f01ccca49e07b560692fe612cfda"),
    _qwen_asset("added_tokens.json", 605, "482ced4679301bf287ebb310bdd1790eb4514232"),
    _qwen_asset("chat_template.json", 1_050, "732bd68bc5427d1fb6c06a59b3bf2456b2155d24"),
    _qwen_asset("config.json", 1_660, "716640c58b6e31b6c86cf12e25978a9f578e4850"),
    _qwen_asset("merges.txt", 1_671_853, "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
    _qwen_asset(
        "model-00001-of-00002.safetensors",
        5_330_940_405,
        "f80072ac0e82a2ace0740eab995f6f9ae2623adb55e6906e21c2f8edca537803",
        "sha256",
        "Qwen weights shard 1 of 2",
    ),
    _qwen_asset(
        "model-00002-of-00002.safetensors",
        306_561_369,
        "016bd9d3596e9b824f5a527875e5830414552c950eee794e98efb44c1cd8dc6a",
        "sha256",
        "Qwen weights shard 2 of 2",
    ),
    _qwen_asset(
        "model.safetensors.index.json",
        107_528,
        "757757a2fcc2944665f9941049287bf1d4b46b86",
    ),
    _qwen_asset("preprocessor_config.json", 350, "7f3b746825e5eef53ed8ed57a91df9e86ee62c0a"),
    _qwen_asset("special_tokens_map.json", 613, "ac23c0aaa2434523c494330aeb79c58395378103"),
    _qwen_asset(
        "tokenizer.json",
        11_421_896,
        "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa",
        "sha256",
    ),
    _qwen_asset("tokenizer_config.json", 7_256, "df3a9d96759529ca1006eb6db024bbb099a97578"),
    _qwen_asset("vocab.json", 2_776_833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
)


class _InstallerTqdm(tqdm):
    """Convert tqdm updates into readable progress lines for the GUI installer."""

    def __init__(self, *args, **kwargs):
        self._last_reported_percent = -1
        super().__init__(*args, **kwargs)

    def display(self, msg: str | None = None, pos: int | None = None) -> None:
        return None

    def update(self, n: int = 1):
        result = super().update(n)
        if self.total:
            percent = min(100, int(self.n * 100 / self.total))
            milestone = percent // 10 * 10
            if milestone > self._last_reported_percent:
                print(f"DOWNLOAD_PROGRESS {self.desc}: {milestone}%", flush=True)
                self._last_reported_percent = milestone
        return result


def _digest_file(path: Path, asset: ModelAsset) -> str:
    if asset.digest_kind == "sha256":
        digest = hashlib.sha256()
    elif asset.digest_kind in {"sha1", "git-sha1"}:
        digest = hashlib.sha1()
        if asset.digest_kind == "git-sha1":
            digest.update(f"blob {asset.size}\0".encode("ascii"))
    else:
        raise ModelAssetError(f"Unsupported checksum type for {asset.label}: {asset.digest_kind}")

    processed = 0
    last_reported_percent = -1
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
            processed += len(chunk)
            percent = min(100, int(processed * 100 / asset.size))
            milestone = percent // 10 * 10
            if milestone > last_reported_percent:
                print(f"VERIFY_PROGRESS {asset.label}: {milestone}%", flush=True)
                last_reported_percent = milestone
    return digest.hexdigest()


def _asset_matches(path: Path, asset: ModelAsset) -> bool:
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    return _digest_file(path, asset) == asset.digest


def _repo_staging_directory(staging_root: Path, repo_id: str) -> Path:
    return staging_root / repo_id.replace("/", "--")


def _download_asset(asset: ModelAsset, project_root: Path, staging_root: Path) -> Path:
    staging_directory = _repo_staging_directory(staging_root, asset.repo_id)
    staging_directory.mkdir(parents=True, exist_ok=True)
    print(
        f"Downloading {asset.label} ({asset.size / 1_000_000:.1f} MB) "
        f"from {asset.repo_id}...",
        flush=True,
    )
    try:
        downloaded_path = Path(
            hf_hub_download(
                repo_id=asset.repo_id,
                filename=asset.filename,
                revision=asset.revision,
                local_dir=str(staging_directory),
                token=False,
                etag_timeout=60,
                tqdm_class=_InstallerTqdm,
            )
        )
    except Exception as error:
        raise ModelAssetError(
            f"Download failed for {asset.label} from {asset.repo_id}: {error}"
        ) from error

    actual_size = downloaded_path.stat().st_size
    if actual_size != asset.size:
        downloaded_path.unlink(missing_ok=True)
        raise ModelAssetError(
            f"{asset.label} has {actual_size:,} bytes; expected {asset.size:,}."
        )
    actual_digest = _digest_file(downloaded_path, asset)
    if actual_digest != asset.digest:
        downloaded_path.unlink(missing_ok=True)
        raise ModelAssetError(f"Checksum verification failed for {asset.label}.")

    destination = project_root / asset.destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(downloaded_path, destination)
    print(f"PASS: {asset.label} downloaded and checksum verified.", flush=True)
    return destination


def _classifier_run_directory(asset: ModelAsset) -> Path:
    return Path("runs") / asset.filename.split("/", maxsplit=1)[0]


def _validate_classifier(asset: ModelAsset, project_root: Path) -> None:
    run_directory = project_root / _classifier_run_directory(asset)
    checkpoint_path = project_root / asset.destination
    config_path = run_directory / "config.json"
    try:
        run_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelAssetError(
            f"Could not read the run configuration for {asset.label}: {error}"
        ) from error

    metadata = checkpoint_metadata(str(checkpoint_path))
    for key in ("model_name", "img_size"):
        if metadata.get(key) != run_config.get(key):
            raise ModelAssetError(
                f"{asset.label} metadata does not match {config_path.relative_to(project_root)} "
                f"for {key}."
            )
    if metadata.get("class_names") != run_config.get("class_names"):
        raise ModelAssetError(
            f"{asset.label} class labels do not match "
            f"{config_path.relative_to(project_root)}."
        )

    model = None
    try:
        model = build_model(
            num_classes=len(run_config["class_names"]),
            name=run_config["model_name"],
            pretrained=False,
            img_size=run_config["img_size"],
        )
        import torch

        load_checkpoint(model, str(checkpoint_path), torch.device("cpu"))
    except Exception as error:
        raise ModelAssetError(f"{asset.label} could not be loaded: {error}") from error
    finally:
        del model
        gc.collect()

    print(f"PASS: {asset.label} loaded and verified.", flush=True)


def _validate_qwen_bundle(project_root: Path) -> None:
    model_directory = project_root / QWEN_MODEL_DIRECTORY
    config_path = model_directory / "config.json"
    index_path = model_directory / "model.safetensors.index.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelAssetError(f"Qwen model metadata could not be read: {error}") from error
    if config.get("model_type") != "qwen2_5_vl":
        raise ModelAssetError("The downloaded Qwen config is not a Qwen2.5-VL model.")

    expected_shards = {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    if set(index.get("weight_map", {}).values()) != expected_shards:
        raise ModelAssetError("The Qwen weight index does not reference both expected shards.")

    try:
        mlx_vlm = importlib.import_module("mlx_vlm")
    except ImportError as error:
        raise ModelAssetError(
            f"Qwen weights are present, but the MLX-VLM runtime is unavailable: {error}"
        ) from error
    if not callable(getattr(mlx_vlm, "load", None)):
        raise ModelAssetError("The installed MLX-VLM package does not expose its model loader.")

    print(
        "PASS: Qwen2.5-VL weights, tokenizer, config, and MLX-VLM runtime verified. "
        "The 7B model will load into memory when first used.",
        flush=True,
    )


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def install_model_assets(project_root: Path, include_qwen: bool | None = None) -> None:
    """Install all supported classifiers and, on Apple Silicon, the local Qwen model."""
    project_root = project_root.resolve()
    if not project_root.is_dir():
        raise ModelAssetError(f"SatScene source directory does not exist: {project_root}")

    if include_qwen is None:
        include_qwen = _is_apple_silicon()
    assets = list(CLASSIFIER_ASSETS)
    if include_qwen:
        assets.extend(QWEN_ASSETS)

    print("STEP: Checking existing model files and available disk space.", flush=True)
    verified: dict[ModelAsset, bool] = {}
    missing_bytes = 0
    for asset in assets:
        destination = project_root / asset.destination
        is_valid = _asset_matches(destination, asset)
        verified[asset] = is_valid
        if is_valid:
            print(f"PASS: {asset.label} checksum already verified.", flush=True)
            continue
        if destination.exists():
            print(f"WARN: Replacing incomplete or invalid {asset.label}.", flush=True)
            destination.unlink()
        missing_bytes += asset.size

    required_bytes = missing_bytes + (_DISK_RESERVE_BYTES if missing_bytes else 0)
    available_bytes = shutil.disk_usage(project_root).free
    if available_bytes < required_bytes:
        required_gib = required_bytes / 1024**3
        available_gib = available_bytes / 1024**3
        raise ModelAssetError(
            f"Model installation needs {required_gib:.1f} GiB free; "
            f"only {available_gib:.1f} GiB is available."
        )

    staging_root = project_root.parent / ".model-download-staging"
    for index, asset in enumerate(CLASSIFIER_ASSETS, start=1):
        print(f"STEP: Installing classification model {index}/3: {asset.label}.", flush=True)
        if not verified[asset]:
            _download_asset(asset, project_root, staging_root)
        _validate_classifier(asset, project_root)

    if include_qwen:
        print(
            "STEP: Installing Qwen2.5-VL (about 5.6 GB) for Apple Silicon.",
            flush=True,
        )
        for asset in QWEN_ASSETS:
            if not verified[asset]:
                _download_asset(asset, project_root, staging_root)
        _validate_qwen_bundle(project_root)
    else:
        print("SKIP: Qwen2.5-VL requires Apple Silicon and is not installed on Intel Macs.", flush=True)

    if staging_root.exists():
        shutil.rmtree(staging_root)
    print("PASS: All supported model assets are ready for SatScene Studio.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    arguments = parser.parse_args()
    try:
        install_model_assets(arguments.project_root)
    except ModelAssetError as error:
        print(f"FAIL: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

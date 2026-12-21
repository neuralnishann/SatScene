import hashlib
from pathlib import Path

import pytest

from satscene import installer_models
from satscene.installer_models import ModelAsset, ModelAssetError, _asset_matches


def test_asset_verification_uses_git_blob_sha1(tmp_path):
    content = b'{"model_type": "test"}\n'
    path = tmp_path / "config.json"
    path.write_bytes(content)
    git_blob_sha = hashlib.sha1(
        f"blob {len(content)}\0".encode("ascii") + content
    ).hexdigest()
    asset = ModelAsset(
        label="test config",
        repo_id="test/repo",
        revision="a" * 40,
        filename="config.json",
        destination=Path(path.name),
        size=len(content),
        digest=git_blob_sha,
        digest_kind="git-sha1",
    )

    assert _asset_matches(path, asset)


def test_asset_verification_rejects_bad_size_or_digest(tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"bad")
    asset = ModelAsset(
        label="test weights",
        repo_id="test/repo",
        revision="a" * 40,
        filename="weights.bin",
        destination=Path(path.name),
        size=3,
        digest="0" * 64,
        digest_kind="sha256",
    )

    assert not _asset_matches(path, asset)

    asset = ModelAsset(
        label=asset.label,
        repo_id=asset.repo_id,
        revision=asset.revision,
        filename=asset.filename,
        destination=asset.destination,
        size=4,
        digest=asset.digest,
        digest_kind=asset.digest_kind,
    )
    assert not _asset_matches(path, asset)


def test_asset_verification_rejects_unsupported_checksum_type(tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"weights")
    asset = ModelAsset(
        label="test weights",
        repo_id="test/repo",
        revision="a" * 40,
        filename="weights.bin",
        destination=Path(path.name),
        size=7,
        digest="0" * 40,
        digest_kind="unsupported",
    )

    with pytest.raises(ModelAssetError, match="Unsupported checksum type"):
        _asset_matches(path, asset)


def test_download_asset_verifies_before_installing(tmp_path, monkeypatch):
    content = b"verified weights"
    asset = ModelAsset(
        label="test weights",
        repo_id="test/repo",
        revision="a" * 40,
        filename="weights.bin",
        destination=Path("models/weights.bin"),
        size=len(content),
        digest=hashlib.sha256(content).hexdigest(),
        digest_kind="sha256",
    )

    def fake_download(**kwargs):
        downloaded = Path(kwargs["local_dir"]) / kwargs["filename"]
        downloaded.parent.mkdir(parents=True, exist_ok=True)
        downloaded.write_bytes(content)
        return str(downloaded)

    monkeypatch.setattr(installer_models, "hf_hub_download", fake_download)
    project_root = tmp_path / "source"
    project_root.mkdir()

    installed = installer_models._download_asset(
        asset,
        project_root,
        tmp_path / "staging",
    )

    assert installed.read_bytes() == content
    assert installed == project_root / asset.destination


def test_download_asset_rejects_corrupt_download(tmp_path, monkeypatch, capsys):
    content = b"wrong bytes"
    asset = ModelAsset(
        label="test weights",
        repo_id="test/repo",
        revision="a" * 40,
        filename="weights.bin",
        destination=Path("models/weights.bin"),
        size=len(content),
        digest=hashlib.sha256(b"expected bytes").hexdigest(),
        digest_kind="sha256",
    )

    def fake_download(**kwargs):
        downloaded = Path(kwargs["local_dir"]) / kwargs["filename"]
        downloaded.parent.mkdir(parents=True, exist_ok=True)
        downloaded.write_bytes(content)
        return str(downloaded)

    monkeypatch.setattr(installer_models, "hf_hub_download", fake_download)
    project_root = tmp_path / "source"
    project_root.mkdir()

    with pytest.raises(ModelAssetError, match="Checksum verification failed"):
        installer_models._download_asset(
            asset,
            project_root,
            tmp_path / "staging",
        )

    assert not (project_root / asset.destination).exists()
    assert "PASS:" not in capsys.readouterr().out


def test_install_model_assets_skips_qwen_when_not_requested(
    tmp_path, monkeypatch, capsys
):
    content = b"test checkpoint"
    asset = ModelAsset(
        label="test classifier",
        repo_id="test/repo",
        revision="a" * 40,
        filename="test/best_model.pth",
        destination=Path("runs/test/best_model.pth"),
        size=len(content),
        digest=hashlib.sha256(content).hexdigest(),
        digest_kind="sha256",
    )

    def fake_download(download_asset, project_root, staging_root):
        destination = project_root / download_asset.destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        return destination

    monkeypatch.setattr(installer_models, "CLASSIFIER_ASSETS", (asset,))
    monkeypatch.setattr(installer_models, "_download_asset", fake_download)
    monkeypatch.setattr(installer_models, "_validate_classifier", lambda *args: None)
    monkeypatch.setattr(installer_models, "_DISK_RESERVE_BYTES", 0)

    installer_models.install_model_assets(tmp_path, include_qwen=False)

    output = capsys.readouterr().out
    assert "SKIP: Qwen2.5-VL" in output
    assert "PASS: All supported model assets are ready" in output

import sys

import pytest

from satscene import train


def test_training_cli_requires_an_explicit_model_config(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["satscene.train"])

    with pytest.raises(SystemExit) as error:
        train.main()

    assert error.value.code == 2
    assert "--config" in capsys.readouterr().err


def test_run_environment_records_provenance(tmp_path):
    (tmp_path / "data.yaml").write_text("names: [A, B]\n", encoding="utf-8")
    cfg = {"data": {"root": str(tmp_path)}}
    environment = train.run_environment(43, cfg)
    assert environment["seed"] == 43
    assert environment["python"]
    assert environment["torch"]
    assert environment["timm"]
    assert len(environment["dataset_digest_sha256"]) == 64

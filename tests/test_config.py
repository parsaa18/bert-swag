from pathlib import Path

from common import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_pretraining_config():
    config = load_config(PROJECT_ROOT / "configs" / "pretraining.yaml")

    assert config["project"]["stage"] == "pretraining"


def test_load_finetuning_config():
    config = load_config(PROJECT_ROOT / "configs" / "finetuning.yaml")

    assert config["project"]["stage"] == "finetuning"

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")

    return config


def load_pretraining_config(
    pretraining_path: str | Path,
    model_path: str | Path,
) -> dict[str, dict[str, Any]]:

    return {
        "pretraining": load_config(pretraining_path),
        "model": load_config(model_path),
    }

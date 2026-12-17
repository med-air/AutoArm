"""Locate the separately provisioned model files."""

import os
from pathlib import Path


def model_assets_dir() -> Path:
    configured = os.environ.get("SURGICALCOPILOT_MODEL_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "models"

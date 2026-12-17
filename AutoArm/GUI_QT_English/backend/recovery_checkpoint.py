"""Durable, data-only checkpoint used by manual backend recovery.

The checkpoint intentionally contains no task, motion, or SDK state.  It is
only a calibration snapshot that a new backend must validate before restoring.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping


CHECKPOINT_VERSION = 1


def checkpoint_path() -> Path:
    configured = os.environ.get("GUI_QT_RECOVERY_CHECKPOINT", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[1] / ".gui_qt_recovery_checkpoint.json"


def save_checkpoint(payload: Mapping[str, Any]) -> Path:
    """Atomically replace the last completed-calibration checkpoint."""
    path = checkpoint_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(payload)
    data["version"] = CHECKPOINT_VERSION
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
    return path


def load_checkpoint() -> dict[str, Any] | None:
    try:
        with checkpoint_path().open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        return payload if payload.get("version") == CHECKPOINT_VERSION else None
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None


def invalidate_checkpoint(reason: str) -> bool:
    path = checkpoint_path()
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    print(f"[RECOVERY_CHECKPOINT] invalidated reason={reason!r}", flush=True)
    return True

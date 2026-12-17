"""Save-only snapshots of the configuration used by one application runtime."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


_FINALIZE_LOCK = threading.Lock()


def _json_value(value: Any, *, depth: int = 0) -> Any:
    """Convert runtime option values into JSON without changing the live object."""
    if depth > 12:
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item, depth=depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item, depth=depth + 1) for item in value]
    if hasattr(value, "tolist"):
        try:
            return _json_value(value.tolist(), depth=depth + 1)
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return _json_value(value.item(), depth=depth + 1)
        except Exception:
            pass
    return repr(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_source(source: Path, destination: Path, files: dict[str, Any]) -> None:
    try:
        source = source.expanduser().resolve()
        if not source.is_file():
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        files[str(destination.relative_to(destination.parents[1]))] = {
            "source": str(source),
            "size_bytes": source.stat().st_size,
            "sha256": _sha256(source),
        }
    except Exception:
        # Snapshotting is diagnostic only and must never affect runtime control.
        return


def _copy_live_file(source: Path, destination: Path) -> None:
    try:
        source = source.expanduser().resolve()
        if source.is_file() and source != destination.resolve():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    except Exception:
        return


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        commit = result.stdout.strip()
        return commit or None
    except Exception:
        return None


def _log_sources(project_root: Path) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    try:
        from safety.csrk_logger import log_file_path

        sources["actions_log"] = Path(log_file_path())
    except Exception:
        pass
    task_status_path = Path(
        os.environ.get(
            "SURGICALCOPILOT_TASK_STATUS_FLAGS",
            os.path.join(tempfile.gettempdir(), "surgicalcopilot_task_status_flags.json"),
        )
    )
    if not task_status_path.is_absolute():
        task_status_path = project_root / task_status_path
    sources["task_status"] = task_status_path
    return sources


def _copy_logs(snapshot_dir: Path, sources: dict[str, Path]) -> None:
    log_dir = snapshot_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        destination = log_dir / (
            "surgicalcopilot_actions.log" if name == "actions_log" else "task_status_flags.json"
        )
        if name == "actions_log":
            # A live link, not a startup-only copy; keep the original log destination.
            try:
                if not destination.exists() and not destination.is_symlink():
                    destination.symlink_to(source.resolve())
            except OSError:
                _copy_live_file(source, destination)
        else:
            _copy_live_file(source, destination)
    try:
        with (log_dir / "runtime_snapshot.log").open("a", encoding="utf-8") as stream:
            stream.write(
                f"{datetime.now(timezone.utc).isoformat()} snapshot_sync "
                + " ".join(f"{name}_source={path}" for name, path in sources.items())
                + "\n"
            )
    except Exception:
        pass


def _finalize_snapshot(snapshot_dir: Path, sources: dict[str, Path]) -> None:
    with _FINALIZE_LOCK:
        _copy_logs(snapshot_dir, sources)


def create_runtime_snapshot(player_opts: Any, *, project_root: str | os.PathLike[str] | None = None) -> str | None:
    """Create a best-effort immutable config snapshot for the current runtime.

    This function only reads/copies files and serializes values. It does not
    alter ``player_opts``, logging destinations, camera settings, or task flow.
    """
    try:
        vppv_dir = Path(__file__).resolve().parents[1]
        root = Path(project_root).expanduser().resolve() if project_root else vppv_dir.parent
        archive_root = Path(
            os.environ.get("SURGICALCOPILOT_RUNTIME_RECORDS_DIR", str(root / "runtime_records"))
        ).expanduser().resolve()
        started_at = datetime.now().astimezone()
        runtime_id = f"{started_at.strftime('%Y%m%d_%H%M%S_%f')}_{os.getpid()}"
        snapshot_dir = archive_root / runtime_id
        (snapshot_dir / "config").mkdir(parents=True, exist_ok=False)
        (snapshot_dir / "metadata").mkdir(parents=True, exist_ok=True)
        files: dict[str, Any] = {}

        source_files = [
            (vppv_dir / "config" / "runtime_options.py", snapshot_dir / "config" / "runtime_options.py"),
            (vppv_dir / "config" / "config.yaml", snapshot_dir / "config" / "config.yaml"),
            (vppv_dir / "config" / "camera_sources.py", snapshot_dir / "config" / "camera_sources.py"),
            (vppv_dir / "config" / "camera_identity.py", snapshot_dir / "config" / "camera_identity.py"),
            (vppv_dir / "config" / "NDDS_QOS_PROFILES.CSROS.xml", snapshot_dir / "config" / "NDDS_QOS_PROFILES.CSROS.xml"),
            (vppv_dir / "robot_grid_positions.yaml", snapshot_dir / "config" / "robot_grid_positions.yaml"),
            (vppv_dir / "selected_corners.yaml", snapshot_dir / "config" / "selected_corners.yaml"),
            (vppv_dir / "robot_projection_data.yaml", snapshot_dir / "config" / "robot_projection_data.yaml"),
        ]
        for source, destination in source_files:
            _copy_source(source, destination, files)

        runtime_module = sys.modules.get("config.runtime_options")
        camera_dir_value = getattr(runtime_module, "CAMERA_DIR", None) if runtime_module else None
        camera_dir = Path(camera_dir_value).expanduser().resolve() if camera_dir_value else None
        if camera_dir is not None and camera_dir.is_dir():
            for source in sorted(camera_dir.iterdir()):
                name = source.name.lower()
                is_camera_parameter = name.startswith("camera_params") and source.suffix == ".py"
                is_calibration_yaml = (
                    source.suffix.lower() in {".yaml", ".yml"}
                    and (name.startswith("endoscope_calibration") or name.startswith("calibration"))
                )
                if is_camera_parameter or is_calibration_yaml:
                    _copy_source(source, snapshot_dir / "config" / "camera_calibration" / source.name, files)

        resolved = _json_value(dict(player_opts) if isinstance(player_opts, Mapping) else vars(player_opts))
        resolved_path = snapshot_dir / "config" / "resolved_runtime_options.json"
        with resolved_path.open("w", encoding="utf-8") as stream:
            json.dump(resolved, stream, indent=2, sort_keys=True, default=repr)
        files["config/resolved_runtime_options.json"] = {
            "source": "in-memory player_opts",
            "size_bytes": resolved_path.stat().st_size,
            "sha256": _sha256(resolved_path),
        }

        runtime_metadata = {
            "runtime_id": runtime_id,
            "started_at": started_at.isoformat(),
            "pid": os.getpid(),
            "python": sys.version,
            "platform": platform.platform(),
            "cwd": os.getcwd(),
            "argv": list(sys.argv),
            "git_commit": _git_commit(root),
            "camera_serial": getattr(runtime_module, "CAMERA_SN", None) if runtime_module else None,
            "camera_zoom": getattr(runtime_module, "CAMERA_ZOOM", None) if runtime_module else None,
            "camera_profile": getattr(runtime_module, "CAMERA_CALIBRATION_PROFILE", None) if runtime_module else None,
            "camera_params_path": getattr(runtime_module, "camera_params_path", None) if runtime_module else None,
            "calibration_yaml": getattr(runtime_module, "calibration_yaml", None) if runtime_module else None,
            "camera_dir": str(camera_dir) if camera_dir is not None else None,
            "files": files,
        }
        with (snapshot_dir / "metadata" / "manifest.json").open("w", encoding="utf-8") as stream:
            json.dump(_json_value(runtime_metadata), stream, indent=2, sort_keys=True, default=repr)

        log_sources = _log_sources(root)
        _copy_logs(snapshot_dir, log_sources)
        atexit.register(_finalize_snapshot, snapshot_dir, log_sources)
        print(f"[RUNTIME_SNAPSHOT] saved={snapshot_dir}", flush=True)
        return str(snapshot_dir)
    except Exception as exc:
        print(f"[RUNTIME_SNAPSHOT] skipped error={exc}", flush=True)
        return None

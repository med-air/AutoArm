"""Best-effort queued behavior and action logging to one shared file."""

from __future__ import annotations

import threading
import queue
import time
import atexit
from datetime import datetime
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional



_FILE_LOCK = threading.Lock()
_SESSION_LOG_PATH: Optional[Path] = None
_BEHAVIOR_QUEUE = queue.Queue(maxsize=2048)


def _behavior_writer():
    while True:
        item = _BEHAVIOR_QUEUE.get()
        try:
            if item is None:
                return
            level, event, detail, fields = item
            _write_file(level, event, detail, fields)
        except Exception:
            pass  # A failed record must not kill the writer or affect producers.
        finally:
            _BEHAVIOR_QUEUE.task_done()


def log_behavior(event: str, **fields) -> None:
    """Append to the shared action log without filesystem I/O on control threads."""
    try:
        fields.setdefault("occurred_at_unix", time.time())
        _BEHAVIOR_QUEUE.put_nowait(("info", event, "", fields))
    except Exception:
        pass


def hardware_identity_context(states: Optional[Any] = None) -> dict[str, Any]:
    """Return best-effort tool and camera identity from already-published state.

    This intentionally does not call ``read_system_state``. Warning/fault paths
    must remain diagnostic only and must never add another hardware read.
    """
    try:
        if states is None:
            supervisor = getattr(sys.modules.get("robot.manipulator_core"), "supervisor", None)
            states = getattr(supervisor, "psa_states", None)
        states = list(states or [])
    except Exception:
        states = []

    context: dict[str, Any] = {}
    for index, state in enumerate(states[:4], start=1):
        tool_type = getattr(state, "toolType", None)
        serial_no = getattr(state, "serialNo", None)
        camera_serial = getattr(state, "cameraSerialNo", None)
        context[f"psa{index}_tool_type"] = tool_type
        context[f"psa{index}_serial_no"] = serial_no
        if camera_serial is not None:
            context[f"psa{index}_camera_serial_no"] = camera_serial
    # PSA2 is the camera arm in this application. Keep the generic field for
    # consumers that do not need to know the arm numbering convention.
    context["camera_serial_no"] = (
        context.get("psa2_camera_serial_no") or context.get("psa2_serial_no")
    )
    return context


def extract_warning_code(message: Any) -> Optional[str]:
    """Extract an application warning identifier such as ``[PSA4_NOT_READY]``."""
    match = re.search(r"\[([A-Za-z0-9_.:-]+)\]", str(message or ""))
    return match.group(1) if match else None


def log_warning(
    message: Any,
    *,
    warning_code: Any = None,
    fault_code: Any = None,
    level: str = "warn",
    **fields: Any,
) -> None:
    """Write a warning/fault with an explicit identifier and hardware context."""
    code = warning_code if warning_code is not None else extract_warning_code(message)
    if code is None:
        code = "UNSPECIFIED_WARNING"
    fields.setdefault("warning_code", code)
    fields.setdefault("fault_code", fault_code)
    fields.update({key: value for key, value in hardware_identity_context().items() if key not in fields})
    log_action("warning_detected", str(message or ""), level=level, **fields)


def log_file_path() -> Path:
    """Return the timestamped persistent log path for this process session."""
    global _SESSION_LOG_PATH
    if _SESSION_LOG_PATH is not None:
        return _SESSION_LOG_PATH

    configured = os.environ.get("SURGICALCOPILOT_LOG_FILE", "").strip()
    project_root = Path(__file__).resolve().parents[2]
    if not configured:
        config_path = project_root / "vppv_voice" / "config" / "config.yaml"
        try:
            import yaml

            with config_path.open("r", encoding="utf-8") as stream:
                config = yaml.safe_load(stream) or {}
            configured = str((config.get("logging") or {}).get("log_file") or "").strip()
        except Exception:
            configured = ""
    if not configured:
        configured = "logs/surgicalcopilot_actions.log"
    path = Path(configured).expanduser()
    path = path.resolve() if path.is_absolute() else (project_root / path).resolve()
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    if path.suffix:
        session_name = f"{path.stem}_{timestamp}{path.suffix}"
    else:
        session_name = f"{path.name}_{timestamp}.log"
    _SESSION_LOG_PATH = path.with_name(session_name)
    return _SESSION_LOG_PATH


def _write_file(level: str, event: str, detail: str, fields: dict[str, Any]) -> None:
    try:
        path = log_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        parts = [f"[{timestamp}]", f"[{str(level or 'info').lower()}]", str(event or "action")]
        if detail:
            parts.append(str(detail))
        parts.extend(f"{key}={value}" for key, value in fields.items() if value is not None)
        with _FILE_LOCK:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(" ".join(parts) + "\n")
    except Exception:
        # A logging destination must never affect robot control or the GUI.
        pass


def log_action(event: str, detail: str = "", *, level: str = "info", node: Optional[Any] = None, **fields) -> None:
    """Keep the existing call interface; native CSRK logging is no longer used."""
    try:
        fields.setdefault("occurred_at_unix", time.time())
        _BEHAVIOR_QUEUE.put_nowait((level, event, detail, fields))
    except Exception:
        pass


def _finish_behavior_log():
    try:
        _BEHAVIOR_QUEUE.put_nowait(None)
    except queue.Full:
        pass
    _behavior_thread.join(timeout=0.5)  # Exit only; never wait in robot control.


try:
    _behavior_thread = threading.Thread(target=_behavior_writer, name="BehaviorLog", daemon=True)
    _behavior_thread.start()
    atexit.register(_finish_behavior_log)
except Exception:
    pass  # Recording must not prevent GUI initialization.

"""FastAPI app for GUI_QT - Phase 1 (system initialization).

Reuses ``RuntimeManager`` from ``vppv_voice/gui_backend/runtime_manager.py``
without modifying anything inside ``vppv_voice/``. The Qt launcher is
responsible for putting that folder on ``sys.path``; when uvicorn is invoked
some other way we fall back to inserting it here.
"""

from __future__ import annotations

import atexit
import asyncio
import base64
from contextlib import contextmanager
from functools import wraps
import json
import math
import os
import queue
import re
import select
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

# Ensure ``vppv_voice`` is importable even if uvicorn is launched directly
# (e.g. ``uvicorn backend.app:app`` instead of via run.py).
_HERE = Path(__file__).resolve().parent
_VPPV_VOICE = (_HERE.parent.parent / "vppv_voice").resolve()
if _VPPV_VOICE.is_dir() and str(_VPPV_VOICE) not in sys.path:
    sys.path.insert(0, str(_VPPV_VOICE))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config.camera_identity import (  # noqa: E402
    CAMERA_SERIAL_ENV,
    CameraNotCalibratedError,
    CameraSerialUnavailableError,
    try_configure_camera_calibration,
)
from config.model_runtime import model_assets_dir
from gui_backend.runtime_manager import (  # noqa: E402
    RuntimeManager,
    connect_arm_with_fresh_rtrk,
)
from safety.motion_limits import move_cp_limited  # noqa: E402
from safety.csrk_logger import hardware_identity_context, log_action, log_warning  # noqa: E402
from utils.calibrated_utils import (  # noqa: E402
    compute_cam_T_rcmtool,
    compute_cam_T_tool,
    read_command_cp,
    read_fresh_command_transform,
    read_measured_cp,
    read_measured_rcm,
    set_shaft_angle_reference,
)
from .connectivity_monitor import ConnectivityMonitor  # noqa: E402
from .frame_cache import LatestFrameCache
from . import emergency_diagnostics as emergency_diag
from .input_timing_api import router as input_timing_router
from .emergency_click_log import router as emergency_click_router
from utils.projection import project_camera_point
from utils.kinematic_offsets import get_arm_kinematic_offset
from utils.tool_offsets import get_installed_tool_offset, read_installed_psa4_tool_type, load_tool_thickness_offset
from .recovery_checkpoint import invalidate_checkpoint, load_checkpoint, save_checkpoint  # noqa: E402


FRONTEND_DIR = (_HERE.parent / "frontend").resolve()
INDEX_HTML = FRONTEND_DIR / "index.html"
VALID_INIT_ARMS = ("psa1", "psa2", "psa3", "psa4")
DEFAULT_INIT_ARMS = ("psa2", "psa4")
GUI_ALLOWED_RUNTIME_ARMS = ("psa2", "psa4")
PSA4_UNDER_SURGEON_CONTROL_WARNING = (
    "[PSA4_UNDER_SURGEON_CONTROL] PSA4 (arm 4) is currently under surgeon control. "
    "Switch control and release PSA4, then retry this action."
)
PSA4_NOT_READY_WARNING = (
    "[PSA4_NOT_READY] PSA4 (arm 4) is not currently Ready. "
    "Check the arm state and instrument installation, confirm PSA4 is Ready, then retry this action."
)
PSA2_NOT_READY_WARNING = (
    "[PSA2_NOT_READY] PSA2 (arm 2) is not currently Ready. "
    "Check the arm state and endoscope installation, confirm PSA2 is Ready, then retry this action."
)
PSA2_UNDER_SURGEON_CONTROL_WARNING = (
    "[PSA2_UNDER_SURGEON_CONTROL] PSA2 (arm 2) is currently under endoscope control. "
    "Release the endoscope pedal, then retry this action."
)
PSA4_CONTROL_CHECK_FAILED_WARNING = (
    "[PSA4_CONTROL_CHECK_FAILED] Could not confirm PSA2/PSA4 Ready or control state. "
    "Check system connections, arm state, and control, then retry this action."
)
PSA4_TOOL_DISCONNECTED_WARNING = (
    "[PSA4_TOOL_DISCONNECTED] The PSA4 (arm 4) instrument is disconnected. "
    "Reinstall the instrument, wait until PSA4 is Ready, then retry this action."
)
PSA4_POSE_NOT_READY_WARNING = (
    "[PSA4_POSE_NOT_READY] The PSA4 pose has not recovered yet. "
    "After reinstalling the instrument, wait until the tool pose recovers, then retry calibration."
)
PSA4_TOOL_TYPE_MISMATCH_PREFIX = "[PSA4_TOOL_TYPE_MISMATCH]"
PSA2_CAMERA_POSITION_CHANGED_PREFIX = "[PSA2_CAMERA_POSITION_CHANGED]"
GOAL_DEPTH_EXCEEDED_PREFIX = "[GOAL_DEPTH_EXCEEDED]"
STEREO_POINT_OUT_OF_VIEW_PREFIX = "[STEREO_POINT_OUT_OF_VIEW]"
PSA4_TASK_TOOL_TYPES = {
    "vessel": (41011, 41012),
    # 41004 and 41041 are both Cadiere Forceps; CSR reports either code.
    "tissue": (41004, 41041),
}
PSA4_TASK_LABELS = {
    "vessel": "vessel or bile-duct clipping",
    "tissue": "tissue grasping",
}
PSA_TOOL_TYPE_LABELS = {
    41011: "Medium Large Clip Applier",
    41012: "Large Clip Applier",
    41004: "Cadiere Forceps",
    41041: "Cadiere Forceps",
}


class CalibrationMotionWarning(RuntimeError):
    """A recoverable calibration preflight block that must not enter Page 9."""



def _parse_init_arms_from_env() -> list[str]:
    """Page 1: GUI_QT_INIT_ARMS env override; default psa2 (camera) + psa4 (tool)."""
    raw = os.environ.get("GUI_QT_INIT_ARMS", "")
    if not raw.strip():
        return list(DEFAULT_INIT_ARMS)

    arms: list[str] = []
    for item in raw.split(","):
        arm = item.strip().lower()
        if arm in GUI_ALLOWED_RUNTIME_ARMS and arm not in arms:
            arms.append(arm)
    if not arms:
        raise RuntimeError(
            "GUI_QT_INIT_ARMS did not contain any valid arms. "
            "Use a comma-separated subset of: psa2,psa4."
        )
    return arms


FIXED_INIT_ARMS = _parse_init_arms_from_env()
ARM_CONNECT_MAX_ATTEMPTS = int(os.environ.get("GUI_QT_ARM_CONNECT_MAX_ATTEMPTS", "50"))
ARM_FRESHNESS_STARTUP_TIMEOUT_SEC = float(
    os.environ.get("GUI_QT_CONNECTIVITY_ARM_STARTUP_TIMEOUT_SEC", "1.5")
)
FINAL_CONFIRMATION_RESOLVED_VISIBLE_SEC = float(
    os.environ.get("GUI_QT_FINAL_CONFIRMATION_RESOLVED_VISIBLE_SEC", "10.0")
)
CALIBRATION_MOTION_TIMEOUT_SEC = float(
    os.environ.get("GUI_QT_CALIBRATION_MOTION_TIMEOUT_SEC", "15.0")
)
LIVE_CAMERA_MAX_FRAME_AGE_SEC = max(
    0.1,
    float(os.environ.get("GUI_QT_LIVE_CAMERA_MAX_FRAME_AGE_SEC", "0.15")),
)
CAMERA_STREAM_FPS = 30.0
CAMERA_PREVIEW_MAX_SIZE = (740, 540)

app = FastAPI(title="VPPV GUI_QT", version="1.0.0.3")
app.include_router(input_timing_router)
app.include_router(emergency_click_router)
# PROCEDURE MAP (pages -> this file -> vppv_voice)
# p1 POST /api/system/init              -> _run_fixed_self_initialization -> RuntimeManager.initialize
# p2 POST /api/system/connectivity/*    -> connectivity_monitor + degrade-recover
# p3 /api/calibration/*                 -> _prepare_calibration_page, overlay, prompt-auto
# p4 POST /api/tasks/select/{task}      -> _check_psa4_available_for_ai_initialization
# p5 POST /api/tasks/points + /start    -> RuntimeManager.start_task -> VisPlayer.init_run
# p7 GET /api/navigation/route          -> _route_payload_from_status; confirm/reset-arm
# p8 POST /api/tasks/completed/reset-arm -> RuntimeManager.reset_arm
# p9 POST /api/system/emergency-stop    -> RuntimeManager.emergency_stop
# Shared status: GET /api/status -> _status_with_validation
#
# FUNCTION TRACE MAP (main operational paths)
# system_init -> RuntimeManager.initialize -> VisPlayer.__init__
# task_select/task_submit_points/task_start -> RuntimeManager.start_task
#   -> RuntimeManager._run_task -> VisPlayer.init_run -> VisPlayer.run_step
#   -> tasks.vessel/tasks.tissue -> ManipulationService
# calibration_prompt_auto -> _run_prompt_auto_calibration -> kinematics_offset update
# calibration_move_center/move_back -> Page 3 calibration motion helpers
# system_emergency_stop -> RuntimeManager.emergency_stop
#   -> safety.takeover.trigger_emergency_stop + E_evHold + task cancellation
# system_emergency_stop_clear -> _prepare_emergency_stop_return
#   -> wait for task thread -> RuntimeManager.recover_from_emergency
# system_voice_assistant/session -> RuntimeManager voice service controls
#   -> voice_assistant_loop -> handle_voice_command -> voice motion watchdog
# tasks/completed/reset-arm and tasks/reset-arm -> RuntimeManager.reset_arm


def _frontend_asset_files() -> tuple[Path, ...]:
    """HTML/JS files whose mtime stamps the GUI_QT_BUILD cache-bust token."""
    return (
        INDEX_HTML,
        FRONTEND_DIR / "connectivity_monitor.js",
        FRONTEND_DIR / "input_timing.js",
        FRONTEND_DIR / "emergency_click_log.js",
        FRONTEND_DIR / "tasks" / "vessel_clipping.js",
        FRONTEND_DIR / "tasks" / "tissue_retraction.js",
    )


def _frontend_asset_stamp() -> int:
    """Newest frontend mtime, used so Qt does not serve a stale index.html."""
    mtimes = []
    for path in _frontend_asset_files():
        mtimes.append(path.stat().st_mtime)
    return int(max(mtimes))


GUI_QT_BUILD = f"gui-qt-{_frontend_asset_stamp()}"


def _frontend_index_html() -> str:
    """Serve index.html with cache-bust query params rewritten to the current stamp."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    stamp = _frontend_asset_stamp()
    html = re.sub(
        r"/static/emergency_click_log\.js\?v=\d+",
        f"/static/emergency_click_log.js?v={stamp}",
        html,
    )
    html = re.sub(
        r"/static/input_timing\.js\?v=\d+",
        f"/static/input_timing.js?v={stamp}",
        html,
    )
    html = re.sub(
        r"/static/connectivity_monitor\.js\?v=\d+",
        f"/static/connectivity_monitor.js?v={stamp}",
        html,
    )
    html = re.sub(
        r"/static/tasks/vessel_clipping\.js\?v=\d+",
        f"/static/tasks/vessel_clipping.js?v={stamp}",
        html,
    )
    html = re.sub(
        r"/static/tasks/tissue_retraction\.js\?v=\d+",
        f"/static/tasks/tissue_retraction.js?v={stamp}",
        html,
    )
    html = re.sub(
        r"const GUI_BUILD = 'gui-qt-\d+';",
        f"const GUI_BUILD = 'gui-qt-{stamp}';",
        html,
    )
    return html


@app.middleware("http")
async def no_store_frontend_static(request: Request, call_next):
    """Log mutating API calls and disable browser caching of / and /static."""
    clearance_trace = None
    if request.method == "POST" and request.url.path == "/api/system/emergency-stop/clear":
        identifier = emergency_diag.request_id(request.headers.get("X-Emergency-Request-ID"))
        request.state.emergency_request_id = identifier
        clearance_trace = emergency_diag.Trace(identifier, "http")
        clearance_trace.stage("http_received", path=request.url.path)
    try:
        response = await call_next(request)
    except BaseException as exc:
        if clearance_trace is not None:
            clearance_trace.stage("http_exception", error=type(exc).__name__)
        raise
    finally:
        if clearance_trace is not None:
            clearance_trace.finish("handler_returned_or_raised")
    if clearance_trace is not None:
        emergency_diag.event(clearance_trace.identifier, "http_response", status=response.status_code)
    if (
        request.url.path.startswith("/api/")
        and request.url.path not in {
            "/api/log/action", "/api/debug/log",
            "/api/system/camera-serial/wait", "/api/system/init",
        }
        and request.method not in {"GET", "HEAD", "OPTIONS"}
    ):
        log_action(
            "api_action",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
        )
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response
manager = RuntimeManager()
# Serializes CSR pose/RCM reads so overlay, preflight, and motion do not interleave.
_ARM_POSE_READ_LOCK = threading.Lock()
_PSA_FAULT_LOG_LOCK = threading.Lock()
_PSA_FAULT_LOGGED_ARMS: set[str] = set()


def _read_fresh_psa_fault_states() -> Dict[str, bool]:
    """Page 2: poll supervisor isFault for psa1–psa4; log each rising edge once."""
    from robot.manipulator_core import supervisor

    with _ARM_POSE_READ_LOCK:
        refresh = getattr(supervisor, "read_system_state", None)
        if not callable(refresh):
            raise RuntimeError("Supervisor does not provide read_system_state().")
        refresh()
        states = list(getattr(supervisor, "psa_states", None) or [])
        faults = {}
        for index, state in enumerate(states[:4]):
            value = getattr(state, "isFault", False)
            if callable(value):
                value = value()
            arm_id = f"psa{index + 1}"
            is_fault = bool(value)
            faults[arm_id] = is_fault
            with _PSA_FAULT_LOG_LOCK:
                already_logged = arm_id in _PSA_FAULT_LOGGED_ARMS
                if is_fault:
                    _PSA_FAULT_LOGGED_ARMS.add(arm_id)
                else:
                    _PSA_FAULT_LOGGED_ARMS.discard(arm_id)
            if is_fault and not already_logged:
                fault_code = next(
                    (
                        getattr(state, field, None)
                        for field in ("faultCode", "faultNo", "errorCode", "errorNo")
                        if getattr(state, field, None) not in (None, "", 0)
                    ),
                    f"{arm_id.upper()}_FAULT",
                )
                identity = hardware_identity_context(states)
                state_camera_serial = getattr(state, "cameraSerialNo", None)
                identity["camera_serial_no"] = (
                    state_camera_serial
                    if state_camera_serial is not None
                    else (getattr(state, "serialNo", None) if arm_id == "psa2" else identity.get("camera_serial_no"))
                )
                log_warning(
                    f"{arm_id.upper()} reported an active fault state.",
                    warning_code=None,
                    fault_code=fault_code,
                    level="error",
                    source="psa_fault_monitor",
                    arm_id=arm_id,
                    fault_state=True,
                    tool_type=getattr(state, "toolType", None),
                    arm_serial_no=getattr(state, "serialNo", None),
                    **identity,
                )
        return faults


def _read_fresh_psa_ready_states() -> list[Any]:
    """Refresh and return supervisor PSA states for current ``isReady`` values."""
    from robot.manipulator_core import supervisor

    refresh = getattr(supervisor, "read_system_state", None)
    if not callable(refresh):
        raise RuntimeError("Supervisor does not provide read_system_state().")
    refresh()
    states = getattr(supervisor, "psa_states", None)
    if states is None:
        raise RuntimeError("Supervisor PSA states are unavailable.")
    return list(states)


def _read_current_arm_ready(arm_id: str) -> bool:
    """Return the current supervisor ``isReady`` state for one PSA arm."""
    states = _read_fresh_psa_ready_states()
    index = int(str(arm_id)[-1]) - 1
    if index < 0 or index >= len(states):
        return False
    state = states[index]
    value = getattr(state, "isReady", False)
    if callable(value):
        value = value()
    return bool(value)


def _read_fresh_psa_engaged_states() -> list[Any]:
    """Refresh and return supervisor PSA states for initialization engagement."""
    from robot.manipulator_core import supervisor

    refresh = getattr(supervisor, "read_system_state", None)
    if not callable(refresh):
        raise RuntimeError("Supervisor does not provide read_system_state().")
    refresh()
    states = getattr(supervisor, "psa_states", None)
    if states is None:
        raise RuntimeError("Supervisor PSA states are unavailable.")
    return list(states)


def _read_current_arm_engaged(arm_id: str) -> bool:
    """Return the current supervisor ``isEngaged`` state for initialization."""
    states = _read_fresh_psa_engaged_states()
    index = int(str(arm_id)[-1]) - 1
    if index < 0 or index >= len(states):
        return False
    state = states[index]
    value = getattr(state, "isEngaged", False)
    if callable(value):
        value = value()
    return bool(value)


# BEGIN CONTINUOUS_CONNECTIVITY_MONITOR
connectivity_monitor = ConnectivityMonitor(
    manager,
    selected_arms=lambda: tuple(FIXED_INIT_ARMS),
    arm_max_age_sec=float(os.environ.get("GUI_QT_CONNECTIVITY_ARM_MAX_AGE_SEC", "0.5")),
    camera_max_age_sec=float(os.environ.get("GUI_QT_CONNECTIVITY_CAMERA_MAX_AGE_SEC", "1.0")),
    camera_max_frozen_sec=float(
        os.environ.get("GUI_QT_CONNECTIVITY_CAMERA_MAX_FROZEN_SEC", "1.5")
    ),
    camera_min_contrast=float(os.environ.get("GUI_QT_CONNECTIVITY_CAMERA_MIN_CONTRAST", "2.0")),
    arm_state_reader=_read_fresh_psa_ready_states,
    psa_fault_reader=_read_fresh_psa_fault_states,
    arm_read_lock=_ARM_POSE_READ_LOCK,
    debug=os.environ.get("GUI_QT_CONNECTIVITY_DEBUG", "1").strip().lower()
    not in {"0", "false", "no", "off"},
)
# END CONTINUOUS_CONNECTIVITY_MONITOR
_SYSTEM_ACTION_LOCK = threading.Lock()
_EMERGENCY_RECOVERY_ACTIVE = threading.Event()
_EMERGENCY_RETURN_STATE_LOCK = threading.Lock()
_EMERGENCY_RETURN_STATE: Dict[str, Any] = {
    "active": False,
    "emergency_return_prepared": False,
    "emergency_return_in_progress": False,
    "error": None,
}
_EMERGENCY_STATUS_CACHE_LOCK = threading.Lock()
_EMERGENCY_STATUS_CACHE: Optional[Dict[str, Any]] = None
_INITIALIZATION_STATE_READING = False
_TASK_ABANDON_LOCK = threading.Lock()
_FINAL_CONFIRMATION_RESET_LOCK = threading.Lock()
_TAKEOVER_HARDWARE_POLL_LOCK = threading.Lock()
_CONNECTIVITY_FAILURE_LOCK = threading.Lock()
_TAKEOVER_HARDWARE_LAST_POLL = 0.0
# Fastest the /api/status path may start another PSA ready/RCM hardware poll.
_TAKEOVER_HARDWARE_POLL_INTERVAL_SEC = 0.050
_TAKEOVER_HARDWARE_POLL_THREAD: threading.Thread | None = None
_CONNECTIVITY_SAFETY_FAILURE: Dict[str, Any] = {
    "active": False,
    "message": None,
    "failures": [],
    "reported_at": 0.0,
}
_LAST_CAMERA_VALIDATION: Dict[str, Any] = {
    "checked": False,
    "camera_frames_ready": False,
    "camera_validation_detail": "Camera validation has not been run yet.",
}
_FIXED_INIT_SERVICES_ALLOWED = False
_FIXED_INIT_ARM_CONNECTION: Optional[Dict[str, bool]] = None
_CALIBRATION_MOTION_LOCK = threading.Lock()
_CALIBRATION_CENTER_POSE_LOCK = threading.Lock()
_CALIBRATION_CENTER_POSE: Dict[str, Any] = {
    "available": False,
    "center_reached": False,
    "restart_required": False,
    "prompt_complete": False,
    "calibration_complete": False,
    "arm_id": None,
    "saved_pose": None,
    "moved_at": None,
    "motion_started": False,
}
_SCREW_LOCALIZATION_DIR = _VPPV_VOICE / "tool screw localization"
_SCREW_TOOL_TYPE_MODELS = {
    41011: "mlca",
    41012: "lca",
    41004: "cadier",
    41041: "cadier",
}
_SCREW_DETECTOR_LOCK = threading.Lock()
_SCREW_DETECTOR_PROCESS: subprocess.Popen | None = None
_CALIBRATION_CAMERA_POSE_LOCK = threading.Lock()
_CALIBRATION_CAMERA_POSE_STATE: Dict[str, Dict[str, Any]] = {}
_OVERLAY_POSE_CACHE_LOCK = threading.Lock()
_OVERLAY_POSE_CACHE: Dict[str, Any] = {}
_OVERLAY_PROJECTION_CACHE_LOCK = threading.Lock()
_OVERLAY_PROJECTION_CACHE: Dict[str, Any] = {}
_CAMERA_OVERLAY_FRAME_LOCK = threading.Lock()
_CAMERA_OVERLAY_FRAME_CACHE: Dict[str, Any] = {}
_OVERLAY_WORKER_STATE_LOCK = threading.Lock()
_OVERLAY_WORKER_THREAD: threading.Thread | None = None
_OVERLAY_WORKER_STOP = threading.Event()
_OVERLAY_WORKER_MODES: dict[str, float] = {}


@contextmanager
def _bounded_lock(lock, timeout_sec: float, label: str):
    """Bound shared-state waits, including camera reads and emergency recovery."""
    if not lock.acquire(timeout=max(0.0, float(timeout_sec))):
        raise RuntimeError(f"{label} lock timed out.")
    try:
        yield
    finally:
        lock.release()
_CAMERA_STREAM_LOG_LOCK = threading.Lock()
_CAMERA_STREAM_LAST_LOG: Dict[str, float] = {}
_TASK_SELECTION_LOCK = threading.Lock()
_TASK_SELECTION: Dict[str, Any] = {
    "selected_task": None,
    "task_selection_pending": False,
    "task_selection_started_at": None,
    "task_selection_client_id": None,
    "task_abandoned_at": None,
    "runtime_task_started_at": None,
    "runtime_task_client_id": None,
}
_ABANDONED_SELECTION_IDS: set[str] = set()
_TASK_CONFIRMATION_LOCK = threading.Lock()
_TASK_CONFIRMATION_STATE: Dict[str, Any] = {
    "reached": False,
    "awaiting": False,
    "task_name": None,
    "requested_at": 0.0,
    "source": None,
    "resolved_at": 0.0,
    "resolution": None,
    "visible_until": 0.0,
}
_NAV_ROUTE_LOG_LOCK = threading.Lock()
_NAV_ROUTE_LAST_LOG: Dict[str, Any] = {
    "signature": None,
    "logged_at": 0.0,
}
_STATUS_DEBUG_LOG_LOCK = threading.Lock()
_STATUS_DEBUG_LAST_LOG: Dict[str, Any] = {
    "signature": None,
    "logged_at": 0.0,
}

TASK_POINT_PROMPTS: Dict[str, Dict[str, Any]] = {
    "tissue": {
        "initial": "Task 'tissue' selected; choose the tissue grasp center, confirm radius, then choose the retraction direction on Page 5.",
        "active": "Select tissue grasp center, confirm radius, then right-click the retraction direction on Page 5.",
        "submitted": "Submitted tissue grasp center, radius, and direction to runtime task.",
        "queued": "Queued tissue grasp center, radius, and direction; waiting for runtime point picker.",
    },
    "vessel": {
        "initial": "Task 'vessel' selected; choose the vessel center point, then the vessel direction point on Page 5.",
        "active": "Select vessel center point, then vessel direction point on Page 5.",
        "submitted": "Submitted vessel center and direction points to runtime task.",
        "queued": "Queued vessel points; waiting for runtime point picker.",
    },
}


class CalibrationPoint(BaseModel):
    x: float
    y: float


class PromptAutoCalibrationRequest(BaseModel):
    left: CalibrationPoint
    right: CalibrationPoint
    threshold_px: float = 1.0
    persist: bool = False


class TaskPointSelection(BaseModel):
    points: list[CalibrationPoint]
    radius_px: Optional[float] = None
    frame_width: Optional[float] = None
    frame_height: Optional[float] = None
    client_run_id: Optional[str] = None
    frame_version: Optional[int] = None
    expires_at: Optional[float] = None


class TaskStartRequest(BaseModel):
    client_run_id: Optional[str] = None
    selection_client_id: Optional[str] = None


class TaskAbandonRequest(BaseModel):
    task: Optional[str] = None
    selection_client_id: Optional[str] = None
    runtime_task_started_at: Optional[float] = None
    runtime_task_client_id: Optional[str] = None


class TaskSelectRequest(BaseModel):
    selection_client_id: Optional[str] = None


class EmergencyStopClearRequest(BaseModel):
    origin_page: Optional[str] = None


class DashboardSettingsRequest(BaseModel):
    trajectory_visualization_mode: str = "None"
    vlm_enable: bool = False
    keyboard_control: bool = True
    save_audio_data: bool = False
    segmentation_model: str = "sam2s"
    task_confirmation_enabled: bool = True
    task_confirmation_timeout_seconds: float = 0.0
    task_confirmation_on_timeout: str = "proceed"
    voice_responses_enabled: bool = True
    voice_assistant_enabled: bool = True
    restart_background_services: bool = True


class SegmentationBackendRequest(BaseModel):
    backend: str
    save_default: bool = False


class ServiceEnabledRequest(BaseModel):
    enabled: bool


class DebugLogRequest(BaseModel):
    label: str
    payload: Dict[str, Any] = {}


class CameraSerialWaitRequest(BaseModel):
    timeout_sec: float = 2.0


class ConnectivityFailureReport(BaseModel):
    message: str = "Connectivity failure detected."
    failures: list[Dict[str, Any]] = []


class _WebTaskPointHook:
    """Bridge runtime SetPoints() calls into the browser Page 5 point picker."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._event = threading.Event()
        self._points: list[list[int]] | None = None
        self._pending_selection: tuple[list[CalibrationPoint], float | None, float | None, float | None] | None = None
        self._radius_px: int | None = None
        self.active = False
        self.window_name = ""
        self.frame_width = 0
        self.frame_height = 0
        self._frame_jpeg: bytes | None = None
        self._frame_version = 0
        self.message = "Task point picker is idle."
        self.error: str | None = None

    def __call__(self, windowname, img, temp_img, scale, w, h):
        """Block VisPlayer.SetPoints until Page 5 POSTs /api/tasks/points."""
        with self._lock:
            self._points = None
            self._radius_px = None
            self._event.clear()
            self.active = True
            self.window_name = str(windowname or "Goal Selection")
            self.frame_width = int(w)
            self.frame_height = int(h)
            self._frame_jpeg = self._encode_frame_jpeg(img)
            self._frame_version += 1
            self.message = "Waiting for Page 5 point selection."
            self.error = None
            if self._pending_selection is not None:
                points, frame_width, frame_height, radius_px = self._pending_selection
                self._points = self._scale_points(points, frame_width, frame_height)
                self._radius_px = self._scale_radius(radius_px, frame_width, frame_height)
                self._pending_selection = None
                self.message = f"Using {len(self._points)} point(s) already submitted from Page 5."
                self._event.set()

        self._event.wait()

        with self._lock:
            points = self._points
            radius_px = self._radius_px
            self.active = False
            if not points:
                self.message = "Point selection cancelled."
                return None
            self.message = f"Received {len(points)} point(s) from Page 5."

        if radius_px is not None:
            try:
                from visual_parser.camera_utils import set_last_sample_radius_px

                set_last_sample_radius_px(radius_px)
            except Exception:
                pass
        return points

    def _encode_frame_jpeg(self, img) -> bytes | None:
        """JPEG-encode the frozen Page 5 picker frame for /api/tasks/point-picker/frame."""
        try:
            import cv2
            import numpy as np

            frame = img
            if frame is None:
                return None
            if getattr(frame, "dtype", None) != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            preview_scale = min(
                1.0,
                CAMERA_PREVIEW_MAX_SIZE[0] / float(frame.shape[1]),
                CAMERA_PREVIEW_MAX_SIZE[1] / float(frame.shape[0]),
            )
            if preview_scale < 1.0:
                frame = cv2.resize(
                    frame,
                    (int(round(frame.shape[1] * preview_scale)), int(round(frame.shape[0] * preview_scale))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                return None
            return encoded.tobytes()
        except Exception as exc:
            self.error = f"Failed to encode point-picker frame: {exc}"
            return None

    def frame_jpeg(self) -> bytes:
        """Return the last encoded Page 5 picker JPEG, or raise if SetPoints has not started."""
        with self._lock:
            frame = self._frame_jpeg
        if frame is None:
            raise RuntimeError("Task point-picker frame is not ready.")
        return frame

    def _scale_points(
        self,
        points: list[CalibrationPoint],
        frame_width: float | None,
        frame_height: float | None,
    ) -> list[list[int]]:
        """Map browser pixels onto the runtime SetPoints image size."""
        target_w = max(1, int(self.frame_width or 1))
        target_h = max(1, int(self.frame_height or 1))
        source_w = max(1.0, float(frame_width or target_w))
        source_h = max(1.0, float(frame_height or target_h))
        scaled: list[list[int]] = []
        for point in points:
            x = int(round(float(point.x) * target_w / source_w))
            y = int(round(float(point.y) * target_h / source_h))
            scaled.append([
                min(max(x, 0), target_w - 1),
                min(max(y, 0), target_h - 1),
            ])
        return scaled

    def _scale_radius(
        self,
        radius_px: float | None,
        frame_width: float | None,
        frame_height: float | None,
    ) -> int | None:
        """Scale the vessel sample radius the same way as the clicked pixels."""
        if radius_px is None:
            return None
        target_w = max(1, int(self.frame_width or 1))
        target_h = max(1, int(self.frame_height or 1))
        source_w = max(1.0, float(frame_width or target_w))
        source_h = max(1.0, float(frame_height or target_h))
        scale = min(target_w / source_w, target_h / source_h)
        return max(1, int(round(float(radius_px) * scale)))

    def submit(
        self,
        points: list[CalibrationPoint],
        frame_width: float | None,
        frame_height: float | None,
        radius_px: float | None,
    ) -> Dict[str, Any]:
        """Page 5 POST /api/tasks/points: wake SetPoints, or queue if the runtime is not waiting yet."""
        with self._lock:
            if not self.active:
                self._pending_selection = (points, frame_width, frame_height, radius_px)
                self.message = f"Queued {len(points)} point(s); waiting for runtime SetPoints()."
                self.error = None
                return self.status()
            scaled = self._scale_points(points, frame_width, frame_height)
            self._points = scaled
            self._radius_px = self._scale_radius(radius_px, frame_width, frame_height)
            self.message = f"Submitted {len(scaled)} point(s) to runtime task."
            self.error = None
            self._event.set()
            return self.status()

    def reset(self, message: str = "Task point picker is idle.") -> None:
        """Unblock a waiting SetPoints call and forget queued Page 5 clicks."""
        with self._lock:
            self._event.set()
            self._points = None
            self._pending_selection = None
            self._radius_px = None
            self.active = False
            self.window_name = ""
            self.frame_width = 0
            self.frame_height = 0
            self._frame_jpeg = None
            self._frame_version += 1
            self.message = message
            self.error = None

    def status(self) -> Dict[str, Any]:
        """Page 5 poll fields: whether SetPoints is waiting and a picker frame exists."""
        with self._lock:
            return {
                "task_point_picker_active": self.active,
                "task_point_picker_ready_for_page5": self.active,
                "task_point_picker_window": self.window_name,
                "task_point_picker_frame_width": self.frame_width,
                "task_point_picker_frame_height": self.frame_height,
                "task_point_picker_has_frame": self._frame_jpeg is not None,
                "task_point_picker_frame_version": self._frame_version,
                "task_point_picker_message": self.message,
                "task_point_picker_error": self.error,
            }


_TASK_POINT_HOOK = _WebTaskPointHook()
_TASK_POINT_SUBMISSION_LOCK = threading.Lock()


class _WebTaskVisualizationHook:
    """Publish runtime task visualization frames for the Page 7 monitor."""

    def __init__(self) -> None:
        from safety.trajectory_confirmation import TrajectoryConfirmationGate

        self._trajectory_confirmation = TrajectoryConfirmationGate()
        self._lock = self._trajectory_confirmation.lock
        self._continue_event = self._trajectory_confirmation.event
        self._jpeg: bytes | None = None
        self.active = False
        self.kind = ""
        self.window_name = ""
        self.message = "Task visualization is idle."
        self.error: str | None = None
        self.updated_at: float | None = None
        self.overlay: Dict[str, Any] = {}
        self._pointcloud_preview = None
        self.rejected = False
        self._voice_player = None

    def reset(self) -> None:
        """Drop the Page 7 preview JPEG and unblock a waiting continue/reject."""
        with self._lock:
            self._jpeg = None
            self.active = False
            self.kind = ""
            self.window_name = ""
            self.message = "Task visualization is idle."
            self.error = None
            self.updated_at = None
            self.overlay = {}
            self._pointcloud_preview = None
            self.rejected = False
            self._trajectory_confirmation.reset()
            self._voice_player = None

    def _store_image(self, kind: str, window_name: str, image, overlay: Optional[Dict[str, Any]] = None, pointcloud_preview=None) -> None:
        """Encode one runtime preview image for Page 7 and wait for confirm/reject."""
        import cv2
        import numpy as np

        img = np.asarray(image)
        if img.ndim != 3 or img.shape[2] != 3:
            raise RuntimeError("Visualization image must be HxWx3.")
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        preview_scale = min(
            1.0,
            CAMERA_PREVIEW_MAX_SIZE[0] / float(img.shape[1]),
            CAMERA_PREVIEW_MAX_SIZE[1] / float(img.shape[0]),
        )
        if preview_scale < 1.0:
            img = cv2.resize(
                img,
                (int(round(img.shape[1] * preview_scale)), int(round(img.shape[0] * preview_scale))),
                interpolation=cv2.INTER_AREA,
            )

        ok, encoded = cv2.imencode(".jpg", img)
        if not ok:
            raise RuntimeError("Task visualization JPEG encoding failed.")

        with self._lock:
            self._jpeg = encoded.tobytes()
            self.active = True
            self.kind = str(kind or "preview")
            self.window_name = str(window_name or "Task Visualization")
            self.message = f"{self.kind.upper()} task visualization is ready on Page 7."
            self.error = None
            self.updated_at = time.time()
            self.overlay = overlay or {}
            self._pointcloud_preview = pointcloud_preview
            self.rejected = False
            self._trajectory_confirmation.open()
            player = getattr(manager.rt, "player", None)
            self._voice_player = player
            if player is not None:
                player._trajectory_confirmation = self._trajectory_confirmation

    def _wait_for_browser_continue(self) -> bool:
        """Wait for button or wake-word approval; cancellation still aborts the preview."""
        with self._lock:
            if not self.active:
                return False
            self.message = "Trajectory is ready on Page 7; waiting for execution confirmation."
        while True:
            self._continue_event.wait(0.05)
            with self._lock:
                if not self.active:
                    return False
                player = self._voice_player
                if player is not None and (
                    player._task_cancel_event.is_set() or manager.rt.state == "emergency_stop"
                ):
                    self.rejected = True
                    self._trajectory_confirmation.cancel()
                if self._continue_event.is_set():
                    accepted = self._trajectory_confirmation.context[1] is True
                    self.active = False
                    self.message = (
                        "Trajectory confirmed on Page 7; runtime may continue."
                        if accepted
                        else "Trajectory rejected on Page 7; returning to point selection."
                    )
                    self._voice_player = None
                    return accepted

    def continue_runtime(self, preview_id: str) -> Dict[str, Any]:
        """Page 7 button uses the same one-shot confirmation as speech."""
        with self._lock:
            if not self.active or self._jpeg is None:
                raise RuntimeError("No active task visualization is waiting for confirmation.")
            if self._voice_player is not None:
                from interaction.voice_service import confirm_trajectory_once

                confirm_trajectory_once(self._voice_player, preview_id=preview_id)
            else:
                self._trajectory_confirmation.confirm(preview_id)
            self.rejected = False
        return self.status()

    def reject_runtime(self, preview_id: str) -> Dict[str, Any]:
        """Page 7 Reselect: abort the preview and send the operator back to Page 5."""
        with self._lock:
            if (not self.active or self._jpeg is None
                    or (self._voice_player is not None
                        and self._voice_player._task_cancel_event.is_set())):
                raise RuntimeError("No active task visualization is waiting for rejection.")
            self._trajectory_confirmation.reject(preview_id)
            self.rejected = True
        return self.status()

    def frame_jpeg(self) -> bytes:
        """JPEG of the last RGB/depth/seg preview shown on Page 7."""
        with self._lock:
            if self._jpeg is None:
                raise RuntimeError("No task visualization frame is available yet.")
            return self._jpeg

    def status(self) -> Dict[str, Any]:
        """Page 7 poll: preview ready, overlay metadata, waiting-for-confirm flag."""
        with self._lock:
            return {
                "task_visualization_active": self.active,
                "task_visualization_kind": self.kind,
                "task_visualization_window": self.window_name,
                "task_visualization_message": self.message,
                "task_visualization_error": self.error,
                "task_visualization_has_frame": self._jpeg is not None,
                "task_visualization_updated_at": self.updated_at,
                "task_visualization_overlay": self.overlay,
                "task_visualization_rejected": self.rejected,
                "task_visualization_preview_id": self._trajectory_confirmation.context[0],
                "task_visualization_waiting_confirmation": self.active and self._trajectory_confirmation.pending,
                "task_visualization_accepted": self._trajectory_confirmation.context[1] is True and not self.rejected,
            }

    def _project_point(self, point, intrinsics_matrix, distortion_coeffs=None):
        """Project a camera-frame 3D point to pixels for the Page 7 waypoint overlay."""
        return project_camera_point(point, intrinsics_matrix, distortion_coeffs)

    def _build_2d_overlay_metadata(self, payload: Dict[str, Any], image) -> Dict[str, Any]:
        """Scale planned waypoints from the color image onto the Page 7 preview JPEG."""
        import numpy as np

        img = np.asarray(image)
        color = np.asarray(payload.get("color_img"))
        if img.ndim < 2 or color.ndim < 2:
            return {}
        image_h, image_w = img.shape[:2]
        color_h, color_w = color.shape[:2]
        if image_w <= 0 or image_h <= 0 or color_w <= 0 or color_h <= 0:
            return {}

        scale_x = float(image_w) / float(color_w)
        scale_y = float(image_h) / float(color_h)
        intrinsics = payload.get("intrinsics_matrix")
        distortion = payload.get("distortion_coeffs")

        def project(point):
            return self._project_point(point, intrinsics, distortion)

        raw_waypoints = payload.get("waypoints_cam_frame")
        if raw_waypoints is None:
            raw_waypoints = []
        raw_rotations = payload.get("waypoints_rotations")
        if raw_rotations is None:
            raw_rotations = []
        failed_position_set = {
            str(name) for name in (payload.get("failed_positions") or [])
        }
        unreachable_index_set = set()
        for index in (payload.get("unreachable_indices") or []):
            if isinstance(index, bool) or index is None:
                continue
            try:
                unreachable_index_set.add(int(index))
            except (TypeError, ValueError):
                continue
        waypoints = []
        waypoint_camera_points = []

        for index, raw_point in enumerate(raw_waypoints):
            try:
                point = np.asarray(raw_point, dtype=float).reshape(-1)[:3]
            except Exception:
                continue
            if point.shape[0] < 3 or not np.all(np.isfinite(point)):
                continue
            waypoint_camera_points.append(point)

            uv_orig = project(point)
            item: Dict[str, Any] = {
                "index": index,
                "camera": [float(point[0]), float(point[1]), float(point[2])],
                "valid": False,
                "reachable": index not in unreachable_index_set,
            }
            if uv_orig is not None:
                u_orig, v_orig = uv_orig
                u = u_orig * scale_x
                v = v_orig * scale_y
                in_frame = 0 <= u_orig < color_w and 0 <= v_orig < color_h
                item.update({
                    "u": float(u),
                    "v": float(v),
                    "u_original": float(u_orig),
                    "v_original": float(v_orig),
                    "in_frame": bool(in_frame),
                    "valid": True,
                })
                if index < len(raw_rotations) and raw_rotations[index] is not None:
                    try:
                        rot = np.asarray(raw_rotations[index], dtype=float)
                    except Exception:
                        rot = None
                    if rot is not None and rot.shape == (3, 3) and np.all(np.isfinite(rot)):
                        axes = []
                        for axis_index, axis_name in enumerate(("x", "y", "z")):
                            axis_vec = rot[:, axis_index].astype(float)
                            norm = float(np.linalg.norm(axis_vec))
                            if norm <= 1e-9:
                                continue
                            end_uv = project(point + 0.01 * axis_vec / norm)
                            if end_uv is None:
                                continue
                            axes.append({
                                "axis": axis_name,
                                "u": float(u),
                                "v": float(v),
                                "u2": float(end_uv[0] * scale_x),
                                "v2": float(end_uv[1] * scale_y),
                            })
                        if axes:
                            item["orientation_axes"] = axes

            waypoints.append(item)

        tool = None
        tool_camera_point = None
        tool_position = payload.get("tool_position_cam")
        if tool_position is not None:
            try:
                tool_point = np.asarray(tool_position, dtype=float).reshape(-1)[:3]
            except Exception:
                tool_point = None
            if tool_point is not None and tool_point.shape[0] >= 3 and np.all(np.isfinite(tool_point)):
                tool_camera_point = tool_point
                uv_tool = project(tool_point)
                if uv_tool is not None:
                    tool = {
                        "u": float(uv_tool[0] * scale_x),
                        "v": float(uv_tool[1] * scale_y),
                        "u_original": float(uv_tool[0]),
                        "v_original": float(uv_tool[1]),
                        "camera": [float(tool_point[0]), float(tool_point[1]), float(tool_point[2])],
                        "in_frame": bool(0 <= uv_tool[0] < color_w and 0 <= uv_tool[1] < color_h),
                    }

        projected_path = []
        # Solid overlay path is planned waypoints only (pre-grasp -> grasp).
        # RL policy steps are projected as blue dots, not a dashed connector.
        path_camera_points = list(waypoint_camera_points)
        for segment_index, (start, end) in enumerate(zip(path_camera_points, path_camera_points[1:])):
            distance = float(np.linalg.norm(end - start))
            sample_count = max(2, int(np.ceil(distance / 0.002)) + 1)
            for sample_index, alpha in enumerate(np.linspace(0.0, 1.0, sample_count)):
                if segment_index > 0 and sample_index == 0:
                    continue
                uv_orig = project(start + alpha * (end - start))
                if uv_orig is None:
                    continue
                projected_path.append({
                    "u": float(uv_orig[0] * scale_x),
                    "v": float(uv_orig[1] * scale_y),
                    "u_original": float(uv_orig[0]),
                    "v_original": float(uv_orig[1]),
                })

        rl_waypoints = []
        for index, raw_point in enumerate(payload.get("rl_waypoints_cam_frame") or []):
            try:
                point = np.asarray(raw_point, dtype=float).reshape(-1)[:3]
            except Exception:
                continue
            if point.shape[0] < 3 or not np.all(np.isfinite(point)):
                continue
            uv_orig = project(point)
            item = {
                "index": index,
                "camera": [float(point[0]), float(point[1]), float(point[2])],
                "valid": False,
                "reachable": f"rl[{index}]" not in failed_position_set,
            }
            if uv_orig is not None:
                u_orig, v_orig = uv_orig
                item.update({
                    "u": float(u_orig * scale_x),
                    "v": float(v_orig * scale_y),
                    "u_original": float(u_orig),
                    "v_original": float(v_orig),
                    "in_frame": bool(0 <= u_orig < color_w and 0 <= v_orig < color_h),
                    "valid": True,
                })
            rl_waypoints.append(item)

        return {
            "kind": "2d",
            "task_type": payload.get("task_type"),
            "image_width": int(image_w),
            "image_height": int(image_h),
            "source_width": int(color_w),
            "source_height": int(color_h),
            "waypoints": waypoints,
            "path": projected_path,
            "rl_waypoints": rl_waypoints,
            "target": waypoints[-1] if waypoints else None,
            "approach_target": waypoints[0] if waypoints else None,
            "tool": tool,
        }

    def render_rgb_depth_seg_blocking(
        self,
        *,
        color_bgr,
        depth,
        seg,
        prompt_point=None,
        prompt_point_2=None,
        window_name="Task Preview (RGB / Depth / Seg)",
        display_scale=1.8,
    ):
        """Compose the RGB/depth/seg panel that Page 7 shows before trajectory confirm."""
        import cv2
        import numpy as np
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        try:
            rgb_bgr = np.asarray(color_bgr)
            dep = np.asarray(depth)
            msk = np.asarray(seg)
            if rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
                raise RuntimeError("Invalid RGB frame for task preview.")
            if dep.ndim != 2:
                dep = np.squeeze(dep)
            if msk.ndim != 2:
                msk = np.squeeze(msk)
            if dep.ndim != 2 or msk.ndim != 2:
                raise RuntimeError("Invalid depth/segmentation frame for task preview.")

            h, w = rgb_bgr.shape[:2]
            if dep.shape[:2] != (h, w):
                dep = cv2.resize(dep, (w, h), interpolation=cv2.INTER_NEAREST)
            if msk.shape[:2] != (h, w):
                msk = cv2.resize(msk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

            dep_f = dep.astype(np.float32, copy=False)
            finite = np.isfinite(dep_f)
            if np.any(finite):
                vmin = float(np.min(dep_f[finite]))
                vmax = float(np.max(dep_f[finite]))
                if vmax <= vmin:
                    vmax = vmin + 1e-6
                dep_safe = dep_f.copy()
                dep_safe[~finite] = vmin
                dep_n = np.clip((dep_safe - vmin) / (vmax - vmin), 0.0, 1.0)
            else:
                dep_n = np.zeros((h, w), dtype=np.float32)
            rgba = plt.get_cmap("viridis")(dep_n)
            dep_rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
            dep_bgr = cv2.cvtColor(dep_rgb, cv2.COLOR_RGB2BGR)

            left = rgb_bgr.copy()
            mask = msk > 0
            if np.any(mask):
                ys, xs = np.where(mask)
                cv2.rectangle(
                    left,
                    (int(xs.min()), int(ys.min())),
                    (int(xs.max()), int(ys.max())),
                    (0, 255, 0),
                    1,
                    lineType=cv2.LINE_AA,
                )

            def draw_point(img, pt, color):
                if pt is None:
                    return
                try:
                    x, y = int(pt[0]), int(pt[1])
                except Exception:
                    return
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(img, (x, y), 5, color, -1, lineType=cv2.LINE_AA)

            draw_point(left, prompt_point, (0, 255, 255))
            draw_point(left, prompt_point_2, (255, 180, 0))

            panel = np.concatenate([left, dep_bgr], axis=1)
            if display_scale and abs(float(display_scale) - 1.0) > 1e-3:
                panel = cv2.resize(
                    panel,
                    (int(panel.shape[1] * float(display_scale)), int(panel.shape[0] * float(display_scale))),
                    interpolation=cv2.INTER_NEAREST,
                )
            self._store_image("2d", window_name, panel, overlay={})
            self._wait_for_browser_continue()
            return None
        except Exception as exc:
            with self._lock:
                self.error = str(exc)
                self.message = "Task visualization failed."
                self.overlay = {}
            return None

    def __call__(self, kind: str, payload: Dict[str, Any]):
        """Runtime visualization hook: 2D waypoint overlay or RGB/depth/seg panel."""
        kind_norm = str(kind or "").strip().lower()
        window_name = str(payload.get("window_name") or "Task Visualization")
        try:
            if kind_norm == "2d":
                from depth_to_pc import visualize_waypoints_2d_on_image

                image = visualize_waypoints_2d_on_image(
                    color_img=payload["color_img"],
                    intrinsics_matrix=payload["intrinsics_matrix"],
                    distortion_coeffs=payload.get("distortion_coeffs"),
                    waypoints_cam_frame=payload.get("waypoints_cam_frame"),
                    waypoints_rotations=payload.get("waypoints_rotations"),
                    tool_position_cam=payload.get("tool_position_cam"),
                    window_name=window_name,
                    close_event=payload.get("close_event"),
                    cancel_event=payload.get("cancel_event"),
                    task_type=payload.get("task_type"),
                    show_window=False,
                    unreachable_indices=payload.get("unreachable_indices"),
                    rl_waypoints_cam_frame=payload.get("rl_waypoints_cam_frame"),
                    failed_positions=payload.get("failed_positions"),
                )
                overlay = self._build_2d_overlay_metadata(payload, image)
            elif kind_norm == "3d":
                from depth_to_pc import render_waypoints_3d_to_image

                image = render_waypoints_3d_to_image(
                    depth_img=payload["depth_img"],
                    intrinsics_matrix=payload["intrinsics_matrix"],
                    waypoints_cam_frame=payload.get("waypoints_cam_frame"),
                    tool_position_cam=payload.get("tool_position_cam"),
                    title=window_name,
                )
                overlay = {}
            else:
                image = None
                overlay = {}

            if image is None:
                raise RuntimeError(f"No {kind_norm or 'task'} visualization image was generated.")
            # Illustration only: own a bounded snapshot of the same plan. Failure
            # must never block trajectory review, planning, or robot execution.
            pointcloud_preview = None
            if kind_norm == "2d":
                try:
                    from .pointcloud_preview import PointCloudPreview

                    player = getattr(manager.rt, "player", None)
                    progress = getattr(player, "initialization_progress", None)
                    if progress is not None:
                        progress.set("pointcloud", "Preparing the 3D scene...")
                    pointcloud_preview = PointCloudPreview(
                        getattr(player, "latest_depth_img", None),
                        payload.get("intrinsics_matrix"), payload.get("color_img"),
                        payload.get("waypoints_cam_frame"), payload.get("waypoints_rotations"),
                        task_type=payload.get("task_type"),
                        segmentation=getattr(player, "latest_seg_img", None),
                    )
                except Exception as exc:
                    print(f"[POINTCLOUD_PREVIEW] Illustration unavailable: {exc}", flush=True)
            self._store_image(kind_norm or "preview", window_name, image, overlay=overlay,
                              pointcloud_preview=pointcloud_preview)
            progress = getattr(getattr(manager.rt, "player", None), "initialization_progress", None)
            if progress is not None:
                progress.set("review", "Trajectory ready for confirmation.")
            accepted = self._wait_for_browser_continue()
            return image if accepted else None
        except Exception as exc:
            with self._lock:
                self.error = str(exc)
                self.message = "Task visualization failed."
                self.overlay = {}
            return None


_TASK_VISUALIZATION_HOOK = _WebTaskVisualizationHook()


def _install_web_task_point_hook() -> None:
    """Page 5/7: replace OpenCV point-picker and trajectory viz with browser hooks."""
    try:
        from visual_parser.camera_utils import set_point_picker_hook

        set_point_picker_hook(_TASK_POINT_HOOK)
    except Exception as exc:
        with _TASK_POINT_HOOK._lock:
            _TASK_POINT_HOOK.error = str(exc)
    try:
        from visual_parser.pointcloud_viz import set_trajectory_visualization_hook

        set_trajectory_visualization_hook(_TASK_VISUALIZATION_HOOK)
    except Exception as exc:
        with _TASK_VISUALIZATION_HOOK._lock:
            _TASK_VISUALIZATION_HOOK.error = str(exc)
    try:
        import main as main_module

        main_module.visualize_rgb_depth_seg_blocking = _TASK_VISUALIZATION_HOOK.render_rgb_depth_seg_blocking
    except Exception as exc:
        with _TASK_VISUALIZATION_HOOK._lock:
            _TASK_VISUALIZATION_HOOK.error = str(exc)


class _WebCalibrationHook:
    """Store Page 3 calibration feedback returned by the browser API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = False
        self.mode = ""
        self.message = "Calibration has not started."
        self.error: str | None = None

    def reset(self, mode: str) -> None:
        """Mark a Page 3 calibration action as running."""
        with self._lock:
            self.active = True
            self.mode = mode
            self.message = f"{mode.replace('_', ' ').title()} calibration running."
            self.error = None

    def finish(self, message: str, error: str | None = None) -> None:
        """End a Page 3 calibration action."""
        with self._lock:
            self.active = False
            self.message = message
            self.error = error

    def acknowledge_error(self) -> None:
        """Clear stale Page 3 feedback after the operator dismisses it."""
        with self._lock:
            self.error = None
            if not self.active:
                self.message = "Calibration page ready."

    def status(self) -> Dict[str, Any]:
        """Page 3 status payload."""
        with self._lock:
            return {
                "active": self.active,
                "mode": self.mode,
                "message": self.message,
                "error": self.error,
            }


_WEB_CALIBRATION_HOOK = _WebCalibrationHook()


@app.get("/static/models/{filename}", include_in_schema=False)
def instrument_preview_model(filename: str):
    if filename not in {"large_clip_applier.json", "cdf_head.json"}:
        raise HTTPException(status_code=404, detail="Unknown instrument model.")
    configured = os.environ.get("GUI_QT_CAD_MODEL_DIR")
    model_dir = Path(configured).expanduser() if configured else model_assets_dir() / "cad"
    path = model_dir / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Instrument model is unavailable.")
    return FileResponse(path, media_type="application/json")


if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _initialize_gui_arms(player) -> None:
    """Initialize the GUI's selected runtime arms with fresh CSR state."""
    manager._ensure_pycsr_importable()
    import main as main_module

    main_module.viz.print_banner("INITIALIZING ROBOTIC ARMS", "blue")
    arm_connections = {}
    arms_to_init = [
        arm for arm in GUI_ALLOWED_RUNTIME_ARMS if arm in player.player_opts.psa_num
    ]
    total_arms = len(arms_to_init)

    for index, arm_id in enumerate(arms_to_init):
        print(
            f"\n{main_module.viz.status_indicator('loading', f'Connecting to {arm_id.upper()}...')}"
        )
        ### define the loading proxies.
        proxy = main_module.ArmProxy(main_module.node_, arm_id)
        setattr(player, f"p{arm_id[-1]}", proxy)
        ### frequently loading the arms with this command. 
        ### we are using the engagement as the way to determine if the arm is installed correctly
        ### if the arm is not engaged correctly, we do not go into the system
        connected, connection_attempts = connect_arm_with_fresh_rtrk(
            proxy,
            arm_id,
            max_attempts=ARM_CONNECT_MAX_ATTEMPTS,
            arm_engaged_reader=_read_current_arm_engaged,
        )
        if connected:
            arm_connections[arm_id] = True
            print(
                f"\r{main_module.viz.status_indicator('success', f'{arm_id.upper()} connected successfully!')}"
            )
            print(
                main_module.viz.progress_bar(
                    index + 1, total_arms, "Arms Initialized", "Complete"
                )
            )
        else:
            arm_connections[arm_id] = False
            print(
                f"\r{main_module.viz.status_indicator('error', f'Failed to connect to {arm_id.upper()}')} "
                f"after {connection_attempts} attempts"
            )

    main_module.viz.print_arm_status(arm_connections)
    player._gui_initial_arm_connections = dict(arm_connections)
    connected_count = sum(arm_connections.values())
    if connected_count == total_arms:
        print(
            f"\n{main_module.viz.status_indicator('success', f'All {total_arms} arms initialized successfully!')}"
        )
    else:
        print(
            f"\n{main_module.viz.status_indicator('warning', f'{connected_count}/{total_arms} arms connected')}"
        )

def _connect_existing_runtime_arm(arm_id: str) -> Dict[str, Any]:
    """Connect one arm on an already-initialized runtime."""
    arm_id = str(arm_id or "").strip().lower()
    if arm_id not in GUI_ALLOWED_RUNTIME_ARMS:
        raise ValueError("Invalid arm id for GUI_QT. Use one of: psa2, psa4.")

    player = getattr(manager.rt, "player", None)
    if player is None:
        raise RuntimeError("Runtime is not initialized.")

    manager._ensure_pycsr_importable()
    import main as main_module

    attr = f"p{arm_id[-1]}"
    proxy = getattr(player, attr, None)
    if proxy is None:
        proxy = main_module.ArmProxy(main_module.node_, arm_id)
        setattr(player, attr, proxy)

    manager._set_state("busy", f"Connecting {arm_id.upper()}...")
    connected, connection_attempts = connect_arm_with_fresh_rtrk(
        proxy,
        arm_id,
        max_attempts=ARM_CONNECT_MAX_ATTEMPTS,
        arm_engaged_reader=_read_current_arm_engaged,
    )
    if connected:
        manager._set_state("ready", f"{arm_id.upper()} connected after {connection_attempts} attempts")
    else:
        manager._set_state("ready", f"{arm_id.upper()} failed after {connection_attempts} attempts")

    if connected:
        global _FIXED_INIT_SERVICES_ALLOWED
        _FIXED_INIT_SERVICES_ALLOWED = True
    _sync_background_services_if_initialized()
    return _status_with_validation()


def _request_fresh_arm_state_publication(arm_ids=None) -> None:
    """Ask connected arms to publish current control state after initialization.

    ``SupervisorProxy.read_system_state()`` only drains already-published DDS
    samples, so readiness/control fields can otherwise remain at a staged value
    until a clutch transition causes a publication.  CSR's sync event is a
    non-motion request and does not require physical clutch/declutch.
    """
    try:
        import PyCSR

        event = getattr(getattr(PyCSR, "ENUM_BT_EVENT_REQ", PyCSR), "E_evSyncArmState", None)
        if event is None:
            print("[PSA_STATE_SYNC] E_evSyncArmState is unavailable; using normal DDS polling.", flush=True)
            return
        player = getattr(manager.rt, "player", None)
        if player is None:
            return
        selected = list(arm_ids or getattr(manager, "_selected_init_arms", []) or FIXED_INIT_ARMS)
        requested = []
        for arm_id in selected:
            arm_id = str(arm_id or "").strip().lower()
            proxy = getattr(player, f"p{arm_id[-1]}", None) if arm_id else None
            if proxy is None:
                continue
            proxy.send_command(event)
            requested.append(arm_id.upper())
        if requested:
            print(f"[PSA_STATE_SYNC] Requested fresh arm state publication: {', '.join(requested)}", flush=True)
            time.sleep(0.15)
    except Exception as exc:
        # State sync improves freshness but must not turn a successful connection
        # into an initialization failure on older firmware/SDK builds.
        print(f"[PSA_STATE_SYNC] Best-effort refresh skipped: {exc}", flush=True)


def _run_single_arm_initialization(arm_id: str) -> Dict[str, Any]:
    """Page 1 per-arm connect: attach psa2/psa4 to an existing runtime, or init just that arm."""
    arm_id = str(arm_id or "").strip().lower()
    if arm_id not in GUI_ALLOWED_RUNTIME_ARMS:
        raise ValueError("Invalid arm id for GUI_QT. Use one of: psa2, psa4.")

    global _LAST_CAMERA_VALIDATION
    _LAST_CAMERA_VALIDATION = {
        "checked": False,
        "camera_frames_ready": False,
        "camera_validation_detail": "Camera validation has not been run yet.",
    }

    selected = list(getattr(manager, "_selected_init_arms", []) or [])
    if manager.rt.initialized:
        if arm_id not in selected:
            selected.append(arm_id)
            manager.set_initialization_arms(selected)
        return _connect_existing_runtime_arm(arm_id)

    manager.set_initialization_arms([arm_id])
    manager.initialize(arm_initializer=_initialize_gui_arms)
    _request_fresh_arm_state_publication([arm_id])
    global _FIXED_INIT_SERVICES_ALLOWED
    _FIXED_INIT_SERVICES_ALLOWED = True
    _install_gui_task_confirmation_bridge()
    _sync_background_services_if_initialized()
    return _status_with_validation()


def _sync_background_services_if_initialized() -> None:
    """Start voice/image background services after GUI_QT initializes runtime."""
    if not _FIXED_INIT_SERVICES_ALLOWED:
        return
    if not manager.rt.initialized or manager.rt.player is None:
        return
    _install_gui_task_confirmation_bridge()
    try:
        manager.start_background_services()
    except Exception as exc:
        try:
            manager._set_state("error", f"Background services failed: {exc}", err=str(exc))
        except Exception:
            pass


def _mapped_task_from_name(task_name: str | None) -> str | None:
    """Normalize GUI/runtime aliases to 'tissue' or 'vessel'."""
    aliases = {
        "lift": "tissue",
        "tissue": "tissue",
        "tissue_demo": "tissue",
        "tissue_retraction": "tissue",
        "vessel": "vessel",
        "vessel_clipping": "vessel",
    }
    return aliases.get(str(task_name or "").strip().lower())


def _point_prompt_for_task(task_name: str | None, phase: str = "initial") -> str:
    """Page 5 instruction text for the current click phase (goal vs assist)."""
    mapped = _mapped_task_from_name(task_name) or "vessel"
    prompts = TASK_POINT_PROMPTS.get(mapped, TASK_POINT_PROMPTS["vessel"])
    return str(prompts.get(phase) or prompts["initial"])


def _clear_gui_task_state(message: str = "Task point picker is idle.") -> None:
    """Idle Page 5/7 hooks and forget the current task selection."""
    _TASK_POINT_HOOK.reset(message)
    _TASK_VISUALIZATION_HOOK.reset()
    _set_gui_task_confirmation(False, clear=True)
    with _TASK_SELECTION_LOCK:
        _TASK_SELECTION.update(
            {
                "selected_task": None,
                "task_selection_pending": False,
                "task_selection_started_at": None,
                "task_selection_client_id": None,
                "task_abandoned_at": time.time(),
                "runtime_task_started_at": None,
                "runtime_task_client_id": None,
            }
        )


def _set_gui_task_confirmation(
    awaiting: bool,
    task_name: str | None = None,
    source: str | None = None,
    resolution: str | None = None,
    clear: bool = False,
) -> None:
    """Page 7: latch/clear the GUI confirm gate (same event voice 'confirm' waits on)."""
    log_event = None
    log_snapshot: Dict[str, Any] | None = None
    with _TASK_CONFIRMATION_LOCK:
        now = time.time()
        if clear:
            _TASK_CONFIRMATION_STATE.update(
                {
                    "reached": False,
                    "awaiting": False,
                    "task_name": None,
                    "requested_at": 0.0,
                    "source": None,
                    "resolved_at": 0.0,
                    "resolution": None,
                    "visible_until": 0.0,
                }
            )
            log_event = "CLEARED"
        elif awaiting:
            _TASK_CONFIRMATION_STATE.update(
                {
                    "reached": True,
                    "awaiting": True,
                    "task_name": str(task_name or "") if task_name is not None else _TASK_CONFIRMATION_STATE.get("task_name"),
                    "requested_at": now,
                    "source": str(source or "") if source is not None else _TASK_CONFIRMATION_STATE.get("source"),
                    "resolved_at": 0.0,
                    "resolution": None,
                    "visible_until": 0.0,
                }
            )
            log_event = "TRIGGERED"
        else:
            _TASK_CONFIRMATION_STATE.update(
                {
                    "reached": bool(_TASK_CONFIRMATION_STATE.get("reached")),
                    "awaiting": False,
                    "task_name": str(task_name or "") if task_name is not None else _TASK_CONFIRMATION_STATE.get("task_name"),
                    "source": str(source or "") if source is not None else _TASK_CONFIRMATION_STATE.get("source"),
                    "resolved_at": now,
                    "resolution": str(resolution or "resolved"),
                    "visible_until": now + max(0.0, FINAL_CONFIRMATION_RESOLVED_VISIBLE_SEC),
                }
            )
            log_event = "RESOLVED"
        log_snapshot = dict(_TASK_CONFIRMATION_STATE)
    player = getattr(manager.rt, "player", None)
    if player is not None:
        try:
            # Invalidate speech captured for any earlier confirmation/session.
            player._voice_context_token = object()
            player._awaiting_task_confirmation = bool(awaiting)
        except Exception:
            pass
    if log_event is not None and log_snapshot is not None:
        print(
            "[GUI_QT_FINAL_CONFIRMATION_FLAG] "
            f"{log_event} "
            f"final_confirmation_reached={bool(log_snapshot.get('reached'))} "
            f"final_confirmation_waiting={bool(log_snapshot.get('awaiting'))} "
            f"task_name={log_snapshot.get('task_name')!r} "
            f"source={log_snapshot.get('source')!r} "
            f"resolution={log_snapshot.get('resolution')!r} "
            f"requested_at={float(log_snapshot.get('requested_at') or 0.0):.3f} "
            f"resolved_at={float(log_snapshot.get('resolved_at') or 0.0):.3f} "
            f"visible_until={float(log_snapshot.get('visible_until') or 0.0):.3f}",
            flush=True,
        )


def _gui_task_confirmation_status() -> Dict[str, Any]:
    """Page 7 status fields for the final clip/grasp confirm gate."""
    with _TASK_CONFIRMATION_LOCK:
        return dict(_TASK_CONFIRMATION_STATE)


def _wait_for_gui_task_confirmation(task_name: str) -> bool:
    """Page 7: block until GUI Confirm, voice confirm, terminal y, or cancel. Never auto-timeout."""
    player = getattr(manager.rt, "player", None)
    if player is None:
        return False
    try:
        cfg = player._load_task_confirmation_config()
    except Exception:
        cfg = {}

    confirm_event = getattr(player, "_task_confirm_event", None)
    cancel_event = getattr(player, "_task_cancel_event", None)
    clear_confirm = getattr(confirm_event, "clear", None)
    if callable(clear_confirm):
        try:
            clear_confirm()
        except Exception:
            pass
    clear_cancel = getattr(cancel_event, "clear", None)
    if callable(clear_cancel):
        try:
            clear_cancel()
        except Exception:
            pass

    try:
        from safety.confirmation import get_task_confirmation_pose_audio_path

        play_wav_file = getattr(player, "play_wav_file", None)
        # if manager.rt.state == "emergency_stop" or bool(getattr(player, "_finished", False)): return False
        if callable(play_wav_file):
            play_wav_file(get_task_confirmation_pose_audio_path(), block=False)
    except Exception:
        pass

    # GUI_QT final manipulation confirmation is safety-critical: do not
    # auto-proceed on timeout. Wait for explicit voice/GUI confirm or cancel.
    deadline = None

    resolution = "resolved"
    try:
        player._awaiting_task_confirmation = True
    except Exception:
        pass
    _set_gui_task_confirmation(
        True,
        task_name=task_name,
        source="gui_qt.wait_for_task_confirmation",
    )
    print(
        "[GUI_QT_FINAL_CONFIRMATION_INPUT] "
        f"task_name={task_name!r} confirm: type y and Enter; cancel: type n and Enter.",
        flush=True,
    )
    stdin_eof_seen = False
    try:
        while True:
            if bool(getattr(player, "_finished", False)) and manager.rt.state == "emergency_stop":
                resolution = "emergency_stopped"
                return False
            is_set = getattr(confirm_event, "is_set", None)
            if callable(is_set):
                try:
                    if is_set() and not (cancel_event is not None and cancel_event.is_set()):
                        resolution = "confirmed"
                        return True
                except Exception:
                    pass
            is_set = getattr(cancel_event, "is_set", None)
            if callable(is_set):
                try:
                    if is_set():
                        resolution = "cancelled"
                        return False
                except Exception:
                    pass
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.0)
            except Exception:
                ready = []
            if ready:
                line = sys.stdin.readline()
                if line == "":
                    if not stdin_eof_seen:
                        stdin_eof_seen = True
                        print(
                            "[GUI_QT_FINAL_CONFIRMATION_INPUT] stdin closed; waiting for voice or GUI confirmation.",
                            flush=True,
                        )
                    time.sleep(0.05)
                    continue
                ans = line.strip().lower()
                if ans == "confirm":
                    from interaction.voice_service import confirm_task_once

                    try:
                        confirm_task_once(player)
                    except RuntimeError:
                        continue
                    resolution = "terminal_confirmed"
                    print(
                        f"[GUI_QT_FINAL_CONFIRMATION_INPUT] terminal confirmed task_name={task_name!r}",
                        flush=True,
                    )
                    return True
                if ans in ("n", "no", "cancel", "abort", "stop", "quit"):
                    resolution = "terminal_cancelled"
                    try:
                        if cancel_event is not None:
                            cancel_event.set()
                    except Exception:
                        pass
                    print(
                        f"[GUI_QT_FINAL_CONFIRMATION_INPUT] terminal cancelled task_name={task_name!r}",
                        flush=True,
                    )
                    return False
                print(
                    f"[GUI_QT_FINAL_CONFIRMATION_INPUT] unrecognized input={ans!r}; type y/n.",
                    flush=True,
                )
            if deadline is not None and time.monotonic() >= deadline:
                resolution = "timeout_cancel"
                return False
            time.sleep(0.05)
    finally:
        try:
            player._awaiting_task_confirmation = False
        except Exception:
            pass
        _set_gui_task_confirmation(
            False,
            task_name=task_name,
            source="gui_qt.wait_for_task_confirmation",
            resolution=resolution,
        )
        print(
            "[GUI_QT_FINAL_CONFIRMATION_WAIT] "
            f"finished task_name={task_name!r} resolution={resolution!r}",
            flush=True,
        )


def _install_gui_confirm_execution_hook() -> None:
    """Replace manipulator confirm_execution with the Page 7 GUI/voice wait."""
    try:
        import robot.manipulator_core as manipulator_core
    except Exception:
        return
    if getattr(manipulator_core, "_gui_qt_confirm_execution_hook", False):
        return
    original_confirm_execution = getattr(manipulator_core, "confirm_execution", None)
    if not callable(original_confirm_execution):
        return

    def gui_qt_confirm_execution(
        task_name: str,
        confirm_fn=None,
        tts_prompt: Optional[str] = None,
        audio_prompt_path: Optional[str] = None,
        audio_confirmation_path: Optional[str] = None,
    ) -> bool:
        player = getattr(manager.rt, "player", None)
        if player is not None:
            gui_wait = getattr(player, "wait_for_task_confirmation", None)
            if callable(gui_wait):
                return bool(
                    original_confirm_execution(
                        task_name=task_name,
                        confirm_fn=gui_wait,
                        tts_prompt=tts_prompt,
                        audio_prompt_path=audio_prompt_path,
                        audio_confirmation_path=audio_confirmation_path,
                    )
                )
            return bool(_wait_for_gui_task_confirmation(task_name))
        return bool(
            original_confirm_execution(
                task_name=task_name,
                confirm_fn=confirm_fn,
                tts_prompt=tts_prompt,
                audio_prompt_path=audio_prompt_path,
                audio_confirmation_path=audio_confirmation_path,
            )
        )

    try:
        manipulator_core._gui_qt_original_confirm_execution = original_confirm_execution
        manipulator_core.confirm_execution = gui_qt_confirm_execution
        manipulator_core._gui_qt_confirm_execution_hook = True
    except Exception:
        pass


def _install_gui_task_confirmation_bridge() -> None:
    """Point VisPlayer.wait_for_task_confirmation at the GUI confirm gate."""
    _install_gui_confirm_execution_hook()
    player = getattr(manager.rt, "player", None)
    if player is None:
        return
    if not getattr(player, "_gui_qt_task_confirmation_bridge", False):
        try:
            player._gui_qt_original_wait_for_task_confirmation = player.wait_for_task_confirmation
        except Exception:
            pass
        try:
            player.wait_for_task_confirmation = _wait_for_gui_task_confirmation
            player._gui_qt_task_confirmation_bridge = True
        except Exception:
            pass
    manipulator = getattr(player, "manipulator", None)
    if manipulator is not None:
        try:
            manipulator.confirm_fn = player.wait_for_task_confirmation
        except Exception:
            pass


def _ensure_gui_task_confirmation_enabled() -> None:
    """Keep the GUI confirm bridge installed after dashboard voice-setting changes."""
    try:
        settings = manager.get_dashboard_settings()
        if bool(settings.get("task_confirmation_enabled", True)):
            return
        manager.apply_dashboard_settings(
            trajectory_visualization_mode=str(settings.get("trajectory_visualization_mode", "None")),
            vlm_enable=bool(settings.get("vlm_enable", False)),
            keyboard_control=bool(settings.get("keyboard_control", True)),
            save_audio_data=bool(settings.get("save_audio_data", False)),
            segmentation_model=str(settings.get("segmentation_model", "sam2s")),
            task_confirmation_enabled=True,
            task_confirmation_timeout_seconds=float(settings.get("task_confirmation_timeout_seconds", 0) or 0),
            task_confirmation_on_timeout=str(settings.get("task_confirmation_on_timeout", "proceed")),
            voice_responses_enabled=bool(settings.get("voice_responses_enabled", True)),
            voice_assistant_enabled=bool(settings.get("voice_assistant_enabled", True)),
            restart_background_services=False,
        )
    except Exception:
        pass


def _selection_matches_task(
    mapped_task: str | None,
    selection_client_id: str | None = None,
    runtime_task_started_at: float | None = None,
    runtime_task_client_id: str | None = None,
) -> bool:
    """True if the stored Page 4/5 selection still matches this task/client id."""
    with _TASK_SELECTION_LOCK:
        selected_task = _TASK_SELECTION.get("selected_task")
        if mapped_task is not None and selected_task is not None and selected_task != mapped_task:
            return False
        if selection_client_id is not None:
            current_selection_id = _TASK_SELECTION.get("task_selection_client_id")
            if str(current_selection_id or "") != str(selection_client_id):
                return False
        if runtime_task_client_id is not None:
            current_client_id = _TASK_SELECTION.get("runtime_task_client_id")
            if str(current_client_id or "") != str(runtime_task_client_id):
                return False
        if runtime_task_started_at is not None:
            current_started_at = _TASK_SELECTION.get("runtime_task_started_at")
            if current_started_at is None:
                return False
            if abs(float(current_started_at) - float(runtime_task_started_at)) > 1e-6:
                return False
        return True


def _clear_gui_task_state_if_matches(
    mapped_task: str | None,
    message: str = "Task point picker is idle.",
    selection_client_id: str | None = None,
    runtime_task_started_at: float | None = None,
    runtime_task_client_id: str | None = None,
) -> bool:
    """Clear Page 5/7 hooks only if the abandon still refers to the same selection."""
    with manager.rt.lock:
        active_mapped_task = _mapped_task_from_name(manager.rt.current_task)
    with _TASK_SELECTION_LOCK:
        selected_task = _TASK_SELECTION.get("selected_task")
        if mapped_task is not None and selected_task is not None and selected_task != mapped_task:
            return False
        if selection_client_id is not None:
            current_selection_id = _TASK_SELECTION.get("task_selection_client_id")
            if str(current_selection_id or "") != str(selection_client_id):
                return False
        if runtime_task_client_id is not None:
            current_client_id = _TASK_SELECTION.get("runtime_task_client_id")
            if str(current_client_id or "") != str(runtime_task_client_id):
                return False
        if runtime_task_started_at is not None:
            current_started_at = _TASK_SELECTION.get("runtime_task_started_at")
            if current_started_at is None:
                return False
            if abs(float(current_started_at) - float(runtime_task_started_at)) > 1e-6:
                return False
        if (
            runtime_task_client_id is None
            and mapped_task is not None
            and selected_task == mapped_task
            and not _TASK_SELECTION.get("task_selection_pending")
            and not (
                selection_client_id is not None
                and _TASK_SELECTION.get("runtime_task_started_at") is None
                and _TASK_SELECTION.get("runtime_task_client_id") is None
            )
        ):
            return False
        _set_gui_task_confirmation(False, clear=True)
        _TASK_SELECTION.update(
            {
                "selected_task": None,
                "task_selection_pending": False,
                "task_selection_started_at": None,
                "task_selection_client_id": None,
                "task_abandoned_at": time.time(),
                "runtime_task_started_at": None,
                "runtime_task_client_id": None,
            }
        )
    runtime_hooks_reset = mapped_task is None or active_mapped_task in (None, mapped_task)
    if runtime_hooks_reset:
        _TASK_POINT_HOOK.reset(message)
        _TASK_VISUALIZATION_HOOK.reset()
    return True


def _guard_task_transition(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        from safety.arm_reset_guard import ArmResetBusy, task_transition

        try:
            with task_transition():
                return function(*args, **kwargs)
        except ArmResetBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return guarded


@_guard_task_transition
def _prepare_runtime_for_next_task(*, reset_player_state: bool = True) -> None:
    """Clear task-local stop flags left by cancel/emergency before launching another task."""
    if reset_player_state:
        manager._require_task_watchdog_idle()
    _set_gui_task_confirmation(False, clear=True)
    try:
        from task_status_flags import reset_task_flags

        reset_task_flags(source="gui_qt.prepare_runtime_for_next_task")
    except Exception:
        pass
    clear_marker = getattr(manager, "clear_task_completion_marker", None)
    if callable(clear_marker):
        try:
            clear_marker()
        except Exception:
            pass
    if not reset_player_state:
        return
    player = getattr(manager.rt, "player", None)
    if player is None:
        return
    for event_name, action in (
        ("_task_cancel_event", "clear"),
        ("_task_confirm_event", "clear"),
    ):
        event = getattr(player, event_name, None)
        method = getattr(event, action, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass
    try:
        player._finished = False
        player._awaiting_task_confirmation = False
        player._tissue_directional_voice_control_active = False
    except Exception:
        pass


def _reset_gui_session_for_initialization() -> None:
    """Restore backend globals to their fresh-process values."""
    global _LAST_CAMERA_VALIDATION, _TAKEOVER_HARDWARE_LAST_POLL

    _WEB_CALIBRATION_HOOK.finish("Calibration has not started.")

    _clear_gui_task_state("Fresh initialization; task point picker reset.")
    with _TASK_SELECTION_LOCK:
        _TASK_SELECTION["task_abandoned_at"] = None
    with _TASK_ABANDON_LOCK:
        _ABANDONED_SELECTION_IDS.clear()
    try:
        from task_status_flags import reset_task_flags

        reset_task_flags(source="gui_qt.fresh_session_reset")
    except Exception:
        pass
    manager.clear_task_completion_marker()
    with _CALIBRATION_CENTER_POSE_LOCK:
        _CALIBRATION_CENTER_POSE.update(
            {
                "available": False,
                "center_reached": False,
                "restart_required": False,
                "prompt_complete": False,
                "calibration_complete": False,
                "arm_id": None,
                "saved_pose": None,
                "moved_at": None,
                "motion_started": False,
            }
        )
    with _OVERLAY_POSE_CACHE_LOCK:
        _OVERLAY_POSE_CACHE.clear()
    with _OVERLAY_PROJECTION_CACHE_LOCK:
        _OVERLAY_PROJECTION_CACHE.clear()
    with _CAMERA_STREAM_LOG_LOCK:
        _CAMERA_STREAM_LAST_LOG.clear()
    with _NAV_ROUTE_LOG_LOCK:
        _NAV_ROUTE_LAST_LOG.update({"signature": None, "logged_at": 0.0})
    with _STATUS_DEBUG_LOG_LOCK:
        _STATUS_DEBUG_LAST_LOG.update({"signature": None, "logged_at": 0.0})
    with _TAKEOVER_HARDWARE_POLL_LOCK:
        _TAKEOVER_HARDWARE_LAST_POLL = 0.0
    with _CONNECTIVITY_FAILURE_LOCK:
        _CONNECTIVITY_SAFETY_FAILURE.update(
            {
                "active": False,
                "message": None,
                "failures": [],
                "reported_at": 0.0,
            }
        )

    connectivity_monitor.reset()
    _reset_takeover_flags_safely(clear_emergency_state=True)
    _LAST_CAMERA_VALIDATION = {
        "checked": False,
        "camera_frames_ready": False,
        "camera_validation_detail": "Fresh session initialized; camera validation has not run yet.",
    }
    print("[GUI_SESSION_RESET] Backend state restored to fresh initialization defaults.", flush=True)


def _wait_for_task_thread_to_stop(timeout_sec: float = 2.0) -> bool:
    """Wait within one deadline, including contention on the runtime lock."""
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while True:
        try:
            with _bounded_lock(manager.rt.lock, deadline - time.monotonic(), "Task shutdown runtime state"):
                task_thread = manager.rt.task_thread
                alive = task_thread is not None and task_thread.is_alive()
        except RuntimeError:
            return False
        if not alive:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return False
        time.sleep(min(0.05, remaining))


def _log_task_thread_stack(context: str) -> str:
    """Print the live task-thread traceback when Page 9 cleanup cannot join it."""
    with _bounded_lock(manager.rt.lock, 1.0, "Task diagnostic runtime state"):
        task_thread = manager.rt.task_thread
    if task_thread is None or task_thread.ident is None:
        return "task thread has no active Python frame"
    try:
        import traceback

        frame = sys._current_frames().get(task_thread.ident)
        if frame is None:
            return "task thread frame is unavailable"
        stack = "".join(traceback.format_stack(frame)).rstrip()
        print(f"[GUI_TASK_THREAD_STACK] context={context}\n{stack}", flush=True)
        return traceback.extract_stack(frame)[-1].line or "task thread stack logged"
    except Exception as exc:
        return f"task thread stack unavailable: {exc}"


def _clear_runtime_task_after_stop(message: str = "Emergency stop cleared; ready for next task") -> None:
    """Force-interrupt a stuck task thread and mark the runtime ready for another task."""
    _set_gui_task_confirmation(False, clear=True)
    with manager.rt.lock:
        task_thread = manager.rt.task_thread
        if task_thread is not None and task_thread.is_alive():
            try:
                manager._force_interrupt_thread(task_thread)
            except Exception:
                pass
        manager.rt.current_task = None
        manager.rt.task_thread = None
        if getattr(manager.rt, "initialized", False):
            manager.rt.state = "ready"
            manager.rt.message = message
            manager.rt.last_error = None


def _reset_takeover_flags_safely(
    clear_emergency_state: bool = False,
    preserve_camera_angle_baseline: bool = False,
    preserve_calibrated_rcm_positions: bool = False,
) -> None:
    """Reset takeover latches; optionally keep Page 3 camera-angle / RCM baselines."""
    try:
        from safety.takeover import reset_takeover_flags

        reset_takeover_flags(
            preserve_camera_angle_baseline=preserve_camera_angle_baseline,
            preserve_calibrated_rcm_positions=preserve_calibrated_rcm_positions,
        )
    except Exception:
        pass
    if clear_emergency_state:
        with manager.rt.lock:
            if getattr(manager.rt, "state", "") == "emergency_stop":
                manager.rt.state = "ready" if getattr(manager.rt, "initialized", False) else "idle"
                manager.rt.message = "Takeover flags reset; initialization may continue."
                manager.rt.last_error = None


def _refresh_takeover_flags_from_hardware() -> None:
    """Kick a hardware poll so Page 2/4 preflight sees current PSA ready/RCM flags.

    This is not a standing timer. GET /api/status calls it; the worker runs at most
    once every ``_TAKEOVER_HARDWARE_POLL_INTERVAL_SEC`` (0.050 s).
    """
    global _TAKEOVER_HARDWARE_LAST_POLL, _TAKEOVER_HARDWARE_POLL_THREAD

    # Skip until AI is running or a calibrated RCM baseline exists; otherwise
    # there is nothing for takeover.py to compare.
    try:
        from safety.takeover import get_takeover_flags_status

        flags = get_takeover_flags_status()
        if not (
            bool(flags.get("ai_control_active"))
            or bool(flags.get("takeover_monitoring_active"))
            or bool(flags.get("psa2_calibrated_rcm_position"))
            or bool(flags.get("psa4_calibrated_rcm_position"))
        ):
            return
    except Exception:
        return

    # Rate-limit: one in-flight worker, and no new start inside 100 ms.
    now = time.monotonic()
    with _TAKEOVER_HARDWARE_POLL_LOCK:
        if (
            _TAKEOVER_HARDWARE_POLL_THREAD is not None
            and _TAKEOVER_HARDWARE_POLL_THREAD.is_alive()
        ):
            return
        if now - _TAKEOVER_HARDWARE_LAST_POLL < _TAKEOVER_HARDWARE_POLL_INTERVAL_SEC:
            return
        _TAKEOVER_HARDWARE_LAST_POLL = now

        def poll_hardware() -> None:
            global _TAKEOVER_HARDWARE_POLL_THREAD
            # PSA2/PSA4 isReady plus surgeon-console takeover bits.
            try:
                from robot.manipulator_core import check_takeover_signal, supervisor
                from safety.takeover import observe_psa_ready_state

                check_takeover_signal(current_arm_id=None)
                psa_states = getattr(supervisor, "psa_states", None) or ()
                for arm_index in (1, 3):
                    if arm_index < len(psa_states):
                        state = psa_states[arm_index]
                        is_ready = getattr(state, "isReady", False)
                        if callable(is_ready):
                            is_ready = is_ready()
                        observe_psa_ready_state(arm_index, bool(is_ready))
            except Exception:
                pass
            # If an arm just returned to Ready, compare live RCM vs calibration snapshot.
            try:
                from safety.takeover import (
                    check_calibrated_rcm_position_after_ready,
                    rcm_position_check_pending_arm_indexes,
                )

                for arm_index in rcm_position_check_pending_arm_indexes():
                    arm_id = f"psa{arm_index + 1}"
                    position = _read_current_rcm_position(arm_id)
                    check_calibrated_rcm_position_after_ready(arm_index, position)
            except Exception as exc:
                print(f"[RCM_POSITION_CHECK] skipped: {exc}", flush=True)
            finally:
                with _TAKEOVER_HARDWARE_POLL_LOCK:
                    if _TAKEOVER_HARDWARE_POLL_THREAD is threading.current_thread():
                        _TAKEOVER_HARDWARE_POLL_THREAD = None

        # Run off the FastAPI request thread so /api/status does not block on DDS.
        _TAKEOVER_HARDWARE_POLL_THREAD = threading.Thread(
            target=poll_hardware,
            name="gui-qt-takeover-poll",
            daemon=True,
        )
        _TAKEOVER_HARDWARE_POLL_THREAD.start()


def _read_current_rcm_position(arm_id: str):
    """Read the physical RCM position from the requested arm proxy."""
    player = getattr(manager.rt, "player", None)
    normalized = str(arm_id or "").strip().lower()
    proxy = getattr(player, f"p{normalized[-1]}", None) if player is not None else None
    if proxy is None:
        raise RuntimeError(f"{normalized.upper()} proxy is unavailable.")
    with _ARM_POSE_READ_LOCK:
        pose = read_measured_rcm(proxy)
    position, _rotation = _calibration_pose_components(pose)
    return tuple(float(value) for value in position)


def _read_current_camera_position():
    """Read the PSA2 Cartesian camera pose used to detect post-calibration motion."""
    player = getattr(manager.rt, "player", None)
    proxy = getattr(player, "p2", None) if player is not None else None
    if proxy is None:
        raise RuntimeError("PSA2 proxy is unavailable.")
    with _ARM_POSE_READ_LOCK:
        pose = read_measured_cp(proxy)
    position, _rotation = _calibration_pose_components(pose)
    return tuple(float(value) for value in position)


def _check_arm_control_preflight(*, source: str, task_name: str = "") -> Dict[str, Any]:
    """Shared PSA2/PSA4 readiness and control checks; no calibration requirements."""
    try:
        from robot.manipulator_core import supervisor
        from safety.takeover import read_psa_control_status

        arm4_status = read_psa_control_status(supervisor, arm_index=3)
        arm2_status = read_psa_control_status(supervisor, arm_index=1)
    except Exception as exc:
        log_warning(
            PSA4_CONTROL_CHECK_FAILED_WARNING, source=source,
            fault_code="PSA_CONTROL_CHECK_FAILED", task=task_name,
        )
        raise HTTPException(status_code=503, detail=PSA4_CONTROL_CHECK_FAILED_WARNING) from exc

    checks = (
        (not bool(arm4_status.get("is_ready")), "psa4", PSA4_NOT_READY_WARNING),
        (not bool(arm2_status.get("is_ready")), "psa2", PSA2_NOT_READY_WARNING),
        (bool(arm2_status.get("is_under_control")), "psa2", PSA2_UNDER_SURGEON_CONTROL_WARNING),
        (bool(arm4_status.get("is_under_control")) or not bool(arm4_status.get("is_swappable")),
         "psa4", PSA4_UNDER_SURGEON_CONTROL_WARNING),
    )
    for blocked, arm_id, warning in checks:
        if blocked:
            log_warning(warning, source=source, task=task_name, arm_id=arm_id)
            raise HTTPException(status_code=409, detail=warning)
    return {"psa2": arm2_status, "psa4": arm4_status}


def _check_psa4_available_for_ai_initialization(task_name: str) -> Dict[str, Any]:
    """Page 4/5 preflight: PSA2/PSA4 ready, released control, matching tool, camera pose."""
    mapped_task = str(task_name or "").strip().lower()
    required_tool_type = PSA4_TASK_TOOL_TYPES.get(mapped_task)
    if required_tool_type is None:
        raise HTTPException(status_code=400, detail=f"Unsupported AI task for tool preflight: {task_name}")
    if isinstance(required_tool_type, (list, tuple, set)):
        required_tool_types = tuple(int(value) for value in required_tool_type)
    else:
        required_tool_types = (int(required_tool_type),)
    arm_states = _check_arm_control_preflight(source="task_preflight", task_name=task_name)
    arm2_status, arm4_status = arm_states["psa2"], arm_states["psa4"]
    if bool(arm2_status.get("camera_angle_changed")):
        baseline_angle = arm2_status.get("camera_angle_baseline")
        current_angle = arm2_status.get("camera_angle")
        warning = (
            "[PSA2_CAMERA_ANGLE_CHANGED] PSA2 (camera arm 2) angle changed from "
            f"{baseline_angle} to {current_angle}. Camera calibration is no longer valid. "
            "Recalibrate before initializing the AI task."
        )
        print(f"[GUI_TASK_PREFLIGHT] {warning}", flush=True)
        log_warning(
            warning,
            source="task_preflight",
            task=task_name,
            arm_id="psa2",
            warning_code="PSA2_CAMERA_ANGLE_CHANGED",
        )
        raise HTTPException(status_code=409, detail=warning)
    if bool(arm2_status.get("camera_zoom_changed")):
        baseline_zoom = arm2_status.get("camera_zoom_baseline")
        current_zoom = arm2_status.get("camera_zoom")
        warning = (
            "[PSA2_CAMERA_ZOOM_CHANGED] PSA2 (camera arm 2) zoom changed from "
            f"{baseline_zoom} to {current_zoom}. Zoom and disparity baselines are fixed. "
            "Restore the calibrated parameters, then re-check camera parameters."
        )
        print(f"[GUI_TASK_PREFLIGHT] {warning}", flush=True)
        log_warning(
            warning,
            source="task_preflight",
            task=task_name,
            arm_id="psa2",
            warning_code="PSA2_CAMERA_ZOOM_CHANGED",
        )
        raise HTTPException(status_code=409, detail=warning)
    if bool(arm2_status.get("camera_disparity_changed")):
        baseline_disparity = arm2_status.get("camera_disparity_baseline")
        current_disparity = arm2_status.get("camera_disparity")
        warning = (
            "[PSA2_CAMERA_DISPARITY_CHANGED] PSA2 (camera arm 2) disparity changed from "
            f"{baseline_disparity} to {current_disparity}. Zoom and disparity baselines are fixed. "
            "Restore the calibrated parameters, then re-check camera parameters."
        )
        print(f"[GUI_TASK_PREFLIGHT] {warning}", flush=True)
        log_warning(
            warning,
            source="task_preflight",
            task=task_name,
            arm_id="psa2",
            warning_code="PSA2_CAMERA_DISPARITY_CHANGED",
        )
        raise HTTPException(status_code=409, detail=warning)
    try:
        from safety.takeover import check_calibrated_camera_position, get_takeover_flags_status

        camera_moved = check_calibrated_camera_position(_read_current_camera_position())
    except ValueError as exc:
        warning = f"{PSA2_CAMERA_POSITION_CHANGED_PREFIX} {exc}"
        print(f"[GUI_TASK_PREFLIGHT] {warning}", flush=True)
        log_warning(
            warning,
            source="task_preflight",
            task=task_name,
            arm_id="psa2",
            warning_code="PSA2_CAMERA_POSITION_CHANGED",
        )
        raise HTTPException(status_code=409, detail=warning) from exc
    except HTTPException:
        raise
    except Exception as exc:
        warning = (
            f"{PSA2_CAMERA_POSITION_CHANGED_PREFIX} Unable to read the current PSA2 camera-arm position. "
            "Recalibrate before initializing the AI task."
        )
        print(f"[GUI_TASK_PREFLIGHT] {warning} error={exc}", flush=True)
        log_warning(
            warning,
            source="task_preflight",
            task=task_name,
            arm_id="psa2",
            warning_code="PSA2_CAMERA_POSITION_CHANGED",
        )
        raise HTTPException(status_code=409, detail=warning) from exc
    if camera_moved:
        warning = str(
            (get_takeover_flags_status() or {}).get("camera_position_warning")
            or f"{PSA2_CAMERA_POSITION_CHANGED_PREFIX} PSA2 camera position changed since calibration."
        )
        print(f"[GUI_TASK_PREFLIGHT] {warning}", flush=True)
        log_warning(
            warning,
            source="task_preflight",
            task=task_name,
            arm_id="psa2",
            warning_code="PSA2_CAMERA_POSITION_CHANGED",
        )
        raise HTTPException(status_code=409, detail=warning)
    rcm_warning = (get_takeover_flags_status() or {}).get("rcm_position_warning")
    if rcm_warning:
        raise HTTPException(status_code=409, detail=f"{rcm_warning} Complete calibration before starting a task.")
    raw_tool_type = arm4_status.get("tool_type")
    try:
        actual_tool_type = int(raw_tool_type)
    except (TypeError, ValueError):
        actual_tool_type = None
    if actual_tool_type not in required_tool_types:
        actual_label = PSA_TOOL_TYPE_LABELS.get(
            actual_tool_type,
            str(raw_tool_type) if raw_tool_type is not None else "not detected",
        )
        required_label = " or ".join(
            dict.fromkeys(
                PSA_TOOL_TYPE_LABELS.get(value, str(value)) for value in required_tool_types
            )
        )
        task_label = PSA4_TASK_LABELS.get(mapped_task, mapped_task)
        warning = (
            f"{PSA4_TOOL_TYPE_MISMATCH_PREFIX} PSA4 (arm 4) current instrument type is {actual_label}, "
            f"the {task_label} task requires instrument type {required_label}. "
            "Install the correct instrument, confirm PSA4 is Ready, then initialize the AI task."
        )
        print(
            "[GUI_TASK_PREFLIGHT] Task initialization blocked: "
            f"task={mapped_task} PSA4 toolType={actual_label} required={required_tool_types}.",
            flush=True,
        )
        log_warning(
            warning,
            source="task_preflight",
            task=task_name,
            arm_id="psa4",
            warning_code="PSA4_TOOL_TYPE_MISMATCH",
            tool_type=actual_tool_type,
            required_tool_type=required_tool_types[0] if len(required_tool_types) == 1 else list(required_tool_types),
            camera_serial_no=arm2_status.get("serial_no"),
        )
        raise HTTPException(status_code=409, detail=warning)

    print(
        "[GUI_TASK_PREFLIGHT] PSA2 and PSA4 are Ready, PSA4 is released, and tool matches; "
        f"task={mapped_task} PSA4 toolType={actual_tool_type} "
        f"PSA2 cameraSerial={arm2_status.get('serial_no')} AI task initialization allowed.",
        flush=True,
    )
    result = dict(arm4_status)
    result["psa2_status"] = arm2_status
    result["psa4_status"] = dict(arm4_status)
    result["task_name"] = mapped_task
    result["required_psa4_tool_type"] = actual_tool_type
    result["required_psa4_tool_types"] = list(required_tool_types)
    result["camera_serial_no"] = arm2_status.get("serial_no")
    return result


def _sample_goal_depth_m(selection: TaskPointSelection) -> float:
    """Read stereo depth at the first selected goal pixel, in meters."""
    import numpy as np

    player = getattr(manager.rt, "player", None)
    if player is None:
        raise RuntimeError("Runtime player is unavailable for goal-depth check.")
    # Keep the native result in a frame-specific cache; the planner reuses it.
    array = np.asarray(player.get_initial_depth())
    if array.ndim != 2 or not array.size:
        raise RuntimeError("Goal depth image is unavailable.")
    target_h, target_w = array.shape
    hook_w = int(getattr(_TASK_POINT_HOOK, "frame_width", 0) or 0)
    hook_h = int(getattr(_TASK_POINT_HOOK, "frame_height", 0) or 0)
    source_w = float(selection.frame_width or hook_w or target_w)
    source_h = float(selection.frame_height or hook_h or target_h)
    point = selection.points[0]
    x = min(max(int(round(float(point.x) * target_w / max(source_w, 1.0))), 0), target_w - 1)
    y = min(max(int(round(float(point.y) * target_h / max(source_h, 1.0))), 0), target_h - 1)
    if array.ndim < 2 or y >= array.shape[0] or x >= array.shape[1]:
        raise RuntimeError("Goal pixel is outside the depth image.")
    return float(array[y, x])


def _check_goal_depth_for_task_initialization(selection: TaskPointSelection) -> None:
    """Block vessel-task init when the selected goal is at or beyond the configured depth."""
    with _TASK_SELECTION_LOCK:
        selected_task = _TASK_SELECTION.get("selected_task")
    if _mapped_task_from_name(selected_task) != "vessel":
        return

    from safety.takeover import check_goal_depth, get_takeover_flags_status

    try:
        depth_m = _sample_goal_depth_m(selection)
        exceeded = check_goal_depth(depth_m)
    except HTTPException:
        raise
    except Exception as exc:
        player = getattr(manager.rt, "player", None)
        cancel_event = getattr(player, "_task_cancel_event", None)
        if cancel_event is not None and cancel_event.is_set():
            raise HTTPException(status_code=409, detail="Task initialization was cancelled.") from exc
        warning = (
            f"{GOAL_DEPTH_EXCEEDED_PREFIX} Unable to read the selected target depth. "
            "Recalibrate before initializing the AI task."
        )
        print(f"[GUI_TASK_PREFLIGHT] {warning} error={exc}", flush=True)
        log_warning(
            warning,
            source="task_preflight",
            warning_code="GOAL_DEPTH_EXCEEDED",
        )
        raise HTTPException(status_code=409, detail=warning) from exc
    if not exceeded:
        return
    warning = str(
        (get_takeover_flags_status() or {}).get("goal_depth_warning")
        or f"{GOAL_DEPTH_EXCEEDED_PREFIX} Selected goal depth exceeds the calibrated working distance."
    )
    print(f"[GUI_TASK_PREFLIGHT] {warning}", flush=True)
    log_warning(
        warning,
        source="task_preflight",
        warning_code="GOAL_DEPTH_EXCEEDED",
    )
    raise HTTPException(status_code=409, detail=warning)


def _check_task_points_in_stereo_overlap(selection: TaskPointSelection) -> None:
    """Reject left-frame prompts that leave frame 2 after the fixed stereo shift."""
    target_w = max(
        1,
        int(getattr(_TASK_POINT_HOOK, "frame_width", 0) or selection.frame_width or 1),
    )
    source_w = max(1.0, float(selection.frame_width or target_w))
    for index, point in enumerate(selection.points, start=1):
        left_x = float(point.x) * target_w / source_w
        right_x = left_x - 30.0
        if right_x > 0.0:
            continue
        warning = (
            f"{STEREO_POINT_OUT_OF_VIEW_PREFIX} Selected point {index} is outside the right "
            "rectified image after the 30 px stereo shift. Select a point farther from the left edge."
        )
        print(f"[GUI_TASK_PREFLIGHT] {warning}", flush=True)
        log_warning(
            warning,
            source="task_point_selection",
            warning_code="STEREO_POINT_OUT_OF_VIEW",
        )
        raise HTTPException(status_code=409, detail=warning)


def _refresh_camera_streams_if_idle() -> bool:
    """Reopen stereo captures after a task ends, but never while a task thread is live."""
    with manager.rt.lock:
        idle = (
            getattr(manager.rt, "initialized", False)
            and manager.rt.player is not None
            and manager.rt.current_task is None
        )
    if not idle:
        return False
    try:
        manager._ensure_player_camera_streams(force_reopen=False)
        return True
    except Exception:
        return False


@_guard_task_transition
def _abandon_active_task_for_selection(
    message: str = "Task abandoned; ready for task selection.",
    timeout_sec: float = 0.35,
    task_name: str | None = None,
    selection_client_id: str | None = None,
    runtime_task_started_at: float | None = None,
    runtime_task_client_id: str | None = None,
) -> Dict[str, Any]:
    """Page 5 back/cancel: stop the current task thread without treating it as completed."""
    mapped_task = _mapped_task_from_name(task_name)
    if selection_client_id is not None:
        _ABANDONED_SELECTION_IDS.add(str(selection_client_id))
    with _TASK_ABANDON_LOCK:
        if not _selection_matches_task(
            mapped_task,
            selection_client_id,
            runtime_task_started_at,
            runtime_task_client_id,
        ):
            status = _status_with_validation()
            status["task_abandoned"] = False
            status["task_selection_cleared"] = False
            status["task_thread_stopped_before_force"] = None
            status["camera_streams_refreshed"] = False
            status["message"] = "Task abandon ignored because task selection changed."
            return status
        selection_cleared = _clear_gui_task_state_if_matches(
            mapped_task,
            message,
            selection_client_id,
            runtime_task_started_at,
            runtime_task_client_id,
        )
        if not selection_cleared:
            status = _status_with_validation()
            status.update(
                task_abandoned=False,
                task_selection_cleared=False,
                task_thread_stopped_before_force=None,
                camera_streams_refreshed=False,
                message="Task cancellation was not applied because the selection or run identity changed. Retry from the current task page.",
            )
            return status
        try:
            manager.cancel_task()
        except Exception:
            pass
        stopped = _wait_for_task_thread_to_stop(timeout_sec)
        if not stopped:
            _clear_runtime_task_after_stop(message)
        else:
            with manager.rt.lock:
                task_thread = manager.rt.task_thread
                if task_thread is None or not task_thread.is_alive():
                    manager.rt.current_task = None
                    manager.rt.task_thread = None
                    if getattr(manager.rt, "initialized", False):
                        manager.rt.state = "ready"
                        manager.rt.message = message
                        manager.rt.last_error = None
        _prepare_runtime_for_next_task()
        camera_streams_refreshed = _refresh_camera_streams_if_idle()
        status = _status_with_validation()
        status["task_abandoned"] = True
        status["task_selection_cleared"] = selection_cleared
        status["task_thread_stopped_before_force"] = stopped
        status["camera_streams_refreshed"] = camera_streams_refreshed
        status["message"] = message
        return status


@_guard_task_transition
def _prepare_completed_task_return(timeout_sec: float = 5.0) -> Dict[str, Any]:
    """Page 8 Next task: wait for cleanup, then return to Page 4 selection."""
    print("[GUI_TASK] Page 8 next-task cleanup requested.", flush=True)
    stopped = _wait_for_task_thread_to_stop(timeout_sec)
    print(f"[GUI_TASK] Page 8 next-task cleanup: task_thread_stopped_before_force={stopped}", flush=True)
    if not stopped:
        raise RuntimeError("Completed task cleanup is still running; next task was not started.")
    with manager.rt.lock:
        task_thread = manager.rt.task_thread
        if task_thread is None or not task_thread.is_alive():
            manager.rt.current_task = None
            manager.rt.task_thread = None
            if getattr(manager.rt, "initialized", False):
                manager.rt.state = "ready"
                manager.rt.message = "Completed task return; ready for task selection."
                manager.rt.last_error = None
    _clear_gui_task_state("Completed task return; ready for task selection.")
    _prepare_runtime_for_next_task()
    status = _status_with_validation()
    status["task_completed_return_prepared"] = True
    status["task_thread_stopped_before_force"] = stopped
    status["camera_streams_refreshed"] = False
    status["camera_streams_refresh_deferred"] = True
    status["message"] = "Completed task return; ready for task selection."
    print(
        f"[GUI_TASK] Page 8 next-task cleanup finished: "
        f"runtime_task_active={status.get('runtime_task_active')}, "
        "camera_streams_refresh_deferred=True",
        flush=True,
    )
    return status


def _is_completed_tissue_voice_motion_emergency(status: Dict[str, Any]) -> bool:
    """True when Page 9 came from a tissue voice-motion stop after a confirmed grasp."""
    task_flags = status.get("task_flags") or {}
    task_name = str(
        status.get("last_completed_task")
        or task_flags.get("task_name")
        or status.get("current_task")
        or ""
    ).strip().lower()
    resolution = str(
        status.get("final_confirmation_resolution")
        or task_flags.get("final_confirmation_resolution")
        or ""
    ).strip().lower()
    reason = str(
        status.get("takeover_emergency_reason")
        or (status.get("takeover_flags") or {}).get("emergency_reason")
        or ""
    ).strip().lower()
    lift_handoff = bool(status.get("tissue_lift_voice_handoff"))
    return bool(
        _mapped_task_from_name(task_name) == "tissue"
        and bool(status.get("task_completed") or task_flags.get("task_completed"))
        and (
            lift_handoff
            or (
                resolution in {"confirmed", "manual_confirmed", "terminal_confirmed"}
                and reason.startswith("voice directional motion emergency stop:")
            )
        )
    )


def _is_calibration_voice_motion_emergency(status: Dict[str, Any]) -> bool:
    """True when Page 9 came from a Page 3 calibration-motion watchdog stop."""
    reason = str(
        status.get("takeover_emergency_reason")
        or (status.get("takeover_flags") or {}).get("emergency_reason")
        or ""
    ).strip().lower()
    return reason.startswith("calibration motion emergency stop:")


def _is_camera_angle_emergency(status: Dict[str, Any]) -> bool:
    """True when camera-angle invalidation stopped an AI task."""
    flags = status.get("takeover_flags") or {}
    reason = str(status.get("takeover_emergency_reason") or flags.get("emergency_reason") or "").lower()
    return "camera angle changed" in reason or bool(flags.get("camera_angle_warning"))


PSA4_RECOVERY_CALLBACK_TIMEOUT_SEC = 0.75


def _psa4_callback_state_is_safe(status: Dict[str, Any]) -> tuple[bool, str]:
    """Check the callback state required before Page 9 may release Hold."""
    if not bool(status.get("is_engaged")):
        return False, "PSA4 is not engaged."
    if not bool(status.get("is_ready")):
        return False, "PSA4 is not Ready."
    if bool(status.get("is_under_control")):
        return False, "PSA4 is under surgeon control."
    if not bool(status.get("is_swappable")):
        return False, "PSA4 has not been released by the surgeon."
    return True, ""


def _require_fresh_safe_psa4_callback() -> Dict[str, Any]:
    """Wait briefly for the state-sync callback; never drain supervisor DDS here."""
    from safety.takeover import (
        psa_control_callback_sequence,
        psa_control_callback_status,
        wait_for_fresh_psa_control_callback,
    )

    started_at = time.monotonic()
    emergency_diag.stage("callback_sequence_read")
    baseline_sequence = psa_control_callback_sequence(3)
    # Refresh before deciding: the cached takeover state may predate arm release.
    print(
        "[EMERGENCY_CLEAR] stage=psa4_callback_request "
        f"baseline_sequence={baseline_sequence} timeout_sec={PSA4_RECOVERY_CALLBACK_TIMEOUT_SEC}",
        flush=True,
    )
    emergency_diag.stage("state_publication_request", baseline_sequence=baseline_sequence)
    _request_fresh_arm_state_publication(("psa4",))
    remaining_sec = max(0.0, PSA4_RECOVERY_CALLBACK_TIMEOUT_SEC - (time.monotonic() - started_at))
    emergency_diag.stage("callback_wait")
    status = wait_for_fresh_psa_control_callback(
        3,
        baseline_sequence,
        remaining_sec,
    )
    if status is None:
        status = psa_control_callback_status(3)
        print(
            "[EMERGENCY_CLEAR] stage=psa4_callback_timeout "
            f"baseline_sequence={baseline_sequence} latest_status={status} "
            f"elapsed_sec={time.monotonic() - started_at:.3f}",
            flush=True,
        )
        if status is None:
            raise RuntimeError(
                "Emergency recovery blocked: PSA4 has not published a control state. "
                "Keep the arm released, then retry."
            )
    safe, reason = _psa4_callback_state_is_safe(status)
    print(
        "[EMERGENCY_CLEAR] stage=psa4_callback_received "
        f"safe={safe} reason={reason or 'none'} status={status} "
        f"elapsed_sec={time.monotonic() - started_at:.3f}",
        flush=True,
    )
    emergency_diag.stage("callback_validated", safe=safe, reason=reason, callback_sequence=status.get("sequence"))
    if not safe:
        raise RuntimeError(f"Emergency recovery blocked: {reason} Retry after PSA4 is Ready and released.")
    return status


def _emergency_return_status_snapshot() -> Dict[str, Any]:
    """Recovery routing needs local state, never a synchronous hardware poll."""
    from safety.takeover import get_takeover_flags_status
    from task_status_flags import get_task_flags_snapshot

    with _bounded_lock(_EMERGENCY_STATUS_CACHE_LOCK, 1.0, "Emergency recovery status cache"):
        status = dict(_EMERGENCY_STATUS_CACHE or {})
    with _bounded_lock(manager.rt.lock, 1.0, "Emergency recovery runtime state"):
        for key in ("initialized", "state", "current_task", "last_completed_task",
                    "last_completed_task_at", "message", "last_error"):
            status[key] = getattr(manager.rt, key, None)
    flags = get_takeover_flags_status()
    task_flags = get_task_flags_snapshot()
    status.update(task_flags=task_flags, task_completed=bool(task_flags.get("task_completed")),
                  final_confirmation_resolution=task_flags.get("final_confirmation_resolution"),
                  tissue_lift_voice_handoff=bool(getattr(
                      getattr(manager.rt, "player", None), "_tissue_lift_voice_handoff", False)))
    status.update(takeover_flags=flags,
                  takeover_emergency_reason=flags.get("emergency_reason"),
                  takeover_emergency_stop=bool(flags.get("emergency_stop")))
    return status


def _prepare_emergency_stop_return(
    timeout_sec: float = 5.0,
    *,
    origin_page: Optional[str] = None,
) -> Dict[str, Any]:
    """Page 9 Return: join the task thread, recover holds, then route to p3/p4/p8."""
    global _EMERGENCY_STATUS_CACHE
    print(
        "[EMERGENCY_CLEAR] stage=request "
        f"origin_page={origin_page!r} runtime_state={getattr(manager.rt, 'state', None)!r} "
        f"initialized={bool(getattr(manager.rt, 'initialized', False))}",
        flush=True,
    )
    emergency_diag.stage("local_snapshot")
    recovery_status = _emergency_return_status_snapshot()
    voice_motion_recovery_candidate = _is_completed_tissue_voice_motion_emergency(recovery_status)
    normalized_origin_page = str(origin_page or "").strip().lower().lstrip("#")
    calibration_motion_recovery_candidate = bool(
        normalized_origin_page == "p3"
        or _is_calibration_voice_motion_emergency(recovery_status)
        or _is_camera_angle_emergency(recovery_status)
    )
    if str(getattr(manager.rt, "state", "") or "") != "emergency_stop":
        emergency_diag.stage("stop_submission")
        manager.emergency_stop(source="Page 9 return cleanup", include_status=False)
    emergency_diag.stage("gui_cleanup")
    _clear_gui_task_state("Emergency stop cleanup in progress.")
    grace_timeout = min(2.0, max(0.0, float(timeout_sec)))
    emergency_diag.stage("task_grace_wait")
    stopped = _wait_for_task_thread_to_stop(grace_timeout)
    force_interrupted = False
    blocked_at = ""
    if not stopped:
        emergency_diag.stage("task_force_interrupt")
        blocked_at = _log_task_thread_stack("page9-emergency-return-grace-timeout")
        with _bounded_lock(manager.rt.lock, 1.0, "Emergency recovery runtime state"):
            task_thread = manager.rt.task_thread
        if task_thread is not None and task_thread.is_alive():
            manager._force_interrupt_thread(task_thread)
            force_interrupted = True
        emergency_diag.stage("task_final_wait")
        stopped = _wait_for_task_thread_to_stop(max(0.0, float(timeout_sec) - grace_timeout))
    print(
        f"[EMERGENCY_CLEAR] stage=task_shutdown "
        f"task_thread_stopped={stopped} force_interrupted={force_interrupted}",
        flush=True,
    )
    emergency_diag.stage("task_shutdown_result", stopped=stopped, force_interrupted=force_interrupted)
    if not stopped:
        raise RuntimeError(
            "Emergency-stop cleanup could not terminate the task; remain on the emergency page. "
            f"Last task location: {blocked_at}"
        )

    emergency_diag.stage("proxy_lookup")
    recovery_proxies = []
    player = getattr(manager.rt, "player", None)
    if getattr(manager.rt, "initialized", False):
        if player is None:
            raise RuntimeError(
                "Emergency recovery cannot access the initialized PSA4 proxy."
            )
        proxy = getattr(player, "p4", None)
        if proxy is None:
            voice_player = getattr(player, "voice_player", None)
            get_proxy = getattr(voice_player, "get_proxy_by_id", None)
            if callable(get_proxy):
                proxy = get_proxy("psa4")
        if proxy is None:
            raise RuntimeError("Emergency recovery cannot reactivate PSA4.")
        recovery_proxies.append(proxy)
        print("[EMERGENCY_CLEAR] stage=psa4_proxy_ready", flush=True)
        emergency_diag.stage("psa4_callback_guard")
        arm_status = _require_fresh_safe_psa4_callback()

    recovery_stage = "release_hold"
    try:
        emergency_diag.stage("runtime_recovery")
        hold_released = manager.recover_from_emergency(
            recovery_proxies=recovery_proxies,
        )
        print(
            f"[EMERGENCY_CLEAR] stage=hold_released released={hold_released}",
            flush=True,
        )
        if recovery_proxies:
            from safety.takeover import psa_control_callback_status

            recovery_stage = "post_release_callback_check"
            emergency_diag.stage("post_release_callback")
            post_release_status = psa_control_callback_status(3)
            state_changed = bool(
                post_release_status
                and int(post_release_status.get("sequence") or 0)
                > int(arm_status.get("sequence") or 0)
            )
            safe, reason = _psa4_callback_state_is_safe(post_release_status or {})
            print(
                "[EMERGENCY_CLEAR] stage=post_release_callback "
                f"state_changed={state_changed} safe={safe} reason={reason or 'none'} "
                f"status={post_release_status}",
                flush=True,
            )
            if state_changed and not safe:
                manager.emergency_stop(
                    source=f"Emergency recovery interrupted by hardware state: {reason}",
                    include_status=False,
                )
                raise RuntimeError(
                    f"Emergency recovery blocked: PSA4 changed during Hold release: {reason}"
                )
        # Hold is released first so a blocked move_cp can return; abort stays
        # latched so remaining reset waypoints are skipped.
        recovery_stage = "arm_reset_idle_wait"
        emergency_diag.stage("arm_reset_wait")
        reset_idle = manager.wait_for_arm_reset_idle(min(2.0, max(0.0, float(timeout_sec))))
        emergency_diag.stage("arm_reset_result", idle=reset_idle)
        print(
            f"[EMERGENCY_CLEAR] stage=arm_reset_idle idle={reset_idle}",
            flush=True,
        )
    except Exception as exc:
        print(
            f"[EMERGENCY_CLEAR] stage=blocked recovery_stage={recovery_stage} error={exc}",
            flush=True,
        )
        raise RuntimeError(
            "Emergency-stop cleanup could not release the controller hold; remain on the emergency page. "
            f"Controller error: {exc}"
        ) from exc

    if calibration_motion_recovery_candidate:
        if not reset_idle:
            manager.emergency_stop(source="Calibration movement is still stopping.", include_status=False)
            raise RuntimeError("Calibration movement is still stopping; remain on the emergency page.")
        print("[EMERGENCY_CLEAR] stage=calibration_motion_wait", flush=True)
        emergency_diag.stage("calibration_motion_lock")
        calibration_stopped = _CALIBRATION_MOTION_LOCK.acquire(
            timeout=max(0.0, float(timeout_sec))
        )
        if not calibration_stopped:
            raise RuntimeError(
                "Calibration movement is still stopping; remain on the emergency page."
            )
        _CALIBRATION_MOTION_LOCK.release()

    voice_motion_recovery_allowed = False
    voice_motion_recovery_warning = ""
    if voice_motion_recovery_candidate:
        try:
            emergency_diag.stage("voice_preflight")
            # Reuse recovery's callback validation; never drain DDS from this worker.
            _require_fresh_safe_psa4_callback()
            voice_motion_recovery_allowed = True
        except Exception as exc:
            voice_motion_recovery_warning = f"Unable to verify PSA4 for voice recovery: {exc}"

    emergency_diag.stage("runtime_state_lock")
    with _bounded_lock(manager.rt.lock, 1.0, "Emergency recovery runtime state"):
        task_thread = manager.rt.task_thread
        if task_thread is None or not task_thread.is_alive():
            manager.rt.current_task = None
            manager.rt.task_thread = None
            if getattr(manager.rt, "initialized", False):
                manager.rt.state = "ready"
                manager.rt.message = (
                    "Voice-motion emergency cleared; returning to the completed tissue task."
                    if voice_motion_recovery_allowed
                    else "Emergency stop cleared; ready for task selection."
                )
                manager.rt.last_error = None
    if voice_motion_recovery_allowed:
        player = getattr(manager.rt, "player", None)
        if player is not None:
            for event_name in ("_task_cancel_event", "_task_confirm_event"):
                event = getattr(player, event_name, None)
                clear_event = getattr(event, "clear", None)
                if callable(clear_event):
                    try:
                        clear_event()
                    except Exception:
                        pass
            try:
                player._finished = False
                player._awaiting_task_confirmation = False
                player._tissue_directional_voice_control_active = True
                player._tissue_lift_voice_handoff = False
            except Exception:
                pass
    else:
        emergency_diag.stage("next_task_cleanup")
        _clear_gui_task_state("Emergency stop cleared; ready for task selection.")
        _prepare_runtime_for_next_task(reset_player_state=False)
    if calibration_motion_recovery_candidate:
        emergency_diag.stage("calibration_prepare")
        calibration_status = _prepare_calibration_page("page3-emergency-recovery")
        if not calibration_status.get("calibration_prepare_ready"):
            raise RuntimeError("Calibration recovery is not ready; remain on the emergency page and retry.")
    # Complete recovery without another DDS read; ordinary polling refreshes
    # display-only hardware fields after this worker has finished.
    emergency_diag.stage("final_snapshot")
    status = _emergency_return_status_snapshot()
    status["emergency_return_prepared"] = True
    status["emergency_return_target"] = (
        "p8"
        if voice_motion_recovery_allowed
        else "p3"
        if calibration_motion_recovery_candidate
        else "p4"
    )
    status["voice_motion_recovery_candidate"] = voice_motion_recovery_candidate
    status["voice_motion_recovery_restored"] = voice_motion_recovery_allowed
    status["voice_motion_recovery_warning"] = voice_motion_recovery_warning
    status["calibration_motion_recovery_candidate"] = calibration_motion_recovery_candidate
    status["emergency_origin_page"] = normalized_origin_page or None
    status["task_thread_stopped_before_return"] = stopped
    status["task_thread_force_interrupted"] = force_interrupted
    status["controller_hold_released"] = hold_released
    status["camera_streams_refreshed"] = False
    status["camera_streams_refresh_deferred"] = True
    status["message"] = (
        "Voice-motion emergency cleared; return to Page 8 for tissue voice control."
        if voice_motion_recovery_allowed
        else calibration_status.get("message", "Emergency stop cleared; return to calibration.")
        if calibration_motion_recovery_candidate
        else "Emergency stop cleared; ready for task selection."
    )
    print(
        "[EMERGENCY_CLEAR] stage=complete "
        f"target={status['emergency_return_target']} hold_released={hold_released} "
        f"task_thread_stopped={stopped}",
        flush=True,
    )
    emergency_diag.stage("final_cache_lock")
    with _bounded_lock(_EMERGENCY_STATUS_CACHE_LOCK, 1.0, "Emergency recovery status cache"):
        _EMERGENCY_STATUS_CACHE = dict(status)
    emergency_diag.stage("recovery_complete")
    return status


def _apply_task_status_aliases(status: Dict[str, Any]) -> None:
    """Flatten nested task_flags onto the top-level /api/status payload."""
    task_flags = status.get("task_flags") or {}
    task_active = bool(status.get("current_task") or _runtime_task_is_active())
    idle_last_completed = bool(
        status.get("last_completed_task")
        and not task_active
    )
    status["task_completed"] = bool(
        task_flags.get("task_completed")
        or idle_last_completed
    )
    status["task_completed_at"] = (
        task_flags.get("task_completed_at")
        or status.get("last_completed_task_at")
        or 0.0
    )
    status["task_failed"] = bool(task_flags.get("task_failed"))
    status["task_failed_at"] = task_flags.get("task_failed_at") or 0.0
    status["task_error"] = (
        task_flags.get("task_error") or status.get("last_error")
        if status["task_failed"]
        else None
    )


def _status_with_validation(*, _allow_emergency_recovery: bool = False) -> Dict[str, Any]:
    """Build the shared /api/status payload. Not a loop; each GET / poll calls this once."""
    global _EMERGENCY_STATUS_CACHE, _INITIALIZATION_STATE_READING
    if _EMERGENCY_RECOVERY_ACTIVE.is_set() and not _allow_emergency_recovery:
        with _EMERGENCY_STATUS_CACHE_LOCK:
            if _EMERGENCY_STATUS_CACHE is not None:
                return dict(_EMERGENCY_STATUS_CACHE)
    _install_gui_task_confirmation_bridge()
    status = manager.get_status()

    # Arm connection / readiness for Page 1–2. Init hides live values; otherwise
    # use the last init snapshot or a fresh supervisor isEngaged/isReady read.
    initialization_in_progress = bool(_INITIALIZATION_STATE_READING)
    status["initialization_in_progress"] = initialization_in_progress
    if initialization_in_progress:
        status["arm_connection"] = {arm: None for arm in FIXED_INIT_ARMS}
        status["selected_arms_ready"] = None
        status["arm_freshness"] = {
            arm: {
                "arm_id": arm,
                "is_ready": None,
                "is_engaged": None,
                "connected": None,
                "healthy": None,
                "link_alive": None,
                "link_state": "reading",
                "error": None,
            }
            for arm in FIXED_INIT_ARMS
        }
    elif _FIXED_INIT_ARM_CONNECTION is not None:
        # Keep the result of the most recent full initialization authoritative.
        # ArmProxy.is_connected is sticky in CSR and may remain true after an
        # arm has been unplugged or after a failed reconnect attempt.
        status["arm_connection"] = dict(_FIXED_INIT_ARM_CONNECTION)
        selected = list(FIXED_INIT_ARMS)
        status["selected_arms_ready"] = bool(
            selected and all(status["arm_connection"].get(arm, False) for arm in selected)
        )
    elif status.get("initialized") and getattr(manager.rt, "player", None) is not None:
        # Live GUI "connected" follows supervisor isEngaged, not sticky ArmProxy.is_connected.
        try:
            engaged_states = _read_fresh_psa_engaged_states()
            ready_states = _read_fresh_psa_ready_states()
            arm_freshness = {}
            live_connections = {
                arm: False
                for arm in FIXED_INIT_ARMS
            }
            for arm in FIXED_INIT_ARMS:
                index = int(arm[-1]) - 1
                engaged_state = engaged_states[index] if 0 <= index < len(engaged_states) else None
                ready_state = ready_states[index] if 0 <= index < len(ready_states) else None
                engaged = getattr(engaged_state, "isEngaged", False) if engaged_state is not None else False
                ready = getattr(ready_state, "isReady", False) if ready_state is not None else False
                if callable(engaged):
                    engaged = engaged()
                if callable(ready):
                    ready = ready()
                live_connections[arm] = bool(engaged)
                arm_freshness[arm] = {
                    "arm_id": arm,
                    "is_ready": bool(ready),
                    "is_engaged": bool(engaged),
                    "connected": bool(engaged),
                    "healthy": bool(engaged),
                    "link_alive": bool(engaged),
                    "link_state": "alive" if engaged else "not_engaged",
                }
            status["arm_freshness"] = arm_freshness
            status["arm_connection"] = live_connections
            status["selected_arms_ready"] = bool(
                FIXED_INIT_ARMS
                and all(live_connections.get(arm, False) for arm in FIXED_INIT_ARMS)
            )
        except Exception:
            # The initialization result remains available if a transient DDS
            # read fails while constructing a normal status response.
            pass

    # Page 7/8: flatten runtime task_flags plus GUI confirmation overlay.
    _apply_task_status_aliases(status)
    task_flags = status.get("task_flags") or {}
    runtime_awaiting_confirmation = bool(status.get("awaiting_task_confirmation"))
    task_completed_snapshot = bool(status.get("task_completed"))
    gui_confirmation = _gui_task_confirmation_status()
    gui_confirmation_visible_until = float(gui_confirmation.get("visible_until") or 0.0)
    gui_confirmation_visible = bool(gui_confirmation_visible_until and time.time() <= gui_confirmation_visible_until)
    confirmation_reached = bool(
        task_flags.get("final_confirmation_reached")
        or gui_confirmation.get("reached")
        or runtime_awaiting_confirmation
    )
    confirmation_waiting = bool(
        task_flags.get("final_confirmation_waiting")
        or gui_confirmation.get("awaiting")
        or runtime_awaiting_confirmation
    ) and not task_completed_snapshot
    status["final_confirmation_reached"] = confirmation_reached
    status["final_confirmation_waiting"] = confirmation_waiting
    status["final_confirmation_visible"] = bool(confirmation_waiting or gui_confirmation_visible)
    status["final_confirmation_task_name"] = (
        task_flags.get("final_confirmation_task_name")
        or gui_confirmation.get("task_name")
    )
    status["final_confirmation_requested_at"] = (
        task_flags.get("final_confirmation_requested_at")
        or gui_confirmation.get("requested_at")
    )
    status["final_confirmation_source"] = (
        task_flags.get("final_confirmation_source")
        or gui_confirmation.get("source")
    )
    status["final_confirmation_resolved_at"] = (
        task_flags.get("final_confirmation_resolved_at")
        or gui_confirmation.get("resolved_at")
    )
    status["final_confirmation_resolution"] = (
        task_flags.get("final_confirmation_resolution")
        or gui_confirmation.get("resolution")
    )
    status["awaiting_task_confirmation"] = confirmation_waiting
    status["task_confirmation_visible"] = status["final_confirmation_visible"]
    status["task_confirmation_task_name"] = status["final_confirmation_task_name"]
    status["task_confirmation_requested_at"] = status["final_confirmation_requested_at"]
    status["task_confirmation_source"] = status["final_confirmation_source"]
    status["task_confirmation_resolved_at"] = status["final_confirmation_resolved_at"]
    status["task_confirmation_resolution"] = status["final_confirmation_resolution"]
    status["task_confirmation_visible_until"] = gui_confirmation_visible_until
    status["runtime_task_active"] = _runtime_task_is_active()
    status["debug_task_lifecycle"] = _task_lifecycle_debug_snapshot()

    # Kick the 100 ms-throttled PSA ready/RCM poll, then copy takeover flags into the payload.
    _refresh_takeover_flags_from_hardware()
    try:
        from safety.takeover import get_takeover_flags_status

        takeover_flags = get_takeover_flags_status()
    except Exception:
        takeover_flags = {}
    status["takeover_flags"] = takeover_flags
    with _CONNECTIVITY_FAILURE_LOCK:
        status["connectivity_safety_failure"] = dict(_CONNECTIVITY_SAFETY_FAILURE)

    # Map takeover flags onto GUI emergency-stop: PSA not Ready, hardware e-stop, or arm swap.
    from safety.motion_watchdog import takeover_stop_reason

    task_active = _runtime_task_is_active()
    explicit_emergency_stop = bool(takeover_flags.get("emergency_stop"))
    emergency_reason = takeover_stop_reason(takeover_flags, include_control_flags=task_active)
    psa2_not_ready_emergency = bool(
        explicit_emergency_stop
        and emergency_reason
        and "PSA2" in emergency_reason
        and "not Ready" in emergency_reason
    )
    psa4_not_ready_emergency = bool(
        explicit_emergency_stop
        and emergency_reason
        and "PSA4" in emergency_reason
        and "not Ready" in emergency_reason
    )
    readiness_emergency_source = (
        "psa2_not_ready"
        if psa2_not_ready_emergency
        else "psa4_not_ready"
        if psa4_not_ready_emergency
        else None
    )
    swap_takeover_during_task = bool(emergency_reason) and not explicit_emergency_stop
    status["takeover_task_active"] = task_active
    status["takeover_emergency_stop"] = explicit_emergency_stop or swap_takeover_during_task
    status["takeover_emergency_reason"] = emergency_reason
    status["takeover_emergency_source"] = (
        readiness_emergency_source
        if readiness_emergency_source
        else "hardware_emergency_stop"
        if explicit_emergency_stop
        else "arm3_arm4_swap"
        if swap_takeover_during_task
        else None
    )
    if status["takeover_emergency_stop"] and status.get("state") != "emergency_stop":
        try:
            manager.emergency_stop(
                source=emergency_reason or "Emergency stop triggered by hardware takeover",
            )
            status = manager.get_status()
            status["takeover_flags"] = takeover_flags
            status["takeover_task_active"] = _runtime_task_is_active()
            status["takeover_emergency_stop"] = True
            status["takeover_emergency_reason"] = emergency_reason
            status["takeover_emergency_source"] = (
                readiness_emergency_source
                if readiness_emergency_source
                else "hardware_emergency_stop"
                if explicit_emergency_stop
                else "arm3_arm4_swap"
            )
        except Exception:
            status["state"] = "emergency_stop"
            status["message"] = emergency_reason or "Emergency stop triggered by hardware takeover"
            status["takeover_emergency_reason"] = emergency_reason
            status["takeover_emergency_source"] = (
                readiness_emergency_source
                if readiness_emergency_source
                else "hardware_emergency_stop"
                if explicit_emergency_stop
                else "arm3_arm4_swap"
            )

    # Page 3 camera check, Page 4 task selection, Page 5 point picker, Page 7 overlay.
    status["tissue_lift_voice_handoff"] = bool(
        getattr(getattr(manager.rt, "player", None), "_tissue_lift_voice_handoff", False)
    )
    status["voice_motion_emergency_recovery_candidate"] = (
        _is_completed_tissue_voice_motion_emergency(status)
    )
    status.update(_LAST_CAMERA_VALIDATION)
    status["fixed_init_arms"] = list(FIXED_INIT_ARMS)
    status["fixed_video_left_source"] = manager.get_video_left_source()
    status["fixed_video_right_source"] = manager.get_video_right_source()
    with _TASK_SELECTION_LOCK:
        status.update(_TASK_SELECTION)
    status.update(_TASK_POINT_HOOK.status())
    status.update(_TASK_VISUALIZATION_HOOK.status())
    progress = getattr(getattr(manager.rt, "player", None), "initialization_progress", None)
    if progress is not None:
        status.update(progress.status())
    selected_task = status.get("selected_task")
    if status.get("task_point_picker_active"):
        selected_task = selected_task or status.get("current_task")
        status["task_point_prompt"] = _point_prompt_for_task(selected_task, "active")
    elif selected_task:
        status["task_point_prompt"] = _point_prompt_for_task(selected_task, "initial")
    else:
        status["task_point_prompt"] = status.get("task_point_picker_message") or "Task point picker is idle."
    invalidating_warning = next(
        (
            value
            for value in (
                takeover_flags.get("camera_angle_warning"),
                takeover_flags.get("camera_optical_warning"),
                takeover_flags.get("rcm_position_warning"),
                takeover_flags.get("camera_position_warning"),
            )
            if value
        ),
        None,
    )
    if invalidating_warning:
        invalidate_checkpoint(str(invalidating_warning))
    with _EMERGENCY_STATUS_CACHE_LOCK:
        _EMERGENCY_STATUS_CACHE = dict(status)
    return status

def _run_exclusive_system_action(action, *args) -> Dict[str, Any]:
    """Serialize Page 1 init/validate so two clicks cannot start overlapping CSR sessions."""
    if not _SYSTEM_ACTION_LOCK.acquire(blocking=False):
        status = _status_with_validation()
        status["message"] = "System initialization is already running. Please wait."
        status["action_in_progress"] = True
        return status

    try:
        return action(*args)
    finally:
        _SYSTEM_ACTION_LOCK.release()


def _validate_camera_frames(timeout_sec: float = 2.0) -> Dict[str, Any]:
    """Page 1: both eyes must produce distinct, non-empty frames."""
    if not getattr(manager.rt, "initialized", False) or getattr(manager.rt, "player", None) is None:
        return {
            "checked": True,
            "camera_frames_ready": False,
            "camera_validation_detail": "Runtime player is not initialized.",
        }

    results = []
    for label in ("left", "right"):
        try:
            frame = _read_gui_camera_frame(label, timeout=timeout_sec)
        except queue.Empty:
            return {
                "checked": True,
                "camera_frames_ready": False,
                "camera_validation_detail": f"{label} camera timed out while waiting for a frame.",
            }
        except Exception as exc:
            return {
                "checked": True,
                "camera_frames_ready": False,
                "camera_validation_detail": f"{label} camera read failed: {exc}",
            }

        shape = getattr(frame, "shape", None)
        if frame is None or shape is None or len(shape) < 2 or shape[0] <= 0 or shape[1] <= 0:
            return {
                "checked": True,
                "camera_frames_ready": False,
                "camera_validation_detail": f"{label} camera produced an invalid frame.",
            }
        results.append((label, int(shape[1]), int(shape[0])))

    # Seed freeze detection before waiting, without rejecting startup blue frames.
    connectivity_monitor.video_snapshot()
    time.sleep(connectivity_monitor.video_validation_observation_sec)
    video_quality = connectivity_monitor.video_snapshot()
    left_fingerprint = (video_quality.get("left") or {}).get("fingerprint")
    right_fingerprint = (video_quality.get("right") or {}).get("fingerprint")
    if left_fingerprint and left_fingerprint == right_fingerprint:
        ### Evaluate duplicate streams after the startup observation window so
        ### identical temporary no-signal frames can recover first.
        return {
            "checked": True,
            "camera_frames_ready": False,
            "camera_validation_detail": (
                "Left and right cameras returned identical image content; "
                "check for a disconnected or duplicated video signal."
            ),
        }
    failed_video = [
        (side, video_quality.get(side) or {})
        for side in ("left", "right")
        if not bool((video_quality.get(side) or {}).get("healthy"))
    ]
    if failed_video:
        detail = "; ".join(
            f"{side} camera: {item.get('error') or 'image is not meaningful'}"
            for side, item in failed_video
        )
        return {
            "checked": True,
            "camera_frames_ready": False,
            "camera_validation_detail": detail,
        }

    return {
        "checked": True,
        "camera_frames_ready": True,
        "camera_validation_detail": "Camera frames validated: "
        + ", ".join(f"{label} {w}x{h}" for label, w, h in results),
    }


def _read_camera_frame(cap, side: str, timeout: float = 1.0):
    """Read one BGR frame from a live capture, preferring the latest buffered image."""
    with _bounded_lock(manager._camera_stream_lock, timeout, f"{side} camera stream"):
        latest = getattr(cap, "latest", None)
        if callable(latest):
            frame = latest()
        else:
            frame = None
        if frame is None:
            try:
                frame = cap.read(timeout=timeout)
            except queue.Empty as exc:
                raise RuntimeError(f"{side} camera timed out while waiting for a frame.") from exc
        if frame is None:
            raise RuntimeError(f"{side} camera produced an empty frame.")
        return frame


def _camera_capture_is_released(cap) -> bool:
    """True when the OpenCV capture is closed, missing, or its reader thread died."""
    if cap is None:
        return True
    if bool(getattr(cap, "_released", False)):
        return True
    reader_thread = getattr(cap, "_reader_thread", None)
    if reader_thread is not None:
        try:
            if not reader_thread.is_alive():
                return True
        except Exception:
            return True
    raw_cap = getattr(cap, "cap", None)
    is_opened = getattr(raw_cap, "isOpened", None)
    if callable(is_opened):
        try:
            return not bool(is_opened())
        except Exception:
            return True
    return False


def _runtime_task_is_active() -> bool:
    """True while a VisPlayer task thread is still running."""
    with manager.rt.lock:
        task_thread = manager.rt.task_thread
        return bool(manager.rt.current_task or (task_thread is not None and task_thread.is_alive()))


def _task_lifecycle_debug_snapshot() -> Dict[str, Any]:
    """Compact task-thread snapshot attached to /api/status debug logs."""
    with manager.rt.lock:
        task_thread = manager.rt.task_thread
        task_thread_alive = bool(task_thread is not None and task_thread.is_alive())
        return {
            "state": manager.rt.state,
            "message": manager.rt.message,
            "current_task": manager.rt.current_task,
            "last_completed_task": manager.rt.last_completed_task,
            "last_completed_task_at": manager.rt.last_completed_task_at,
            "last_error": manager.rt.last_error,
            "task_thread_present": task_thread is not None,
            "task_thread_alive": task_thread_alive,
            "task_thread_name": getattr(task_thread, "name", None),
            "task_thread_ident": getattr(task_thread, "ident", None),
            "runtime_task_active_by_current_task": bool(manager.rt.current_task),
            "runtime_task_active_by_thread": task_thread_alive,
        }


def _camera_debug_snapshot(side: str) -> Dict[str, Any]:
    """Capture health fields printed when a stream read fails."""
    player = getattr(manager.rt, "player", None)
    cap_attr = "cap_0" if side == "left" else "cap_2"
    cap = getattr(player, cap_attr, None) if player is not None else None
    task_thread = getattr(manager.rt, "task_thread", None)
    raw_cap = getattr(cap, "cap", None)
    raw_open = None
    if raw_cap is not None:
        try:
            raw_open = bool(raw_cap.isOpened())
        except Exception:
            raw_open = "error"
    healthy = None
    is_healthy = getattr(cap, "is_healthy", None)
    if callable(is_healthy):
        try:
            healthy = bool(is_healthy(max_age=2.5))
        except Exception as exc:
            healthy = f"error:{exc}"
    return {
        "state": getattr(manager.rt, "state", None),
        "initialized": bool(getattr(manager.rt, "initialized", False)),
        "current_task": getattr(manager.rt, "current_task", None),
        "task_thread_alive": bool(task_thread is not None and task_thread.is_alive()),
        "task_thread_name": getattr(task_thread, "name", None),
        "runtime_task_active": _runtime_task_is_active(),
        "cap_attr": cap_attr,
        "cap_present": cap is not None,
        "cap_released": bool(getattr(cap, "_released", False)) if cap is not None else None,
        "cap_reader_alive": bool(getattr(cap, "_reader_thread", None) is not None and getattr(cap, "_reader_thread").is_alive()) if cap is not None else None,
        "cap_raw_open": raw_open,
        "cap_healthy": healthy,
    }


def _log_camera_stream_error(context: str, side: str, exc: Exception, *, throttle_sec: float = 2.0) -> None:
    """Rate-limit camera-stream error prints so MJPEG loops do not flood stdout."""
    key = f"{context}:{side}:{type(exc).__name__}:{str(exc)[:120]}"
    now = time.monotonic()
    with _CAMERA_STREAM_LOG_LOCK:
        last = _CAMERA_STREAM_LAST_LOG.get(key, 0.0)
        if now - last < throttle_sec:
            return
        _CAMERA_STREAM_LAST_LOG[key] = now
    snapshot = _camera_debug_snapshot(side)
    print(f"[GUI_CAMERA_STREAM_ERROR] context={context} side={side} error={type(exc).__name__}: {exc} snapshot={snapshot}", flush=True)


def _ensure_camera_capture(side: str, force_reopen: bool = False):
    """Return the live left/right capture; refuse reopen while a task thread owns the cameras."""
    shutdown_event = getattr(manager, "_camera_shutdown_event", None)
    if shutdown_event is not None and shutdown_event.is_set():
        raise RuntimeError("Camera runtime is shutting down for cold initialization.")
    if not manager.rt.initialized or manager.rt.player is None:
        raise RuntimeError("Runtime is not initialized.")
    side = str(side or "").strip().lower()
    if side not in {"left", "right"}:
        raise ValueError("Camera side must be 'left' or 'right'.")
    with manager._camera_stream_lock:
        cap_attr = "cap_0" if side == "left" else "cap_2"
        player = manager.rt.player
        cap = getattr(player, cap_attr, None)
        should_reopen = force_reopen or _camera_capture_is_released(cap)
        if should_reopen and _runtime_task_is_active():
            exc = RuntimeError(f"{side} camera is busy with the active runtime task.")
            _log_camera_stream_error("ensure-camera-capture-blocked", side, exc)
            raise exc
        if should_reopen:
            manager._ensure_player_camera_streams(
                force_reopen=force_reopen,
                reopen_side=side,
            )
            cap = getattr(player, cap_attr, None)
        if cap is None or bool(getattr(cap, "_released", False)):
            raise RuntimeError(f"{side} camera is not open.")
        return cap


def _read_gui_camera_frame(
    side: str,
    timeout: float = 1.0,
    max_age_sec: float | None = None,
):
    """Read a GUI stereo frame; retry with a reopen only when no task is running."""
    """side are: [left, right]"""
    def read_once(cap):
        """One capture read plus optional freshness check against max_age_sec."""
        frame = _read_camera_frame(cap, side, timeout=timeout)
        #### checks if the camera is reading new images.
        if max_age_sec is not None:
            age_reader = getattr(cap, "_latest_age", None)
            if not callable(age_reader):
                raise RuntimeError(f"{side} camera does not expose frame freshness.")
            age = age_reader()
            if age is None or float(age) > float(max_age_sec):
                age_text = "unknown" if age is None else f"{float(age):.3f}s"
                raise RuntimeError(
                    f"{side} camera frame is stale (age={age_text}, max={float(max_age_sec):.3f}s)."
                )
        return frame
    ### define the cameras here
    cap = _ensure_camera_capture(side, force_reopen=False)
    try:
        return read_once(cap)
    except Exception:
        if _runtime_task_is_active():
            raise
        cap = _ensure_camera_capture(side, force_reopen=True)
        return read_once(cap)


def _calibration_screw_model_name() -> tuple[str, Optional[int], str]:
    """Page 3: YOLO model for the clip tool currently on PSA4."""
    try:
        states = _read_fresh_psa_ready_states()
        if len(states) <= 3:
            raise RuntimeError("Supervisor state for PSA4 is unavailable.")
        raw_tool_type = getattr(states[3], "toolType", None)
        if callable(raw_tool_type):
            raw_tool_type = raw_tool_type()
        tool_type = int(raw_tool_type) if raw_tool_type is not None else None
    except Exception as exc:
        raise RuntimeError(f"Could not read the PSA4 tool type for screw detection: {exc}") from exc
    model_name = _SCREW_TOOL_TYPE_MODELS.get(tool_type)
    if model_name is None:
        raise RuntimeError(
            f"No screw-localization model is configured for PSA4 tool type {tool_type}."
        )
    tool_label = PSA_TOOL_TYPE_LABELS.get(tool_type, f"PSA4 tool type {tool_type}")
    return model_name, tool_type, tool_label


def _screw_detector_python() -> str:
    """Interpreter that can import the YOLO screw-localization worker."""
    configured = os.environ.get("GUI_QT_SCREW_DETECTION_PYTHON")
    if configured:
        return configured
    candidate = Path.home() / "screw_yolo11_workspace" / ".venv" / "bin" / "python"
    return str(candidate) if candidate.is_file() else sys.executable


def _stop_screw_detector_worker() -> None:
    """Kill the long-lived YOLO subprocess used by Page 3 screw detection."""
    global _SCREW_DETECTOR_PROCESS
    process = _SCREW_DETECTOR_PROCESS
    _SCREW_DETECTOR_PROCESS = None
    if process is None:
        return
    try:
        if process.stdin:
            process.stdin.close()
    except Exception:
        pass
    try:
        process.terminate()
        process.wait(timeout=1.0)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


atexit.register(_stop_screw_detector_worker)


def _screw_detector_worker() -> subprocess.Popen:
    """Start or reuse the YOLO worker that scores left/right screw pixels."""
    global _SCREW_DETECTOR_PROCESS
    process = _SCREW_DETECTOR_PROCESS
    if process is not None and process.poll() is None:
        return process
    _stop_screw_detector_worker()
    ### start the gui_screw_worker process
    worker = _SCREW_LOCALIZATION_DIR / "gui_screw_worker.py"
    if not worker.is_file():
        raise RuntimeError(f"Screw detector worker is missing: {worker}")
    env = os.environ.copy()
    env.setdefault("GUI_QT_SCREW_DETECTION_DEVICE", "cpu")
    process = subprocess.Popen(
        [_screw_detector_python(), str(worker)],
        cwd=str(_VPPV_VOICE),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        env=env,
    )
    _SCREW_DETECTOR_PROCESS = process
    return process


def _worker_image_payload(image) -> str:
    """Base64 JPEG sent to the screw-detector worker stdin."""
    ok, encoded = __import__("cv2").imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Could not encode an input camera frame for screw detection.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _run_screw_detector_worker(model_name: str, images: list[Any]) -> list[Dict[str, Any]]:
    """Ask the YOLO worker for screw detections on one or more BGR images."""
    request = {"model": model_name, "images": [_worker_image_payload(image) for image in images]}
    for attempt in range(2):
        process = _screw_detector_worker()
        if process.stdin is None or process.stdout is None:
            raise RuntimeError("Screw detector worker pipes are unavailable.")
        try:
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("Screw detector worker exited without a response.")
            response = json.loads(line)
            if not response.get("ok"):
                raise RuntimeError(str(response.get("error") or "Screw detector worker failed."))
            predictions = response.get("predictions")
            if not isinstance(predictions, list) or len(predictions) != 2:
                raise RuntimeError("Screw detector worker returned an invalid stereo result.")
            return predictions
        except Exception:
            _stop_screw_detector_worker()
            if attempt == 1:
                raise
    raise RuntimeError("Screw detector worker failed.")


def _warm_screw_detector_worker(model_name: str) -> None:
    """Load the YOLO weights once so Page 3 detection does not stall on first click."""
    request = {"action": "warmup", "model": model_name}
    for attempt in range(2):
        process = _screw_detector_worker()
        if process.stdin is None or process.stdout is None:
            raise RuntimeError("Screw detector worker pipes are unavailable.")
        try:
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("Screw detector worker exited without a response.")
            response = json.loads(line)
            if not response.get("ok") or not response.get("warmed_up"):
                raise RuntimeError(str(response.get("error") or "Screw detector warm-up failed."))
            return
        except Exception:
            _stop_screw_detector_worker()
            if attempt == 1:
                raise


def _read_rectified_stereo_pair():
    """Left/right rectified BGR pair used by overlay and screw detection."""
    if not manager.rt.initialized or manager.rt.player is None:
        raise RuntimeError("Runtime is not initialized.")
    player = manager.rt.player
    cap_left = _ensure_camera_capture("left", force_reopen=False)
    cap_right = _ensure_camera_capture("right", force_reopen=False)
    left = _read_camera_frame(cap_left, "left")
    right = _read_camera_frame(cap_right, "right")

    import cv2
    from visual_parser.camera_utils import my_rectify

    fs = getattr(player, "fs", None)
    if fs is None:
        fs = cv2.FileStorage(player.player_opts.fs_path, cv2.FILE_STORAGE_READ)
        player.fs = fs
    return my_rectify(left, right, fs)


def _detect_calibration_screw_points() -> Dict[str, Any]:
    """Page 3 poll: YOLO screw pixels on both eyes, plus stereo-consistency flags."""
    center_pose = _center_pose_status_payload()
    if not bool(center_pose.get("center_reached")):
        raise RuntimeError("Move the calibration arm to center before starting screw detection.")

    model_name, tool_type, tool_label = _calibration_screw_model_name()
    left, right = _read_rectified_stereo_pair()
    with _SCREW_DETECTOR_LOCK:
        predictions = _run_screw_detector_worker(model_name, [left, right])

    sides: Dict[str, Any] = {}
    detected_points: Dict[str, Optional[tuple[float, float]]] = {}
    for side, frame, prediction in zip(("left", "right"), (left, right), predictions):
        height, width = frame.shape[:2]
        raw_point = prediction.get("point") if isinstance(prediction, dict) else None
        point = tuple(float(value) for value in raw_point[:2]) if raw_point else None
        detected_points[side] = point
        sides[side] = {
            "detected": point is not None,
            "point": {"x": point[0], "y": point[1]} if point is not None else None,
            "confidence": prediction.get("confidence") if isinstance(prediction, dict) else None,
            "box_xyxy": prediction.get("box_xyxy") if isinstance(prediction, dict) else None,
            "boundary": prediction.get("boundary") if isinstance(prediction, dict) else None,
            "frame": {"width": int(width), "height": int(height)},
        }

    stereo = {
        "valid": False,
        "disparity_px": None,
        "epipolar_error_px": None,
        "epipolar_anchor": None,
    }
    left_point = detected_points["left"]
    right_point = detected_points["right"]
    if left_point is not None and right_point is not None:
        left_confidence = float(sides["left"].get("confidence") or 0.0)
        right_confidence = float(sides["right"].get("confidence") or 0.0)
        anchor = "left" if left_confidence >= right_confidence else "right"
        if anchor == "left":
            right_point = (right_point[0], left_point[1])
            detected_points["right"] = right_point
            sides["right"]["point"]["y"] = right_point[1]
        else:
            left_point = (left_point[0], right_point[1])
            detected_points["left"] = left_point
            sides["left"]["point"]["y"] = left_point[1]
        disparity = float(left_point[0] - right_point[0])
        epipolar_error = abs(float(left_point[1] - right_point[1]))
        max_epipolar_error = float(os.environ.get("GUI_QT_SCREW_MAX_EPIPOLAR_ERROR_PX", "25.0"))
        stereo.update({
            "valid": bool(disparity > 0.0 and epipolar_error <= max_epipolar_error),
            "disparity_px": disparity,
            "epipolar_error_px": epipolar_error,
            "max_epipolar_error_px": max_epipolar_error,
            "epipolar_anchor": anchor,
        })

    return {
        "active": True,
        "ready_to_confirm": bool(stereo["valid"]),
        "model": model_name,
        "tool_type": tool_type,
        "tool_label": tool_label,
        "detected_at": time.time(),
        "left": sides["left"],
        "right": sides["right"],
        "stereo": stereo,
    }


def _encode_camera_jpeg(frame, label: str) -> bytes:
    """JPEG-encode one BGR frame for HTTP camera endpoints."""
    import cv2
    import numpy as np

    if frame is None:
        raise RuntimeError(f"{label} camera produced an empty frame.")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    preview_scale = min(
        1.0,
        CAMERA_PREVIEW_MAX_SIZE[0] / float(frame.shape[1]),
        CAMERA_PREVIEW_MAX_SIZE[1] / float(frame.shape[0]),
    )
    if preview_scale < 1.0:
        frame = cv2.resize(
            frame,
            (int(round(frame.shape[1] * preview_scale)), int(round(frame.shape[0] * preview_scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError(f"{label} camera frame JPEG encoding failed.")
    return encoded.tobytes()


def _overlay_arm_engagement_status(arm_id: str) -> Dict[str, bool]:
    """Read current tool engagement without the takeover-status log spam."""
    from robot.manipulator_core import supervisor

    arm_id = str(arm_id or "").strip().lower()
    empty = {"is_engaged": False, "is_cam_arm": False}
    try:
        refresh = getattr(supervisor, "read_system_state", None)
        if callable(refresh):
            refresh()
        states = list(getattr(supervisor, "psa_states", None) or [])
        index = int(arm_id[-1]) - 1
        if index < 0 or index >= len(states):
            return empty
        state = states[index]

        def _flag(name: str) -> bool:
            value = getattr(state, name, False)
            if callable(value):
                value = value()
            return bool(value)

        return {"is_engaged": _flag("isEngaged"), "is_cam_arm": _flag("isCamArm")}
    except Exception:
        return empty


def _bind_calibration_tool_arm(player) -> tuple[str, Any]:
    """Force the calibration runtime back onto PSA4 after a tool swap."""
    proxy = getattr(player, "p4", None)
    if proxy is None:
        raise RuntimeError("No connected arm proxy is available for tool pose overlay.")
    try:
        player.p = proxy
        player.current_arm_id = "psa4"
    except Exception:
        pass
    return "psa4", proxy


def _select_tool_overlay_arm(player) -> tuple[str, Any]:
    """Pick the instrument arm for calibration overlay.

    PSA2 is the endoscope. After a tool unplug, overlay can latch onto PSA2
    because ``isReady`` stays true there. Always rebind PSA4 and use
    ``isEngaged`` so a re-plug recovers the tool functions.
    """
    arm_id, proxy = _bind_calibration_tool_arm(player)
    status = _overlay_arm_engagement_status(arm_id)
    if bool(status.get("is_cam_arm")):
        raise RuntimeError("No connected arm proxy is available for tool pose overlay.")
    if not bool(status.get("is_engaged")):
        raise RuntimeError("PSA4 tool is not engaged.")
    return arm_id, proxy


def _refresh_camera_stereo_tool_overlay_frames(overlay_mode: str = "full"):
    """Page 3/4/7 overlay: calibrated CAM_T_TOOL + opts kinematics_offset[arm]."""
    if not manager.rt.initialized or manager.rt.player is None:
        raise RuntimeError("Runtime is not initialized.")

    overlay_mode = str(overlay_mode or "full").strip().lower()
    if overlay_mode not in {"full", "tip"}:
        raise ValueError("Tool overlay mode must be 'full' or 'tip'.")

    player = manager.rt.player
    if not _CAMERA_OVERLAY_FRAME_LOCK.acquire(blocking=False):
        cached = _CAMERA_OVERLAY_FRAME_CACHE.get(overlay_mode)
        if (
            cached
            and cached.get("player") is player
            and time.monotonic() - cached.get("updated_at", 0.0) < 0.25
        ):
            return cached["left"], cached["right"]
        raise RuntimeError("camera overlay is busy; frame skipped.")
    try:
        # The overlay worker owns pacing; a second cache timer can skip frames.
        refresh_started = time.monotonic()
        ### the cap_left and cap_right are videocapture from the player class. Raw images
        cap_left = _ensure_camera_capture("left", force_reopen=False)
        cap_right = _ensure_camera_capture("right", force_reopen=False)
        ### return raw images from both eyes
        left = _read_camera_frame(cap_left, "left", timeout=0.05)
        right = _read_camera_frame(cap_right, "right", timeout=0.05)
        ### select the tool overlay arm. it is by default psa4.
        arm_id, arm_proxy = _select_tool_overlay_arm(player)

        # Always key off the overlay arm (PSA4), not player.current_arm_id — that
        # can go stale after reset and silently fall back to [0, 0, 0].
        kinematic_offset = _current_arm_kinematic_offset(player, arm_id)

        tool_offset = get_installed_tool_offset(player.player_opts)

        from interaction.calibration_runtime import render_calibration6_overlay

        if bool(getattr(player.player_opts, "use_calibrated_function", False)):
            ### if we are using the calibrated functions, go here
            ecm_proxy = getattr(player, "p2", None)
            if ecm_proxy is None:
                raise RuntimeError(
                    "PSA2 proxy is unavailable for the calibrated camera-to-tool transform."
                )
            with _bounded_lock(_ARM_POSE_READ_LOCK, 0.0, "arm pose read"):
                # Live CAM_T_TOOL = inv(PSA2_CPcal) @ inv(PSA2_RCMcal) @ PSA4_RCMcal @ PSA4_CPcal.
                cam_T_tool = compute_cam_T_tool(
                    proxy_tool=arm_proxy,
                    proxy_ecm=ecm_proxy,
                )
                overlay_pose = _calibration_pose_from_homogeneous(cam_T_tool)
            pose_updated = True
        else:
            ### if not, go here
            with _bounded_lock(_ARM_POSE_READ_LOCK, 0.0, "arm pose read"):
                pose_updated = bool(arm_proxy.read_pose_twist_jaw())
                if not pose_updated:
                    raise RuntimeError("Tool pose unavailable; composite frame skipped.")
                overlay_pose = _copy_calibration_pose(arm_proxy.pose)
        if pose_updated:
            _store_calibration_camera_pose(arm_id, overlay_pose)
        ### we are passing raw images to this function
        left_overlay, right_overlay, meta = render_calibration6_overlay(
            left,
            right,
            arm_proxy,
            kinematic_offset,
            tool_offset=tool_offset,
            pose_override=overlay_pose,
            show_axes=overlay_mode == "full",
            show_j6=overlay_mode == "full",
            show_tip=True, #overlay_mode == "tip",
        )
        try:
            _cache_overlay_pose(arm_id, overlay_pose.p, kinematic_offset)
        except Exception:
            pass
        try:
            _cache_overlay_projection(arm_id, meta)
        except Exception:
            pass
        _CAMERA_OVERLAY_FRAME_CACHE[overlay_mode] = {
            "player": player,
            "updated_at": refresh_started,
            "left": left_overlay,
            "right": right_overlay,
        }
        return left_overlay, right_overlay
    finally:
        _CAMERA_OVERLAY_FRAME_LOCK.release()


def _overlay_worker_loop() -> None:
    while not _OVERLAY_WORKER_STOP.is_set():
        started = time.monotonic()
        if not manager.rt.initialized or manager.rt.player is None:
            _OVERLAY_WORKER_STOP.wait(1.0 / CAMERA_STREAM_FPS)
            continue
        with _OVERLAY_WORKER_STATE_LOCK:
            for mode, requested_at in tuple(_OVERLAY_WORKER_MODES.items()):
                if started - requested_at > 0.5:
                    del _OVERLAY_WORKER_MODES[mode]
            modes = tuple(_OVERLAY_WORKER_MODES)
        for mode in modes:
            try:
                _refresh_camera_stereo_tool_overlay_frames(mode)
            except Exception:
                continue
        _OVERLAY_WORKER_STOP.wait(max(0.001, 1.0 / CAMERA_STREAM_FPS - (time.monotonic() - started)))


def _ensure_overlay_worker(overlay_mode: str) -> None:
    global _OVERLAY_WORKER_THREAD
    mode = str(overlay_mode or "full").strip().lower()
    with _OVERLAY_WORKER_STATE_LOCK:
        _OVERLAY_WORKER_MODES[mode] = time.monotonic()
        if _OVERLAY_WORKER_THREAD is None or not _OVERLAY_WORKER_THREAD.is_alive():
            _OVERLAY_WORKER_STOP.clear()
            _OVERLAY_WORKER_THREAD = threading.Thread(
                target=_overlay_worker_loop,
                name="gui-overlay-worker",
                daemon=True,
            )
            _OVERLAY_WORKER_THREAD.start()


def _camera_stereo_tool_overlay_frames(overlay_mode: str = "full"):
    """Return the latest GUI overlay without doing live camera/DDS work in HTTP."""
    mode = str(overlay_mode or "full").strip().lower()
    if mode not in {"full", "tip"}:
        raise ValueError("Tool overlay mode must be 'full' or 'tip'.")
    _ensure_overlay_worker(mode)
    player = manager.rt.player
    cached = _CAMERA_OVERLAY_FRAME_CACHE.get(mode)
    if (
        cached
        and cached.get("player") is player
        and time.monotonic() - cached.get("updated_at", 0.0) < 0.25
    ):
        missing_frames = getattr(player, "_gui_tool_overlay_missing_frames", {})
        for side in ("left", "right"):
            missing_frames.pop((side, mode), None)
        return cached["left"], cached["right"]
    raise RuntimeError("Overlay frame is not ready.")


def _current_tool_pose_overlay_payload() -> Dict[str, Any]:
    """JSON twin of the stereo overlay: projected TCP/tip for Page 3 debug text."""
    if not manager.rt.initialized or manager.rt.player is None:
        raise RuntimeError("Runtime is not initialized.")

    import numpy as np

    player = manager.rt.player
    arm_id, arm_proxy = _select_tool_overlay_arm(player)

    kinematic_offset = np.asarray(
        _current_arm_kinematic_offset(player, arm_id),
        dtype=float,
    ).reshape(-1)[:3]

    tool_offset = get_installed_tool_offset(player.player_opts)

    from interaction.calibration_runtime import (
        CALIB6_T_MATRIX,
        _j6_to_j6f_cam,
        convert_pos,
        intrinsics_matrix,
        intrinsics_matrix_right,
    )

    if bool(getattr(player.player_opts, "use_calibrated_function", False)):
        ecm_proxy = getattr(player, "p2", None)
        if ecm_proxy is None:
            raise RuntimeError(
                "PSA2 proxy is unavailable for the calibrated camera-to-tool transform."
            )
        with _ARM_POSE_READ_LOCK:
            cam_T_tool = compute_cam_T_tool(
                proxy_tool=arm_proxy,
                proxy_ecm=ecm_proxy,
            )
        raw_pos = np.asarray(cam_T_tool[:3, 3], dtype=float)
        rot_matrix = np.asarray(cam_T_tool[:3, :3], dtype=float)
    else:
        with _ARM_POSE_READ_LOCK:
            arm_proxy.read_pose_twist_jaw()
        raw_pos = arm_proxy.pose.p
        tool_rot = arm_proxy.pose.M
        rot_matrix = np.array(
            [
                [tool_rot[0, 0], tool_rot[0, 1], tool_rot[0, 2]],
                [tool_rot[1, 0], tool_rot[1, 1], tool_rot[1, 2]],
                [tool_rot[2, 0], tool_rot[2, 1], tool_rot[2, 2]],
            ],
            dtype=float,
        )
    calibrated_pos = np.array(
        [raw_pos[0] + kinematic_offset[0], raw_pos[1] + kinematic_offset[1], raw_pos[2] + kinematic_offset[2]],
        dtype=float,
    )
    tip_pos = _j6_to_j6f_cam(rot_matrix, calibrated_pos, tool_offset)

    def project(pos, intrinsics):
        u, v = project_camera_point(pos, intrinsics)
        return {"x": u, "y": v}

    j6_left = project(calibrated_pos, intrinsics_matrix)
    tip_left = project(tip_pos, intrinsics_matrix)
    calibrated_right = convert_pos(calibrated_pos, CALIB6_T_MATRIX)
    tip_right_pos = convert_pos(tip_pos, CALIB6_T_MATRIX)
    j6_right = project(calibrated_right, intrinsics_matrix_right)
    tip_right = project(tip_right_pos, intrinsics_matrix_right)

    frame_sizes: Dict[str, Dict[str, int]] = {}
    for side, cap_attr in (("left", "cap_0"), ("right", "cap_2")):
        cap = getattr(player, cap_attr, None)
        frame = None
        latest = getattr(cap, "latest", None) if cap is not None else None
        if callable(latest):
            try:
                frame = latest()
            except Exception:
                frame = None
        shape = getattr(frame, "shape", None)
        if shape is not None and len(shape) >= 2:
            frame_sizes[side] = {"width": int(shape[1]), "height": int(shape[0])}
        else:
            frame_sizes[side] = {"width": 800, "height": 600}

    return {
        "available": True,
        "task": getattr(player, "task", None),
        "arm_id": arm_id,
        "frame": frame_sizes,
        "left": {"j6": j6_left, "tip": tip_left},
        "right": {"j6": j6_right, "tip": tip_right},
        "xyz": {
            "j6_cam": [float(v) for v in calibrated_pos.reshape(-1)[:3]],
            "tip_cam": [float(v) for v in np.asarray(tip_pos, dtype=float).reshape(-1)[:3]],
        },
    }


def _compare_prompt_point_to_tool_overlay(side: str, point: CalibrationPoint) -> Dict[str, Any]:
    """Page 3 debug: pixel error between the screw prompt and the projected TCP."""
    side = str(side or "").strip().lower()
    if side not in {"left", "right"}:
        raise ValueError("Calibration point side must be 'left' or 'right'.")

    cache = _recent_overlay_projection(max_age_sec=1.5)
    source = "overlay_stream_cache"
    if cache is not None:
        projection = cache.get("projection") or {}
        side_payload = projection.get(side) or {}
        tool_center = side_payload.get("j6") or {}
        arm_id = cache.get("arm_id")
        age = cache.get("age")
    else:
        overlay = _current_tool_pose_overlay_payload()
        side_payload = overlay.get(side) or {}
        tool_center = side_payload.get("j6") or {}
        arm_id = overlay.get("arm_id")
        age = None
        source = "fresh_projection_fallback"

    overlay_x = float(tool_center["x"])
    overlay_y = float(tool_center["y"])
    prompt_x = float(point.x)
    prompt_y = float(point.y)
    dx = prompt_x - overlay_x
    dy = prompt_y - overlay_y

    result = {
        "side": side,
        "arm_id": arm_id,
        "source": source,
        "projection_age_sec": age,
        "prompt": {"x": prompt_x, "y": prompt_y},
        "overlay_tool_center": {"x": overlay_x, "y": overlay_y},
        "delta": {"x": dx, "y": dy},
        "distance_px": float((dx * dx + dy * dy) ** 0.5),
    }
    age_text = f" age={age:.3f}s" if age is not None else ""
    print(
        "[POINT_PROMPT_COMPARE] "
        f"side={side} arm={result['arm_id']} source={source}{age_text} "
        f"prompt=({prompt_x:.2f},{prompt_y:.2f}) "
        f"overlay_tool=({overlay_x:.2f},{overlay_y:.2f}) "
        f"delta=({dx:.2f},{dy:.2f}) "
        f"distance_px={result['distance_px']:.2f}",
        flush=True,
    )
    return result


def _tool_projection_for_offset(raw_pos, offset):
    """Project a candidate kinematics_offset TCP onto both stereo images."""
    import numpy as np
    from interaction.calibration_runtime import (
        CALIB6_T_MATRIX,
        convert_pos,
        intrinsics_matrix,
        intrinsics_matrix_right,
    )

    raw = _as_3_vector(raw_pos, "raw_pos")
    off = _as_3_vector(offset, "kinematic_offset")
    calibrated_pos = raw + off

    left = project_camera_point(calibrated_pos, intrinsics_matrix)
    right = project_camera_point(
        convert_pos(calibrated_pos, CALIB6_T_MATRIX),
        intrinsics_matrix_right,
    )
    return np.array([left[0], left[1], right[0], right[1]], dtype=float)


def _as_3_vector(value, label: str, default=None):
    """Coerce CSR/numpy pose-like values to a length-3 float array."""
    import numpy as np

    if value is None:
        if default is None:
            raise RuntimeError(f"{label} is not available.")
        value = default
    if isinstance(value, dict):
        raise RuntimeError(f"{label} must be a 3D vector, got dict keys={list(value.keys())}.")

    try:
        return np.asarray([float(value[0]), float(value[1]), float(value[2])], dtype=float)
    except Exception:
        pass

    for attrs in (("x", "y", "z"), ("X", "Y", "Z")):
        try:
            return np.asarray([float(getattr(value, attr)) for attr in attrs], dtype=float)
        except Exception:
            pass

    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
    except Exception as exc:
        raise RuntimeError(f"{label} must be numeric 3D vector, got {value!r}.") from exc
    if arr.size == 1 and default is not None:
        arr = np.asarray(default, dtype=float).reshape(-1)
    if arr.size < 3:
        raise RuntimeError(f"{label} must have 3 numeric values, got {value!r}.")
    arr = arr[:3].astype(float)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"{label} contains non-finite values: {value!r}.")
    return arr


def _apply_kinematic_offset_to_runtime(arm_id: str, new_offset, persist: bool = False) -> None:
    """Write kinematics_offset[arm] into the live VisPlayer opts after prompt-auto."""
    new_values = [float(v) for v in new_offset]
    player = manager.rt.player
    if player is None:
        raise RuntimeError("Runtime is not initialized.")

    opts = getattr(player, "player_opts", None) or getattr(manager, "_player_opts", None)
    if opts is None:
        raise RuntimeError("Runtime options are not loaded.")

    offsets = getattr(opts, "kinematics_offset", None)
    if isinstance(offsets, dict):
        offsets[arm_id] = new_values
    try:
        player.player_opts.kinematics_offset[arm_id] = new_values
    except Exception:
        pass
    try:
        manager._player_opts.kinematics_offset[arm_id] = new_values
    except Exception:
        pass
    if persist:
        from interaction.config_persistence import save_kinematic_offset_to_config

        save_kinematic_offset_to_config(arm_id, new_values, opts)


def _run_prompt_auto_calibration(req: PromptAutoCalibrationRequest) -> Dict[str, Any]:
    """Page 3: solve kinematics_offset from the stereo prompt pixels."""
    if not manager.rt.initialized or manager.rt.player is None:
        raise RuntimeError("Runtime is not initialized.")
    _require_calibration_not_stopped()
    with _CALIBRATION_CENTER_POSE_LOCK:
        if not _CALIBRATION_CENTER_POSE.get("center_reached") or _CALIBRATION_CENTER_POSE.get("restart_required"):
            raise RuntimeError("Move to the calibration center before calculating calibration.")
        _CALIBRATION_CENTER_POSE.update(prompt_complete=False, calibration_complete=False)

    import numpy as np

    player = manager.rt.player
    arm_id, arm_proxy = _select_tool_overlay_arm(player)
    target = np.asarray([req.left.x, req.left.y, req.right.x, req.right.y], dtype=float).reshape(-1)
    if target.size != 4 or not np.all(np.isfinite(target)):
        raise RuntimeError(f"Prompt target pixels must be finite left/right x/y values, got {target.tolist()}.")

    initial_offset = _as_3_vector(
        _current_arm_kinematic_offset(player, arm_id),
        "initial_kinematic_offset",
    )

    if bool(getattr(player.player_opts, "use_calibrated_function", False)):
        ecm_proxy = getattr(player, "p2", None)
        if ecm_proxy is None:
            raise RuntimeError(
                "PSA2 proxy is unavailable for the calibrated camera-to-tool transform."
            )
        with _ARM_POSE_READ_LOCK:
            # Hold TCP fixed; search xyz offset until projected pixels match the prompts.
            cam_T_tool = compute_cam_T_tool(
                proxy_tool=arm_proxy,
                proxy_ecm=ecm_proxy,
            )
        raw_pos = _as_3_vector(cam_T_tool[:3, 3], "arm_pose_position")
        tool_rotation = np.asarray(cam_T_tool[:3, :3], dtype=float)
    else:
        with _ARM_POSE_READ_LOCK:
            arm_proxy.read_pose_twist_jaw()
        raw_pos = _as_3_vector(arm_proxy.pose.p, "arm_pose_position")
        tool_rot = arm_proxy.pose.M
        tool_rotation = np.asarray(
            [[tool_rot[row, col] for col in range(3)] for row in range(3)],
            dtype=float,
        )

    # Capture the correction reference from the command/PSM pose only.
    reference_pose = read_command_cp(arm_proxy)
    set_shaft_angle_reference(
        [reference_pose.p[i] for i in range(3)],
        [[reference_pose.M[row, col] for col in range(3)] for row in range(3)],
    )

    threshold = max(0.25, float(req.threshold_px or 1.0))
    max_passes = 80
    step_sizes = [0.0003, 0.0001, 0.00003, 0.00001]
    offset = initial_offset.copy()

    def projection(candidate):
        return _tool_projection_for_offset(raw_pos, candidate)

    def residual(candidate):
        return target - projection(candidate)

    def residual_norm(candidate):
        return float(np.linalg.norm(residual(candidate)))

    current_error = residual_norm(offset)
    trace = []
    # print(
    #     "[PROMPT_AUTO_CALIB] stage=start "
    #     f"arm={arm_id} target={target.tolist()} initial_offset={initial_offset.tolist()} "
    #     f"initial_error_px={current_error:.3f} threshold_px={threshold:.3f}",
    #     flush=True,
    # )
    solve_deadline = time.monotonic() + 20.0
    for pass_index in range(max_passes):
        improved_pass = False
        for axis in ( 0, 1, 2):
            improved_axis = False
            axis_step_count = 0
            for step_size in step_sizes:
                if current_error <= threshold:
                    break
                while current_error > threshold:
                    _require_calibration_not_stopped()
                    if time.monotonic() >= solve_deadline:
                        raise RuntimeError("Calibration calculation timed out. Re-select the points and retry.")
                    plus = offset.copy()
                    minus = offset.copy()
                    plus[axis] += step_size
                    minus[axis] -= step_size
                    plus_error = residual_norm(plus)
                    minus_error = residual_norm(minus)
                    if plus_error < current_error or minus_error < current_error:
                        if plus_error <= minus_error:
                            offset = plus
                            current_error = plus_error
                            direction = 1
                        else:
                            offset = minus
                            current_error = minus_error
                            direction = -1
                        axis_step_count += 1
                        improved_axis = True
                        improved_pass = True
                        projected = projection(offset)
                        err_vec = target - projected
                        item = {
                            "pass": int(pass_index),
                            "axis": int(axis),
                            "axis_step": int(axis_step_count),
                            "step_m": float(direction * step_size),
                            "offset": [float(v) for v in offset],
                            "projected": [float(v) for v in projected],
                            "error": [float(v) for v in err_vec],
                            "error_norm_px": float(current_error),
                        }
                        trace.append(item)
                        # print(
                        #     "[PROMPT_AUTO_CALIB] stage=step "
                        #     f"pass={pass_index} axis={axis} axis_step={axis_step_count} "
                        #     f"step_m={direction * step_size:+.6f} "
                        #     f"offset={item['offset']} error={item['error']} "
                        #     f"norm_px={current_error:.3f}",
                        #     flush=True,
                        # )
                    else:
                        break
            if not improved_axis:
                print(
                    "[PROMPT_AUTO_CALIB] stage=axis_no_improve "
                    f"pass={pass_index} axis={axis} norm_px={current_error:.3f}",
                    flush=True,
                )
        if current_error <= threshold:
            break
        if not improved_pass:
            print(
                "[PROMPT_AUTO_CALIB] stage=no_improvement "
                f"pass={pass_index} norm_px={current_error:.3f}",
                flush=True,
            )
            break
    
    final_projection = projection(offset)
    final_error = target - final_projection
    right_surface_error = final_error[2:4]
    right_surface_error_norm = float(np.linalg.norm(right_surface_error))
    max_stereo_error_px = 25.0
    if right_surface_error_norm > max_stereo_error_px:
        raise RuntimeError(
            f"Rejected inconsistent stereo prompts: right surface reprojection error is "
            f"{right_surface_error_norm:.2f}px (limit {max_stereo_error_px:.1f}px)."
        )
    # The screw match solves the visible tool surface. Convert the PSA4
    # tool-frame surface-to-wrist vector into the camera frame before storing it.
    if str(arm_id).lower() == "psa4":
        tool_type = read_installed_psa4_tool_type()
        tool_thickness_offset = load_tool_thickness_offset(player.player_opts, tool_type)
        y_shaft_angle_deg = float(np.degrees(np.arccos(np.clip(
            np.dot(tool_rotation[:, 1], np.array([0.0, 0.0, 1.0])), -1.0, 1.0
        ))))
        # tool_thickness_offset[1] = (
        #     0.0047 if y_shaft_angle_deg > 120.0
        #     else 0.0043 if y_shaft_angle_deg < 120.0
        #     else 0.0045
        # )
        # print(
        #     f"[PROMPT_AUTO_CALIB] PSA4 toolType={tool_type} y_shaft_angle={y_shaft_angle_deg:.2f} deg "
        #     f"thickness_offset_y={tool_thickness_offset[1]:.4f} m",
        #     flush=True,
        # )
        offset += tool_rotation @ tool_thickness_offset
    delta = offset - initial_offset
    persist_psa4_offset = False#str(arm_id).lower() == "psa4"
    _require_calibration_not_stopped()
    _apply_kinematic_offset_to_runtime(arm_id, offset, persist=persist_psa4_offset)
    with _CALIBRATION_CENTER_POSE_LOCK:
        _CALIBRATION_CENTER_POSE["prompt_complete"] = True
    try:
        _cache_overlay_pose(arm_id, raw_pos, offset)
    except Exception:
        pass

    print(
        "[PROMPT_AUTO_CALIB] stage=done "
        f"arm={arm_id} final_offset={offset.tolist()} delta={delta.tolist()} "
        f"projection={final_projection.tolist()} error={final_error.tolist()} "
        f"norm_px={float(np.linalg.norm(final_error)):.3f} iterations={len(trace)}",
        flush=True,
    )

    payload = _calibration_status_payload()
    payload["calibration"] = {
        **payload.get("calibration", {}),
        "active": False,
        "mode": "prompt_auto",
        "message": (
            f"Prompt auto calibration finished for {arm_id.upper()}: "
            f"error {float(np.linalg.norm(final_error)):.2f}px."
        ),
        "error": None,
        "prompt_auto_result": {
            "arm_id": arm_id,
            "target": [float(v) for v in target],
            "projected_after": [float(v) for v in final_projection],
            "pixel_error_after": [float(v) for v in final_error],
            "pixel_error_norm_after": float(np.linalg.norm(final_error)),
            "old_offset": [float(v) for v in initial_offset],
            "new_offset": [float(v) for v in offset],
            "delta": [float(v) for v in delta],
            "iterations": len(trace),
            "trace_tail": trace[-12:],
            "threshold_px": threshold,
            "persisted": persist_psa4_offset,
        },
    }
    payload["message"] = payload["calibration"]["message"]
    return payload



def _clear_calibration_center_pose() -> None:
    """Forget the origin saved by Move-to-center (Page 3 leave / retry)."""
    with _CALIBRATION_CENTER_POSE_LOCK:
        _CALIBRATION_CENTER_POSE.update(
            {
                "available": False,
                "center_reached": False,
                "restart_required": False,
                "prompt_complete": False,
                "calibration_complete": False,
                "arm_id": None,
                "saved_pose": None,
                "moved_at": None,
                "motion_started": False,
            }
        )


def _discard_unstarted_calibration_origin() -> None:
    """Drop a saved origin if Move-to-center never actually commanded motion."""
    with _CALIBRATION_CENTER_POSE_LOCK:
        if bool(_CALIBRATION_CENTER_POSE.get("motion_started")):
            return
    _clear_calibration_center_pose()


def _require_calibration_not_stopped() -> None:
    """Reject late calibration work while an emergency is active, without DDS reads."""
    from safety.takeover import get_takeover_flags_status

    if (str(getattr(manager.rt, "state", "")) == "emergency_stop"
            or get_takeover_flags_status().get("emergency_stop")):
        raise RuntimeError("Calibration was stopped. Clear the emergency stop before retrying.")


def _mark_calibration_for_restart() -> None:
    """A partial move must allow a new attempt without forcing an old return."""
    with _CALIBRATION_CENTER_POSE_LOCK:
        if _CALIBRATION_CENTER_POSE.get("available") and _CALIBRATION_CENTER_POSE.get("motion_started"):
            _CALIBRATION_CENTER_POSE.update(
                center_reached=False, restart_required=True,
                prompt_complete=False, calibration_complete=False,
            )


def _is_retryable_calibration_init_error(exc: Exception) -> bool:
    """True for CSR connect errors that Page 3 can retry without a full reboot."""
    message = str(exc or "")
    return any(
        marker in message
        for marker in (
            "PSA4 tool is not engaged",
            "No connected arm proxy is available for tool pose overlay",
            "No fresh",
            "snapshot was produced by the calibration overlay",
        )
    )


def _copy_calibration_pose(pose):
    """Deep-copy a PyCSR Frame so later motion cannot mutate the saved origin."""
    import PyCSR

    position, rotation = _calibration_pose_components(pose)
    copied_rotation = PyCSR.Rotation(
        rotation[0, 0], rotation[0, 1], rotation[0, 2],
        rotation[1, 0], rotation[1, 1], rotation[1, 2],
        rotation[2, 0], rotation[2, 1], rotation[2, 2],
    )
    copied_position = PyCSR.Vector(position[0], position[1], position[2])
    return PyCSR.Frame(copied_rotation, copied_position)


def _calibration_pose_from_homogeneous(transform):
    """Build a PyCSR Frame from a 4x4 homogeneous matrix (camera-frame center)."""
    import numpy as np
    import PyCSR

    matrix = np.asarray(transform, dtype=float)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise RuntimeError("Camera-to-tool transform must be a finite 4x4 matrix.")
    rotation = PyCSR.Rotation(
        matrix[0, 0], matrix[0, 1], matrix[0, 2],
        matrix[1, 0], matrix[1, 1], matrix[1, 2],
        matrix[2, 0], matrix[2, 1], matrix[2, 2],
    )
    position = PyCSR.Vector(matrix[0, 3], matrix[1, 3], matrix[2, 3])
    return PyCSR.Frame(rotation, position)


def _clear_calibration_camera_pose_state() -> None:
    """Forget the PSA2 pose snapshot used to detect post-calibration camera motion."""
    with _CALIBRATION_CAMERA_POSE_LOCK:
        _CALIBRATION_CAMERA_POSE_STATE.clear()


def _refresh_calibration_page_arm_states() -> Dict[str, Dict[str, Any]]:
    """Read every PSA state when Page 3 starts from a fresh session."""
    from robot.manipulator_core import supervisor
    from safety.takeover import read_psa_control_status

    arm_states = {}
    with _ARM_POSE_READ_LOCK:
        for arm_index in range(4):
            arm_states[f"psa{arm_index + 1}"] = read_psa_control_status(
                supervisor,
                arm_index=arm_index,
            )
    return arm_states


def _store_calibration_camera_pose(arm_id: str, pose) -> None:
    """Save the Page 3 complete() camera-arm pose baseline."""
    normalized = str(arm_id or "").strip().lower()
    snapshot = _copy_calibration_pose(pose)
    with _CALIBRATION_CAMERA_POSE_LOCK:
        _CALIBRATION_CAMERA_POSE_STATE[normalized] = {
            "pose": snapshot,
            "updated_at": time.monotonic(),
        }


def _read_fresh_calibration_camera_pose(
    arm_id: str,
    *,
    label: str,
    timeout_sec: float = 3.0,
    max_age_sec: float = 0.5,
    proxy: Any | None = None,
):
    normalized = str(arm_id or "").strip().lower()
    player = manager.rt.player
    calibrated_enabled = bool(
        player is not None
        and getattr(player.player_opts, "use_calibrated_function", False)
    )
    ecm_proxy = getattr(player, "p2", None) if calibrated_enabled else None
    if calibrated_enabled and ecm_proxy is None:
        raise RuntimeError(
            "PSA2 proxy is unavailable for the calibrated camera-to-tool transform."
        )
    deadline = time.monotonic() + max(0.05, float(timeout_sec))
    last_age: float | None = None
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if proxy is not None:
            try:
                ### if we are using the calibrated functions
                if calibrated_enabled:
                    with _ARM_POSE_READ_LOCK:
                        ### this is calculating the tool position under camera's frame
                        cam_T_tool = compute_cam_T_tool(
                            proxy_tool=proxy,
                            proxy_ecm=ecm_proxy,
                        )
                        ### convert this Pose(camera) to PyCSR.Frame
                        snapshot = _calibration_pose_from_homogeneous(cam_T_tool)
                    ### store this pose
                    _store_calibration_camera_pose(normalized, snapshot)
                    return snapshot
                ### if we are not using the calibrated functions
                with _ARM_POSE_READ_LOCK:
                    updated = bool(proxy.read_pose_twist_jaw())
                    pose = getattr(proxy, "pose", None) if updated else None
                if updated and pose is not None:
                    snapshot = _copy_calibration_pose(pose)
                    _store_calibration_camera_pose(normalized, snapshot)
                    return snapshot
            except Exception as exc:
                last_error = exc
        now = time.monotonic()
        with _CALIBRATION_CAMERA_POSE_LOCK:
            state = _CALIBRATION_CAMERA_POSE_STATE.get(normalized)
            if state is not None:
                last_age = max(0.0, now - float(state.get("updated_at", 0.0)))
                pose = state.get("pose")
                if pose is not None and last_age <= float(max_age_sec):
                    return _copy_calibration_pose(pose)
        time.sleep(0.01)

    age_text = "unavailable" if last_age is None else f"{last_age:.3f}s"
    detail = f" Last read failed: {last_error}" if last_error is not None else ""
    raise RuntimeError(
        f"No fresh {label} snapshot was produced by the calibration overlay "
        f"(age={age_text}).{detail}"
    )


def _read_fresh_calibration_pose(
    proxy,
    *,
    label: str,
    timeout_sec: float = 1.5,
    read_method: str | None = None,
    pose_attr: str | None = None,
):
    """Read the command-frame CP that ``move_cp_limited`` / ``move_command_cp`` use.

    Must match the move API frame: ``measured_cp_calibrated`` when
    ``use_calibrated_function`` is on, otherwise raw ``measured_cp``.
    Require a new SDK sample instead of accepting a cached measured_* result.
    ``read_method`` / ``pose_attr`` are ignored (kept for older call sites).
    """
    del read_method, pose_attr
    try:
        matrix = read_fresh_command_transform(
            proxy, read_lock=_ARM_POSE_READ_LOCK, timeout_sec=timeout_sec,
        )
        return _calibration_pose_from_homogeneous(matrix)
    except Exception as exc:
        raise RuntimeError(f"No fresh {label} sample was received. {exc}") from exc


def _calibration_center_depth_clearance_check(player: Any) -> Dict[str, Any]:
    """Block center calibration when a coherent near object occupies its workspace.

    The point cloud is reconstructed from the rectified left image.  A connected
    component of at least 20 pixels under the 50 mm clearance threshold is
    treated as an obstacle; isolated stereo outliers are ignored.
    """
    import cv2
    import numpy as np
    from config.runtime_options import player_opts

    clearance_threshold_m = player_opts.clearance_threshold_m
    min_cluster_points = player_opts.min_cluster_points
    central_crop_fraction = player_opts.central_crop_fraction

    depth_service = getattr(player, "depth_service", None)
    if depth_service is None or not callable(getattr(depth_service, "get_depth", None)):
        raise RuntimeError("Calibration clearance check is unavailable: the depth service is not ready.")
    if getattr(player, "depth_model", None) is None:
        print("[CENTER_MOVE_CALIB] stage=load_depth_model", flush=True)
        depth_service.load_depth_model()

    left_raw = _read_gui_camera_frame(
        "left", timeout=1.0, max_age_sec=LIVE_CAMERA_MAX_FRAME_AGE_SEC
    )
    right_raw = _read_gui_camera_frame(
        "right", timeout=1.0, max_age_sec=LIVE_CAMERA_MAX_FRAME_AGE_SEC
    )
    # assert left_raw.shape[1] == 600
    from visual_parser.camera_utils import my_rectify

    fs = cv2.FileStorage(player.player_opts.fs_path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(
            f"Calibration clearance check could not open stereo calibration file: {player.player_opts.fs_path}"
        )
    try:
        left_rect, right_rect = my_rectify(left_raw, right_raw, fs)
    finally:
        fs.release()

    depth = np.asarray(
        depth_service.get_depth(
            cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(right_rect, cv2.COLOR_BGR2RGB),
        ),
        dtype=float,
    )
    if depth.ndim != 2 or depth.size == 0:
        raise RuntimeError("Calibration clearance check received an invalid depth map.")

    frame_h, frame_w = depth.shape
    intrinsics = np.asarray(player.player_opts.intrinsics_matrix, dtype=float).reshape(3, 3).copy()
    u, v = np.meshgrid(np.arange(frame_w, dtype=float), np.arange(frame_h, dtype=float))
    point_cloud = np.dstack((
        (u - intrinsics[0, 2]) * depth / intrinsics[0, 0],
        (v - intrinsics[1, 2]) * depth / intrinsics[1, 1],
        depth,
    ))

    x_margin = round(frame_w * (1.0 - central_crop_fraction) / 2.0)
    y_margin = round(frame_h * (1.0 - central_crop_fraction) / 2.0)
    central_depth = point_cloud[y_margin:frame_h - y_margin, x_margin:frame_w - x_margin, 2]
    near_mask = np.isfinite(central_depth) & (central_depth > 0.0) & (
        central_depth < clearance_threshold_m
    )
    component_count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        near_mask.astype(np.uint8), connectivity=8
    )
    cluster_sizes = stats[1:component_count, cv2.CC_STAT_AREA]
    qualifying_clusters = cluster_sizes[cluster_sizes >= min_cluster_points]
    nearest_cluster_depth_m = None
    if qualifying_clusters.size:
        qualifying_labels = np.flatnonzero(
            stats[:, cv2.CC_STAT_AREA] >= min_cluster_points
        )
        qualifying_labels = qualifying_labels[qualifying_labels != 0]
        nearest_label = min(
            qualifying_labels,
            key=lambda label: float(np.min(central_depth[_labels == label])),
        )
        nearest_cluster_depth_m = float(np.min(central_depth[_labels == nearest_label]))
        nearest_cluster_size = int(stats[nearest_label, cv2.CC_STAT_AREA])
        raise RuntimeError(
            "Calibration center move is blocked: a connected cluster of "
            f"{nearest_cluster_size} predicted points is only "
            f"{nearest_cluster_depth_m * 1000.0:.1f} mm from the camera "
            f"inside the central {int(central_crop_fraction * 100)}% workspace "
            f"(minimum required clearance: {clearance_threshold_m * 1000.0:.0f} mm). "
            "Move the camera farther from tissue/background and try again."
        )

    valid_depth = central_depth[np.isfinite(central_depth) & (central_depth > 0.0)]
    if valid_depth.size == 0:
        raise RuntimeError("Calibration center move is blocked: no valid central depth points were found.")
    result = {
        "central_crop_fraction": central_crop_fraction,
        "clearance_threshold_m": clearance_threshold_m,
        "min_cluster_points": min_cluster_points,
        "nearest_depth_m": float(np.min(valid_depth)),
        "nearest_cluster_depth_m": nearest_cluster_depth_m,
        "near_cluster_count": int(qualifying_clusters.size),
    }
    print(
        "[CENTER_MOVE_CALIB] stage=clearance_passed "
        f"nearest_depth_mm={result['nearest_depth_m'] * 1000.0:.1f} "
        f"central_crop={int(central_crop_fraction * 100)}%",
        flush=True,
    )
    return result


def _check_calibration_motion_preflight(arm_id: str) -> None:
    """Warn only when a calibration movement button is clicked."""
    _require_calibration_not_stopped()
    normalized_arm_id = str(arm_id or "").strip().lower()
    if normalized_arm_id not in {"psa1", "psa2", "psa3", "psa4"}:
        raise RuntimeError(f"Cannot monitor calibration safety for arm {arm_id!r}.")
    try:
        arm_states = _check_arm_control_preflight(source="calibration_preflight")
    except HTTPException as exc:
        # Calibration callers handle this as a retryable warning, not an e-stop.
        raise CalibrationMotionWarning(exc.detail) from exc
    if not bool(arm_states["psa4"].get("is_engaged")):
        raise CalibrationMotionWarning(PSA4_TOOL_DISCONNECTED_WARNING)


def _move_selected_tool_to_calibration_center(player, arm_id: str, proxy):
    """Page 3 Move-to-center: save origin pose, command PSA4 to camera-frame center."""
    import numpy as np
    import PyCSR
    ### we first of all check that if the environment is clear
    clearance_check = _calibration_center_depth_clearance_check(player)
    # Command-frame origin (same space as move_command_cp / Move Back).
    saved_pose = _read_fresh_calibration_pose(
        proxy,
        label=f"{arm_id.upper()} command-frame pose",
    )
    # Persist the origin before commanding motion so a partial/failed move can
    # still be recovered through the Move Back action.
    with _CALIBRATION_CENTER_POSE_LOCK:
        _CALIBRATION_CENTER_POSE.update({
            "available": True,
            "center_reached": False,
            "restart_required": False,
            "prompt_complete": False,
            "calibration_complete": False,
            "arm_id": arm_id,
            "saved_pose": saved_pose,
            "moved_at": time.time(),
            "motion_started": False,
        })

    # Same camera↔command map the task uses (compute_cam_T_rcmtool), not a
    # mixed cam_T_tool @ inv(pose_bTVMt) transform.
    ecm_proxy = getattr(player, "p2", None)
    if ecm_proxy is None:
        raise RuntimeError(
            "PSA2 proxy is unavailable for the calibrated camera-to-command transform."
        )
    transform_inputs = {}
    if bool(getattr(player.player_opts, "use_calibrated_function", False)):
        cam_t_base_psm = compute_cam_T_rcmtool(
            proxy_tool=proxy,
            proxy_ecm=ecm_proxy,
            default_use_calibrated=True,
            require_fresh=True,
            read_lock=_ARM_POSE_READ_LOCK,
            diagnostics=transform_inputs,
        )
    else:
        tool_pose_cam = _read_fresh_calibration_camera_pose(
            arm_id,
            label=f"{arm_id.upper()} camera-frame pose",
            proxy=proxy,
        )
        ecm_pos, ecm_rot = _calibration_pose_components(tool_pose_cam)
        tip_pose_psm = np.array(
            [
                [ecm_rot[0, 0], ecm_rot[0, 1], ecm_rot[0, 2], ecm_pos[0]],
                [ecm_rot[1, 0], ecm_rot[1, 1], ecm_rot[1, 2], ecm_pos[1]],
                [ecm_rot[2, 0], ecm_rot[2, 1], ecm_rot[2, 2], ecm_pos[2]],
                [0, 0, 0, 1],
            ],
            dtype=float,
        )
        psm_pose = _read_fresh_calibration_pose(
            proxy,
            label=f"{arm_id.upper()} command-frame pose",
        )
        psm_pos, psm_rot = _calibration_pose_components(psm_pose)
        rcm_pose_psm = np.array(
            [
                [psm_rot[0, 0], psm_rot[0, 1], psm_rot[0, 2], psm_pos[0]],
                [psm_rot[1, 0], psm_rot[1, 1], psm_rot[1, 2], psm_pos[1]],
                [psm_rot[2, 0], psm_rot[2, 1], psm_rot[2, 2], psm_pos[2]],
                [0, 0, 0, 1],
            ],
            dtype=float,
        )
        cam_t_base_psm = tip_pose_psm @ np.linalg.inv(rcm_pose_psm)
    base_psm_t_cam = np.linalg.inv(np.asarray(cam_t_base_psm, dtype=float))

    # Camera-frame center from opts, mapped into the command CP frame for move_cp*.
    cam_target = np.asarray(player.player_opts.calibration_center_pose_cam, dtype=float).reshape(3)
    rcm_target = base_psm_t_cam[:3, :3] @ cam_target + base_psm_t_cam[:3, 3]
    cam_rot = np.asarray(player.player_opts.calibration_center_rot_cam, dtype=float).reshape(3, 3)
    rcm_rot = base_psm_t_cam[:3, :3] @ cam_rot
    manipulator = getattr(player, "manipulator", None)
    reachability_warnings = []
    position_check = getattr(manipulator, "check_reachability", None)
    if callable(position_check):
        reachable, warning = position_check(rcm_target)
        if not reachable:
            reachability_warnings.append(str(warning))
    rotation_check = getattr(manipulator, "check_rotation_reachability", None)
    if callable(rotation_check):
        reachable, warning = rotation_check(rcm_rot)
        if not reachable:
            reachability_warnings.append(str(warning))
    if reachability_warnings:
        from scipy.spatial.transform import Rotation

        log_action(
            "calibration_target_rejected", " | ".join(reachability_warnings),
            level="warn", arm_id=arm_id, transform_inputs=transform_inputs,
            cam_t_base_psm=np.asarray(cam_t_base_psm).tolist(),
            camera_target_rotation=cam_rot.tolist(),
            target_position=rcm_target.tolist(),
            target_rpy_deg=Rotation.from_matrix(rcm_rot).as_euler("xyz", degrees=True).tolist(),
        )
        raise CalibrationMotionWarning(
            "[CALIBRATION_TARGET_UNREACHABLE] " + " | ".join(reachability_warnings)
        )
    rot_goal = PyCSR.Rotation(
        rcm_rot[0, 0], rcm_rot[0, 1], rcm_rot[0, 2],
        rcm_rot[1, 0], rcm_rot[1, 1], rcm_rot[1, 2],
        rcm_rot[2, 0], rcm_rot[2, 1], rcm_rot[2, 2],
    )
    move_goal = PyCSR.Frame(rot_goal, PyCSR.Vector(rcm_target[0], rcm_target[1], rcm_target[2]))
    with _CALIBRATION_CENTER_POSE_LOCK:
        _CALIBRATION_CENTER_POSE["motion_started"] = True
    segment_count, segment_duration = _run_calibration_motion_with_voice_watchdog(
        player,
        proxy,
        arm_id,
        lambda cancel_check: move_cp_limited(
            proxy,
            move_goal,
            acc=1.0,
            duration=3.0,
            jaw=0.65,
            # Center uses a large preset orientation; coarser steps keep the
            # move near the 3s budget while still slerping rotation.
            max_rotation_step_deg=30.0,
            cancel_check=cancel_check,
        ),
        label="move to calibration center",
        motion_type="calibration",
    )
    verification = _wait_for_calibration_return(
        proxy,
        move_goal,
        motion_label="Move to calibration center",
        timeout_sec=segment_count * segment_duration + 3.0,
    )
    return arm_id, proxy, saved_pose, verification, clearance_check


def _run_calibration_motion_with_voice_watchdog(
    player,
    proxy,
    arm_id: str,
    motion_factory,
    *,
    label: str,
    motion_type: str = "voice",
):
    """Use the voice-motion watchdog for a segmented calibration command."""
    from interaction.voice_service import _run_voice_motion_with_emergency_stop

    from safety.motion_watchdog import csr_stop_reason

    _require_calibration_not_stopped()
    cancel_requested = threading.Event()
    manager.clear_robot_warning()
    warning_started_at = time.monotonic()

    def fresh_csr_warning_reason():
        reason = csr_stop_reason(
            manager.get_motion_robot_warning(arm_id), arm_id, warning_started_at,
        )
        return f"[CALIBRATION_CSR_WARNING] {reason}" if reason else None
    ### setup the ai contril flag to monitor the emergency stop
    manager._set_ai_control_active(
        True,
        f"calibration.{label}",
        monitor_takeover=True,
    )
    completed, result = _run_voice_motion_with_emergency_stop(
        player,
        proxy,
        arm_id,
        lambda: motion_factory(cancel_requested.is_set),
        duration_sec=3.0,
        label=label,
        on_stop=cancel_requested.set,
        motion_type=motion_type,
        timeout_sec=max(0.1, CALIBRATION_MOTION_TIMEOUT_SEC),
        stop_reason_check=fresh_csr_warning_reason,
    )
    if not completed:
        result_text = str(result)
        if "[CALIBRATION_CSR_WARNING]" in result_text:
            warning_detail = result_text.split("[CALIBRATION_CSR_WARNING]", 1)[1].strip()
            result = f"[CALIBRATION_CSR_WARNING] {warning_detail}"
        elif "timed out after" in result_text.lower():
            result = f"[CALIBRATION_MOVE_TIMEOUT] {result_text}"
        manager.emergency_stop(source=f"Calibration motion emergency stop: {result}")
        raise RuntimeError(str(result))
    return result


def _center_pose_status_payload() -> Dict[str, Any]:
    """Whether a Move-to-center origin exists so Page 3 can enable prompt-auto."""
    with _CALIBRATION_CENTER_POSE_LOCK:
        return {
            "available": bool(_CALIBRATION_CENTER_POSE.get("available")),
            "center_reached": bool(_CALIBRATION_CENTER_POSE.get("center_reached")),
            "restart_required": bool(_CALIBRATION_CENTER_POSE.get("restart_required")),
            "calibration_complete": bool(_CALIBRATION_CENTER_POSE.get("calibration_complete")),
            "arm_id": _CALIBRATION_CENTER_POSE.get("arm_id"),
            "moved_at": _CALIBRATION_CENTER_POSE.get("moved_at"),
        }


def _calibration_pose_components(pose) -> tuple[Any, Any]:
    """Split a PyCSR Frame into position vector and rotation matrix."""
    import numpy as np

    position = np.asarray(
        [pose.p[0], pose.p[1], pose.p[2]],
        dtype=float,
    )
    rotation = np.asarray(
        [
            [pose.M[0, 0], pose.M[0, 1], pose.M[0, 2]],
            [pose.M[1, 0], pose.M[1, 1], pose.M[1, 2]],
            [pose.M[2, 0], pose.M[2, 1], pose.M[2, 2]],
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation)):
        raise RuntimeError("Calibration pose contains non-finite values.")
    return position, rotation


def _wait_for_calibration_return(
    proxy,
    target_pose,
    *,
    motion_label: str = "Move back",
    timeout_sec: float = 6.0,
    position_tolerance_m: float = 0.002,
    rotation_tolerance_deg: float = 2.0,
) -> Dict[str, float]:
    import numpy as np

    target_position, target_rotation = _calibration_pose_components(target_pose)
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    last_position_error = float("inf")
    last_rotation_error = float("inf")
    last_read_error: Exception | None = None

    while time.monotonic() < deadline:
        _require_calibration_not_stopped()
        try:
            measured_pose = _read_fresh_calibration_pose(
                proxy,
                label="command-frame pose",
                timeout_sec=min(0.5, max(0.05, deadline - time.monotonic())),
            )
            measured_position, measured_rotation = _calibration_pose_components(measured_pose)
            last_position_error = float(np.linalg.norm(measured_position - target_position))
            relative_rotation = target_rotation.T @ measured_rotation
            cosine = float(np.clip((np.trace(relative_rotation) - 1.0) / 2.0, -1.0, 1.0))
            last_rotation_error = float(np.degrees(np.arccos(cosine)))
            last_read_error = None
            if (
                last_position_error <= float(position_tolerance_m)
                and last_rotation_error <= float(rotation_tolerance_deg)
            ):
                print(
                    "[CENTER_MOVE_CALIB] stage=motion_verified "
                    f"motion={motion_label!r} "
                    f"position_error_mm={last_position_error * 1000.0:.2f} "
                    f"rotation_error_deg={last_rotation_error:.2f}",
                    flush=True,
                )
                return {
                    "position_error_m": last_position_error,
                    "rotation_error_deg": last_rotation_error,
                }
        except Exception as exc:
            last_read_error = exc
        time.sleep(0.1)

    read_detail = f" Last pose read failed: {last_read_error}" if last_read_error is not None else ""
    raise RuntimeError(
        f"{motion_label} was not verified; the saved original pose has been retained. "
        f"Position error={last_position_error * 1000.0:.2f} mm, "
        f"rotation error={last_rotation_error:.2f} deg.{read_detail}"
    )


def _move_to_calibration_center_only() -> Dict[str, Any]:
    ### check if the runtime is available
    if not manager.rt.initialized or manager.rt.player is None:
        raise RuntimeError("Runtime is not initialized.")
    ### forbidden the calibration procedure if one is already running
    if not _CALIBRATION_MOTION_LOCK.acquire(blocking=False):
        raise RuntimeError("Another calibration movement is already running.")
    center_reached = False
    pause_event = getattr(manager.rt, "image_save_pause_event", None)
    try:
        with _CALIBRATION_CENTER_POSE_LOCK:
            restart_required = bool(_CALIBRATION_CENTER_POSE.get("restart_required"))
            leftover_unstarted = bool(_CALIBRATION_CENTER_POSE.get("available")) and not bool(
                _CALIBRATION_CENTER_POSE.get("motion_started")
            )
            already_moved = bool(_CALIBRATION_CENTER_POSE.get("available")) and bool(
                _CALIBRATION_CENTER_POSE.get("motion_started")
            )
            already_reached = bool(_CALIBRATION_CENTER_POSE.get("center_reached"))
            blocked_arm_id = str(_CALIBRATION_CENTER_POSE.get("arm_id") or "tool").upper()
        if leftover_unstarted:
            _discard_unstarted_calibration_origin()
        elif already_moved and not restart_required:
            if already_reached:
                center_reached = True
                payload = _calibration_status_payload()
                payload["message"] = f"{blocked_arm_id} is already at the calibration center."
                return payload
            raise RuntimeError(
                f"Move to center is blocked because {blocked_arm_id} already has a saved original pose. "
                "Click Move Back before moving to center again."
            )
        player = manager.rt.player
        manager._set_ai_control_active(False, "calibration.move_to_center.preflight")
        ### check the status of the arms
        _check_calibration_motion_preflight("psa4")
        from robot.manipulator_core import supervisor
        from safety.takeover import set_camera_angle_calibration_baseline
        set_camera_angle_calibration_baseline(supervisor, arm_index=1)
        ### select arm 4 as the AI arm. this function returns arm4. 
        arm_id, proxy = _select_tool_overlay_arm(player)
        if pause_event is not None:
            pause_event.set()
        _WEB_CALIBRATION_HOOK.reset("move_to_center")
        manager._set_state("busy", "Moving tool to calibration center...")
        ### move the tool to the calibration center.
        arm_id, _proxy, _saved_pose, verification, clearance_check = (
            _move_selected_tool_to_calibration_center(player, arm_id, proxy)
        )
        _require_calibration_not_stopped()
        with _CALIBRATION_CENTER_POSE_LOCK:
            _CALIBRATION_CENTER_POSE["center_reached"] = True
        center_reached = True
        _WEB_CALIBRATION_HOOK.finish(f"{arm_id.upper()} moved to calibration center.")
        manager._set_state("ready", f"{arm_id.upper()} moved to calibration center")
        payload = _calibration_status_payload()
        payload["calibration_center_pose"] = _center_pose_status_payload()
        payload["calibration_center_verification"] = verification
        payload["calibration_center_clearance"] = clearance_check
        payload["message"] = f"{arm_id.upper()} moved to calibration center."
        return payload
    except CalibrationMotionWarning as exc:
        _discard_unstarted_calibration_origin()
        _mark_calibration_for_restart()
        log_warning(str(exc), source="calibration_preflight", fault_code="CALIBRATION_MOTION_WARNING")
        _WEB_CALIBRATION_HOOK.finish(str(exc))
        manager._set_state("ready", str(exc))
        raise
    except Exception as exc:
        _discard_unstarted_calibration_origin()
        _mark_calibration_for_restart()
        if _is_retryable_calibration_init_error(exc):
            warning = CalibrationMotionWarning(PSA4_POSE_NOT_READY_WARNING)
            log_warning(str(warning), source="calibration_preflight", fault_code="CALIBRATION_MOTION_WARNING")
            _WEB_CALIBRATION_HOOK.finish(str(warning))
            manager._set_state("ready", str(warning))
            raise warning from exc
        _WEB_CALIBRATION_HOOK.finish("Move to calibration center failed.", error=str(exc))
        if str(getattr(manager.rt, "state", "")) not in {"emergency_stop", "error"}:
            manager._set_state("error", f"Move to calibration center failed: {exc}")
        raise
    finally:
        try:
            manager._set_ai_control_active(False, "calibration.move_to_center.finally")
            if not center_reached and pause_event is not None:
                pause_event.clear()
        finally:
            _CALIBRATION_MOTION_LOCK.release()


def _move_back_from_calibration_center() -> Dict[str, Any]:
    """Page 3: return PSA4 to the command-frame origin saved before Move-to-center."""
    if not _CALIBRATION_MOTION_LOCK.acquire(blocking=False):
        raise RuntimeError("Another calibration movement is already running.")
    pause_event = None
    try:
        with _CALIBRATION_CENTER_POSE_LOCK:
            if not _CALIBRATION_CENTER_POSE.get("available"):
                raise RuntimeError("Move-back is blocked until Move to Center succeeds.")
            arm_id = str(_CALIBRATION_CENTER_POSE.get("arm_id") or "")
            saved_pose = _CALIBRATION_CENTER_POSE.get("saved_pose")

        if not manager.rt.initialized or manager.rt.player is None:
            raise RuntimeError("Runtime is not initialized.")
        if not arm_id or saved_pose is None:
            raise RuntimeError("Saved center calibration origin pose is not available.")

        player = manager.rt.player
        proxy = getattr(player, f"p{arm_id[-1]}", None)
        if proxy is None:
            proxy = player.voice_player.get_proxy_by_id(arm_id)
        if proxy is None:
            raise RuntimeError(f"Cannot find proxy for {arm_id.upper()}.")
        if not _read_current_arm_ready(arm_id):
            raise RuntimeError(f"{arm_id.upper()} is not Ready; the saved original pose was retained.")
        manager._set_ai_control_active(False, "calibration.move_back.preflight")
        _check_calibration_motion_preflight(arm_id)
        pause_event = getattr(manager.rt, "image_save_pause_event", None)
        manager._set_state("busy", f"Returning {arm_id.upper()} to original pose...")
        # Longer budget so large center→origin rotation undos can finish.
        segment_count, segment_duration = _run_calibration_motion_with_voice_watchdog(
            player,
            proxy,
            arm_id,
            lambda cancel_check: move_cp_limited(
                proxy,
                saved_pose,
                acc=1.0,
                duration=3.0,
                jaw=0.65,
                max_rotation_step_deg=30.0,
                cancel_check=cancel_check,
            ),
            label="move back",
            motion_type="calibration",
        )
        verification = _wait_for_calibration_return(
            proxy,
            saved_pose,
            timeout_sec=segment_count * segment_duration + 3.0,
        )
        _require_calibration_not_stopped()
        with _CALIBRATION_CENTER_POSE_LOCK:
            calibration_complete = bool(_CALIBRATION_CENTER_POSE.get("prompt_complete"))
            _CALIBRATION_CENTER_POSE.update({
                "available": False,
                "center_reached": False,
                "restart_required": False,
                "prompt_complete": False,
                "calibration_complete": calibration_complete,
                "arm_id": None,
                "saved_pose": None,
                "moved_at": None,
                "motion_started": False,
            })
        _WEB_CALIBRATION_HOOK.finish(f"{arm_id.upper()} returned to original pose.")
        manager._set_state("ready", f"{arm_id.upper()} returned to original pose")
        payload = _calibration_status_payload()
        payload["calibration_center_pose"] = _center_pose_status_payload()
        payload["calibration_return_verification"] = verification
        payload["message"] = f"{arm_id.upper()} returned to original pose."
        return payload
    except CalibrationMotionWarning as exc:
        _mark_calibration_for_restart()
        log_warning(str(exc), source="calibration_preflight", fault_code="CALIBRATION_MOTION_WARNING")
        _WEB_CALIBRATION_HOOK.finish(str(exc))
        manager._set_state("ready", str(exc))
        raise
    except Exception as exc:
        _mark_calibration_for_restart()
        _WEB_CALIBRATION_HOOK.finish("Move back to original pose failed.", error=str(exc))
        if str(getattr(manager.rt, "state", "")) not in {"emergency_stop", "error"}:
            manager._set_state("error", f"Move back to original pose failed: {exc}")
        raise
    finally:
        try:
            manager._set_ai_control_active(False, "calibration.move_back.finally")
            if pause_event is not None:
                pause_event.clear()
        finally:
            _CALIBRATION_MOTION_LOCK.release()


def _camera_frame_jpeg(side: str) -> bytes:
    """Unrectified JPEG for one eye (debug / raw stream)."""
    side = str(side or "").strip().lower()
    if side not in {"left", "right"}:
        raise ValueError("Camera side must be 'left' or 'right'.")
    if not manager.rt.initialized or manager.rt.player is None:
        raise RuntimeError("Runtime is not initialized.")

    try:
        left_overlay, right_overlay = _camera_stereo_tool_overlay_frames()
        frame = left_overlay if side == "left" else right_overlay
        return _encode_camera_jpeg(frame, f"{side} calibrated tool overlay")
    except Exception:
        pass

    frame = _read_gui_camera_frame(side)
    return _encode_camera_jpeg(frame, side)


def _live_camera_frame_jpeg(side: str) -> bytes:
    """Page 7/8 live JPEG with a freshness cap so stale frames are not shown."""
    side = str(side or "").strip().lower()
    if side not in {"left", "right"}:
        raise ValueError("Camera side must be 'left' or 'right'.")
    if not manager.rt.initialized or manager.rt.player is None:
        raise RuntimeError("Runtime is not initialized.")

    frame = _read_gui_camera_frame(
        side,
        timeout=0.2,
        max_age_sec=LIVE_CAMERA_MAX_FRAME_AGE_SEC,
    )
    return _encode_camera_jpeg(frame, f"{side} live")


def _draw_dashed_line(img, pt1, pt2, color, thickness, dash_len=14, gap_len=10):
    """Draw the Page 7 planned-path overlay (dashed camera-frame segments)."""
    import cv2
    import numpy as np

    start = np.asarray(pt1, dtype=float)
    end = np.asarray(pt2, dtype=float)
    vec = end - start
    dist = float(np.linalg.norm(vec))
    if dist < 1.0:
        return
    direction = vec / dist
    drawn = 0.0
    while drawn < dist:
        seg_start = start + direction * drawn
        seg_end = start + direction * min(drawn + dash_len, dist)
        cv2.line(
            img,
            (int(round(seg_start[0])), int(round(seg_start[1]))),
            (int(round(seg_end[0])), int(round(seg_end[1]))),
            color,
            int(thickness),
            cv2.LINE_AA,
        )
        drawn += dash_len + gap_len


def _task_visualization_live_frame_jpeg(side: str = "left") -> bytes:
    """Page 7 right pane: live stereo plus projected waypoint overlay."""
    side = str(side or "").strip().lower()
    if side not in {"left", "right"}:
        raise ValueError("Camera side must be 'left' or 'right'.")

    import cv2
    import numpy as np

    visualization = _TASK_VISUALIZATION_HOOK.status()
    overlay = visualization.get("task_visualization_overlay") or {}
    if overlay.get("kind") != "2d":
        raise RuntimeError("No 2D task trajectory is available.")

    try:
        left_overlay, right_overlay = _camera_stereo_tool_overlay_frames(overlay_mode="tip")
    except RuntimeError:
        # Keep live rectified video available while tool tracking is unavailable.
        return _rectified_camera_frame_jpeg(side, overlay_mode="tip")
    frame = (left_overlay if side == "left" else right_overlay).copy()
    frame_h, frame_w = frame.shape[:2]
    source_w = max(1.0, float(overlay.get("source_width") or frame_w))
    source_h = max(1.0, float(overlay.get("source_height") or frame_h))

    def project_overlay_point(item):
        if not isinstance(item, dict):
            return None
        try:
            u = float(item.get("u_original"))
            v = float(item.get("v_original"))
        except (TypeError, ValueError):
            return None
        if not np.isfinite(u) or not np.isfinite(v):
            return None
        return int(round(u * frame_w / source_w)), int(round(v * frame_h / source_h))

    path = [
        point
        for point in (project_overlay_point(item) for item in (overlay.get("path") or []))
        if point is not None
    ]
    waypoints = list(overlay.get("waypoints") or [])
    unreachable_points = {
        index
        for index, waypoint in enumerate(waypoints)
        if isinstance(waypoint, dict) and waypoint.get("reachable") is False
    }
    path_color = (0, 0, 255) if unreachable_points else (0, 220, 255)
    if len(path) >= 2:
        polyline = np.asarray(path, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [polyline], False, (8, 10, 14), 7, cv2.LINE_AA)
        cv2.polylines(frame, [polyline], False, path_color, 3, cv2.LINE_AA)
        cv2.arrowedLine(frame, path[-2], path[-1], path_color, 3, cv2.LINE_AA, tipLength=0.35)

    rl_blue = (255, 201, 76)
    rl_yellow = (0, 255, 255)
    rl_pts = [
        (point, item.get("reachable") is not False)
        for item in (overlay.get("rl_waypoints") or [])
        for point in [project_overlay_point(item)]
        if point is not None
    ]
    rl_color = (0, 0, 255) if any(not reachable for _, reachable in rl_pts) else rl_blue
    if len(rl_pts) >= 2:
        rl_poly = np.asarray([point for point, _ in rl_pts], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [rl_poly], False, (8, 10, 14), 5, cv2.LINE_AA)
        cv2.polylines(frame, [rl_poly], False, rl_color, 2, cv2.LINE_AA)
    servo_first = None
    if waypoints:
        servo_first = project_overlay_point(waypoints[0])
    if servo_first is None and path:
        servo_first = path[0]
    if rl_pts and servo_first is not None:
        cv2.line(frame, rl_pts[-1][0], servo_first, (8, 10, 14), 5, cv2.LINE_AA)
        cv2.line(frame, rl_pts[-1][0], servo_first, rl_yellow, 2, cv2.LINE_AA)
    for point, reachable in rl_pts:
        cv2.circle(frame, point, 6, (8, 10, 14), -1, cv2.LINE_AA)
        cv2.circle(frame, point, 4, rl_blue if reachable else (0, 0, 255), -1, cv2.LINE_AA)

    for index, waypoint in enumerate(waypoints):
        point = project_overlay_point(waypoint)
        if point is None:
            continue
        unreachable = index in unreachable_points
        if unreachable:
            color = (0, 0, 255)
        elif index == 0:
            color = (0, 190, 255)
        else:
            color = (80, 220, 120)
        outer = 10 if unreachable else (7 if index == 0 else 5)
        inner = 7 if unreachable else (5 if index == 0 else 3)
        cv2.circle(frame, point, outer, (8, 10, 14), -1, cv2.LINE_AA)
        cv2.circle(frame, point, inner, color, -1, cv2.LINE_AA)

    return _encode_camera_jpeg(frame, f"{side} live trajectory")


def _task_visualization_aux_frame_jpeg(kind: str) -> bytes:
    """Execution-page thumbnails; reading these never advances a confirmation gate."""
    import cv2
    import numpy as np

    kind = str(kind or "").strip().lower()
    if kind not in {"depth", "segmentation", "pointcloud"}:
        raise ValueError("Auxiliary visualization must be depth, segmentation, or pointcloud.")
    if kind == "pointcloud":
        with _TASK_VISUALIZATION_HOOK._lock:
            preview = _TASK_VISUALIZATION_HOOK._pointcloud_preview
        if preview is None:
            raise RuntimeError("No point cloud preview is available for this plan.")
        return preview.jpeg()
    player = getattr(manager.rt, "player", None)
    if player is None:
        raise RuntimeError("Runtime player is unavailable.")

    if kind == "depth":
        depth = np.asarray(getattr(player, "latest_depth_img", None), dtype=np.float32)
        if depth.ndim != 2 or depth.size == 0:
            raise RuntimeError("No depth preview is available.")
        valid = depth[np.isfinite(depth) & (depth > 0.0)]
        frame = np.zeros(depth.shape, dtype=np.uint8)
        if valid.size:
            lo, hi = np.percentile(valid, [2.0, 98.0])
            if hi <= lo:
                hi = lo + 1e-6
            frame = np.clip((depth - lo) * 255.0 / (hi - lo), 0.0, 255.0).astype(np.uint8)
        frame = cv2.applyColorMap(frame, cv2.COLORMAP_VIRIDIS)
        label = "DEPTH"
    else:
        seg = np.asarray(getattr(player, "latest_seg_img", None))
        if seg.ndim != 2 or seg.size == 0:
            raise RuntimeError("No segmentation preview is available.")
        mask = (seg > 0).astype(np.uint8) * 255
        frame = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        label = "SEGMENTATION"

    cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (255, 255, 255), 2)
    cv2.putText(frame, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return _encode_camera_jpeg(frame, f"{kind} preview")


def _rectified_camera_frame_jpeg(side: str, overlay_mode: str = "full") -> bytes:
    """Page 3/4 stereo JPEG with optional calibrated TCP/tip overlay."""
    side = str(side or "").strip().lower()
    if side not in {"left", "right"}:
        raise ValueError("Camera side must be 'left' or 'right'.")
    overlay_mode = str(overlay_mode or "full").strip().lower()
    if overlay_mode not in {"full", "tip", "none"}:
        raise ValueError("Overlay mode must be 'full', 'tip', or 'none'.")
    if not manager.rt.initialized or manager.rt.player is None:
        raise RuntimeError("Runtime is not initialized.")

    player = manager.rt.player
    cap_left = _ensure_camera_capture("left", force_reopen=False)
    cap_right = _ensure_camera_capture("right", force_reopen=False)
    if cap_left is None or cap_right is None:
        raise RuntimeError("Stereo cameras are not open.")

    if overlay_mode != "none":
        try:
            left_overlay, right_overlay = _camera_stereo_tool_overlay_frames(overlay_mode=overlay_mode)
        except RuntimeError:
            # Fall through to the same rectification without a tool overlay.
            pass
        else:
            frame = left_overlay if side == "left" else right_overlay
            return _encode_camera_jpeg(frame, f"rectified {side} {overlay_mode} tool overlay")

    try:
        left = _read_camera_frame(cap_left, "left", timeout=0.05)
        right = _read_camera_frame(cap_right, "right", timeout=0.05)
    except Exception:
        if _runtime_task_is_active():
            raise
        cap_left = _ensure_camera_capture("left", force_reopen=True)
        cap_right = _ensure_camera_capture("right", force_reopen=True)
        left = _read_camera_frame(cap_left, "left", timeout=0.05)
        right = _read_camera_frame(cap_right, "right", timeout=0.05)

    import cv2
    from visual_parser.camera_utils import my_rectify

    fs = getattr(player, "fs", None)
    if fs is None:
        fs = cv2.FileStorage(player.player_opts.fs_path, cv2.FILE_STORAGE_READ)
        player.fs = fs
    left_rect, right_rect = my_rectify(left, right, fs)
    frame = left_rect if side == "left" else right_rect
    if overlay_mode != "none":
        # Count consecutive fallback frames separately for each eye and overlay mode.
        missing_frames = getattr(player, "_gui_tool_overlay_missing_frames", {})
        key = (side, overlay_mode)
        missing_frames[key] = missing_frames.get(key, 0) + 1
        player._gui_tool_overlay_missing_frames = missing_frames
        if missing_frames[key] > 20:
            for color, thickness in (((8, 10, 14), 3), ((0, 200, 255), 1)):
                cv2.putText(frame, "Tool overlay unavailable", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, thickness, cv2.LINE_AA)
    return _encode_camera_jpeg(frame, f"rectified {side}")


def _produce_gui_jpeg(key):
    kind, side, overlay = key
    player = manager.rt.player
    for attr in ("cap_0", "cap_2"):
        cap = getattr(player, attr, None)
        age_reader = getattr(cap, "_latest_age", None)
        age = age_reader() if callable(age_reader) else None
        if age is None or age > LIVE_CAMERA_MAX_FRAME_AGE_SEC:
            raise RuntimeError("Camera frame is stale.")
    if kind == "trajectory":
        return _task_visualization_live_frame_jpeg(side)
    if kind == "rectified":
        return _rectified_camera_frame_jpeg(side, overlay_mode=overlay)
    return (_live_camera_frame_jpeg if kind == "live" else _camera_frame_jpeg)(side)


_GUI_JPEG_CACHE = LatestFrameCache(
    _produce_gui_jpeg, lambda: manager.rt.player, interval=1.0 / CAMERA_STREAM_FPS
)
atexit.register(_GUI_JPEG_CACHE.stop)


def _gui_jpeg(kind, side, overlay="full"):
    if side not in {"left", "right"} or overlay not in {"full", "tip", "none"}:
        raise ValueError("Invalid camera side or overlay mode.")
    return _GUI_JPEG_CACHE.get((kind, side, overlay))


async def _camera_mjpeg_stream(side: str, rectified: bool = False):
    """Endless MJPEG generator for raw or rectified stereo endpoints."""
    boundary = b"--frame\r\n"
    delay = 1.0 / CAMERA_STREAM_FPS
    while True:
        started = time.monotonic()
        try:
            frame = _gui_jpeg("rectified" if rectified else "raw", side)
        except Exception as exc:
            await asyncio.sleep(0.1)
            continue
        yield (
            boundary
            + b"Content-Type: image/jpeg\r\n"
            + b"Cache-Control: no-store\r\n\r\n"
            + frame
            + b"\r\n"
        )
        elapsed = time.monotonic() - started
        await asyncio.sleep(max(0.0, delay - elapsed))


async def _live_camera_mjpeg_stream(side: str, fps: float = CAMERA_STREAM_FPS):
    """Page 7/8 MJPEG of the live (un-overlaid) stereo feed."""
    boundary = b"--frame\r\n"
    delay = 1.0 / max(1.0, float(fps))
    while True:
        started = time.monotonic()
        try:
            frame = _gui_jpeg("live", side)
        except Exception as exc:
            await asyncio.sleep(0.05)
            continue
        yield (
            boundary
            + b"Content-Type: image/jpeg\r\n"
            + b"Cache-Control: no-store\r\n\r\n"
            + frame
            + b"\r\n"
        )
        elapsed = time.monotonic() - started
        await asyncio.sleep(max(0.0, delay - elapsed))


def _calibration_status_payload() -> Dict[str, Any]:
    """Page 3 poll payload: runtime status plus hook/center-pose fields."""
    payload = _status_with_validation()
    payload["calibration"] = _WEB_CALIBRATION_HOOK.status()
    payload["calibration_center_pose"] = _center_pose_status_payload()
    return payload


def _prepare_calibration_page(reason: str = "manual") -> Dict[str, Any]:
    """Serialize page cleanup with saving, moving to, and returning from center."""
    if not _CALIBRATION_MOTION_LOCK.acquire(blocking=False):
        payload = (_emergency_return_status_snapshot() if reason == "page3-emergency-recovery"
                   else _calibration_status_payload())
        payload["message"] = "Calibration movement is in progress; page preparation was skipped."
        payload["calibration_prepare_ready"] = False
        payload["calibration_prepare_reason"] = reason
        return payload
    try:
        payload = _prepare_idle_calibration_page(reason)
        payload["calibration_prepare_ready"] = not bool(payload.get("calibration_arm_state_error"))
        return payload
    finally:
        _CALIBRATION_MOTION_LOCK.release()


def _prepare_idle_calibration_page(reason: str) -> Dict[str, Any]:
    """Page 3 enter: rebind PSA4, clear stale overlay/center pose, refresh cameras."""
    interrupted = reason == "page3-emergency-recovery"
    if interrupted:
        _require_calibration_not_stopped()
    can_calibrate_here = False
    with _CALIBRATION_CENTER_POSE_LOCK:
        if interrupted:
            # The motion lock is held and emergency recovery has waited for
            # motion to stop. Reuse center_reached as calibration readiness at
            # the stopped position, retaining the original return pose.
            can_calibrate_here = bool(
                _CALIBRATION_CENTER_POSE.get("available")
                and _CALIBRATION_CENTER_POSE.get("motion_started")
                and _CALIBRATION_CENTER_POSE.get("saved_pose") is not None
            )
            _CALIBRATION_CENTER_POSE.update(
                center_reached=can_calibrate_here, restart_required=not can_calibrate_here,
                prompt_complete=False, calibration_complete=False,
            )
        center_pose_active = bool(_CALIBRATION_CENTER_POSE.get("available"))
        restart_required = bool(_CALIBRATION_CENTER_POSE.get("restart_required"))
        calibration_complete = bool(_CALIBRATION_CENTER_POSE.get("calibration_complete"))
    if (center_pose_active or restart_required or calibration_complete) and not interrupted:
        payload = _calibration_status_payload()
        payload["message"] = (
            "Calibration interrupted. Adjust the arm if needed, then restart calibration from the current position."
            if restart_required
            else "Calibration complete. Continue to task selection."
            if calibration_complete
            else "Calibration is already in progress; the saved return pose was retained."
        )
        payload["calibration_prepare_reason"] = reason
        return payload

    # Voice-command warnings are transient feedback for the preceding task page.
    # Do not replay one when Page 3 is reloaded for calibration.
    try:
        from task_status_flags import consume_arm_reset_handoff, get_task_flags_snapshot

        snapshot = get_task_flags_snapshot()
        consume_arm_reset_handoff(source=f"gui_qt.prepare_calibration_page.{reason}")
        resolution = str(snapshot.get("final_confirmation_resolution") or "").strip().lower()
        if resolution not in {"confirmed", "manual_confirmed", "terminal_confirmed"}:
            clear_marker = getattr(manager, "clear_task_completion_marker", None)
            if callable(clear_marker):
                clear_marker()
    except Exception:
        pass
    player = getattr(manager.rt, "player", None)
    if player is not None:
        player._voice_gui_warning = None
        player._voice_gui_warning_at = 0.0
        if not interrupted:
            try:
                _bind_calibration_tool_arm(player)
            except Exception:
                pass

    # Recovery requires fresh calibration points while retaining the return pose.
    if not interrupted:
        _clear_calibration_center_pose()
    else:
        invalidate_checkpoint("Calibration interrupted by emergency stop; recalibration required.")
        pause_event = getattr(manager.rt, "image_save_pause_event", None)
        if pause_event is not None:
            pause_event.clear()
    _clear_calibration_camera_pose_state()
    with _OVERLAY_POSE_CACHE_LOCK:
        _OVERLAY_POSE_CACHE.clear()
    with _OVERLAY_PROJECTION_CACHE_LOCK:
        _OVERLAY_PROJECTION_CACHE.clear()
    _WEB_CALIBRATION_HOOK.reset("")
    ready_message = (
        "Emergency stop cleared. Select calibration points at the current position, then finish calibration and return."
        if interrupted and can_calibrate_here
        else "Calibration interrupted. Restart calibration to save a return pose."
        if interrupted
        else "Calibration page ready."
    )
    _WEB_CALIBRATION_HOOK.finish(ready_message)
    try:
        from safety.takeover import clear_calibration_invalidation_warnings

        clear_calibration_invalidation_warnings(preserve_rcm_warning=True)
    except Exception:
        pass
    if interrupted:
        # Recovery has already validated/released the controller. Camera and
        # ordinary DDS reads belong to Page 3, not the emergency worker.
        payload = _emergency_return_status_snapshot()
        payload.pop("calibration_arm_state_error", None)
        payload.update(
            calibration=_WEB_CALIBRATION_HOOK.status(),
            calibration_center_pose=_center_pose_status_payload(),
            calibration_prepare_reason=reason,
            camera_streams_refresh_deferred=True,
            message=ready_message,
        )
        return payload
    if str(getattr(manager.rt, "state", "")) == "error":
        manager._set_state("ready", "Calibration page ready.")
    arm_states = {}
    arm_state_error = None
    try:
        if getattr(manager.rt, "initialized", False) and manager.rt.player is not None:
            arm_states = _refresh_calibration_page_arm_states()
    except Exception as exc:
        arm_state_error = str(exc)
    try:
        if getattr(manager.rt, "initialized", False) and manager.rt.player is not None and not _runtime_task_is_active():
            manager._ensure_player_camera_streams(force_reopen=False)
    except Exception as exc:
        payload = _calibration_status_payload()
        payload["calibration_arm_states"] = arm_states
        payload["calibration_arm_state_error"] = arm_state_error or str(exc)
        payload["message"] = f"Calibration page ready; camera check failed: {exc}"
        payload["calibration_prepare_reason"] = reason
        return payload
    payload = _calibration_status_payload()
    payload["calibration_arm_states"] = arm_states
    payload["calibration_arm_state_error"] = arm_state_error
    payload["message"] = ready_message
    payload["calibration_prepare_reason"] = reason
    return payload


def _current_arm_kinematic_offset(player, arm_id: str) -> list[float]:
    """Read the overlay arm's live offset; endpoint boundaries handle errors."""
    return get_arm_kinematic_offset(getattr(player, "player_opts", None), arm_id).tolist()


def _cache_overlay_pose(arm_id: str, raw_pos, offset) -> None:
    """Remember the last overlay TCP so a dropped CSR read can reuse it briefly."""
    import numpy as np

    raw_arr = np.asarray(raw_pos, dtype=float).reshape(-1)[:3]
    off_arr = np.asarray(offset, dtype=float).reshape(-1)[:3]
    if raw_arr.shape[0] != 3 or not np.all(np.isfinite(raw_arr)):
        return
    with _OVERLAY_POSE_CACHE_LOCK:
        _OVERLAY_POSE_CACHE.clear()
        _OVERLAY_POSE_CACHE.update(
            {
                "arm_id": str(arm_id or "").lower(),
                "raw_pos": [float(v) for v in raw_arr],
                "offset": [float(v) for v in off_arr],
                "timestamp": time.time(),
            }
        )


def _cache_overlay_projection(arm_id: str, meta: Dict[str, Any]) -> None:
    """Cache projected left/right J6 and tip pixels for overlay flicker recovery."""
    def point(name: str) -> Dict[str, float] | None:
        value = meta.get(name) if isinstance(meta, dict) else None
        if value is None or len(value) < 2:
            return None
        return {"x": float(value[0]), "y": float(value[1])}

    projection = {
        "left": {
            "j6": point("j6_left"),
            "tip": point("tip_left"),
        },
        "right": {
            "j6": point("j6_right"),
            "tip": point("tip_right"),
        },
    }
    with _OVERLAY_PROJECTION_CACHE_LOCK:
        _OVERLAY_PROJECTION_CACHE.clear()
        _OVERLAY_PROJECTION_CACHE.update(
            {
                "arm_id": str(arm_id or "").lower(),
                "projection": projection,
                "timestamp": time.time(),
            }
        )


def _recent_overlay_projection(max_age_sec: float = 1.5) -> Dict[str, Any] | None:
    """Return cached overlay pixels if they are still fresh enough to draw."""
    with _OVERLAY_PROJECTION_CACHE_LOCK:
        data = dict(_OVERLAY_PROJECTION_CACHE)
    if not data:
        return None
    age = time.time() - float(data.get("timestamp") or 0.0)
    if age > float(max_age_sec):
        return None
    data["age"] = age
    return data


def _recent_overlay_pose(max_age_sec: float = 2.0):
    """Return cached overlay TCP/offset if the last CSR pose read is still fresh."""
    import numpy as np

    with _OVERLAY_POSE_CACHE_LOCK:
        data = dict(_OVERLAY_POSE_CACHE)
    if not data:
        return None
    age = time.time() - float(data.get("timestamp") or 0.0)
    if age > float(max_age_sec):
        return None
    raw = np.asarray(data.get("raw_pos"), dtype=float).reshape(-1)[:3]
    offset = np.asarray(data.get("offset"), dtype=float).reshape(-1)[:3]
    if raw.shape[0] != 3 or offset.shape[0] != 3:
        return None
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(offset)):
        return None
    return str(data.get("arm_id") or "").lower(), raw, offset, age


def _run_fixed_self_initialization() -> Dict[str, Any]:
    """Page 1: kill any old runtime, initialize CSR/VisPlayer, validate cameras."""
    global _INITIALIZATION_STATE_READING
    global _FIXED_INIT_SERVICES_ALLOWED
    global _FIXED_INIT_ARM_CONNECTION
    _FIXED_INIT_SERVICES_ALLOWED = False
    _FIXED_INIT_ARM_CONNECTION = {arm: False for arm in FIXED_INIT_ARMS}
    _INITIALIZATION_STATE_READING = True
    global _LAST_CAMERA_VALIDATION

    _LAST_CAMERA_VALIDATION = {
        "checked": False,
        "camera_frames_ready": False,
        "camera_validation_detail": "Camera validation has not been run yet.",
    }

    had_runtime = bool(manager.rt.initialized or manager.rt.player is not None)
    if had_runtime:
        manager._set_state("busy", "Resetting previous runtime before full reconnection...")
        manager.kill_runtime()
        # Give hardware resources a short moment to settle before reconnecting.
        time.sleep(0.75)

    _reset_gui_session_for_initialization()
    manager.set_initialization_arms(FIXED_INIT_ARMS)
    try:
        manager.initialize(arm_initializer=_initialize_gui_arms)
    except CameraSerialUnavailableError as exc:
        _INITIALIZATION_STATE_READING = False
        try:
            manager.release_camera_streams()
        except Exception as release_exc:
            print(f"[GUI_INIT] camera release skipped after PSA2 serial failure: {release_exc}", flush=True)
        detail = str(exc)
        _LAST_CAMERA_VALIDATION = {
            "checked": True,
            "camera_frames_ready": False,
            "camera_validation_detail": detail,
        }
        response = manager.get_status()
        response.update(_LAST_CAMERA_VALIDATION)
        response.update(
            {
                "selected_arms_ready": None,
                "arm_connection": {},
                "connectivity_failures": [
                    {
                        "component": "arm",
                        "id": getattr(exc, "failure_id", None) or "psa2_camera_serial",
                        "label": "PSA2 camera serial",
                        "detail": detail,
                    }
                ],
            }
        )
        return response
    except CameraNotCalibratedError as exc:
        _INITIALIZATION_STATE_READING = False
        try:
            manager.release_camera_streams()
        except Exception as release_exc:
            print(f"[GUI_INIT] camera release skipped after calibration failure: {release_exc}", flush=True)
        detail = str(exc)
        _LAST_CAMERA_VALIDATION = {
            "checked": True,
            "camera_frames_ready": False,
            "camera_validation_detail": detail,
        }
        response = manager.get_status()
        response.update(_LAST_CAMERA_VALIDATION)
        response.update(
            {
                "selected_arms_ready": None,
                "arm_connection": {},
                "connectivity_failures": [
                    {
                        "component": "runtime",
                        "id": "camera_calibration",
                        "label": "System initialization",
                        "detail": detail,
                    }
                ],
            }
        )
        return response
    _request_fresh_arm_state_publication(FIXED_INIT_ARMS)
    _install_gui_task_confirmation_bridge()

    status = manager.get_status()
    camera_validation = _validate_camera_frames(timeout_sec=2.0)
    if status.get("initialized") and getattr(manager.rt, "player", None) is not None:
        arm_freshness = connectivity_monitor.wait_for_arm_freshness(
            FIXED_INIT_ARMS,
            timeout_sec=ARM_FRESHNESS_STARTUP_TIMEOUT_SEC,
        )
    else:
        arm_freshness = connectivity_monitor.arm_snapshot(FIXED_INIT_ARMS)
    player = getattr(manager.rt, "player", None)
    arm_connection = {}
    not_ready_arms = []
    for arm in FIXED_INIT_ARMS:
        fresh = arm_freshness.get(arm) or {}
        arm_connection[arm] = bool(fresh.get("connected"))
        if arm_connection[arm] and not bool(fresh.get("is_ready")):
            not_ready_arms.append(arm)
    status["arm_connection"] = arm_connection
    status["arm_freshness"] = arm_freshness
    status["selected_arms_ready"] = bool(
        FIXED_INIT_ARMS
        and all(arm_connection.get(arm, False) for arm in FIXED_INIT_ARMS)
        and not not_ready_arms
    )
    failed_arms = [
        arm.upper()
        for arm in FIXED_INIT_ARMS
        if not bool(arm_connection.get(arm, False))
    ]

    if not status.get("selected_arms_ready") or not bool(camera_validation.get("camera_frames_ready")):
        _INITIALIZATION_STATE_READING = False
        _FIXED_INIT_ARM_CONNECTION = dict(arm_connection)
        _FIXED_INIT_SERVICES_ALLOWED = False
        try:
            manager.stop_background_services()
        except Exception as exc:
            print(f"[GUI_INIT] Failed to stop background services after initialization failure: {exc}", flush=True)
        try:
            manager.release_camera_streams()
        except Exception as exc:
            print(f"[GUI_INIT] camera release skipped after connectivity failure: {exc}", flush=True)
        detail = camera_validation.get("camera_validation_detail") or ""
        _LAST_CAMERA_VALIDATION = dict(camera_validation)
        arm_detail = (
            f"Arm connectivity incomplete ({', '.join(failed_arms)}). "
            if failed_arms
            else f"Arm readiness incomplete ({', '.join(arm.upper() for arm in not_ready_arms)}). "
            if not_ready_arms
            else ""
        )
        _LAST_CAMERA_VALIDATION["camera_validation_detail"] = (
            f"{arm_detail}{detail}".strip()
            if not status.get("selected_arms_ready")
            else detail
        )
        response = _status_with_validation()
        response.update(
            {
                "arm_connection": arm_connection,
                "arm_freshness": arm_freshness,
                "selected_arms_ready": bool(status.get("selected_arms_ready")),
                "camera_frames_ready": bool(camera_validation.get("camera_frames_ready")),
                "camera_validation_detail": _LAST_CAMERA_VALIDATION["camera_validation_detail"],
            }
        )
        return response

    # Start voice/image background services only after every required arm has
    # passed the fresh connectivity check. A missing arm must stay on Page 2
    # without launching the voice assistant.
    _FIXED_INIT_SERVICES_ALLOWED = True
    # A successful initialization no longer needs the failure override.  Live
    # status can resume using the normal connectivity monitor.
    _FIXED_INIT_ARM_CONNECTION = None
    _sync_background_services_if_initialized()

    if bool(camera_validation.get("camera_frames_ready")) and manager.has_emergency_hold():
        try:
            manager.release_emergency_hold()
        except Exception as exc:
            detail = f"Controller Hold could not be released after successful reconnection: {exc}"
            manager._set_state("error", detail, err=detail)
            raise RuntimeError(detail) from exc

    _reset_takeover_flags_safely(clear_emergency_state=True)
    # Do not let a previous failed initialization keep the frontend in its
    # failure branch after this initialization has passed.
    with manager.rt.lock:
        manager.rt.last_error = None
    _LAST_CAMERA_VALIDATION = camera_validation
    _INITIALIZATION_STATE_READING = False
    response = _status_with_validation()
    response.update(
        {
            "arm_connection": arm_connection,
            "arm_freshness": arm_freshness,
            "selected_arms_ready": True,
        }
    )
    return response


def _checkpoint_value_matches(expected: Any, actual: Any) -> bool:
    """Compare persisted scalar calibration values without accepting missing data."""
    if expected is None or actual is None:
        return False
    try:
        return abs(float(expected) - float(actual)) <= 1e-6
    except (TypeError, ValueError):
        return str(expected) == str(actual)


def _checkpoint_kinematic_offsets(value: Any) -> Dict[str, list[float]]:
    """Validate the session offsets before applying them to a new runtime."""
    if not isinstance(value, dict) or not value:
        raise ValueError("session kinematic offsets are missing")
    offsets = {}
    for arm_id, offset in value.items():
        values = [float(offset[index]) for index in range(3)]
        if not all(math.isfinite(item) for item in values):
            raise ValueError(f"kinematic offset for {arm_id} is not finite")
        offsets[str(arm_id).strip().lower()] = values
    return offsets


def _restore_calibration_checkpoint() -> Dict[str, Any]:
    """Build a new runtime and restore calibration only after live validation.

    This runs only in a newly spawned backend process.  It never restores a
    task or issues motion; controller Hold is released only after control and
    identity checks pass.
    """
    global _FIXED_INIT_SERVICES_ALLOWED, _LAST_CAMERA_VALIDATION

    checkpoint = load_checkpoint()
    if checkpoint is None:
        return {
            "recovery_restored": False,
            "recovery_target": "p3",
            "recovery_message": "No completed-calibration recovery checkpoint is available.",
            "recovery_failures": ["calibration checkpoint is missing or invalid"],
        }

    selected_arms = checkpoint.get("selected_init_arms") or list(FIXED_INIT_ARMS)
    try:
        session_kinematic_offsets = _checkpoint_kinematic_offsets(
            checkpoint.get("kinematic_offsets")
        )
    except (TypeError, ValueError, IndexError) as exc:
        return {
            "recovery_restored": False,
            "recovery_target": "p3",
            "recovery_message": "The completed session has no valid kinematic-offset snapshot.",
            "recovery_failures": [str(exc)],
        }
    _FIXED_INIT_SERVICES_ALLOWED = False
    _reset_gui_session_for_initialization()
    manager.set_initialization_arms(selected_arms)
    try:
        manager.initialize(arm_initializer=_initialize_gui_arms)
        for arm_id, offset in session_kinematic_offsets.items():
            _apply_kinematic_offset_to_runtime(arm_id, offset, persist=False)
        _request_fresh_arm_state_publication(selected_arms)
        _LAST_CAMERA_VALIDATION = _validate_camera_frames(timeout_sec=2.0)
        from robot.manipulator_core import supervisor
        from safety.takeover import (
            RCM_POSITION_DISPLACEMENT_THRESHOLD_M,
            camera_movement_threshold_m,
            clear_calibration_invalidation_warnings,
            read_psa_control_status,
            set_calibrated_camera_position,
            set_calibrated_rcm_positions,
            set_camera_angle_calibration_baseline,
        )

        psa2 = read_psa_control_status(supervisor, arm_index=1)
        psa4 = read_psa_control_status(supervisor, arm_index=3)
        camera_position = _read_current_camera_position()
        rcm_positions = {1: _read_current_rcm_position("psa2"), 3: _read_current_rcm_position("psa4")}
    except Exception as exc:
        return {
            "recovery_restored": False,
            "recovery_target": "p3",
            "recovery_message": "Recovery validation could not read the current hardware state.",
            "recovery_failures": [str(exc)],
        }

    optics = checkpoint.get("camera_optics") or {}
    expected_rcm = checkpoint.get("rcm_positions") or {}
    failures = []
    if not bool(_LAST_CAMERA_VALIDATION.get("camera_frames_ready")):
        failures.append(str(_LAST_CAMERA_VALIDATION.get("camera_validation_detail") or "stereo frames are unavailable"))
    if not all(bool((psa2 if arm == "psa2" else psa4).get("is_ready")) and bool((psa2 if arm == "psa2" else psa4).get("is_engaged")) for arm in ("psa2", "psa4")):
        failures.append("PSA2 and PSA4 must both be Ready and engaged")
    if bool(psa4.get("is_under_control")) or bool(psa4.get("is_cam_arm")):
        failures.append("PSA4 remains under surgeon/camera control")
    if not _checkpoint_value_matches(checkpoint.get("camera_serial"), os.environ.get(CAMERA_SERIAL_ENV) or psa2.get("serial_no")):
        failures.append("PSA2 camera identity changed or is unreadable")
    if not _checkpoint_value_matches(checkpoint.get("psa4_serial"), psa4.get("serial_no")):
        failures.append("PSA4 identity changed or is unreadable")
    if not _checkpoint_value_matches(checkpoint.get("psa4_tool_type"), psa4.get("tool_type")):
        failures.append("PSA4 instrument type changed or is unreadable")
    for field in ("camera_angle", "camera_zoom", "camera_disparity"):
        if not _checkpoint_value_matches(optics.get(field), psa2.get(field)):
            failures.append(f"PSA2 {field.replace('_', ' ')} changed or is unreadable")
    try:
        if math.dist(tuple(checkpoint["camera_position"]), camera_position) > camera_movement_threshold_m():
            failures.append("PSA2 camera Cartesian position changed since calibration")
        for arm_index in (1, 3):
            expected = expected_rcm.get(str(arm_index))
            if expected is None or math.dist(tuple(expected), rcm_positions[arm_index]) > RCM_POSITION_DISPLACEMENT_THRESHOLD_M:
                failures.append(f"PSA{arm_index + 1} RCM position changed since calibration")
    except (KeyError, TypeError, ValueError):
        failures.append("calibration pose baseline is missing or invalid")

    control_safe = not bool(psa4.get("is_under_control")) and not bool(psa4.get("is_cam_arm"))
    if control_safe:
        try:
            manager.recover_from_emergency(recovery_proxies=[getattr(manager.rt.player, "p4")])
        except Exception as exc:
            failures.append(f"controller Hold could not be released: {exc}")

    if failures:
        _clear_gui_task_state("Recovery validation requires recalibration.")
        _prepare_runtime_for_next_task(reset_player_state=False)
        manager._set_state("ready", "Recovery validation requires recalibration.")
        return {
            "recovery_restored": False,
            "recovery_target": "p3",
            "recovery_message": "Calibration was not restored; complete calibration again.",
            "recovery_failures": failures,
        }

    set_camera_angle_calibration_baseline(supervisor, arm_index=1)
    set_calibrated_camera_position(checkpoint["camera_position"])
    set_calibrated_rcm_positions({1: expected_rcm["1"], 3: expected_rcm["3"]})
    clear_calibration_invalidation_warnings()
    _FIXED_INIT_SERVICES_ALLOWED = True
    _sync_background_services_if_initialized()
    _clear_gui_task_state("Recovered backend; select a new task.")
    _prepare_runtime_for_next_task(reset_player_state=False)
    manager._set_state("ready", "Recovered calibrated session; ready for task selection.")
    print("[RECOVERY_CHECKPOINT] restored target=p4", flush=True)
    return {
        "recovery_restored": True,
        "recovery_target": "p4",
        "recovery_message": "Calibrated session restored; select a new task.",
        "recovery_failures": [],
    }


@app.post("/api/system/recovery/restore")
def system_recovery_restore():
    """Manual, fresh-backend recovery endpoint used by the Qt supervisor."""
    try:
        return _restore_calibration_checkpoint()
    except Exception as exc:
        print(f"[RECOVERY_CHECKPOINT] restore_failed error={exc}", flush=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/")
def root(request: Request):
    """Serve the Qt frontend HTML with a no-store cache header."""
    frontend_asset_stamp = _frontend_asset_stamp()
    print(
        f"[GUI_QT_FRONTEND_ROOT] build=gui-qt-{frontend_asset_stamp} query={request.url.query!r} frontend={INDEX_HTML}",
        flush=True,
    )
    return Response(
        content=_frontend_index_html(),
        media_type="text/html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Qt WebEngine probes /favicon.ico; return empty so it does not 404-spam logs."""
    return Response(status_code=204)


@app.get("/api/status")
def get_status():
    """All pages: runtime + camera + task_flags snapshot."""
    status = _status_with_validation()
    dbg = status.get("debug_task_lifecycle") or {}
    should_debug_log = bool(
        status.get("current_task")
        or status.get("runtime_task_active")
        or status.get("last_completed_task")
        or status.get("task_completed")
        or status.get("awaiting_task_confirmation")
        or status.get("final_confirmation_reached")
        or status.get("final_confirmation_waiting")
        or status.get("final_confirmation_visible")
    )
    if should_debug_log:
        signature = (
            status.get("state"),
            status.get("current_task"),
            status.get("runtime_task_active"),
            status.get("last_completed_task"),
            status.get("task_completed"),
            status.get("final_confirmation_reached"),
            status.get("final_confirmation_waiting"),
            status.get("final_confirmation_visible"),
            status.get("final_confirmation_resolution"),
            dbg.get("task_thread_alive"),
        )
        now = time.time()
        with _STATUS_DEBUG_LOG_LOCK:
            should_debug_log = (
                _STATUS_DEBUG_LAST_LOG.get("signature") != signature
                or now - float(_STATUS_DEBUG_LAST_LOG.get("logged_at") or 0.0) >= 1.0
            )
            if should_debug_log:
                _STATUS_DEBUG_LAST_LOG["signature"] = signature
                _STATUS_DEBUG_LAST_LOG["logged_at"] = now
    # if should_debug_log:
    #     print(
    #         "[GUI_STATUS_DEBUG] "
    #         f"state={status.get('state')} "
    #         f"message={status.get('message')} "
    #         f"current_task={status.get('current_task')} "
    #         f"runtime_task_active={status.get('runtime_task_active')} "
    #         f"last_completed_task={status.get('last_completed_task')} "
    #         f"task_completed={status.get('task_completed')} "
    #         f"task_completed_at={status.get('task_completed_at')} "
    #         f"final_confirmation_reached={status.get('final_confirmation_reached')} "
    #         f"final_confirmation_waiting={status.get('final_confirmation_waiting')} "
    #         f"final_confirmation_visible={status.get('final_confirmation_visible')} "
    #         f"final_confirmation_task_name={status.get('final_confirmation_task_name')} "
    #         f"final_confirmation_resolution={status.get('final_confirmation_resolution')} "
    #         f"awaiting_task_confirmation={status.get('awaiting_task_confirmation')} "
    #         f"task_confirmation_visible={status.get('task_confirmation_visible')} "
    #         f"task_confirmation_visible_until={status.get('task_confirmation_visible_until')} "
    #         f"task_thread_present={dbg.get('task_thread_present')} "
    #         f"task_thread_alive={dbg.get('task_thread_alive')} "
    #         f"selected_task={status.get('selected_task')} "
    #         f"task_selection_pending={status.get('task_selection_pending')}",
    #         flush=True,
    #     )
    return status


# BEGIN CONTINUOUS_CONNECTIVITY_MONITOR
@app.get("/api/system/connectivity")
def system_connectivity():
    """Return one read-only live connectivity snapshot."""
    return connectivity_monitor.snapshot()


def _connectivity_report_overlaps_emergency() -> tuple[bool, Optional[str]]:
    """Keep expected emergency controller transitions out of Page 2 handling."""
    from safety.motion_watchdog import takeover_stop_reason

    if str(getattr(manager.rt, "state", "") or "") == "emergency_stop":
        return True, "Emergency stop is active."
    try:
        from safety.takeover import get_takeover_flags_status

        flags = get_takeover_flags_status() or {}
    except Exception:
        return False, None
    reason = takeover_stop_reason(flags)
    return reason is not None, reason


@app.post("/api/system/connectivity/failure")
def system_connectivity_failure(report: ConnectivityFailureReport):
    """Page 2: halt motion, latch the failure snapshot, and route to the result page."""
    message = str(report.message or "Connectivity failure detected.").strip()
    failures = [dict(item) for item in report.failures]
    overlaps_emergency, emergency_reason = _connectivity_report_overlaps_emergency()
    if overlaps_emergency:
        if str(getattr(manager.rt, "state", "") or "") != "emergency_stop":
            try:
                manager.emergency_stop(
                    source=emergency_reason or "Emergency stop triggered by hardware takeover",
                )
            except Exception as exc:
                # The report coincides with an emergency handoff.  Do not let
                # bookkeeping failure route the GUI into normal Page 2 teardown.
                print(
                    f"[GUI_CONNECTIVITY_FAILURE] emergency latch request failed: {exc}",
                    flush=True,
                )
        status = _status_with_validation()
        status["connectivity_failure_suppressed"] = True
        status["connectivity_failure_suppression_reason"] = emergency_reason
        status["connectivity_halt_requested"] = False
        return status
    for failure in failures:
        failure_kind = str(failure.get("failure_kind") or "connectivity_warning")
        failure_id = str(failure.get("id") or failure_kind)
        log_warning(
            str(failure.get("detail") or message),
            source="connectivity_monitor",
            warning_code=(
                "VOICE_DEVICE_MISSING"
                if failure_kind == "voice_device_missing"
                else (failure_id if failure_kind != "psa_fault" else None)
            ),
            fault_code=failure_id if failure_kind == "psa_fault" else None,
            failure_kind=failure_kind,
            component=failure.get("component"),
            failure_id=failure_id,
            recovery_action=failure.get("recovery_action"),
        )
    hardware_failure = any(
        str(item.get("component") or "").strip().lower() in {"arm", "video", "runtime"}
        or str(item.get("failure_kind") or "").strip().lower() == "psa_fault"
        for item in failures
    )
    if hardware_failure:
        try:
            manager.stop_background_services()
        except Exception as exc:
            print(f"[GUI_CONNECTIVITY_FAILURE] background stop skipped: {exc}", flush=True)
        try:
            manager.release_camera_streams()
        except Exception as exc:
            print(f"[GUI_CONNECTIVITY_FAILURE] camera release skipped: {exc}", flush=True)
        try:
            manager._stop_robot_warning_monitoring()
        except Exception as exc:
            print(f"[GUI_CONNECTIVITY_FAILURE] warning monitor stop skipped: {exc}", flush=True)
    task_was_active = _runtime_task_is_active()
    with _CONNECTIVITY_FAILURE_LOCK:
        already_active = bool(_CONNECTIVITY_SAFETY_FAILURE.get("active"))
        _CONNECTIVITY_SAFETY_FAILURE.update(
            {
                "active": True,
                "message": message,
                "failures": failures,
                "reported_at": time.time(),
            }
        )
    if not already_active:
        manager.halt_for_connectivity_failure(message)
        _clear_gui_task_state("Connectivity failure halted the active task.")
    status = _status_with_validation()
    status["connectivity_halt_requested"] = bool(task_was_active and not already_active)
    return status


@app.post("/api/system/connectivity/degrade-recover")
def system_connectivity_degrade_recover():
    """Release a connection-failure Hold only for operator-approved voice degradation."""
    with _CONNECTIVITY_FAILURE_LOCK:
        failure_components = {
            str(item.get("component") or "").strip().lower()
            for item in (_CONNECTIVITY_SAFETY_FAILURE.get("failures") or [])
            if isinstance(item, dict)
        }
    blocked_components = failure_components.intersection({"arm", "video", "runtime"})
    if blocked_components:
        raise HTTPException(
            status_code=409,
            detail=(
                "GUI-only degradation is not allowed for robot or stereo connectivity failures. "
                "Restore connectivity and run system initialization."
            ),
        )
    arm_freshness = connectivity_monitor.arm_snapshot(FIXED_INIT_ARMS)
    unavailable_arms = [
        arm.upper()
        for arm in FIXED_INIT_ARMS
        if not bool((arm_freshness.get(arm) or {}).get("link_alive"))
    ]
    if unavailable_arms:
        raise HTTPException(
            status_code=409,
            detail=(
                "GUI-only degradation cannot release the controller Hold while robot arms are unavailable: "
                + ", ".join(unavailable_arms)
            ),
        )
    if manager.has_emergency_hold():
        try:
            manager.release_emergency_hold()
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Controller Hold could not be released for degraded recovery: {exc}",
            ) from exc
    with _CONNECTIVITY_FAILURE_LOCK:
        _CONNECTIVITY_SAFETY_FAILURE.update(
            {"active": False, "message": None, "failures": [], "reported_at": 0.0}
        )
    manager._set_state("ready", "GUI-only degraded recovery selected; controller Hold released.")
    return _status_with_validation()
# END CONTINUOUS_CONNECTIVITY_MONITOR


def _route_payload_from_status(status: Dict[str, Any]) -> Dict[str, Any]:
    """Page 7/shell: map runtime flags to a GUI page id (p2/p3/p4/p5/p7/p8/p9)."""
    task_flags = status.get("task_flags") or {}
    emergency_active = bool(status.get("takeover_emergency_stop") or (status.get("takeover_flags") or {}).get("emergency_stop"))
    connectivity_failure = status.get("connectivity_safety_failure") or {}
    psa_fault_failure = bool(
        connectivity_failure.get("active")
        and any(
            str(item.get("failure_kind") or "").strip().lower() == "psa_fault"
            for item in (connectivity_failure.get("failures") or [])
            if isinstance(item, dict)
        )
    )
    final_requested_at = max(
        float(status.get("final_confirmation_requested_at") or 0.0),
        float(task_flags.get("final_confirmation_requested_at") or 0.0),
    )
    final_resolved_at = max(
        float(status.get("final_confirmation_resolved_at") or 0.0),
        float(task_flags.get("final_confirmation_resolved_at") or 0.0),
    )
    final_confirmation_waiting = bool(
        status.get("final_confirmation_waiting")
        or status.get("awaiting_task_confirmation")
        or task_flags.get("final_confirmation_waiting")
    )
    final_confirmation_reached = bool(
        status.get("final_confirmation_reached")
        or task_flags.get("final_confirmation_reached")
    )
    task_completed = bool(
        status.get("task_completed")
        or task_flags.get("task_completed")
    )
    final_confirmation_unresolved = bool(
        final_confirmation_waiting
        or (
            final_confirmation_reached
            and final_requested_at > 0.0
            and (final_resolved_at <= 0.0 or final_requested_at >= final_resolved_at)
        )
    )
    final_confirmation_requested = final_confirmation_unresolved
    final_confirmation_resolved = bool(
        final_resolved_at > 0.0
        or status.get("final_confirmation_resolution")
        or task_flags.get("final_confirmation_resolution")
    )
    final_confirmation_resolution = str(
        status.get("final_confirmation_resolution")
        or task_flags.get("final_confirmation_resolution")
        or ""
    ).strip().lower()
    confirmed_task_completion = bool(
        task_completed
        and final_confirmation_resolution in {
            "confirmed",
            "manual_confirmed",
            "terminal_confirmed",
        }
    )
    runtime_task_active = bool(status.get("runtime_task_active"))
    final_confirmation_reset_completed = (
        bool(task_flags.get("arm_reset_completed"))
        and not task_flags.get("arm_reset_failed")
        and not status.get("arm_reset_in_progress")
    ) and str(
        task_flags.get("arm_reset_origin") or ""
    ).strip().lower().startswith("interaction.voice_service.")
    runtime_execution_active = bool(
        not task_completed
        and not final_confirmation_reached
        and not final_confirmation_resolved
        and runtime_task_active
        and status.get("current_task")
        and status.get("task_selection_pending") is False
        and not status.get("task_point_picker_active")
    )
    trajectory_preview_requested = bool(task_flags.get("trajectory_preview_requested"))
    trajectory_preview_active = bool(
        status.get("task_visualization_active")
        or task_flags.get("trajectory_preview_active")
    )
    trajectory_preview_resolved = bool(
        task_flags.get("trajectory_preview_completed")
        or task_flags.get("trajectory_preview_skipped")
    )
    trajectory_preview_rejected = bool(
        status.get("task_visualization_rejected")
        or task_flags.get("trajectory_preview_rejected")
    )

    declined_task_completion = bool(
        task_completed
        and final_confirmation_resolution in {
            "cancelled",
            "canceled",
            "timeout_cancel",
            "confirmation_error_cancelled",
        }
    )

    route = None
    reason = None
    if psa_fault_failure:
        route = "p2"
        reason = "psa_fault"
    elif emergency_active:
        route = "p9"
        reason = "emergency_stop"
    elif bool(connectivity_failure.get("active")):
        route = "p2"
        reason = "connectivity_failure"
    elif final_confirmation_reset_completed:
        route = "p4"
        reason = "final_confirmation_reset_completed"
    elif confirmed_task_completion:
        route = "p8"
        reason = "confirmed_task_completed"
    elif final_confirmation_requested:
        route = "p7"
        reason = "final_confirmation_requested"
    elif trajectory_preview_active and not trajectory_preview_rejected:
        route = "p7"
        reason = "trajectory_preview_confirmation_needed"
    elif task_completed and not declined_task_completion:
        route = "p8"
        reason = "task_completed"
    elif runtime_execution_active and trajectory_preview_resolved and not trajectory_preview_rejected:
        route = "p7"
        reason = "runtime_execution_active"

    return {
        "route": route,
        "reason": reason,
        "arm_reset_in_progress": bool(status.get("arm_reset_in_progress")),
        "emergency_active": emergency_active,
        "final_confirmation_requested": final_confirmation_requested,
        "final_confirmation_unresolved": final_confirmation_unresolved,
        "final_confirmation_resolved": final_confirmation_resolved,
        "runtime_execution_active": runtime_execution_active,
        "trajectory_preview_active": trajectory_preview_active,
        "trajectory_preview_requested": trajectory_preview_requested,
        "trajectory_preview_resolved": trajectory_preview_resolved,
        "trajectory_preview_rejected": trajectory_preview_rejected,
        "task_completed": task_completed,
        "state": status.get("state"),
        "message": status.get("message"),
        "current_task": status.get("current_task"),
        "runtime_task_active": status.get("runtime_task_active"),
        "task_selection_pending": status.get("task_selection_pending"),
        "task_point_picker_active": status.get("task_point_picker_active"),
        "task_point_prompt": status.get("task_point_prompt"),
        "last_completed_task": status.get("last_completed_task"),
        "last_completed_task_at": status.get("last_completed_task_at"),
        "final_confirmation_reached": status.get("final_confirmation_reached"),
        "final_confirmation_waiting": status.get("final_confirmation_waiting"),
        "final_confirmation_visible": status.get("final_confirmation_visible"),
        "final_confirmation_task_name": status.get("final_confirmation_task_name"),
        "final_confirmation_source": status.get("final_confirmation_source"),
        "final_confirmation_requested_at": status.get("final_confirmation_requested_at"),
        "final_confirmation_resolved_at": status.get("final_confirmation_resolved_at"),
        "final_confirmation_resolution": status.get("final_confirmation_resolution"),
        "awaiting_task_confirmation": status.get("awaiting_task_confirmation"),
        "task_confirmation_visible": status.get("task_confirmation_visible"),
        "task_completed_at": status.get("task_completed_at"),
        "task_flags": {
            "arm_reset_requested": task_flags.get("arm_reset_requested"),
            "arm_reset_completed": task_flags.get("arm_reset_completed"),
            "arm_reset_origin": task_flags.get("arm_reset_origin"),
            "trajectory_preview_requested": task_flags.get("trajectory_preview_requested"),
            "trajectory_preview_active": task_flags.get("trajectory_preview_active"),
            "trajectory_preview_completed": task_flags.get("trajectory_preview_completed"),
            "trajectory_preview_skipped": task_flags.get("trajectory_preview_skipped"),
            "trajectory_preview_rejected": task_flags.get("trajectory_preview_rejected"),
            "final_confirmation_reached": task_flags.get("final_confirmation_reached"),
            "final_confirmation_waiting": task_flags.get("final_confirmation_waiting"),
            "final_confirmation_task_name": task_flags.get("final_confirmation_task_name"),
            "final_confirmation_source": task_flags.get("final_confirmation_source"),
            "final_confirmation_requested_at": task_flags.get("final_confirmation_requested_at"),
            "final_confirmation_resolved_at": task_flags.get("final_confirmation_resolved_at"),
            "final_confirmation_resolution": task_flags.get("final_confirmation_resolution"),
            "task_completed": task_flags.get("task_completed"),
            "task_completed_at": task_flags.get("task_completed_at"),
        },
        "debug_task_lifecycle": status.get("debug_task_lifecycle") or {},
    }


def _log_navigation_route(payload: Dict[str, Any]) -> None:
    """Throttle-print /api/navigation/route decisions for page-transition debug."""
    route = payload.get("route")
    if not route:
        return
    dbg = payload.get("debug_task_lifecycle") or {}
    signature = (
        route,
        payload.get("reason"),
        payload.get("current_task"),
        payload.get("runtime_task_active"),
        payload.get("last_completed_task"),
        payload.get("final_confirmation_reached"),
        payload.get("final_confirmation_waiting"),
        payload.get("final_confirmation_resolution"),
        payload.get("runtime_execution_active"),
        payload.get("task_completed"),
    )
    now = time.time()
    with _NAV_ROUTE_LOG_LOCK:
        if _NAV_ROUTE_LAST_LOG.get("signature") == signature and now - float(_NAV_ROUTE_LAST_LOG.get("logged_at") or 0.0) < 1.0:
            return
        _NAV_ROUTE_LAST_LOG["signature"] = signature
        _NAV_ROUTE_LAST_LOG["logged_at"] = now
    # print(
    #     "[GUI_NAV_ROUTE] "
    #     f"route={route} "
    #     f"reason={payload.get('reason')} "
    #     f"current_task={payload.get('current_task')} "
    #     f"runtime_task_active={payload.get('runtime_task_active')} "
    #     f"task_selection_pending={payload.get('task_selection_pending')} "
    #     f"task_point_picker_active={payload.get('task_point_picker_active')} "
    #     f"last_completed_task={payload.get('last_completed_task')} "
    #     f"final_confirmation_requested={payload.get('final_confirmation_requested')} "
    #     f"final_confirmation_reached={payload.get('final_confirmation_reached')} "
    #     f"final_confirmation_waiting={payload.get('final_confirmation_waiting')} "
    #     f"final_confirmation_visible={payload.get('final_confirmation_visible')} "
    #     f"final_confirmation_task_name={payload.get('final_confirmation_task_name')} "
    #     f"final_confirmation_resolution={payload.get('final_confirmation_resolution')} "
    #     f"final_confirmation_unresolved={payload.get('final_confirmation_unresolved')} "
    #     f"final_confirmation_resolved={payload.get('final_confirmation_resolved')} "
    #     f"final_confirmation_requested_at={payload.get('final_confirmation_requested_at')} "
    #     f"final_confirmation_resolved_at={payload.get('final_confirmation_resolved_at')} "
    #     f"task_completed_at={payload.get('task_completed_at')} "
    #     f"runtime_execution_active={payload.get('runtime_execution_active')} "
    #     f"task_completed={payload.get('task_completed')} "
    #     f"task_thread_alive={dbg.get('task_thread_alive')}",
    #     flush=True,
    # )


@app.get("/api/navigation/route")
def get_navigation_route():
    """SimpleApp/Page 7 poll: which page the backend wants next."""
    from safety.arm_reset_guard import arm_reset_in_progress

    gui_confirmation = _gui_task_confirmation_status()
    gui_awaiting_confirmation = bool(gui_confirmation.get("awaiting"))
    if gui_awaiting_confirmation:
        with _TASK_SELECTION_LOCK:
            selected_task = _TASK_SELECTION.get("selected_task")
            task_selection_pending = bool(_TASK_SELECTION.get("task_selection_pending"))
        dbg = _task_lifecycle_debug_snapshot()
        payload = {
            "route": "p7",
            "reason": "final_confirmation_flag_direct",
            "arm_reset_in_progress": arm_reset_in_progress(),
            "emergency_active": False,
            "final_confirmation_requested": True,
            "final_confirmation_unresolved": True,
            "final_confirmation_resolved": False,
            "runtime_execution_active": False,
            "task_completed": False,
            "state": dbg.get("state"),
            "message": dbg.get("message"),
            "current_task": dbg.get("current_task") or selected_task,
            "runtime_task_active": bool(dbg.get("runtime_task_active_by_current_task") or dbg.get("runtime_task_active_by_thread")),
            "task_selection_pending": task_selection_pending,
            "task_point_picker_active": False,
            "task_point_prompt": None,
            "last_completed_task": dbg.get("last_completed_task"),
            "last_completed_task_at": dbg.get("last_completed_task_at"),
            "final_confirmation_reached": bool(gui_confirmation.get("reached")),
            "final_confirmation_waiting": True,
            "final_confirmation_visible": True,
            "final_confirmation_task_name": gui_confirmation.get("task_name"),
            "final_confirmation_source": gui_confirmation.get("source"),
            "final_confirmation_requested_at": gui_confirmation.get("requested_at") or 0.0,
            "final_confirmation_resolved_at": gui_confirmation.get("resolved_at") or 0.0,
            "final_confirmation_resolution": gui_confirmation.get("resolution"),
            "awaiting_task_confirmation": True,
            "task_confirmation_visible": True,
            "task_completed_at": 0.0,
            "task_flags": {
                "final_confirmation_reached": bool(gui_confirmation.get("reached")),
                "final_confirmation_waiting": True,
                "final_confirmation_task_name": gui_confirmation.get("task_name"),
                "final_confirmation_source": gui_confirmation.get("source"),
                "final_confirmation_requested_at": gui_confirmation.get("requested_at") or 0.0,
                "final_confirmation_resolved_at": gui_confirmation.get("resolved_at") or 0.0,
                "final_confirmation_resolution": gui_confirmation.get("resolution"),
                "task_completed": False,
                "task_completed_at": 0.0,
            },
            "debug_task_lifecycle": dbg,
        }
        _log_navigation_route(payload)
        return payload

    status = _status_with_validation()
    payload = _route_payload_from_status(status)
    _log_navigation_route(payload)
    return payload


@app.post("/api/debug/log")
def debug_log(req: DebugLogRequest):
    """Frontend debug sink; logging is currently disabled to keep stdout quiet."""
    # print(f"[GUI_QT_DEBUG] {req.label}: {req.payload}", flush=True)
    return {"ok": True}


@app.get("/api/build")
def get_build():
    """Cache-bust token so Qt reloads index.html after frontend edits."""
    frontend_mtime = INDEX_HTML.stat().st_mtime
    frontend_asset_stamp = _frontend_asset_stamp()
    return {
        "app": "GUI_QT",
        "build": f"gui-qt-{frontend_asset_stamp}",
        "frontend": str(INDEX_HTML),
        "frontend_mtime": frontend_mtime,
        "frontend_mtime_int": int(frontend_mtime),
        "frontend_asset_stamp": frontend_asset_stamp,
        "backend": str(Path(__file__).resolve()),
    }


@app.get("/api/system/options")
def system_options():
    """Page 1: fixed init arms plus configured camera device paths."""
    try:
        return {
            "status": _status_with_validation(),
            "video_devices": manager.list_video_devices(),
            "fixed_init_arms": list(FIXED_INIT_ARMS),
            "fixed_video_left_source": manager.get_video_left_source(),
            "fixed_video_right_source": manager.get_video_right_source(),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/camera-serial/wait")
def system_camera_serial_wait(req: Optional[CameraSerialWaitRequest] = None):
    """Page 1: poll PSA2 arm state / camera serial without quitting.

    Returns quickly with ``waiting=True`` when the serial is not yet readable so
    the UI can prompt the operator to re-initialize arm 2 and keep polling.
    """
    timeout_sec = float(getattr(req, "timeout_sec", 2.0) if req is not None else 2.0)
    timeout_sec = max(0.0, min(timeout_sec, 30.0))
    try:
        result = try_configure_camera_calibration(timeout_sec=timeout_sec, require_tool_state=True)
        result["message"] = (
            f"Camera serial {result['serial']} is available."
            if result.get("ok")
            else (
                result.get("detail")
                or "Arm 2 state / camera serial is not publishing yet. Re-initialize arm 2."
            )
        )
        return result
    except CameraNotCalibratedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/init")
def system_init():
    """Page 1: full self-check (arms + cameras)."""
    global _INITIALIZATION_STATE_READING
    try:
        return _run_exclusive_system_action(_run_fixed_self_initialization)
    except Exception as exc:
        _INITIALIZATION_STATE_READING = False
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/init/arm/{arm_id}")
def system_init_arm(arm_id: str):
    """Page 1: connect one arm (psa2 or psa4) without a full re-init."""
    try:
        return _run_exclusive_system_action(_run_single_arm_initialization, arm_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/camera/validate")
def system_validate_cameras():
    """Page 1: confirm both captures still produce frames."""
    try:
        global _LAST_CAMERA_VALIDATION
        def validate():
            global _LAST_CAMERA_VALIDATION
            _LAST_CAMERA_VALIDATION = _validate_camera_frames(timeout_sec=2.0)
            return _status_with_validation()

        return _run_exclusive_system_action(validate)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/system/camera/frame/{side}")
async def system_camera_frame(side: str):
    """Raw (unrectified) JPEG for one eye."""
    try:
        return Response(
            content=_gui_jpeg("raw", side),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/system/camera/rectified-frame/{side}")
async def system_camera_rectified_frame(side: str, overlay: str = "full"):
    """Page 3/4 stereo JPEG with optional TCP/tip overlay."""
    try:
        return Response(
            content=_gui_jpeg("rectified", side, overlay),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/system/camera/live-frame/{side}")
async def system_camera_live_frame(side: str):
    """Page 7/8 live JPEG (no calibration overlay)."""
    try:
        return Response(
            content=_gui_jpeg("live", side),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/system/camera/stream/{side}")
async def system_camera_stream(side: str):
    """MJPEG of the raw (unrectified) eye."""
    side = str(side or "").strip().lower()
    if side not in {"left", "right"}:
        raise HTTPException(status_code=400, detail="Camera side must be 'left' or 'right'.")
    return StreamingResponse(
        _camera_mjpeg_stream(side),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/system/camera/live-stream/{side}")
async def system_camera_live_stream(side: str, fps: float = CAMERA_STREAM_FPS):
    """Page 7/8 MJPEG live view."""
    side = str(side or "").strip().lower()
    if side not in {"left", "right"}:
        raise HTTPException(status_code=400, detail="Camera side must be 'left' or 'right'.")
    return StreamingResponse(
        _live_camera_mjpeg_stream(side, fps=fps),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/system/camera/rectified-stream/{side}")
async def system_camera_rectified_stream(side: str):
    """Page 3/4 MJPEG rectified stereo with tool overlay."""
    side = str(side or "").strip().lower()
    if side not in {"left", "right"}:
        raise HTTPException(status_code=400, detail="Camera side must be 'left' or 'right'.")
    return StreamingResponse(
        _camera_mjpeg_stream(side, rectified=True),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/system/tool-pose-overlay")
def system_tool_pose_overlay():
    """Projected TCP/tip pixels for Page 3 overlay debug."""
    try:
        return _current_tool_pose_overlay_payload()
    except Exception as exc:
        return {"available": False, "error": str(exc)}


@app.get("/api/calibration/status")
def calibration_status():
    """Page 3 poll: hook state plus center-pose availability."""
    return _calibration_status_payload()


@app.post("/api/calibration/acknowledge-error")
def calibration_acknowledge_error():
    """Page 3 dismiss-error: clear hook.error without leaving the page."""
    _WEB_CALIBRATION_HOOK.acknowledge_error()
    if str(getattr(manager.rt, "state", "") or "") == "error":
        manager._set_state("ready", "Calibration page ready.")
    return _calibration_status_payload()


@app.get("/api/calibration/screw-detection")
def calibration_screw_detection():
    """Page 3 poll: YOLO screw pixels on the current rectified pair."""
    try:
        return _detect_calibration_screw_points()
    except Exception as exc:
        print(f"[CALIBRATION_SCREW_DETECTION] failed error={exc}", flush=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/calibration/screw-detection/prepare")
def calibration_screw_detection_prepare():
    """Page 3: warm the screw-detector worker for the installed clip tool."""
    try:
        model_name, tool_type, tool_label = _calibration_screw_model_name()
        with _SCREW_DETECTOR_LOCK:
            _warm_screw_detector_worker(model_name)
        return {
            "ready": True,
            "model": model_name,
            "tool_type": tool_type,
            "tool_label": tool_label,
        }
    except Exception as exc:
        print(f"[CALIBRATION_SCREW_DETECTION] warmup failed error={exc}", flush=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/calibration/prepare")
def calibration_prepare():
    """Enter Page 3: rebind PSA4 overlay arm and clear stale calibration state."""
    try:
        return _prepare_calibration_page("page-enter")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/calibration/complete")
def calibration_complete():
    """Leave Page 3: store PSA2 cartesian/angle and PSA2/PSA4 RCM baselines."""
    try:
        _require_calibration_not_stopped()
        with _CALIBRATION_CENTER_POSE_LOCK:
            if _CALIBRATION_CENTER_POSE.get("restart_required"):
                raise RuntimeError("Calibration was interrupted; restart calibration before continuing.")
            if (_CALIBRATION_CENTER_POSE.get("available")
                    or not _CALIBRATION_CENTER_POSE.get("calibration_complete")):
                raise RuntimeError("Finish calibration and verify the return to origin before continuing.")
        from robot.manipulator_core import supervisor
        from safety.takeover import (
            clear_calibration_invalidation_warnings,
            set_calibrated_camera_position,
            set_calibrated_rcm_positions,
            set_camera_angle_calibration_baseline,
        )

        clear_calibration_invalidation_warnings(preserve_rcm_warning=True)
        camera_angle_status = set_camera_angle_calibration_baseline(supervisor, arm_index=1)
        # Same calibrated readers as the overlay so the later "camera moved" check matches.
        camera_position_status = set_calibrated_camera_position(_read_current_camera_position())
        rcm_status = set_calibrated_rcm_positions({
            1: _read_current_rcm_position("psa2"),
            3: _read_current_rcm_position("psa4"),
        })
        payload = _calibration_status_payload()
        ### this part saves the calibrated configs such as camera angle(up/down), 
        ### and RCM positions
        payload["camera_angle_calibration"] = camera_angle_status
        payload["camera_position_calibration"] = camera_position_status
        payload["rcm_position_calibration"] = rcm_status
        try:
            from safety.takeover import read_psa_control_status

            psa4_status = read_psa_control_status(supervisor, arm_index=3)
            checkpoint = {
                "completed_at": time.time(),
                "selected_init_arms": list(getattr(manager, "_selected_init_arms", FIXED_INIT_ARMS)),
                "camera_serial": os.environ.get(CAMERA_SERIAL_ENV) or camera_angle_status.get("serial_no"),
                "psa4_serial": psa4_status.get("serial_no"),
                "psa4_tool_type": psa4_status.get("tool_type"),
                "camera_optics": {
                    key: camera_angle_status.get(key)
                    for key in ("camera_angle", "camera_zoom", "camera_disparity")
                },
                "camera_position": camera_position_status.get("psa2_camera_position"),
                "rcm_positions": {
                    "1": rcm_status.get("psa2_rcm_position"),
                    "3": rcm_status.get("psa4_rcm_position"),
                },
                "kinematic_offsets": {
                    str(arm_id).strip().lower(): [float(offset[index]) for index in range(3)]
                    for arm_id, offset in getattr(manager.rt.player.player_opts, "kinematics_offset", {}).items()
                },
                "voice_enabled": bool(manager.get_dashboard_settings().get("voice_assistant_enabled")),
            }
            checkpoint_path = save_checkpoint(checkpoint)
            payload["recovery_checkpoint_saved"] = True
            print(f"[RECOVERY_CHECKPOINT] saved={checkpoint_path}", flush=True)
        except Exception as exc:
            # A checkpoint is a recovery convenience; a completed calibration remains valid.
            payload["recovery_checkpoint_saved"] = False
            print(f"[RECOVERY_CHECKPOINT] save_failed error={exc}", flush=True)
        payload["message"] = (
            "Calibration completed; camera angle, camera Cartesian position, "
            "and PSA2/PSA4 RCM positions recorded."
        )
        return payload
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/camera/recheck-parameters")
### this is called whenever the arm changes from unready to ready mode
def camera_recheck_parameters():
    """Compare live PSA2 zoom/disparity with the calibrated baselines without stopping the system."""
    try:
        from robot.manipulator_core import supervisor
        from safety.takeover import recheck_camera_optical_parameters

        status = recheck_camera_optical_parameters(supervisor, arm_index=1)
        if status.get("aligned"):
            status["message"] = "Camera zoom and disparity match the calibrated baselines."
        else:
            status["message"] = (
                "Camera zoom and disparity still do not match the calibrated baselines. "
                "Restore the fixed parameters and re-check."
            )
        return status
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/calibration/point/{side}")
def calibration_point(side: str, point: CalibrationPoint):
    """Page 3: accept a left/right prompt pixel (manual click or screw detection)."""
    try:
        side = str(side or "").strip().lower()
        if side not in {"left", "right"}:
            raise ValueError("Calibration point side must be 'left' or 'right'.")
        try:
            comparison = _compare_prompt_point_to_tool_overlay(side, point)
        except Exception as exc:
            # A manual point must remain usable when automatic screw detection
            # or the live pose overlay has no valid sample. The comparison is
            # diagnostic only and must not block accepting the user's point.
            print(f"[POINT_PROMPT_COMPARE] skipped side={side} error={exc}", flush=True)
            comparison = {
                "side": side,
                "source": "manual_point_without_overlay",
                "comparison_error": str(exc),
            }
        payload = _calibration_status_payload()
        payload["calibration_prompt_compare"] = comparison
        return payload
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/calibration/prompt-auto")
def calibration_prompt_auto(req: PromptAutoCalibrationRequest):
    """Page 3: solve kinematics_offset so overlay matches the screw prompt pixels."""
    if not _CALIBRATION_MOTION_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Another calibration action is already running.")
    try:
        return _run_prompt_auto_calibration(req)
    except ValueError as exc:
        import traceback

        print(f"[PROMPT_AUTO_CALIB] stage=failed error={exc}", flush=True)
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        import traceback

        print(f"[PROMPT_AUTO_CALIB] stage=failed error={exc}", flush=True)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _CALIBRATION_MOTION_LOCK.release()


@app.post("/api/calibration/move-center")
def calibration_move_center():
    """Page 3: move PSA4 to the camera-frame calibration center and save origin."""
    try:
        return _move_to_calibration_center_only()
    except CalibrationMotionWarning as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        import traceback

        print(f"[CENTER_MOVE_CALIB] stage=failed error={exc}", flush=True)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/calibration/move-back")
def calibration_move_back():
    """Page 3: return PSA4 to the pose saved before Move to center."""
    try:
        return _move_back_from_calibration_center()
    except CalibrationMotionWarning as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        import traceback

        print(f"[CENTER_MOVE_CALIB] stage=move_back_failed error={exc}", flush=True)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/tasks/start/{task_name}")
@_guard_task_transition
def task_start(task_name: str, req: Optional[TaskStartRequest] = None):
    """Page 5: start VisPlayer.init_run in a background thread.
        Task name: from the URL click mapping
        req: the optional json body, works similar as config, but with instances.    
    """
    mapped = _mapped_task_from_name(task_name)
    if mapped is None:
        raise HTTPException(status_code=400, detail="Task must be tissue/tissue_retraction or vessel/vessel_clipping.")
    client_run_id = str(req.client_run_id if req and req.client_run_id else f"{mapped}-{time.time():.6f}")
    selection_client_id = str(req.selection_client_id) if req and req.selection_client_id else None
    ### this checks if this selection was previously cancelled or abondoned. 
    ### this matters because we do not want an older page 5 HTTP request that 
    ### arrives after we already nagivated back to page 4 conflict with our new operation
    if selection_client_id is not None and selection_client_id in _ABANDONED_SELECTION_IDS:
        status = _status_with_validation()
        status["message"] = f"Task '{mapped}' start ignored because task selection was abandoned."
        status["task_launch_phase"] = "ignored_abandoned_selection"
        return status
    ### check the final task confirmatino is enabled;
    _ensure_gui_task_confirmation_enabled()
    ### this is to allow us to use the GUI to select the points for task
    _install_web_task_point_hook()
    ### this is to allow us to confirm with the GUI button
    _install_gui_task_confirmation_bridge()
    ### clear the last runtime before start a new task.
    if str(getattr(manager.rt, "state", "") or "") == "emergency_stop":
        _clear_runtime_task_after_stop()
    with manager.rt.lock:
        active_task = manager.rt.current_task
        task_thread = manager.rt.task_thread
        task_alive = task_thread is not None and task_thread.is_alive()
    if task_alive:
        active_mapped = _mapped_task_from_name(active_task)
        with _TASK_SELECTION_LOCK:
            selected_task = _TASK_SELECTION.get("selected_task")
            task_selection_pending = bool(_TASK_SELECTION.get("task_selection_pending"))
        if active_mapped == mapped and selected_task == mapped and task_selection_pending:
            status = _status_with_validation()
            status["message"] = f"Task '{mapped}' is already initializing/running. Continue on Page 5."
            return status
        # A different (or stale) task thread is still alive; drop it before this start.
        _abandon_active_task_for_selection(
            f"Previous task abandoned before starting '{mapped}'.",
            timeout_sec=0.25,
            task_name=active_task,
        )
        with _TASK_SELECTION_LOCK:
            _TASK_SELECTION.update(
                {
                    "selected_task": mapped,
                    "task_selection_pending": False,
                    "task_selection_started_at": None,
                    "task_selection_client_id": selection_client_id,
                    "task_abandoned_at": None,
                    "runtime_task_started_at": None,
                    "runtime_task_client_id": None,
                }
            )
    _prepare_runtime_for_next_task()
    with _TASK_SELECTION_LOCK:
        current_selected_task = _TASK_SELECTION.get("selected_task")
        current_selection_client_id = _TASK_SELECTION.get("task_selection_client_id")
        selection_is_waiting_for_this_task = (
            current_selected_task == mapped
            and _TASK_SELECTION.get("runtime_task_started_at") is None
            and (
                selection_client_id is None
                or str(current_selection_client_id or "") == selection_client_id
            )
        )
    if not selection_is_waiting_for_this_task:
        status = _status_with_validation()
        status["message"] = f"Task '{mapped}' start ignored because task selection changed."
        status["task_launch_phase"] = "ignored_stale_start"
        return status
    task_preflight = _check_psa4_available_for_ai_initialization(mapped)
    _TASK_POINT_HOOK.reset(_point_prompt_for_task(mapped, "initial"))
    _TASK_VISUALIZATION_HOOK.reset()
    runtime_task_started_at = time.time()
    with _TASK_SELECTION_LOCK:
        _TASK_SELECTION.update(
            {
                "selected_task": mapped,
                "task_selection_pending": True,
                "task_selection_started_at": runtime_task_started_at,
                "task_selection_client_id": selection_client_id,
                "task_abandoned_at": None,
                "runtime_task_started_at": runtime_task_started_at,
                "runtime_task_client_id": client_run_id,
            }
        )
    try:
        # _install_gui_task_confirmation_bridge()
        manager.start_task(mapped)
    except Exception as exc:
        with _TASK_SELECTION_LOCK:
            _TASK_SELECTION["task_selection_pending"] = False
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    status = _status_with_validation()
    status["task_preflight"] = task_preflight
    status["message"] = f"Task '{mapped}' runtime started. Complete embedded point selection on Page 5."
    return status


@app.post("/api/tasks/select/{task_name}")
@_guard_task_transition
def task_select(task_name: str, req: Optional[TaskSelectRequest] = None):
    """Page 4 confirm: preflight only; does not start the task thread."""
    mapped = _mapped_task_from_name(task_name)
    if mapped is None:
        raise HTTPException(status_code=400, detail="Task must be tissue/tissue_retraction or vessel/vessel_clipping.")
    task_preflight = _check_psa4_available_for_ai_initialization(mapped)
    player = getattr(manager.rt, "player", None)
    if player is not None:
        # A new selection always needs its own final confirmation before
        # directional tissue voice motion can be used again.
        player._tissue_directional_voice_control_active = False
    selection_client_id = str(req.selection_client_id) if req and req.selection_client_id else f"{mapped}-selection-{time.time():.6f}"
    _ABANDONED_SELECTION_IDS.discard(selection_client_id)
    _TASK_POINT_HOOK.reset(_point_prompt_for_task(mapped, "initial"))
    with _TASK_SELECTION_LOCK:
        _TASK_SELECTION.update(
            {
                "selected_task": mapped,
                "task_selection_pending": False,
                "task_selection_started_at": None,
                "task_selection_client_id": selection_client_id,
                "task_abandoned_at": None,
                "runtime_task_started_at": None,
                "runtime_task_client_id": None,
            }
        )
    status = _status_with_validation()
    status["task_preflight"] = task_preflight
    status["message"] = f"Task '{mapped}' selected. Runtime initialization will start from Page 5."
    status["task_launch_phase"] = "selected_only"
    return status


@app.post("/api/tasks/points")
def task_submit_points(selection: TaskPointSelection):
    """Page 5: hand clicked pixels to VisPlayer._select_goal_points; vessel depth check."""
    if not selection.points:
        raise HTTPException(status_code=400, detail="At least one point is required.")
    if not _TASK_POINT_SUBMISSION_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Target depth is still being checked. Wait, or cancel this task.")
    player = getattr(manager.rt, "player", None)
    version = None
    try:
        with _TASK_SELECTION_LOCK, _TASK_POINT_HOOK._lock:
            selected_task = _TASK_SELECTION.get("selected_task")
            run_id = _TASK_SELECTION.get("runtime_task_client_id")
            version = _TASK_POINT_HOOK._frame_version

        def validate_current():
            if (selected_task not in PSA4_TASK_TOOL_TYPES
                    or _TASK_SELECTION.get("selected_task") != selected_task
                    or _TASK_SELECTION.get("runtime_task_client_id") != run_id
                    or (selection.client_run_id is not None and selection.client_run_id != run_id)
                    or (selection.frame_version is not None and selection.frame_version != version)
                    or _TASK_POINT_HOOK._frame_version != version
                    or not _TASK_POINT_HOOK.active or _TASK_POINT_HOOK._points is not None
                    or (selection.expires_at is not None and (not math.isfinite(selection.expires_at) or time.time() >= selection.expires_at))
                    or player is not getattr(manager.rt, "player", None)
                    or (player is not None and player._task_cancel_event.is_set())
                    or str(manager.rt.state) == "emergency_stop"):
                raise HTTPException(status_code=409, detail="This point submission expired or its task/frame changed. Cancel and reselect the task if needed.")

        with _TASK_SELECTION_LOCK, _TASK_POINT_HOOK._lock:
            validate_current()
        task_preflight = _check_psa4_available_for_ai_initialization(selected_task)
        _check_task_points_in_stereo_overlap(selection)
        _check_goal_depth_for_task_initialization(selection)
        # A slow inference may outlive cancellation or a new capture. Do not
        # let its pixels enter the next run. Recheck hardware before accepting.
        task_preflight = _check_psa4_available_for_ai_initialization(selected_task)
        with _TASK_SELECTION_LOCK, _TASK_POINT_HOOK._lock:
            validate_current()
            status = _TASK_POINT_HOOK.submit(
                selection.points,
                selection.frame_width,
                selection.frame_height,
                selection.radius_px,
            )
            _TASK_SELECTION["task_selection_pending"] = False
        status["task_preflight"] = task_preflight
        status["task_point_prompt"] = _point_prompt_for_task(selected_task, "submitted")
        return status
    except HTTPException as exc:
        with _TASK_POINT_HOOK._lock:
            # Keep a rejected selection explicitly retryable on its frozen
            # frame. Cancel Task remains available to capture a fresh scene.
            if _TASK_POINT_HOOK.active and _TASK_POINT_HOOK._frame_version == version:
                _TASK_POINT_HOOK.message = f"Points not accepted: {exc.detail} Reselect points and retry, or Cancel Task for a new frame."
        raise
    finally:
        _TASK_POINT_SUBMISSION_LOCK.release()


@app.get("/api/tasks/point-picker/frame")
def task_point_picker_frame():
    """Page 5: JPEG of the frozen selection frame while SetPoints is waiting."""
    try:
        return Response(
            content=_TASK_POINT_HOOK.frame_jpeg(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/tasks/visualization/status")
def task_visualization_status():
    """Page 7: same as /api/status; kept for the trajectory-preview poller."""
    return _status_with_validation()


@app.get("/api/tasks/visualization/frame")
def task_visualization_frame():
    """Page 7: RGB/depth/seg preview JPEG from the visualization hook."""
    try:
        return Response(
            content=_TASK_VISUALIZATION_HOOK.frame_jpeg(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/tasks/visualization/live-frame/{side}")
async def task_visualization_live_frame(side: str):
    """Page 7: live stereo JPEG with planned waypoint overlay."""
    try:
        return Response(
            content=_gui_jpeg("trajectory", side, "tip"),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/tasks/visualization/aux-frame/{kind}")
def task_visualization_aux_frame(kind: str):
    """Execution page: depth, segmentation, or 3D scene/target-pose thumbnail."""
    try:
        return Response(
            content=_task_visualization_aux_frame_jpeg(kind),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/tasks/visualization/pointcloud")
def task_visualization_pointcloud(preview_id: str):
    """Read the captured scene without touching runtime, motion, or approval state."""
    with _TASK_VISUALIZATION_HOOK._lock:
        current_id = _TASK_VISUALIZATION_HOOK._trajectory_confirmation.context[0]
        if not preview_id or preview_id != current_id:
            raise HTTPException(status_code=409, detail="The trajectory preview has changed.")
        preview = _TASK_VISUALIZATION_HOOK._pointcloud_preview
    if preview is None:
        raise HTTPException(status_code=503, detail="No point cloud is available for this plan.")
    return Response(
        content=json.dumps(preview.scene(), allow_nan=False),
        media_type="application/json",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.post("/api/tasks/visualization/continue")
def task_visualization_continue(preview_id: str):
    """Page 7: accept the planned trajectory and continue into manipulation."""
    try:
        _TASK_VISUALIZATION_HOOK.continue_runtime(preview_id)
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/tasks/visualization/reject")
def task_visualization_reject(preview_id: str = ""):
    """Reject an active or reachability-failed preview and return to Page 5."""
    before = _status_with_validation()
    selected_task = _mapped_task_from_name(before.get("selected_task") or before.get("current_task"))
    if selected_task is None:
        raise HTTPException(status_code=409, detail="No selected task is available for point reselection.")

    visualization = _TASK_VISUALIZATION_HOOK.status()
    if preview_id and preview_id != visualization.get("task_visualization_preview_id"):
        raise HTTPException(status_code=409, detail="This trajectory preview has been replaced.")
    task_error = str(before.get("task_error") or before.get("last_error") or "")
    recoverable_initialization_failure = bool(
        before.get("task_failed")
        and task_error.startswith("Reachability check failed during task initialization.")
    )
    already_rejected = bool(
        visualization.get("task_visualization_rejected")
        or (before.get("task_flags") or {}).get("trajectory_preview_rejected")
    )
    if visualization.get("task_visualization_active"):
        try:
            _TASK_VISUALIZATION_HOOK.reject_runtime(preview_id)
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    elif not (recoverable_initialization_failure or already_rejected):
        raise HTTPException(
            status_code=409,
            detail="No active task visualization is waiting for rejection.",
        )

    if not _wait_for_task_thread_to_stop(timeout_sec=3.0):
        stack = _log_task_thread_stack("trajectory-preview-reject")
        raise HTTPException(
            status_code=409,
            detail=f"Task did not stop after rejecting the trajectory preview: {stack}",
        )

    selection_client_id = before.get("task_selection_client_id") or f"{selected_task}-selection-{time.time():.6f}"
    _prepare_runtime_for_next_task()
    manager._set_state("ready", "Task target rejected; ready for point reselection.")
    _TASK_POINT_HOOK.reset(_point_prompt_for_task(selected_task, "initial"))
    _TASK_VISUALIZATION_HOOK.reset()
    with _TASK_SELECTION_LOCK:
        _TASK_SELECTION.update(
            {
                "selected_task": selected_task,
                "task_selection_pending": False,
                "task_selection_started_at": None,
                "task_selection_client_id": selection_client_id,
                "task_abandoned_at": None,
                "runtime_task_started_at": None,
                "runtime_task_client_id": None,
            }
        )

    status = _status_with_validation()
    status["trajectory_preview_rejected"] = True
    status["prompt_reselection_ready"] = True
    status["message"] = "Trajectory preview rejected; reselect prompt points on Page 5."
    return status


@app.post("/api/system/wakeword/check")
def system_check_wakeword():
    """Page 1: one-shot 'Hey SurRoL' listen after arms/cameras pass."""
    try:
        return manager.check_wake_word_once()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


class FrontendActionLog(BaseModel):
    event: str
    detail: str = ""
    page: str = ""


@app.post("/api/log/action")
def log_frontend_action(payload: FrontendActionLog):
    """Persist a GUI click/page event into the action log."""
    log_action(
        payload.event or "frontend_action",
        payload.detail,
        page=payload.page or None,
        source="frontend",
    )
    return {"ok": True}


@app.post("/api/system/command/check")
def system_check_command():
    """Page 1/2: parse one voice command without moving the robot."""
    try:
        return manager.check_command_parse_once()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/dashboard/settings")
def dashboard_settings():
    """Read persisted voice/image/segmentation dashboard defaults."""
    try:
        return manager.get_dashboard_settings()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/dashboard/settings")
def dashboard_apply_settings(settings: DashboardSettingsRequest):
    """Write dashboard defaults and optionally restart background services."""
    try:
        manager.apply_dashboard_settings(
            trajectory_visualization_mode=settings.trajectory_visualization_mode,
            vlm_enable=settings.vlm_enable,
            keyboard_control=settings.keyboard_control,
            save_audio_data=settings.save_audio_data,
            segmentation_model=settings.segmentation_model,
            task_confirmation_enabled=True,
            task_confirmation_timeout_seconds=settings.task_confirmation_timeout_seconds,
            task_confirmation_on_timeout=settings.task_confirmation_on_timeout,
            voice_responses_enabled=settings.voice_responses_enabled,
            voice_assistant_enabled=settings.voice_assistant_enabled,
            restart_background_services=settings.restart_background_services,
        )
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/segmentation/backend")
def segmentation_backend(req: SegmentationBackendRequest):
    """Switch FastSAM vs SAM2S for the next task without restarting CSR."""
    try:
        valid = {"sam2s_remote", "sam2s_file", "sam2s", "fastsam"}
        backend = str(req.backend or "").strip().lower()
        if backend not in valid:
            raise ValueError("Backend must be one of: sam2s_remote, sam2s_file, sam2s, fastsam.")
        manager.set_segmentation_backend(backend)
        if req.save_default:
            manager.save_segmentation_backend_default()
        return _status_with_validation()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/segmentation/sam2s_remote_ping")
def segmentation_sam2s_remote_ping():
    """Check whether the remote SAM2S socket is reachable."""
    try:
        return manager.ping_sam2s_remote()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/voice-assistant")
def system_voice_assistant(req: ServiceEnabledRequest):
    """Enable/disable the voice-assistant process (persisted dashboard setting)."""
    try:
        manager.apply_voice_assistant_enabled(req.enabled)
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/voice-assistant/session")
def system_voice_assistant_session(req: ServiceEnabledRequest):
    """Page 2 degrade: turn the live voice session on or off without killing the process."""
    try:
        manager.apply_voice_assistant_session_enabled(req.enabled)
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/image-saving")
def system_image_saving(req: ServiceEnabledRequest):
    """Enable/disable continuous stereo image logging."""
    try:
        manager.apply_continuous_image_saving_enabled(req.enabled)
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/background/sync")
def system_background_sync():
    """Start or stop voice/image threads to match dashboard settings."""
    try:
        manager.sync_background_services()
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/stop")
def system_stop():
    """Stop background voice/image threads; keep CSR runtime alive."""
    try:
        manager.stop_background_services()
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/kill")
def system_kill():
    """Tear down VisPlayer/CSR and reset GUI session globals for a cold reconnect."""
    try:
        manager.kill_runtime()
        _reset_gui_session_for_initialization()
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/system/emergency-stop")
def system_emergency_stop():
    """API entry point for the main GUI emergency-stop control.

    Called by the frontend EmergencyBar. Delegates hardware hold, task
    cancellation, safety-latch activation, and runtime-state update to
    ``manager.emergency_stop``.
    """
    try:
        manager.emergency_stop()
        _clear_gui_task_state("Emergency stop triggered; task point picker reset.")
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _traced_emergency_stop_return(origin_page: Optional[str], identifier: str) -> None:
    with emergency_diag.worker_trace(identifier):
        _run_emergency_stop_return(origin_page)


def _run_emergency_stop_return(origin_page: Optional[str]) -> None:
    _EMERGENCY_RECOVERY_ACTIVE.set()
    try:
        result = _prepare_emergency_stop_return(origin_page=origin_page)
        emergency_diag.stage("publish_success")
        with _EMERGENCY_RETURN_STATE_LOCK:
            _EMERGENCY_RETURN_STATE.update(
                result,
                active=False,
                emergency_return_prepared=True,
                emergency_return_in_progress=False,
                error=None,
            )
    except Exception as exc:
        emergency_diag.stage("recovery_failed", error=str(exc))
        print(
            f"[EMERGENCY_CLEAR] stage=request_failed origin_page={origin_page!r} error={exc}",
            flush=True,
        )
        with _EMERGENCY_RETURN_STATE_LOCK:
            _EMERGENCY_RETURN_STATE.update(
                active=False,
                emergency_return_prepared=False,
                emergency_return_in_progress=False,
                error=str(exc),
            )
    finally:
        _EMERGENCY_RECOVERY_ACTIVE.clear()


@app.post("/api/system/emergency-stop/clear")
def system_emergency_stop_clear(request: Request, payload: Optional[EmergencyStopClearRequest] = None):
    """Dispatch recovery from the HTTP worker pool; keep lock waits off the event loop."""
    origin_page = payload.origin_page if payload is not None else None
    identifier = getattr(request.state, "emergency_request_id", None) or emergency_diag.request_id()
    emergency_diag.event(identifier, "endpoint_entered", origin_page=origin_page)
    emergency_diag.event(identifier, "recovery_state_lock_wait")
    with _EMERGENCY_RETURN_STATE_LOCK:
        emergency_diag.event(identifier, "recovery_state_lock_acquired")
        if _EMERGENCY_RETURN_STATE.get("active"):
            emergency_diag.event(identifier, "existing_recovery",
                                 active_request_id=_EMERGENCY_RETURN_STATE.get("recovery_request_id"))
            return dict(_EMERGENCY_RETURN_STATE)
        previous_request_id = _EMERGENCY_RETURN_STATE.get("recovery_request_id")
        prepared = bool(_EMERGENCY_RETURN_STATE.get("emergency_return_prepared"))
    # Snapshot takes other locks. Never hold the recovery-state lock while
    # waiting for it, so clear-status and concurrent requests remain responsive.
    already_recovered = False
    if prepared:
        try:
            status = _emergency_return_status_snapshot()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        already_recovered = status.get("state") != "emergency_stop" and not status.get("takeover_emergency_stop")
    with _EMERGENCY_RETURN_STATE_LOCK:
        # Another request may have started (or completed) recovery while the
        # snapshot was taken. Reuse its result rather than starting a second worker.
        if (_EMERGENCY_RETURN_STATE.get("active")
                or _EMERGENCY_RETURN_STATE.get("recovery_request_id") != previous_request_id):
            return dict(_EMERGENCY_RETURN_STATE)
        if already_recovered and _EMERGENCY_RETURN_STATE.get("emergency_return_prepared"):
            emergency_diag.event(identifier, "already_recovered",
                                 active_request_id=_EMERGENCY_RETURN_STATE.get("recovery_request_id"))
            return dict(_EMERGENCY_RETURN_STATE)
        _EMERGENCY_RETURN_STATE.update(
            active=True,
            recovery_request_id=identifier,
            emergency_return_prepared=False,
            emergency_return_in_progress=True,
            error=None,
        )
    worker = threading.Thread(
        target=_traced_emergency_stop_return,
        args=(origin_page, identifier),
        name="gui-emergency-clear",
        daemon=True,
    )
    emergency_diag.event(identifier, "worker_start_requested")
    try:
        worker.start()
    except Exception as exc:
        emergency_diag.event(identifier, "worker_start_failed", error=str(exc))
        raise
    emergency_diag.event(identifier, "worker_started", worker_id=worker.ident)
    return {
        "recovery_request_id": identifier,
        "emergency_return_prepared": False,
        "emergency_return_in_progress": True,
        "message": "Emergency cleanup is in progress.",
    }


@app.get("/api/system/emergency-stop/clear-status")
def system_emergency_stop_clear_status():
    with _EMERGENCY_RETURN_STATE_LOCK:
        return dict(_EMERGENCY_RETURN_STATE)


@app.post("/api/system/robot-warning/acknowledge")
def system_robot_warning_acknowledge():
    """Dismiss a workspace/limit warning so the GUI can continue."""
    manager.clear_robot_warning()
    return _status_with_validation()


@app.post("/api/system/voice-warning/acknowledge")
def system_voice_warning_acknowledge():
    """Dismiss the latest voice-control warning so reloads do not replay it."""
    player = getattr(manager.rt, "player", None)
    if player is not None:
        player._voice_gui_warning = None
        player._voice_gui_warning_at = 0.0
        player._voice_gui_warning_seq = 0
    return _status_with_validation()


@app.post("/api/system/camera/release")
def system_release_cameras():
    """Close stereo captures so a cold reconnect can reopen them."""
    try:
        manager.release_camera_streams()
        global _LAST_CAMERA_VALIDATION
        _LAST_CAMERA_VALIDATION = {
            "checked": False,
            "camera_frames_ready": False,
            "camera_validation_detail": "Camera streams were released; run camera validation again.",
        }
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/tasks/confirm")
def task_confirm():
    """Page 7: GUI confirm of the final clip/grasp (same gate as voice 'confirm')."""
    try:
        before_status = _status_with_validation()
        if not bool(before_status.get("final_confirmation_waiting")):
            raise RuntimeError("Task confirmation is only available while final confirmation is waiting.")
        print(
            "[GUI_QT_MANUAL_CONFIRM] "
            f"received current_task={before_status.get('current_task')!r} "
            f"runtime_task_active={before_status.get('runtime_task_active')} "
            f"awaiting_task_confirmation={before_status.get('awaiting_task_confirmation')} "
            f"final_confirmation_reached={before_status.get('final_confirmation_reached')} "
            f"final_confirmation_waiting={before_status.get('final_confirmation_waiting')} "
            f"task_completed={before_status.get('task_completed')}",
            flush=True,
        )
        manager.confirm_task()
        _set_gui_task_confirmation(False, resolution="manual_confirmed")
        status = _status_with_validation()
        print(
            "[GUI_QT_MANUAL_CONFIRM] "
            f"event_set current_task={status.get('current_task')!r} "
            f"runtime_task_active={status.get('runtime_task_active')} "
            f"awaiting_task_confirmation={status.get('awaiting_task_confirmation')} "
            f"final_confirmation_resolution={status.get('final_confirmation_resolution')!r} "
            f"task_completed={status.get('task_completed')}",
            flush=True,
        )
        return status
    except Exception as exc:
        print(f"[GUI_QT_MANUAL_CONFIRM] failed error={exc}", flush=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tasks/final-confirmation/reset-arm")
@_guard_task_transition
def task_final_confirmation_reset_arm():
    """Page 7: voice-path 'reset arm' while final confirmation is waiting."""
    if not _FINAL_CONFIRMATION_RESET_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Arm reset is already running.")
    try:
        status = _status_with_validation()
        if not bool(status.get("final_confirmation_waiting")):
            raise RuntimeError("Arm reset is only available while final confirmation is waiting.")
        reset_flags = status.get("task_flags") or {}
        if bool(reset_flags.get("arm_reset_requested")):
            raise RuntimeError(
                "Arm reset has already been used for this task trial. Start a new task trial before resetting again."
            )

        player = getattr(manager.rt, "player", None)
        if player is None:
            raise RuntimeError("Runtime is not initialized.")
        voice_player = getattr(player, "voice_player", None)
        get_proxy = getattr(voice_player, "get_proxy_by_id", None)
        if not callable(get_proxy) or get_proxy("psa4") is None:
            raise RuntimeError("PSA4 is unavailable for reset.")

        from interaction.voice_service import handle_voice_command

        command_status, command_message = handle_voice_command(
            player,
            manager._viz,
            "reset arm",
            reset_origin="gui",
        )
        if command_status == "return_to_wake_word":
            raise RuntimeError(command_message)
        if not _wait_for_task_thread_to_stop(5.0):
            raise RuntimeError("Task cancellation did not finish; arm reset was not handed off.")
        status = _status_with_validation()
        reset_flags = status.get("task_flags") or {}
        if reset_flags.get("arm_reset_failed"):
            raise RuntimeError(reset_flags.get("arm_reset_error") or command_message or "Arm reset failed.")
        if not reset_flags.get("arm_reset_completed"):
            raise RuntimeError(command_message or f"Arm reset did not complete ({command_status}).")
        return status
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[GUI_QT_FINAL_CONFIRMATION_RESET] failed error={exc}", flush=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        _FINAL_CONFIRMATION_RESET_LOCK.release()


@app.post("/api/tasks/cancel")
def task_cancel():
    """Stop the current task thread and return to task selection."""
    try:
        return _abandon_active_task_for_selection("Task cancelled; ready for task selection.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tasks/abandon")
def task_abandon(req: Optional[TaskAbandonRequest] = None):
    """Page 5 back/cancel: drop a pending selection without treating it as a completed task."""
    try:
        return _abandon_active_task_for_selection(
            task_name=req.task if req else None,
            selection_client_id=req.selection_client_id if req else None,
            runtime_task_started_at=req.runtime_task_started_at if req else None,
            runtime_task_client_id=req.runtime_task_client_id if req else None,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tasks/completed-return")
def task_completed_return():
    """Page 8 Next task: wait for cleanup, then return to Page 4."""
    try:
        return _prepare_completed_task_return()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tasks/completed/reset-arm")
@_guard_task_transition
def task_completed_reset_arm():
    """Page 8: replay recorded trajectory backward after a confirmed task."""
    if not _FINAL_CONFIRMATION_RESET_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Arm reset is already running.")
    try:
        status = _status_with_validation()
        resolution = str(status.get("final_confirmation_resolution") or "").strip().lower()
        if not bool(status.get("task_completed")) or resolution not in {
            "confirmed",
            "manual_confirmed",
            "terminal_confirmed",
        }:
            raise RuntimeError("Page 8 arm reset requires a confirmed completed task.")
        if not _wait_for_task_thread_to_stop(5.0):
            raise RuntimeError("Task cleanup is still running; arm reset was not started.")

        player = getattr(manager.rt, "player", None)
        if player is None:
            raise RuntimeError("Runtime is not initialized.")
        from interaction.voice_service import handle_voice_command

        command_status, command_message = handle_voice_command(
            player, manager._viz, "reset arm", reset_origin="gui",
        )
        if command_status == "return_to_wake_word":
            raise RuntimeError(command_message)
        status = _status_with_validation()
        reset_flags = status.get("task_flags") or {}
        if reset_flags.get("arm_reset_failed") or not reset_flags.get("arm_reset_completed"):
            raise RuntimeError(reset_flags.get("arm_reset_error") or command_message or "Arm reset did not complete.")
        status["completed_task_arm_reset"] = True
        status["message"] = "Arm reset complete."
        return status
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[GUI_QT_COMPLETED_TASK_RESET] failed error={exc}", flush=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        _FINAL_CONFIRMATION_RESET_LOCK.release()


@app.post("/api/tasks/reset-arm")
@_guard_task_transition
def task_reset_arm():
    """Generic reset: replay trajectory, then clear flags for the next task."""
    if not _FINAL_CONFIRMATION_RESET_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Arm reset is already running.")
    try:
        if _runtime_task_is_active():
            raise RuntimeError("Arm reset is unavailable while the task is still active.")
        manager.reset_arm()
        _prepare_runtime_for_next_task()
        return _status_with_validation()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        _FINAL_CONFIRMATION_RESET_LOCK.release()

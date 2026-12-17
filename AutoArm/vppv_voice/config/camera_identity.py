import os
import time
from typing import Optional

from config import camera_sources


CAMERA_SERIAL_ENV = "SURGICALCOPILOT_CAMERA_SERIAL_NO"
CAMERA_CALIBRATION_DIR_ENV = "SURGICALCOPILOT_CAMERA_CALIBRATION_DIR"
PSA2_INDEX = 1
DEFAULT_CAMERA_ZOOM = "1-0"
DEFAULT_TIMEOUT_SEC = float(os.environ.get("GUI_QT_CAMERA_SERIAL_TIMEOUT_SEC", "10"))
# Same PSA set as supervisor.psa_states[:4]. ArmProxy is a CSR singleton keyed
# by (Node, arm_name); this Node uses the same QoS file as main.py, so later
# init_all_arms reuses these proxies instead of binding a throwaway node.
INIT_ARM_IDS = ("psa1", "psa2", "psa3", "psa4")
PSA2_CAMERA_SERIAL_UNAVAILABLE_PREFIX = "[PSA2_CAMERA_SERIAL_UNAVAILABLE]"
PSA2_CAMERA_SERIAL_UNAVAILABLE_MESSAGE = (
    f"{PSA2_CAMERA_SERIAL_UNAVAILABLE_PREFIX} Unable to read arm 2 (PSA2) state / camera serial yet. "
    "Re-initialize arm 2 (clutch and reactivate) so real-time arm state publishes again. "
    "The system will keep reading and continue automatically once the state is available."
)


class CameraNotCalibratedError(FileNotFoundError):
    pass


class CameraSerialUnavailableError(RuntimeError):
    """PSA2 did not publish a usable camera serial before calibration load."""

    failure_id = "psa2_camera_serial"
    failure_prefix = PSA2_CAMERA_SERIAL_UNAVAILABLE_PREFIX


def _camera_calibration_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "camera_intrinsics"))


def _valid_serial(value) -> Optional[str]:
    if value is None:
        return None
    serial = str(value).strip()
    if not serial or serial == "0":
        return None
    return serial


def _timer_is_active(supervisor) -> bool:
    return bool(getattr(supervisor, "_timer_running", False))


def _refresh_system_state(supervisor) -> None:
    # SupervisorProxy starts a 20 Hz reader that already take()s DDS samples.
    # A second take() from this thread can steal the first PSA2 publication.
    if _timer_is_active(supervisor):
        return
    refresh = getattr(supervisor, "read_system_state", None)
    if callable(refresh):
        refresh()


def _read_psa2_serial(supervisor) -> Optional[str]:
    states = list(getattr(supervisor, "psa_states", None) or [])
    state = states[PSA2_INDEX] if len(states) > PSA2_INDEX else None
    if state is None:
        return None
    return _valid_serial(getattr(state, "serialNo", None)) or _valid_serial(
        getattr(state, "cameraSerialNo", None)
    )


def _make_init_arm_proxies(node) -> dict:
    """Attach ArmProxy for every PSA so calibrated CP can be take()n during serial poll."""
    try:
        from csrk.arm_proxy import ArmProxy
    except Exception:
        return {}
    proxies = {}
    for arm_id in INIT_ARM_IDS:
        try:
            proxies[arm_id] = ArmProxy(node, arm_id)
        except Exception:
            continue
    return proxies


def _poll_measured_cp_calibrated(proxies) -> None:
    """Best-effort DDS take of measured_cp_calibrated(); never blocks serial discovery."""
    for proxy in proxies.values():
        reader = getattr(proxy, "measured_cp_calibrated", None)
        if not callable(reader):
            continue
        try:
            reader()
        except Exception:
            pass


def _request_psa2_state_sync(proxy) -> None:
    """Best-effort request for a fresh PSA2 supervisor-state publication."""
    if proxy is None:
        return
    try:
        import PyCSR

        event = getattr(getattr(PyCSR, "ENUM_BT_EVENT_REQ", PyCSR), "E_evSyncArmState", None)
        if event is None:
            return
        sender = getattr(proxy, "send_command", None)
        if not callable(sender):
            return
        sender(event)
    except Exception:
        pass


def _preferred_camera_param_names(profile: Optional[str] = None) -> tuple:
    """Exact intrinsic filenames only — never match camera_params* wildcards."""
    names = []
    if profile:
        names.append(f"camera_params_{profile}.py")
    names.append("camera_params.py")
    names.append("camera_params_n4.py")
    return tuple(names)


def _has_intrinsic_files(camera_dir: str, profile: Optional[str] = None) -> bool:
    """True only when an exact preferred camera_params file exists in camera_dir."""
    if not os.path.isdir(camera_dir):
        return False
    return any(
        os.path.isfile(os.path.join(camera_dir, name))
        for name in _preferred_camera_param_names(profile)
    )


def _configured_calibration_dir() -> Optional[str]:
    configured = os.environ.get(
        CAMERA_CALIBRATION_DIR_ENV, camera_sources.CAMERA_CALIBRATION_DIR
    )
    if not configured:
        return None
    configured = os.path.expanduser(configured)
    if not os.path.isabs(configured):
        configured = os.path.join(os.path.dirname(__file__), "..", configured)
    camera_dir = os.path.abspath(configured)
    # Use both artifacts from the same session; never fall back to another camera.
    for filename in ("camera_params.py", "endoscope_calibration.yaml"):
        if not os.path.isfile(os.path.join(camera_dir, filename)):
            raise CameraNotCalibratedError(
                f"Configured calibration directory {camera_dir} is missing {filename}"
            )
    return camera_dir


def resolve_camera_calibration_dir(
    serial: str,
    zoom: str = DEFAULT_CAMERA_ZOOM,
    calibration_root: Optional[str] = None,
    profile: Optional[str] = None,
) -> str:
    """Return the configured session, or resolve this serial's intrinsic folder.

    An explicit calibration_root requests serial-based lookup under that root.

    Accepted layouts (exact filenames only):
    - ``<serial>/<zoom>/camera_params_<profile>.py`` or ``camera_params.py``
    - ``<serial>/camera_params_<profile>.py`` or ``camera_params.py``
    """
    if calibration_root is None:
        configured = _configured_calibration_dir()
        if configured is not None:
            return configured
    root = calibration_root or _camera_calibration_root()
    serial_dir = os.path.join(root, str(serial).strip())
    print(f"serial_dir: {serial_dir}")
    if not os.path.isdir(serial_dir):
        raise CameraNotCalibratedError(f"Camera {serial} has not been calibrated")
    for camera_dir in (os.path.join(serial_dir, zoom), serial_dir):
        if _has_intrinsic_files(camera_dir, profile=profile):
            return camera_dir
    raise CameraNotCalibratedError(f"Camera {serial} has not been calibrated")


def _require_calibration(serial: str, calibration_root: Optional[str] = None) -> str:
    return resolve_camera_calibration_dir(serial, calibration_root=calibration_root)


def _stop_temporary_supervisor(supervisor) -> None:
    stop = getattr(supervisor, "stop_timer", None)
    if not callable(stop):
        return
    try:
        stop()
    except Exception:
        pass


def configure_camera_calibration(
    timeout_sec: Optional[float] = None,
    calibration_root: Optional[str] = None,
    require_tool_state: bool = False,
) -> str:
    """Read PSA2's camera serial before runtime options load intrinsics.

    While waiting, also take() ``measured_cp_calibrated()`` on each PSA ArmProxy
    so calibrated Cartesian topics are draining on the shared CSR Node. When the
    serial stays unavailable, raise ``CameraSerialUnavailableError`` so the GUI
    can ask the operator to clutch/reactivate PSA2 and retry.
    """
    if timeout_sec is None:
        timeout_sec = DEFAULT_TIMEOUT_SEC

    existing = _valid_serial(os.environ.get(CAMERA_SERIAL_ENV))
    if existing is not None and not require_tool_state:
        camera_dir = _require_calibration(existing, calibration_root)
        print(
            f"[GUI_CAMERA_IDENTITY] PSA2 camera serial={existing}; "
            f"calibration={camera_dir}",
            flush=True,
        )
        return existing

    from csrk.node import Node
    from csrk.supervisor_proxy import SupervisorProxy

    qos_path = os.path.join(os.path.dirname(__file__), "NDDS_QOS_PROFILES.CSROS.xml")
    node = Node(qos_path)
    supervisor = SupervisorProxy(node)
    arm_proxies = _make_init_arm_proxies(node)
    psa2_proxy = arm_proxies.get("psa2")
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    next_sync_at = time.monotonic()
    last_error = None
    waiting_for_tool = False
    try:
        while True:
            try:
                now = time.monotonic()
                if now >= next_sync_at:
                    _request_psa2_state_sync(psa2_proxy)
                    next_sync_at = now + 1.0
                _refresh_system_state(supervisor)
                _poll_measured_cp_calibrated(arm_proxies)
                serial = _read_psa2_serial(supervisor)
            except Exception as exc:
                last_error = exc
                serial = None
            if serial is not None:
                camera_dir = _require_calibration(serial, calibration_root)
                states = list(getattr(supervisor, "psa_states", []) or [])
                tool = states[3] if len(states) > 3 else None
                waiting_for_tool = require_tool_state and not (
                    tool is not None
                    and bool(getattr(tool, "hasReceivedState", True))
                    and bool(getattr(tool, "isEngaged", False))
                    and int(getattr(tool, "toolType", 0) or 0) > 0
                )
                if not waiting_for_tool:
                    os.environ[CAMERA_SERIAL_ENV] = serial
                    print(
                        f"[GUI_CAMERA_IDENTITY] PSA2 camera serial={serial}; "
                        f"calibration={camera_dir}",
                        flush=True,
                    )
                    return serial
            if time.monotonic() >= deadline:
                detail = f" Last read error: {last_error}" if last_error else ""
                raise CameraSerialUnavailableError(
                    (
                        "PSA4 tool state is not readable or the instrument is not engaged. "
                        "Clutch and reactivate arm 4, then release it. "
                        "The system will keep waiting and continue automatically."
                        if waiting_for_tool else PSA2_CAMERA_SERIAL_UNAVAILABLE_MESSAGE
                    ) + detail
                )
            time.sleep(0.05)
    finally:
        _stop_temporary_supervisor(supervisor)


def try_configure_camera_calibration(
    timeout_sec: Optional[float] = None,
    calibration_root: Optional[str] = None,
    require_tool_state: bool = False,
) -> dict:
    """One wait slice for PSA2 serial discovery without aborting the GUI.

    Returns ``{"ok": True, "serial": ...}`` when readable, otherwise
    ``{"ok": False, "waiting": True, ...}`` so the UI can ask the operator to
    re-initialize arm 2 while continuing to poll.
    """
    try:
        serial = configure_camera_calibration(
            timeout_sec=timeout_sec,
            calibration_root=calibration_root,
            require_tool_state=require_tool_state,
        )
        return {
            "ok": True,
            "waiting": False,
            "serial": serial,
            "id": CameraSerialUnavailableError.failure_id,
            "detail": None,
        }
    except CameraNotCalibratedError as exc:
        raise
    except CameraSerialUnavailableError as exc:
        return {
            "ok": False,
            "waiting": True,
            "serial": None,
            "id": getattr(exc, "failure_id", None) or "psa2_camera_serial",
            "detail": str(exc),
        }

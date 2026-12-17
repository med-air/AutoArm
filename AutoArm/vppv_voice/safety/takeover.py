import os
import threading
import math
import time
from safety.csrk_logger import log_behavior
from safety.input_timing import recorder as input_timing_recorder


# Global flags for takeover signals (thread-safe)
_takeover_lock = threading.Lock()
_psa_callback_condition = threading.Condition(_takeover_lock)
_emergency_stop_flag = False
_swappable_arm3_flag = False
_arm4_under_control_flag = False
_ai_control_active_flag = False
_takeover_monitoring_active_flag = False
_emergency_stop_reason = None
_emergency_log_event = {}
# Survives recover_from_emergency so an interrupted reset cannot continue after Hold is released.
_reset_motion_abort = threading.Event()
_psa_ready_state = {}
_psa_camera_angle_baseline = {}
_psa_camera_angle_current = {}
_camera_angle_warning = None
_psa_camera_zoom_baseline = {}
_psa_camera_zoom_current = {}
_camera_zoom_warning = None
_psa_camera_disparity_baseline = {}
_psa_camera_disparity_current = {}
_camera_disparity_warning = None
_calibrated_rcm_positions = {}
_current_rcm_positions = {}
_rcm_ready_recovery_pending = set()
_rcm_position_warning = None
RCM_POSITION_DISPLACEMENT_THRESHOLD_M = 0.010
_calibrated_camera_position = None
_current_camera_position = None
_camera_position_warning = None
_goal_depth_warning = None
# Latest callback payloads are the recovery authority.  Recovery must not
# compete with motion/status code by taking another supervisor DDS sample.
_psa_control_callback_state = {}
_psa_control_callback_sequence = {}
CAMERA_MOVEMENT_THRESHOLD_M = 0.020
GOAL_DEPTH_MAX_M = 0.008
_EMERGENCY_STOP_AUDIO_PATH = os.path.normpath(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "interactable_voice",
            "Action_Terminated.mp3",
        )
    )
)


def _read_psa_ready(state) -> bool:
    value = getattr(state, "isReady", False)
    if callable(value):
        value = value()
    return bool(value)


def _read_camera_angle(state):
    """Read the CSR camera-angle field without treating an unavailable value as zero."""
    return getattr(state, "cameraAngle", None)


def _read_camera_zoom(state):
    """Read the CSR camera-zoom field without treating an unavailable value as zero."""
    value = getattr(state, "zoominRatio", None)
    if value is None:
        value = getattr(state, "zoomInRatio", None)
    return value


# CSR getVisualDisparityLevel() is (wire nibble) - 4, so unset/default is -4.
from config.runtime_options import player_opts
from task_status_flags import get_task_flags_snapshot
if player_opts.visual_disparity_level is not None:
    DEFAULT_VISUAL_DISPARITY_LEVEL = player_opts.visual_disparity_level

def _read_camera_disparity(state):
    """Read the CSR camera-disparity field; unavailable values default to 0."""
    value = getattr(state, "visualDiparityLevel", None)
    if value is None:
        value = getattr(state, "visualDisparityLevel", None)
    if value is None:
        return DEFAULT_VISUAL_DISPARITY_LEVEL
    return value



def _camera_angles_match(expected, actual) -> bool:
    try:
        return abs(float(expected) - float(actual)) <= 1e-6
    except (TypeError, ValueError):
        return expected == actual


def _record_camera_angle(arm_index: int, camera_angle) -> bool:
    """Store the fresh-session camera baseline and report a later angle change."""
    global _camera_angle_warning
    if camera_angle is None:
        return False
    _psa_camera_angle_current[arm_index] = camera_angle
    baseline = _psa_camera_angle_baseline.get(arm_index)
    if baseline is None:
        return False
    if _camera_angles_match(baseline, camera_angle):
        return False
    _camera_angle_warning = (
        f"PSA{arm_index + 1} camera angle changed from {baseline} to {camera_angle}. "
        "Camera calibration is no longer valid."
    )
    return True


def _record_camera_disparity(arm_index: int, camera_disparity) -> bool:
    """Store the fresh-session camera disparity baseline and report a later disparity change."""
    global _camera_disparity_warning
    if camera_disparity is None:
        return False
    _psa_camera_disparity_current[arm_index] = camera_disparity
    baseline = _psa_camera_disparity_baseline.get(arm_index)
    if baseline is None:
        return False
    if _camera_disparity_match(baseline, camera_disparity):
        return False
    _camera_disparity_warning = (
        f"PSA{arm_index + 1} camera disparity changed from {baseline} to {camera_disparity}. "
        "Zoom and disparity baselines are fixed."
    )
    return True


def _record_camera_zoom(arm_index: int, camera_zoom) -> bool:
    """Store the fresh-session camera zoom baseline and report a later zoom change."""
    global _camera_zoom_warning
    if camera_zoom is None:
        return False
    _psa_camera_zoom_current[arm_index] = camera_zoom
    baseline = _psa_camera_zoom_baseline.get(arm_index)
    if baseline is None:
        return False
    if _camera_zoom_match(baseline, camera_zoom):
        return False
    _camera_zoom_warning = (
        f"PSA{arm_index + 1} camera zoom changed from {baseline} to {camera_zoom}. "
        "Zoom and disparity baselines are fixed."
    )
    return True


def _camera_disparity_match(expected, actual) -> bool:
    try:
        return abs(float(expected) - float(actual)) <= 1e-6
    except (TypeError, ValueError):
        return expected == actual


def _camera_zoom_match(expected, actual) -> bool:
    try:
        return abs(float(expected) - float(actual)) <= 1e-6
    except (TypeError, ValueError):
        return expected == actual


def set_camera_angle_calibration_baseline(supervisor, arm_index: int = 1):
    """Replace PSA2 camera angle/zoom/disparity baselines after calibration."""
    global _camera_angle_warning, _camera_zoom_warning, _camera_disparity_warning
    arm_index = int(arm_index)
    status = read_psa_control_status(supervisor, arm_index=arm_index)
    camera_angle = status.get("camera_angle")
    camera_zoom = status.get("camera_zoom")
    camera_disparity = status.get("camera_disparity")
    if camera_angle is None:
        raise RuntimeError(
            f"PSA{arm_index + 1} cameraAngle is unavailable; cannot complete camera calibration."
        )
    with _takeover_lock:
        _psa_camera_angle_baseline[arm_index] = camera_angle
        _psa_camera_angle_current[arm_index] = camera_angle
        _camera_angle_warning = None
        if camera_zoom is not None:
            _psa_camera_zoom_baseline[arm_index] = camera_zoom
            _psa_camera_zoom_current[arm_index] = camera_zoom
            _camera_zoom_warning = None
        if camera_disparity is not None:
            _psa_camera_disparity_baseline[arm_index] = camera_disparity
            _psa_camera_disparity_current[arm_index] = camera_disparity
            _camera_disparity_warning = None
    status["camera_angle_baseline"] = camera_angle
    status["camera_angle_changed"] = False
    status["camera_zoom_baseline"] = _psa_camera_zoom_baseline.get(arm_index)
    status["camera_zoom_changed"] = False
    status["camera_disparity_baseline"] = _psa_camera_disparity_baseline.get(arm_index)
    status["camera_disparity_changed"] = False
    return status


def _optical_parameter_aligned(baseline, current, match_fn) -> bool:
    if baseline is None:
        return True
    if current is None:
        return False
    return bool(match_fn(baseline, current))


def _combined_camera_optical_warning():
    parts = [
        warning
        for warning in (_camera_zoom_warning, _camera_disparity_warning)
        if warning
    ]
    return " ".join(parts) if parts else None


def recheck_camera_optical_parameters(supervisor, arm_index: int = 1):
    """Re-read PSA2 zoom/disparity and clear the warning only when both match baseline."""
    global _camera_zoom_warning, _camera_disparity_warning
    arm_index = int(arm_index)
    status = read_psa_control_status(supervisor, arm_index=arm_index)
    zoom_aligned = _optical_parameter_aligned(
        status.get("camera_zoom_baseline"),
        status.get("camera_zoom"),
        _camera_zoom_match,
    )
    disparity_aligned = _optical_parameter_aligned(
        status.get("camera_disparity_baseline"),
        status.get("camera_disparity"),
        _camera_disparity_match,
    )
    aligned = zoom_aligned and disparity_aligned
    with _takeover_lock:
        if zoom_aligned:
            _camera_zoom_warning = None
        if disparity_aligned:
            _camera_disparity_warning = None
        warning = _combined_camera_optical_warning()
    status["zoom_aligned"] = zoom_aligned
    status["disparity_aligned"] = disparity_aligned
    status["aligned"] = aligned
    status["warning"] = warning
    print(
        "[CAMERA_OPTICAL_RECHECK] "
        f"arm=PSA{arm_index + 1} aligned={aligned} "
        f"zoom_aligned={zoom_aligned} disparity_aligned={disparity_aligned} "
        f"zoom={status.get('camera_zoom')} zoom_baseline={status.get('camera_zoom_baseline')} "
        f"disparity={status.get('camera_disparity')} "
        f"disparity_baseline={status.get('camera_disparity_baseline')}",
        flush=True,
    )
    return status


def _runtime_distance_m(attr_name, fallback):
    try:
        from config.runtime_options import player_opts

        value = float(getattr(player_opts, attr_name, fallback))
    except (TypeError, ValueError):
        return float(fallback)
    except Exception:
        return float(fallback)
    if not math.isfinite(value) or value <= 0:
        return float(fallback)
    return value


def camera_movement_threshold_m():
    """PSA2 Cartesian displacement allowed since calibration, in meters."""
    return _runtime_distance_m("camera_movement_threshold_m", CAMERA_MOVEMENT_THRESHOLD_M)


def goal_depth_max_m():
    """Selected goal stereo depth must stay strictly below this, in meters."""
    return _runtime_distance_m("goal_depth_max_m", GOAL_DEPTH_MAX_M)


def _normalize_rcm_position(position):
    try:
        values = tuple(float(position[index]) for index in range(3))
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("RCM position must contain three numeric coordinates.") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError("RCM position contains non-finite coordinates.")
    return values


def set_calibrated_rcm_positions(positions):
    """Store the named PSA2/PSA4 RCM positions produced by a completed calibration."""
    global _rcm_position_warning
    normalized = {
        int(arm_index): _normalize_rcm_position(position)
        for arm_index, position in dict(positions).items()
    }
    missing = {1, 3}.difference(normalized)
    if missing:
        missing_labels = ", ".join(f"PSA{arm_index + 1}" for arm_index in sorted(missing))
        raise ValueError(f"Calibration RCM position is unavailable for {missing_labels}.")
    with _takeover_lock:
        _calibrated_rcm_positions.clear()
        _calibrated_rcm_positions.update(normalized)
        _current_rcm_positions.clear()
        _current_rcm_positions.update(normalized)
        _rcm_ready_recovery_pending.clear()
        _rcm_position_warning = None
    return {
        "psa2_rcm_position": normalized[1],
        "psa4_rcm_position": normalized[3],
        "threshold_m": RCM_POSITION_DISPLACEMENT_THRESHOLD_M,
    }


def check_calibrated_rcm_position_after_ready(arm_index: int, position) -> bool:
    """Compare a fresh RCM position only after that arm recovers to Ready."""
    global _rcm_position_warning
    arm_index = int(arm_index)
    current = _normalize_rcm_position(position)
    with _takeover_lock:
        _current_rcm_positions[arm_index] = current
        if arm_index not in _rcm_ready_recovery_pending:
            return False
        _rcm_ready_recovery_pending.discard(arm_index)
        baseline = _calibrated_rcm_positions.get(arm_index)
        if baseline is None:
            return False
        displacement_m = math.dist(baseline, current)
        exceeds_threshold = displacement_m > RCM_POSITION_DISPLACEMENT_THRESHOLD_M
        print(
            "[RCM_POSITION_CHECK] "
            f"arm=PSA{arm_index + 1} event=ready_recovery "
            f"baseline_m={baseline} current_m={current} "
            f"displacement_mm={displacement_m * 1000.0:.2f} "
            f"threshold_mm={RCM_POSITION_DISPLACEMENT_THRESHOLD_M * 1000.0:.2f} "
            f"exceeds_threshold={exceeds_threshold}",
            flush=True,
        )
        if displacement_m <= RCM_POSITION_DISPLACEMENT_THRESHOLD_M:
            return False
        _rcm_position_warning = (
            f"PSA{arm_index + 1} RCM position changed by {displacement_m * 1000.0:.1f} mm "
            f"since calibration (limit {RCM_POSITION_DISPLACEMENT_THRESHOLD_M * 1000.0:.0f} mm). "
            "Camera calibration is no longer valid."
        )
        return True


def _normalize_cartesian_position(position, label="Camera position"):
    try:
        values = tuple(float(position[index]) for index in range(3))
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"{label} must contain three numeric coordinates.") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{label} contains non-finite coordinates.")
    return values


def set_calibrated_camera_position(position):
    """Store the PSA2 Cartesian camera pose produced by a completed calibration."""
    global _calibrated_camera_position, _current_camera_position, _camera_position_warning
    global _goal_depth_warning
    normalized = _normalize_cartesian_position(position, label="Camera position")
    with _takeover_lock:
        _calibrated_camera_position = normalized
        _current_camera_position = normalized
        _camera_position_warning = None
        _goal_depth_warning = None
    threshold_m = camera_movement_threshold_m()
    return {
        "psa2_camera_position": normalized,
        "threshold_m": threshold_m,
    }


def get_calibrated_camera_position():
    with _takeover_lock:
        return _calibrated_camera_position


def check_calibrated_camera_position(position) -> bool:
    """Compare the live PSA2 Cartesian pose with the calibration snapshot."""
    global _current_camera_position, _camera_position_warning
    current = _normalize_cartesian_position(position, label="Camera position")
    threshold_m = camera_movement_threshold_m()
    with _takeover_lock:
        _current_camera_position = current
        baseline = _calibrated_camera_position
        if baseline is None:
            raise ValueError(
                "PSA2 camera Cartesian position was not recorded during calibration."
            )
        displacement_m = math.dist(baseline, current)
        exceeds_threshold = displacement_m > threshold_m
        print(
            "[CAMERA_POSITION_CHECK] "
            "arm=PSA2 event=task_initialization "
            f"baseline_m={baseline} current_m={current} "
            f"displacement_mm={displacement_m * 1000.0:.2f} "
            f"threshold_mm={threshold_m * 1000.0:.2f} "
            f"exceeds_threshold={exceeds_threshold}",
            flush=True,
        )
        if not exceeds_threshold:
            _camera_position_warning = None
            return False
        _camera_position_warning = (
            "[PSA2_CAMERA_POSITION_CHANGED] PSA2 Cartesian position has moved relative to calibration by "
            f"{displacement_m * 1000.0:.1f} mm (limit {threshold_m * 1000.0:.0f} mm). "
            "Camera calibration is no longer valid. Please recalibrate before initializing the AI task."
        )
        return True


def check_goal_depth(depth_m) -> bool:
    """Return True when the selected goal depth is missing or not smaller than the limit."""
    global _goal_depth_warning
    max_m = goal_depth_max_m()
    try:
        depth = float(depth_m)
    except (TypeError, ValueError):
        depth = float("nan")
    valid = math.isfinite(depth) and depth > 0
    exceeds_threshold = (not valid) or (depth >= max_m)
    print(
        "[GOAL_DEPTH_CHECK] "
        f"depth_mm={(depth * 1000.0) if valid else float('nan'):.2f} "
        f"max_mm={max_m * 1000.0:.2f} valid={valid} exceeds_threshold={exceeds_threshold}",
        flush=True,
    )
    with _takeover_lock:
        if not exceeds_threshold:
            _goal_depth_warning = None
            return False
        if not valid:
            _goal_depth_warning = (
                "[GOAL_DEPTH_EXCEEDED] The target is too far from the camera."
                f"Target distance needs to be within {max_m * 1000.0:.0f} mm. It is recommended to recalibrate the camera"
            )
        else:
            _goal_depth_warning = (
                "[GOAL_DEPTH_EXCEEDED] Target distance is "
                f"{depth * 1000.0:.1f} mm, needs to be within {max_m * 1000.0:.0f} mm."
                "Please recalibrate or select a closer target"
            )
        return True


def clear_calibration_invalidation_warnings(*, preserve_rcm_warning=False):
    """Drop latched recalibration warnings without clearing pose baselines."""
    global _camera_position_warning, _goal_depth_warning, _rcm_position_warning
    with _takeover_lock:
        _camera_position_warning = None
        _goal_depth_warning = None
        if not preserve_rcm_warning:
            _rcm_position_warning = None


def rcm_position_check_pending_arm_indexes():
    """Return arms that recovered to Ready and still require an RCM comparison."""
    with _takeover_lock:
        return tuple(sorted(_rcm_ready_recovery_pending))


def _observe_psa_ready_state_locked(arm_index: int, is_ready: bool):
    """Record readiness while holding ``_takeover_lock`` and return its transition."""
    arm_index = int(arm_index)
    current_ready = bool(is_ready)
    previous_ready = _psa_ready_state.get(arm_index)
    _psa_ready_state[arm_index] = current_ready
    recovered_to_ready = (
        arm_index in (1, 3)
        and previous_ready is False
        and current_ready
        and arm_index in _calibrated_rcm_positions
    )
    if recovered_to_ready:
        _rcm_ready_recovery_pending.add(arm_index)
    return previous_ready, recovered_to_ready


def observe_psa_ready_state(arm_index: int, is_ready: bool) -> bool:
    """Record a readiness observation and report whether it recovered to Ready."""
    with _takeover_lock:
        _previous_ready, recovered_to_ready = _observe_psa_ready_state_locked(
            arm_index, is_ready
        )
        return recovered_to_ready


def set_ai_control_active(
    active: bool,
    source: str = "runtime",
    *,
    monitor_takeover: bool = True,
) -> None:
    """Record AI motion, optionally enabling takeover emergencies for that motion."""
    global _ai_control_active_flag, _takeover_monitoring_active_flag
    global _emergency_stop_flag, _emergency_stop_reason
    active = bool(active)
    with _takeover_lock:
        changed = _ai_control_active_flag != active
        _ai_control_active_flag = active
        _takeover_monitoring_active_flag = bool(active and monitor_takeover)
        if _takeover_monitoring_active_flag:
            for arm_id in (1, 3):
                if _psa_ready_state.get(arm_id) is False:
                    _emergency_stop_flag = True
                    _emergency_stop_reason = (
                        f"Emergency stop: PSA{arm_id + 1} is not Ready when AI execution starts."
                    )
                    break
    if changed:
        print(f"[TAKEOVER] AI control active={active} source={source}")
    if active and _emergency_stop_reason:
        print(f"[TAKEOVER] {_emergency_stop_reason}", flush=True)


def set_takeover_monitoring_active(
    active: bool,
    source: str = "runtime",
) -> None:
    """Enable takeover monitoring during a task phase that has no AI motion yet."""
    global _takeover_monitoring_active_flag, _emergency_stop_flag, _emergency_stop_reason
    active = bool(active)
    with _takeover_lock:
        changed = _takeover_monitoring_active_flag != active
        _takeover_monitoring_active_flag = active
        if active:
            for arm_id in (1, 3):
                if _psa_ready_state.get(arm_id) is False:
                    _emergency_stop_flag = True
                    _emergency_stop_reason = (
                        f"Emergency stop: PSA{arm_id + 1} is not Ready when task monitoring starts."
                    )
                    break
    if changed:
        print(f"[TAKEOVER] Monitoring active={active} source={source}", flush=True)
    if active and _emergency_stop_reason:
        print(f"[TAKEOVER] {_emergency_stop_reason}", flush=True)


def read_psa_control_status(supervisor, arm_index: int = 3):
    """Refresh and return the current, non-latched control state for one PSA."""
    arm_index = int(arm_index)
    refresh = getattr(supervisor, "read_system_state", None)
    if not callable(refresh):
        raise RuntimeError("Supervisor does not provide read_system_state().")
    refresh()

    psa_states = getattr(supervisor, "psa_states", None)
    if psa_states is None or not 0 <= arm_index < len(psa_states):
        raise RuntimeError(f"Supervisor state for PSA{arm_index + 1} is unavailable.")
    state = psa_states[arm_index]
    is_ready = _read_psa_ready(state)
    is_under_control = bool(getattr(state, "isUnderControl", False))
    is_cam_arm = bool(getattr(state, "isCamArm", False))
    is_swappable = bool(getattr(state, "isSwappable", False))
    is_engaged = bool(getattr(state, "isEngaged", False))
    tool_type = getattr(state, "toolType", None)
    serial_no = getattr(state, "serialNo", None)
    camera_angle = _read_camera_angle(state)
    camera_zoom = _read_camera_zoom(state)
    camera_disparity = _read_camera_disparity(state)
    observe_psa_ready_state(arm_index, is_ready)
    with _takeover_lock:
        # camera_angle_changed = _record_camera_angle(armId, camera_angle)
        camera_angle_changed = (_record_camera_angle(arm_index, camera_angle)
                                if is_ready
                                else False
                            )
        camera_zoom_changed = _record_camera_zoom(arm_index, camera_zoom)
        camera_disparity_changed = _record_camera_disparity(arm_index, camera_disparity)
    # print(
    #     f"[PSA_CONTROL_STATUS] arm=PSA{arm_index + 1} "
    #     f"isReady={is_ready} isSwappable={is_swappable} "
    #     f"isUnderControl={is_under_control} isEngaged={is_engaged} "
    #     f"toolType={tool_type} serialNo={serial_no} cameraAngle={camera_angle} "
    #     f"cameraZoom={camera_zoom} cameraDisparity={camera_disparity}",
    #     flush=True,
    # )
    return {
        "arm_index": arm_index,
        "arm_id": f"psa{arm_index + 1}",
        "is_under_control": is_under_control,
        "is_cam_arm": is_cam_arm,
        "is_swappable": is_swappable,
        "is_ready": is_ready,
        "is_engaged": is_engaged,
        "tool_type": tool_type,
        "serial_no": serial_no,
        "camera_angle": camera_angle,
        "camera_angle_baseline": _psa_camera_angle_baseline.get(arm_index),
        "camera_angle_changed": camera_angle_changed,
        "camera_zoom": camera_zoom,
        "camera_zoom_baseline": _psa_camera_zoom_baseline.get(arm_index),
        "camera_zoom_changed": camera_zoom_changed,
        "camera_disparity": camera_disparity,
        "camera_disparity_baseline": _psa_camera_disparity_baseline.get(arm_index),
        "camera_disparity_changed": camera_disparity_changed,
    }


def psa_control_callback_sequence(arm_index: int = 3) -> int:
    """Return the sequence of the latest supervisor callback for one PSA."""
    with _takeover_lock:
        return int(_psa_control_callback_sequence.get(int(arm_index), 0))


def psa_control_callback_status(arm_index: int = 3):
    """Return the latest normalized callback state without reading DDS."""
    with _takeover_lock:
        status = _psa_control_callback_state.get(int(arm_index))
        return dict(status) if status is not None else None


def wait_for_fresh_psa_control_callback(
    arm_index: int,
    after_sequence: int,
    timeout_sec: float,
):
    """Wait for a newer callback without consuming supervisor state samples."""
    arm_index = int(arm_index)
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    with _psa_callback_condition:
        while int(_psa_control_callback_sequence.get(arm_index, 0)) <= int(after_sequence):
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            _psa_callback_condition.wait(timeout=remaining)
        status = _psa_control_callback_state.get(arm_index)
        return dict(status) if status is not None else None


def psa_state_updated_callback(armId, psa_state):
    """Monitor PSA state changes and set takeover flags."""
    global _emergency_stop_flag, _emergency_stop_reason
    global _swappable_arm3_flag, _arm4_under_control_flag
    global _emergency_log_event
    observed_at, observed_mono = time.time(), time.monotonic()
    detected = None
    confirmation_waiting = bool(
        get_task_flags_snapshot().get("final_confirmation_waiting")
    )
    current_ready = _read_psa_ready(psa_state)
    camera_angle = _read_camera_angle(psa_state)
    camera_zoom = _read_camera_zoom(psa_state)
    camera_disparity = _read_camera_disparity(psa_state)
    # print(
    #     f"[DEBUG] Callback triggered: PSA{armId+1} - "
    #     f"isCamArm={psa_state.isCamArm}, isUnderControl={psa_state.isUnderControl}, isSwappable={psa_state.isSwappable}"
    # )
    with _takeover_lock:
        callback_sequence = int(_psa_control_callback_sequence.get(armId, 0)) + 1
        was_stopped = _emergency_stop_flag or _swappable_arm3_flag or _arm4_under_control_flag
        _psa_control_callback_sequence[armId] = callback_sequence
        timing_previous_state = _psa_control_callback_state.get(armId)
        _psa_control_callback_state[armId] = {
            "arm_index": armId,
            "sequence": callback_sequence,
            "is_under_control": bool(getattr(psa_state, "isUnderControl", False)),
            "is_cam_arm": bool(getattr(psa_state, "isCamArm", False)),
            "is_swappable": bool(getattr(psa_state, "isSwappable", False)),
            "is_ready": bool(current_ready),
            "is_engaged": bool(getattr(psa_state, "isEngaged", False)),
        }
        timing_current_state = _psa_control_callback_state[armId]
        previous_ready, _recovered_to_ready = _observe_psa_ready_state_locked(
            armId, current_ready
        )
        # camera_angle_changed = _record_camera_angle(armId, camera_angle)
        camera_angle_changed = (
                                _record_camera_angle(armId, camera_angle)
                                if current_ready
                                else False
                            )

        camera_zoom_changed = _record_camera_zoom(armId, camera_zoom)
        camera_disparity_changed = _record_camera_disparity(armId, camera_disparity)
        ### this is the camera pedal
        if (
            _takeover_monitoring_active_flag
            and not confirmation_waiting
            and armId == 1 and psa_state.isUnderControl
        ):
            # Detect camera pedal activation during monitored execution.
            print(f"[TAKEOVER] CamArm state detected on PSA{armId+1} - Emergency stop triggered")
            _emergency_stop_flag = True
            _emergency_stop_reason = (
                f"Emergency stop: PSA{armId + 1} camera-arm state detected during AI execution."
            )
        # this is for arm readiness detection
        if (
            _takeover_monitoring_active_flag
            and armId in (1, 3)
            and previous_ready is True
            and not current_ready
        ):
            _emergency_stop_flag = True
            _emergency_stop_reason = (
                f"Emergency stop: PSA{armId + 1} changed from Ready to not Ready "
                "during AI execution."
            )
            print(f"[TAKEOVER] {_emergency_stop_reason}", flush=True)
        # this is for camera angle change detection
        if (
            _takeover_monitoring_active_flag
            and not confirmation_waiting
            and armId == 1
            and camera_angle_changed
        ):
            _emergency_stop_flag = True
            _emergency_stop_reason = _camera_angle_warning
            print(f"[TAKEOVER] {_emergency_stop_reason}", flush=True)
        # this is for camera zoom and disparity change detection
        if armId == 1 and (camera_zoom_changed or camera_disparity_changed):
            print(
                "[TAKEOVER] Camera zoom/disparity changed; warning only, no emergency stop. "
                f"zoom_warning={_camera_zoom_warning} disparity_warning={_camera_disparity_warning}",
                flush=True,
            )
        # this is arm 4 under surgeon control detection
        if _takeover_monitoring_active_flag and psa_state.isSwappable and armId == 2:
            print(
                f"[TAKEOVER] *** Swappable detected on PSA3 (armId={armId+1}) - "
                "Surgeon switching to arm4 - AI TERMINATED ***"
            )
            _swappable_arm3_flag = True
        if _takeover_monitoring_active_flag and armId == 3 and psa_state.isUnderControl:
            print(f"[TAKEOVER] *** PSA4 (armId={armId+1}) under surgeon control - AI TERMINATED ***")
            _arm4_under_control_flag = True
        if not was_stopped and (_emergency_stop_flag or _swappable_arm3_flag or _arm4_under_control_flag):
            detected = dict(occurred_at_unix=observed_at, detected_monotonic=observed_mono,
                            trigger_source="surgeon_pedal_state" if (psa_state.isCamArm or
                                _swappable_arm3_flag or _arm4_under_control_flag) else "hardware_state",
                            arm=f"PSA{armId + 1}", reason=_emergency_stop_reason or "surgeon takeover")
            _emergency_log_event = detected
        _psa_callback_condition.notify_all()

    try:
        input_timing_recorder.observe_pedal_state(
            armId, timing_previous_state, timing_current_state, observed_mono, observed_at
        )
    except Exception:
        pass  # Passive measurement must never interrupt stop handling.
    if detected:
        log_behavior("EMERGENCY_STOP_DETECTED", **detected)
    if psa_state.isUnderControl:
        if armId == 3:
            print("[INFO] PSA4 is under control - AI continues (collaboration mode)")
        else:
            print(f"[INFO] PSA{armId + 1} is under control")
    return armId, psa_state.isUnderControl, psa_state.isSwappable


def _play_emergency_stop_audio() -> None:
    """Play the terminated-action clip without blocking the emergency latch."""
    try:
        from audio_playback import play_prerecorded_audio

        play_prerecorded_audio(_EMERGENCY_STOP_AUDIO_PATH, block=False)
    except Exception as exc:
        print(f"[TAKEOVER] Emergency stop audio failed: {exc}", flush=True)


def trigger_emergency_stop(reason: str = "Manual emergency stop (GUI)"):
    """Set the emergency latch; joint-limit stops use their own warning clip.

    Called by ``RuntimeManager.emergency_stop`` and directly by lower-level
    robot-warning and voice-motion watchdogs. It only sets the shared flag;
    the caller is responsible for sending the hardware hold command when its
    robot proxy is available.
    """
    global _emergency_stop_flag, _emergency_stop_reason
    global _emergency_log_event
    detected = None
    with _takeover_lock:
        already_latched = _emergency_stop_flag
        if not _emergency_log_event or (not already_latched and not (_swappable_arm3_flag or _arm4_under_control_flag)):
            detected = dict(occurred_at_unix=time.time(), detected_monotonic=time.monotonic(),
                            trigger_source="hardware_state" if already_latched else
                            "gui_button" if reason in ("Emergency Stop button", "Manual emergency stop (GUI)")
                            else "surgeon_pedal_state" if any(term in str(reason).lower() for term in
                                ("under surgeon control", "not swappable", "camera-arm state"))
                            else "watchdog", reason=str(reason))
            _emergency_log_event = detected
        _emergency_stop_flag = True
        _emergency_stop_reason = str(reason)
    abort_reset_motion()
    if detected:
        log_behavior("EMERGENCY_STOP_DETECTED", **detected)
    print(f"[TAKEOVER] Emergency stop triggered: {reason}")
    # The CSR warning callback already announces this cause. Keep the emergency
    # latch and Hold path, but do not overlap it with the generic stop clip.
    if not already_latched and "triggered joint limit" not in str(reason).casefold():
        _play_emergency_stop_audio()


def log_emergency_hold(*, source: str, sent: bool, proxy=None) -> None:
    """Measure software detection-to-Hold-send only, not physical stopping time."""
    try:
        completed_mono, completed_at = time.monotonic(), time.time()
        # Published by replacement, never mutated: no extra safety-lock wait.
        event = dict(_emergency_log_event)
        detected_mono = event.pop("detected_monotonic", None)
        detected_at = event.pop("occurred_at_unix", None)
        log_behavior("EMERGENCY_HOLD_SENT" if sent else "EMERGENCY_HOLD_FAILED",
                     **event, source=source, detected_at_unix=detected_at,
                     occurred_at_unix=completed_at,
                     detection_to_hold_send_ms=(completed_mono - detected_mono) * 1000
                     if sent and detected_mono is not None else None)
        if sent and proxy is not None:
            from safety.stop_observer import observe_hold
            observe_hold(proxy, detected_mono, detected_at, event.get("trigger_source"), completed_mono)
    except Exception:
        pass  # Diagnostics must not interrupt emergency cancellation/cleanup.


def abort_reset_motion() -> None:
    """Latch that an in-flight arm reset must not continue after Hold is released."""
    _reset_motion_abort.set()


def clear_reset_motion_abort() -> None:
    """Allow a newly started arm reset. Do not call this during emergency recovery."""
    _reset_motion_abort.clear()


def is_reset_motion_aborted() -> bool:
    """True after e-stop until the next intentional reset starts."""
    return _reset_motion_abort.is_set()


def dispatch_motion_command(dispatch):
    """Atomically reject Cartesian dispatch after an emergency latch."""
    with _takeover_lock:
        if _emergency_stop_flag:
            raise RuntimeError(_emergency_stop_reason or "Emergency stop is active; motion command rejected.")
    return dispatch()


def check_takeover_signal(supervisor, current_arm_id=None):
    """Return whether robot/task motion must stop for takeover or e-stop.

    Called repeatedly by ``Manipulator.check_takeover`` during robot motion.
    The manual emergency flag is checked before reading fresh supervisor state.
    """
    global _emergency_stop_flag, _swappable_arm3_flag, _arm4_under_control_flag
    # Fast path: manual emergency stop should return immediately.
    with _takeover_lock:
        if _emergency_stop_flag:
            return True, _emergency_stop_reason or "Emergency stop triggered"

    try:
        supervisor.read_system_state()
    except Exception as e:
        print(f"[WARNING] Failed to read system state: {e}")

    with _takeover_lock:
        if _emergency_stop_flag:
            return True, _emergency_stop_reason or "Emergency stop triggered"
        if _arm4_under_control_flag and current_arm_id == "psa4":
            return True, "TAKEOVER: Surgeon is controlling arm4 - AI terminated"
        if _swappable_arm3_flag:
            if current_arm_id in ["psa3", "psa4"] or current_arm_id is None:
                return True, "TAKEOVER: Surgeon switching from arm3 to arm4 - AI terminated (surgeon wants arm4 control)"

    return False, None


def reset_takeover_flags(
    preserve_camera_angle_baseline: bool = False,
    preserve_calibrated_rcm_positions: bool = False,
):
    """Reset all takeover flags for a new operation."""
    global _emergency_stop_flag, _emergency_stop_reason
    global _emergency_log_event
    global _swappable_arm3_flag, _arm4_under_control_flag, _takeover_monitoring_active_flag
    global _camera_angle_warning, _camera_zoom_warning, _camera_disparity_warning
    global _rcm_position_warning, _camera_position_warning, _goal_depth_warning
    global _calibrated_camera_position, _current_camera_position
    with _takeover_lock:
        _emergency_stop_flag = False
        _emergency_stop_reason = None
        _emergency_log_event = {}
        _swappable_arm3_flag = False
        _arm4_under_control_flag = False
        _takeover_monitoring_active_flag = False
        _psa_ready_state.clear()
        if not preserve_camera_angle_baseline:
            _psa_camera_angle_baseline.clear()
            _psa_camera_angle_current.clear()
            _camera_angle_warning = None
            _psa_camera_zoom_baseline.clear()
            _psa_camera_zoom_current.clear()
            _camera_zoom_warning = None
            _psa_camera_disparity_baseline.clear()
            _psa_camera_disparity_current.clear()
            _camera_disparity_warning = None
        _rcm_ready_recovery_pending.clear()
        _camera_position_warning = None
        _goal_depth_warning = None
        if not preserve_calibrated_rcm_positions:
            _calibrated_rcm_positions.clear()
            _current_rcm_positions.clear()
            _rcm_position_warning = None
            _calibrated_camera_position = None
            _current_camera_position = None
    print("[TAKEOVER] All takeover flags reset")


def get_takeover_flags_status():
    """Return current takeover flag status for debugging."""
    with _takeover_lock:
        return {
            "emergency_stop": _emergency_stop_flag,
            "emergency_reason": _emergency_stop_reason,
            "psa2_is_ready": _psa_ready_state.get(1),
            "psa4_is_ready": _psa_ready_state.get(3),
            "psa2_camera_angle": _psa_camera_angle_current.get(1),
            "psa2_camera_angle_baseline": _psa_camera_angle_baseline.get(1),
            "camera_angle_warning": _camera_angle_warning,
            "psa2_camera_zoom": _psa_camera_zoom_current.get(1),
            "psa2_camera_zoom_baseline": _psa_camera_zoom_baseline.get(1),
            "camera_zoom_warning": _camera_zoom_warning,
            "psa2_camera_disparity": _psa_camera_disparity_current.get(1),
            "psa2_camera_disparity_baseline": _psa_camera_disparity_baseline.get(1),
            "camera_disparity_warning": _camera_disparity_warning,
            "camera_optical_warning": _combined_camera_optical_warning(),
            "psa2_calibrated_rcm_position": _calibrated_rcm_positions.get(1),
            "psa4_calibrated_rcm_position": _calibrated_rcm_positions.get(3),
            "psa2_current_rcm_position": _current_rcm_positions.get(1),
            "psa4_current_rcm_position": _current_rcm_positions.get(3),
            "rcm_position_warning": _rcm_position_warning,
            "psa2_calibrated_camera_position": _calibrated_camera_position,
            "psa2_current_camera_position": _current_camera_position,
            "camera_position_warning": _camera_position_warning,
            "goal_depth_warning": _goal_depth_warning,
            "swappable_arm3": _swappable_arm3_flag,
            "arm4_under_control": _arm4_under_control_flag,
            "ai_control_active": _ai_control_active_flag,
            "takeover_monitoring_active": _takeover_monitoring_active_flag,
        }

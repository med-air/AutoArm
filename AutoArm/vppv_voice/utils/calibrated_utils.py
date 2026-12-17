"""Minimal helpers for CSR calibrated vs raw arm transforms.

One runtime switch, ``player_opts.use_calibrated_function``, drives both reads
and motion. When enabled, the calibrated topics (``measured_cp_calibrated``,
``measured_rcm_calibrated``) and the calibrated motion call
``move_cp_calibrated`` are used together; otherwise the raw
``measured_cp`` / ``measured_rcm`` and ``move_cp`` are used together.
"""

from __future__ import annotations

from contextlib import nullcontext
import time
from typing import Any, Optional

import numpy as np

try:
    from interaction.task_session_recorder import observe_pose, observe_transform
except ModuleNotFoundError:
    from vppv_voice.interaction.task_session_recorder import observe_pose, observe_transform

_shaft_angle_reference_deg = None


def set_shaft_angle_reference(position, rotation) -> float:
    """Set the shaft-angle baseline explicitly at the calibration pose."""
    global _shaft_angle_reference_deg
    position = np.asarray(position, dtype=float).reshape(3)
    rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
    _shaft_angle_reference_deg = float(np.degrees(np.arccos(np.clip(
        np.dot(position / np.linalg.norm(position), rotation[:, 1] / np.linalg.norm(rotation[:, 1])),
        -1.0, 1.0,
    ))))
    print(f"[SHAFT_CORRECTION] reference_angle_deg={_shaft_angle_reference_deg:.3f}", flush=True)
    print(f"[SHAFT_CORRECTION] reference_angle_deg={_shaft_angle_reference_deg:.3f}", flush=True)
    return _shaft_angle_reference_deg


def _resolve_calibrated(override: Optional[bool]) -> bool:
    """Resolve the calibrated-read switch, honoring an explicit override."""
    if override is not None:
        return bool(override)
    try:
        from config.runtime_options import player_opts
    except Exception:
        try:
            from vppv_voice.config.runtime_options import player_opts
        except Exception:
            return False
    return bool(getattr(player_opts, "use_calibrated_function", False))


def _frame_to_homogeneous(frame: Any, api_name: str) -> np.ndarray:
    """Convert a CSR frame (``.M`` + ``.p``) into a 4x4 homogeneous matrix."""
    if frame is None:
        raise RuntimeError(f"{api_name}() did not return a frame.")
    try:
        matrix = np.asarray(
            [[frame.M[row, column] for column in range(3)] for row in range(3)],
            dtype=np.float64,
        )
        position = np.asarray([frame.p[index] for index in range(3)], dtype=np.float64)
    except Exception as exc:
        raise RuntimeError(f"{api_name}() returned an invalid frame.") from exc

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = matrix
    transform[:3, 3] = position
    if not np.all(np.isfinite(transform)):
        raise RuntimeError(f"{api_name}() returned non-finite transform values.")
    return transform


def _read_frame(proxy: Any, api_name: str) -> Any:
    """Call a CSR reader method by name and reject a missing/empty result."""
    reader = getattr(proxy, api_name, None)
    if not callable(reader):
        raise RuntimeError(f"{api_name}() is unavailable on {proxy!r}.")
    frame = reader()
    if frame is None:
        raise RuntimeError(f"{api_name}() did not return a frame.")
    observe_pose(proxy, api_name, frame)
    return frame


def read_measured_cp(proxy: Any, use_calibrated: Optional[bool] = None):
    """Read CP from the calibrated or raw CSR topic."""
    api_name = "measured_cp_calibrated" if _resolve_calibrated(use_calibrated) else "measured_cp"
    return _read_frame(proxy, api_name)


def read_command_cp(proxy: Any):
    """Read CP in the frame consumed by the matching move command.

    Mirrors the single switch: calibrated CP when ``use_calibrated_function``
    is enabled (for ``move_cp_calibrated``), raw CP otherwise (for ``move_cp``).
    """
    return read_measured_cp(proxy, use_calibrated=None)


def _read_fresh_pose_matrices(requests, *, read_lock=None, timeout_sec=1.5, max_age_sec=0.1):
    """Copy newly received SDK samples within one bounded receipt-time window.

    Public measured_* getters discard the SDK's update flag and may return an
    old cached frame. The reader/attribute pairs below match those getters.
    Receipt times are local; they do not establish device-time synchronization.
    Release the shared read lock between attempts so overlays can keep running.
    """
    sdk_readers = {
        "measured_cp": ("read_pose_twist_jaw_bTVMt", "pose_bTVMt"),
        "measured_cp_calibrated": ("read_pose_twist_jaw_bTVMt_calibrated", "pose_bTVMt_calibrated"),
        "measured_rcm": ("read_pose_twist_grp_stamped", "pose_rcm"),
        "measured_rcm_calibrated": ("read_pose_twist_grp_stamped_calibrated", "pose_rcm_calibrated"),
    }
    samples = {}
    last_error = None
    deadline = time.monotonic() + max(0.05, float(timeout_sec))
    while time.monotonic() < deadline:
        with read_lock if read_lock is not None else nullcontext():
            for name, (proxy, api_name) in requests.items():
                if name in samples and time.monotonic() - samples[name][1] <= max_age_sec:
                    continue
                samples.pop(name, None)
                reader_name, pose_attr = sdk_readers[api_name]
                reader = getattr(proxy, reader_name, None)
                if not callable(reader):
                    raise RuntimeError(f"No fresh {name} sample: {reader_name}() is unavailable.")
                try:
                    if reader():
                        frame = getattr(proxy, pose_attr, None)
                        matrix = _frame_to_homogeneous(frame, api_name)
                        samples[name] = (matrix, time.monotonic())
                        observe_pose(proxy, api_name, frame)
                except Exception as exc:
                    last_error = exc
        now = time.monotonic()
        samples = {name: sample for name, sample in samples.items()
                   if now - sample[1] <= max_age_sec}
        if len(samples) == len(requests):
            return {name: sample[0] for name, sample in samples.items()}
        time.sleep(0.01)
    missing = ", ".join(name for name in requests if name not in samples)
    detail = f" Last read failed: {last_error}" if last_error is not None else ""
    raise RuntimeError(f"No fresh {missing} sample was received.{detail}")


def read_fresh_command_transform(proxy: Any, *, read_lock=None, timeout_sec=1.5):
    """Return a detached 4x4 command-frame CP only after a new SDK sample."""
    api_name = "measured_cp_calibrated" if _resolve_calibrated(None) else "measured_cp"
    return _read_fresh_pose_matrices(
        {"command_cp": (proxy, api_name)}, read_lock=read_lock, timeout_sec=timeout_sec,
    )["command_cp"]


def move_command_cp(proxy: Any, goal: Any, *args, **kwargs):
    """Dispatch one Cartesian pose to the matching calibrated/raw move call."""
    api_name = "move_cp_calibrated" if _resolve_calibrated(None) else "move_cp"
    mover = getattr(proxy, api_name, None)
    if not callable(mover):
        raise RuntimeError(f"{api_name}() is unavailable on {proxy!r}.")
    from safety.takeover import dispatch_motion_command
    return dispatch_motion_command(lambda: mover(goal, *args, **kwargs))

def read_measured_rcm(proxy: Any, use_calibrated: Optional[bool] = None):
    """Read RCM from the calibrated or raw CSR topic."""
    refresh = getattr(proxy, "read_rcm_pose_wrt_world", None)
    if callable(refresh):
        refresh()
    api_name = "measured_rcm_calibrated" if _resolve_calibrated(use_calibrated) else "measured_rcm"
    return _read_frame(proxy, api_name)


def _compute_cam_T_tool_and_cp(
    proxy_tool: Any,
    proxy_ecm: Any,
    default_use_calibrated: Optional[bool] = None,
    *,
    require_fresh: bool = False,
    read_lock=None,
    diagnostics=None,
):
    """Compute the camera pose and retain the exact CP used in its chain."""
    if proxy_tool is None or proxy_ecm is None:
        raise RuntimeError("PSA2 and PSA4 proxies are required.")
    if proxy_tool is proxy_ecm:
        raise RuntimeError("The PSA2 and PSA4 proxies must be different.")

    calibrated = _resolve_calibrated(default_use_calibrated)
    if require_fresh:
        cp_api = "measured_cp_calibrated" if calibrated else "measured_cp"
        rcm_api = "measured_rcm_calibrated" if calibrated else "measured_rcm"
        poses = _read_fresh_pose_matrices({
            "ecm_cp": (proxy_ecm, cp_api), "cam_rcm": (proxy_ecm, rcm_api),
            "tool_rcm": (proxy_tool, rcm_api), "tool_cp": (proxy_tool, cp_api),
        }, read_lock=read_lock)
        ecm_cp, cam_rcm, tool_rcm, tool_cp = (
            poses[name] for name in ("ecm_cp", "cam_rcm", "tool_rcm", "tool_cp")
        )
    else:
        ecm_cp = _frame_to_homogeneous(read_measured_cp(proxy_ecm, calibrated), "measured_cp")
        cam_rcm = _frame_to_homogeneous(read_measured_rcm(proxy_ecm, calibrated), "measured_rcm")
        tool_rcm = _frame_to_homogeneous(read_measured_rcm(proxy_tool, calibrated), "measured_rcm")
        tool_cp = _frame_to_homogeneous(read_measured_cp(proxy_tool, calibrated), "measured_cp")

    cam_T_tool = (
        np.linalg.inv(ecm_cp)
        @ np.linalg.inv(cam_rcm)
        @ tool_rcm
        @ tool_cp
    )
    # Use the command/PSM pose only for shaft-correction angle calculation.
    correction_position = tool_cp[:3, 3]
    correction_rotation = tool_cp[:3, :3]
    position = correction_position
    rotation = cam_T_tool[:3, :3]
    position_norm = float(np.linalg.norm(position))
    tool_y_norm = float(np.linalg.norm(correction_rotation[:, 1]))
    if position_norm > 1e-9 and tool_y_norm > 1e-9:
        global _shaft_angle_reference_deg
        shaft = position / position_norm
        tool_y = correction_rotation[:, 1] / tool_y_norm
        shaft_angle_deg = float(np.degrees(np.arccos(np.clip(np.dot(shaft, tool_y), -1.0, 1.0))))
        try:
            from config.runtime_options import player_opts
            gain = float(getattr(player_opts, "shaft_correction_gain", 0.0))
        except Exception:
            gain = 0.0
        correction = np.radians(
            gain * (shaft_angle_deg - _shaft_angle_reference_deg)
        ) if _shaft_angle_reference_deg is not None else 0.0
        # print(
        #     f"[SHAFT_CORRECTION] current_angle_deg={shaft_angle_deg:.3f} "
        #     f"reference_angle_deg={_shaft_angle_reference_deg} "
        #     f"delta_deg={(shaft_angle_deg - _shaft_angle_reference_deg) if _shaft_angle_reference_deg is not None else 0.0:.3f} "
        #     f"gain={gain:.4f} applied_local_y_deg={np.degrees(correction):+.3f}",
        #     flush=True,
        # )
        c, s = np.cos(correction), np.sin(correction)
        cam_T_tool[:3, :3] = rotation @ np.array(
            [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64
        )
    if not np.all(np.isfinite(cam_T_tool)):
        raise RuntimeError("Computed CAM_T_TOOL contains non-finite values.")
    observe_transform(proxy_tool, cam_T_tool, tool_cp=tool_cp, tool_rcm=tool_rcm,
                      ecm_cp=ecm_cp, cam_rcm=cam_rcm, calibrated=calibrated,
                      reference_angle_deg=_shaft_angle_reference_deg,
                      correction_local_y_rad=locals().get("correction"),
                      gain=locals().get("gain"), current_angle_deg=locals().get("shaft_angle_deg"))
    if diagnostics is not None:
        diagnostics.update(
            calibrated=calibrated, ecm_cp=ecm_cp.tolist(), cam_rcm=cam_rcm.tolist(),
            tool_rcm=tool_rcm.tolist(), tool_cp=tool_cp.tolist(),
            reference_angle_deg=_shaft_angle_reference_deg,
            correction_local_y_rad=locals().get("correction"),
        )
    return cam_T_tool, tool_cp


def compute_cam_T_tool(
    proxy_tool: Any,
    proxy_ecm: Any,
    default_use_calibrated: Optional[bool] = None,
) -> np.ndarray:
    """Compute camera-from-tool from PSA2/PSA4 measured CP and RCM frames."""
    cam_T_tool, _ = _compute_cam_T_tool_and_cp(proxy_tool, proxy_ecm, default_use_calibrated)
    return cam_T_tool


def compute_cam_T_rcmtool(
    proxy_tool: Any,
    proxy_ecm: Any,
    default_use_calibrated: Optional[bool] = None,
    *,
    require_fresh: bool = False,
    read_lock=None,
    diagnostics=None,
) -> np.ndarray:
    """Compute camera-to-``move_cp`` transform.

    The tool CP inverted here matches the move frame: calibrated when the
    switch is enabled, raw otherwise. Reuse the same CP sample in both halves
    of the calculation so tool motion between reads cannot change this map.
    """
    cam_T_tool, command_cp = _compute_cam_T_tool_and_cp(
        proxy_tool, proxy_ecm, default_use_calibrated,
        require_fresh=require_fresh, read_lock=read_lock, diagnostics=diagnostics,
    )
    cam_T_rcmtool = cam_T_tool @ np.linalg.inv(command_cp)
    if not np.all(np.isfinite(cam_T_rcmtool)):
        raise RuntimeError("Computed CAM_T_RCMtool contains non-finite values.")
    return cam_T_rcmtool

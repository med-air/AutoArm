"""Task-domain status flags for GUI/page routing.

These helpers are deliberately passive: they only record and print status.
They must never change task control flow or raise back into robot logic.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from typing import Any, Dict, Optional


_LOCK = threading.Lock()
_SNAPSHOT_PATH = os.environ.get(
    "SURGICALCOPILOT_TASK_STATUS_FLAGS",
    os.path.join(tempfile.gettempdir(), "surgicalcopilot_task_status_flags.json"),
)

_FLAG_DEFAULTS: Dict[str, Any] = {
    "task_name": None,
    "updated_at": 0.0,
    "updated_source": None,
    "task_started": False,
    "task_started_at": 0.0,
    "point_selection_requested": False,
    "point_selection_waiting": False,
    "point_selection_submitted": False,
    "point_selection_cancelled": False,
    "point_selection_point_count": 0,
    "trajectory_preview_requested": False,
    "trajectory_preview_active": False,
    "trajectory_preview_completed": False,
    "trajectory_preview_skipped": False,
    "trajectory_preview_rejected": False,
    "navigation_goal_reached": False,
    "final_grasp_started": False,
    "final_grasp_started_at": 0.0,
    "manipulation_sequence_started": False,
    "manipulation_sequence_completed": False,
    "manipulation_sequence_aborted": False,
    "final_confirmation_reached": False,
    "final_confirmation_waiting": False,
    "final_confirmation_task_name": None,
    "final_confirmation_requested_at": 0.0,
    "final_confirmation_source": None,
    "final_confirmation_resolved_at": 0.0,
    "final_confirmation_resolution": None,
    "arm_reset_requested": False,
    "arm_reset_requested_at": 0.0,
    "arm_reset_origin": None,
    "arm_reset_completed": False,
    "arm_reset_completed_at": 0.0,
    "arm_reset_failed": False,
    "arm_reset_error": None,
    "task_completed": False,
    "task_completed_at": 0.0,
    "task_failed": False,
    "task_failed_at": 0.0,
    "task_error": None,
    "task_cancelled": False,
    "task_cancelled_at": 0.0,
}

_STATE: Dict[str, Any] = dict(_FLAG_DEFAULTS)


def _safe_task_name(task_name: Optional[str] = None) -> Optional[str]:
    if task_name is not None:
        return str(task_name)
    current = _STATE.get("task_name")
    return str(current) if current is not None else None


def _write_snapshot(snapshot: Dict[str, Any]) -> None:
    try:
        directory = os.path.dirname(_SNAPSHOT_PATH)
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp_path = f"{_SNAPSHOT_PATH}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2, sort_keys=True)
        os.replace(tmp_path, _SNAPSHOT_PATH)
    except Exception:
        pass


def _record(event: str, *, task_name: Optional[str] = None, source: Optional[str] = None, **updates: Any) -> None:
    try:
        now = time.time()
        with _LOCK:
            already_confirmed = _STATE.get("final_confirmation_resolution") == "confirmed"
            if task_name is not None:
                _STATE["task_name"] = str(task_name)
            elif _STATE.get("task_name") is None and updates.get("task_name") is not None:
                _STATE["task_name"] = str(updates["task_name"])
            _STATE["updated_at"] = now
            _STATE["updated_source"] = source or event
            for key, value in updates.items():
                _STATE[key] = value
            snapshot = dict(_STATE)
        _write_snapshot(snapshot)
        from interaction.task_session_recorder import status_event
        status_event(event, snapshot)
        from safety.csrk_logger import log_behavior
        log_behavior(event, task_name=snapshot.get("task_name"), source=source, **updates)
        if event == "FINAL_CONFIRMATION_RESOLVED" and not already_confirmed and updates.get("final_confirmation_resolution") == "confirmed":
            log_behavior("TASK_END_CONFIRMED", task_name=snapshot.get("task_name"), source=source,
                         confirmation=updates.get("final_confirmation_task_name"))
        print(
            "[TASK_STATUS_FLAG] "
            f"{event} "
            f"task_name={snapshot.get('task_name')!r} "
            f"source={source or event!r} "
            + " ".join(f"{key}={value!r}" for key, value in updates.items()),
            flush=True,
        )
    except Exception:
        pass


def reset_task_flags(task_name: Optional[str] = None, *, source: str = "task_flags.reset") -> None:
    try:
        with _LOCK:
            _STATE.clear()
            _STATE.update(_FLAG_DEFAULTS)
            if task_name is not None:
                _STATE["task_name"] = str(task_name)
            _STATE["updated_at"] = time.time()
            _STATE["updated_source"] = source
            snapshot = dict(_STATE)
        _write_snapshot(snapshot)
        print(
            "[TASK_STATUS_FLAG] RESET "
            f"task_name={snapshot.get('task_name')!r} source={source!r}",
            flush=True,
        )
        from interaction.task_session_recorder import status_event
        status_event("SESSION_FLAGS_RESET", snapshot)
    except Exception:
        pass


def get_task_flags_snapshot() -> Dict[str, Any]:
    try:
        with _LOCK:
            return dict(_STATE)
    except Exception:
        return dict(_FLAG_DEFAULTS)


def mark_task_started(task_name: str, *, source: str) -> None:
    reset_task_flags(task_name, source=f"{source}.reset")
    _record(
        "TASK_STARTED",
        task_name=task_name,
        source=source,
        task_started=True,
        task_started_at=time.time(),
    )


def mark_point_selection_requested(task_name: Optional[str], *, source: str, window_name: Optional[str] = None) -> None:
    _record(
        "POINT_SELECTION_REQUESTED",
        task_name=_safe_task_name(task_name),
        source=source,
        point_selection_requested=True,
        point_selection_waiting=True,
        point_selection_submitted=False,
        point_selection_cancelled=False,
        point_selection_window=window_name,
    )


def mark_point_selection_submitted(task_name: Optional[str], point_count: int, *, source: str) -> None:
    _record(
        "POINT_SELECTION_SUBMITTED",
        task_name=_safe_task_name(task_name),
        source=source,
        point_selection_waiting=False,
        point_selection_submitted=True,
        point_selection_cancelled=False,
        point_selection_point_count=int(point_count or 0),
    )


def mark_point_selection_cancelled(task_name: Optional[str], *, source: str) -> None:
    _record(
        "POINT_SELECTION_CANCELLED",
        task_name=_safe_task_name(task_name),
        source=source,
        point_selection_waiting=False,
        point_selection_cancelled=True,
    )


def mark_trajectory_preview(task_name: Optional[str], state: str, *, source: str) -> None:
    state_norm = str(state or "").strip().lower()
    updates: Dict[str, Any] = {}
    if state_norm == "requested":
        updates.update(
            trajectory_preview_requested=True,
            trajectory_preview_active=True,
            trajectory_preview_completed=False,
            trajectory_preview_skipped=False,
            trajectory_preview_rejected=False,
        )
    elif state_norm == "completed":
        updates.update(
            trajectory_preview_active=False,
            trajectory_preview_completed=True,
        )
    elif state_norm == "skipped":
        updates.update(
            trajectory_preview_active=False,
            trajectory_preview_skipped=True,
        )
    elif state_norm == "rejected":
        updates.update(
            trajectory_preview_active=False,
            trajectory_preview_completed=False,
            trajectory_preview_rejected=True,
        )
    else:
        updates["trajectory_preview_state"] = state_norm
    _record(
        f"TRAJECTORY_PREVIEW_{state_norm.upper() or 'UPDATED'}",
        task_name=_safe_task_name(task_name),
        source=source,
        **updates,
    )


def mark_navigation_goal_reached(task_name: Optional[str], *, source: str, reason: Optional[str] = None) -> None:
    _record(
        "NAVIGATION_GOAL_REACHED",
        task_name=_safe_task_name(task_name),
        source=source,
        navigation_goal_reached=True,
        navigation_goal_reached_reason=reason,
    )


def mark_final_grasp_started(task_name: Optional[str] = None, *, source: str) -> None:
    _record(
        "FINAL_GRASP_STARTED",
        task_name=_safe_task_name(task_name),
        source=source,
        final_grasp_started=True,
        final_grasp_started_at=time.time(),
    )


def mark_manipulation_sequence(task_name: Optional[str], state: str, *, source: str) -> None:
    state_norm = str(state or "").strip().lower()
    updates: Dict[str, Any] = {}
    if state_norm == "started":
        updates.update(
            manipulation_sequence_started=True,
            manipulation_sequence_completed=False,
            manipulation_sequence_aborted=False,
        )
    elif state_norm == "completed":
        updates.update(
            manipulation_sequence_completed=True,
            manipulation_sequence_aborted=False,
        )
    elif state_norm == "aborted":
        updates.update(
            manipulation_sequence_completed=False,
            manipulation_sequence_aborted=True,
        )
    else:
        updates["manipulation_sequence_state"] = state_norm
    _record(
        f"MANIPULATION_SEQUENCE_{state_norm.upper() or 'UPDATED'}",
        task_name=_safe_task_name(task_name),
        source=source,
        **updates,
    )


def mark_final_confirmation_requested(
    task_name: Optional[str],
    confirmation_task_name: str,
    *,
    source: str,
) -> None:
    _record(
        "FINAL_CONFIRMATION_REQUESTED",
        task_name=_safe_task_name(task_name),
        source=source,
        final_confirmation_reached=True,
        final_confirmation_waiting=True,
        final_confirmation_task_name=str(confirmation_task_name or ""),
        final_confirmation_requested_at=time.time(),
        final_confirmation_source=source,
        final_confirmation_resolved_at=0.0,
        final_confirmation_resolution=None,
    )


def mark_final_confirmation_resolved(
    task_name: Optional[str],
    confirmation_task_name: str,
    resolution: str,
    *,
    source: str,
) -> None:
    _record(
        "FINAL_CONFIRMATION_RESOLVED",
        task_name=_safe_task_name(task_name),
        source=source,
        final_confirmation_reached=True,
        final_confirmation_waiting=False,
        final_confirmation_task_name=str(confirmation_task_name or ""),
        final_confirmation_resolved_at=time.time(),
        final_confirmation_resolution=str(resolution or "resolved"),
    )


def mark_arm_reset(
    task_name: Optional[str],
    state: str,
    *,
    source: str,
    error: Any = None,
) -> None:
    state_norm = str(state or "").strip().lower()
    now = time.time()
    if state_norm == "requested":
        updates = {
            "arm_reset_requested": True,
            "arm_reset_requested_at": now,
            "arm_reset_completed": False,
            "arm_reset_completed_at": 0.0,
            "arm_reset_failed": False,
            "arm_reset_error": None,
        }
    elif state_norm == "completed":
        updates = {
            "arm_reset_requested": True,
            "arm_reset_completed": True,
            "arm_reset_completed_at": now,
            "arm_reset_failed": False,
            "arm_reset_error": None,
        }
    else:
        updates = {
            "arm_reset_requested": True,
            "arm_reset_completed": False,
            "arm_reset_failed": True,
            "arm_reset_error": str(error or "Arm reset failed"),
        }
    _record(
        f"ARM_RESET_{state_norm.upper() or 'FAILED'}",
        task_name=_safe_task_name(task_name),
        source=source,
        **updates,
    )


def consume_arm_reset_handoff(*, source: str) -> None:
    """Stop routing back to task selection after the user leaves that handoff.

    `arm_reset_completed` is a one-shot Page 7/8 → Page 4 signal. Leaving it
    set makes `/api/navigation/route` keep returning `p4`, which yanks the UI
    off Page 3 after a later calibration visit.

    An unconfirmed reset also leaves `task_completed` set. If that flag is
    kept after the handoff is consumed, the router treats the trial as an
    archive event and yanks the UI to Page 8.
    """
    snapshot = get_task_flags_snapshot()
    if not bool(snapshot.get("arm_reset_completed")):
        return
    resolution = str(snapshot.get("final_confirmation_resolution") or "").strip().lower()
    confirmed = resolution in {
        "confirmed",
        "manual_confirmed",
        "terminal_confirmed",
    }
    updates = {
        "arm_reset_completed": False,
        "arm_reset_completed_at": 0.0,
    }
    if not confirmed:
        updates.update(
            {
                "task_completed": False,
                "task_completed_at": 0.0,
                "final_confirmation_waiting": False,
            }
        )
    _record(
        "ARM_RESET_HANDOFF_CONSUMED",
        source=source,
        **updates,
    )


def claim_arm_reset(task_name: Optional[str], *, source: str) -> bool:
    """Reserve the single arm-reset allowance for the active task trial."""
    try:
        now = time.time()
        with _LOCK:
            if bool(_STATE.get("arm_reset_requested")):
                snapshot = dict(_STATE)
                allowed = False
            else:
                resolved_task_name = _safe_task_name(task_name)
                if resolved_task_name is not None:
                    _STATE["task_name"] = resolved_task_name
                _STATE.update(
                    {
                        "updated_at": now,
                        "updated_source": source,
                        "arm_reset_requested": True,
                        "arm_reset_requested_at": now,
                        "arm_reset_origin": source,
                        "arm_reset_completed": False,
                        "arm_reset_completed_at": 0.0,
                        "arm_reset_failed": False,
                        "arm_reset_error": None,
                    }
                )
                snapshot = dict(_STATE)
                allowed = True
        _write_snapshot(snapshot)
        event = "ARM_RESET_RESERVED" if allowed else "ARM_RESET_REJECTED_ALREADY_USED"
        print(
            "[TASK_STATUS_FLAG] "
            f"{event} task_name={snapshot.get('task_name')!r} source={source!r}",
            flush=True,
        )
        return allowed
    except Exception:
        return False


def mark_task_completed(task_name: Optional[str], *, source: str) -> None:
    _record(
        "TASK_COMPLETED",
        task_name=_safe_task_name(task_name),
        source=source,
        task_completed=True,
        task_completed_at=time.time(),
    )


def mark_task_failed(task_name: Optional[str], error: Any, *, source: str) -> None:
    _record(
        "TASK_FAILED",
        task_name=_safe_task_name(task_name),
        source=source,
        task_failed=True,
        task_failed_at=time.time(),
        task_error=str(error),
        trajectory_preview_active=False,
    )


def mark_task_cancelled(task_name: Optional[str], *, source: str) -> None:
    _record(
        "TASK_CANCELLED",
        task_name=_safe_task_name(task_name),
        source=source,
        task_cancelled=True,
        task_cancelled_at=time.time(),
    )

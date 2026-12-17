import os
import re
import threading
import time

import numpy as np
import yaml

from interaction.calibration_runtime import reset_arm_to_initial_pose
from interaction.keyboard_backdoor import KeyboardBackdoor
from interaction import voice_recording
from task_status_flags import claim_arm_reset, get_task_flags_snapshot, mark_arm_reset
from safety.csrk_logger import log_warning
from safety.motion_limits import move_cp_limited
from safety.takeover import (
    clear_reset_motion_abort,
    get_takeover_flags_status,
    is_reset_motion_aborted,
)
from utils.calibrated_utils import move_command_cp, read_command_cp

_UNRECOGNIZED_AUDIO = os.path.join(
    os.path.dirname(__file__), "..", "interactable_voice", "unrecognized_notification.mp3"
)

CONFIRMATION_MAX_FAILED_ATTEMPTS = 5
_DIRECTIONAL_VOICE_COMMAND_WORDS = {"up", "down", "in", "out", "left", "right"}
_TISSUE_TASK_NAMES = {"tissue_demo", "tissue_1", "tissue", "tissue_retraction"}
_VOICE_ACTION_LOCK = threading.RLock()
_VOICE_CALL_CONTEXT = threading.local()


def voice_command_context(player):
    """Bind captured speech to one task/confirmation, including GUI resolutions."""
    flags = get_task_flags_snapshot() or {}
    trajectory = getattr(player, "_trajectory_confirmation", None)
    return (
        getattr(player, "_voice_context_token", None),
        getattr(player, "task", None),
        bool(getattr(player, "_awaiting_task_confirmation", False)),
        trajectory.context if trajectory is not None else None,
        bool(getattr(player, "_finished", False)),
        tuple(bool(getattr(player, name, None) and getattr(player, name).is_set())
              for name in ("_task_confirm_event", "_task_cancel_event")),
        tuple(flags.get(name) for name in (
            "task_started_at", "final_confirmation_requested_at",
            "arm_reset_requested_at", "task_completed_at", "task_failed_at", "task_cancelled_at",
        )),
    )


def trajectory_confirmation_pending(player):
    gate = getattr(player, "_trajectory_confirmation", None)
    return gate is not None and gate.pending


def confirm_trajectory_once(player, *, preview_id, expected_context=None):
    """Voice and GUI consume only the matching trajectory preview's gate."""
    if not _VOICE_ACTION_LOCK.acquire(blocking=False):
        raise RuntimeError("An arm command is already running. Confirmation was not accepted.")
    try:
        gate = getattr(player, "_trajectory_confirmation", None)
        if gate is None:
            raise RuntimeError("No trajectory preview is waiting for confirmation.")
        with gate.lock:
            if expected_context is not None and expected_context != voice_command_context(player):
                raise RuntimeError("Task state changed; discarded the old voice command.")
            if (player._task_cancel_event.is_set()
                    or (get_task_flags_snapshot() or {}).get("arm_reset_requested")):
                raise RuntimeError("This trajectory confirmation has been cancelled.")
            gate.confirm(preview_id)
    finally:
        _VOICE_ACTION_LOCK.release()


def confirm_task_once(player, *, expected_context=None):
    """Consume final clip/grasp approval without resolving trajectory review."""

    if not _VOICE_ACTION_LOCK.acquire(blocking=False):
        raise RuntimeError("An arm command is already running. Confirmation was not accepted.")
    try:
        if expected_context is not None and expected_context != voice_command_context(player):
            raise RuntimeError("Task state changed; discarded the old voice command.")
        if (not getattr(player, "_awaiting_task_confirmation", False)
                or trajectory_confirmation_pending(player)
                or player._task_confirm_event.is_set()
                or player._task_cancel_event.is_set()
                or (get_task_flags_snapshot() or {}).get("arm_reset_requested")):
            raise RuntimeError("This final task confirmation is no longer pending.")
        player._tissue_directional_voice_control_active = (
            str(getattr(player, "task", "") or "").strip().lower() in _TISSUE_TASK_NAMES
        )
        player._task_confirm_event.set()
    finally:
        _VOICE_ACTION_LOCK.release()


def _set_voice_phase(player, phase: str) -> None:
    try:
        if getattr(_VOICE_CALL_CONTEXT, "suppress_indicator", False):
            return
        player._voice_assistant_phase = phase
    except Exception:
        pass


def _publish_voice_gui_warning(player, message: str) -> None:
    try:
        if bool(getattr(player, "_suppress_voice_indicator_updates", False)):
            return
        player._voice_gui_warning = str(message)
        player._voice_gui_warning_at = time.time()
        player._voice_gui_warning_seq = int(getattr(player, "_voice_gui_warning_seq", 0) or 0) + 1
        log_warning(str(message), source="voice_warning", task=str(getattr(player, "task", "") or ""))
    except Exception:
        pass


def _tissue_directional_voice_control_allowed(player) -> bool:
    """Directional arm motion is an explicit, confirmed tissue-task session."""
    task_name = str(getattr(player, "task", "") or "").strip().lower()
    return bool(
        task_name in _TISSUE_TASK_NAMES
        and getattr(player, "_tissue_directional_voice_control_active", False)
    )


def _task_reset_allowed(player) -> bool:
    """Allow reset after confirmation or a fully stopped terminal task."""
    if bool(getattr(player, "_awaiting_task_confirmation", False)):
        return True
    try:
        flags = get_task_flags_snapshot() or {}
        terminal = bool(
            flags.get("task_completed")
            or flags.get("task_failed")
            or flags.get("task_cancelled")
        )
        if not terminal:
            return False
        # RuntimeManager records the terminal task flag just before its
        # cleanup finally-block clears AI control. Do not start reset motion
        # during that short handoff window.
        takeover = get_takeover_flags_status() or {}
        return not bool(takeover.get("ai_control_active", True))
    except Exception:
        return False


def _wait_for_task_reset_handoff(player, timeout_sec=5.0) -> bool:
    """Wait for cancelled confirmation and AI motion to relinquish the arm."""
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while True:
        takeover = get_takeover_flags_status() or {}
        if (
            not getattr(player, "_awaiting_task_confirmation", False)
            and not takeover.get("ai_control_active", True)
        ):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _run_voice_motion_with_emergency_stop(
    player,
    proxy,
    arm_id,
    motion,
    duration_sec,
    label,
    on_stop=None,
    motion_type="voice",
    timeout_sec=None,
    stop_reason_check=None,
):
    """Run spoken arm motion under the same safety watchdog as AI motion.

    Called by ``handle_voice_command`` for directional movement and reset
    commands, and by the Qt backend's calibration-motion watchdog. It polls
    takeover/robot readiness, sets the shared emergency flag, and sends
    ``E_evHold`` if the voice motion becomes unsafe.
    """
    from safety.motion_watchdog import MotionStopWatchdog, takeover_stop_reason

    arm_index = {"psa2": 1, "psa4": 3}.get(
        str(arm_id or "").strip().lower(),
        3,
    )
    result = {}
    completed = threading.Event()

    def run_motion():
        try:
            result["value"] = motion()
        except Exception as exc:
            result["error"] = exc
        finally:
            completed.set()
            if release_reset_worker is not None:
                release_reset_worker()

    def emergency_reason():
        # if getattr(player, "_task_cancel_event", None) and player._task_cancel_event.is_set(): return "Task cancellation requested."
        if callable(stop_reason_check):
            try:
                reason = stop_reason_check()
            except Exception as exc:
                return f"Motion warning check failed: {exc}"
            if reason:
                return str(reason)
        try:
            from robot.manipulator_core import supervisor
            from safety.takeover import get_takeover_flags_status, read_psa_control_status

            takeover = get_takeover_flags_status()
            takeover_reason = takeover_stop_reason(takeover)
            if takeover_reason:
                return takeover_reason
            status = read_psa_control_status(supervisor, arm_index=arm_index)
            camera_status=read_psa_control_status(supervisor, arm_index=1)
            
        except Exception as exc:
            return f"Voice motion safety check failed: {exc}"
        if not status.get("is_ready"):
            ### trigger emergency stop if the arm is not ready
            return f"PSA{arm_index + 1} is not Ready during motion."
        if status.get("is_under_control"):
            ### trigger emergency stop if the psa4 is under surgeon's control
            return f"PSA{arm_index + 1} is under surgeon control during motion."
        if not status.get("is_swappable"):
            ### trigger emergency stop if psa3 is not swapable(i.e., surgeon takeover triggered)
            return f"PSA{arm_index + 1} is not swappable during motion."
        if status.get("is_cam_arm"):
            ### trigger emergency stop if the camera pedal is pressed(move camera)
            return f"PSA{arm_index + 1} entered camera-arm state during motion."
        # if camera_status.get("is_ready"):
        #         return f"Camera is not Ready during motion."
        # if motion_type == "calibration" and camera_status.get("is_cam_arm"):
        #     return f"Camera entered camera-arm state during motion."
        return None

    def stop(reason):
        if callable(on_stop):
            try:
                ### this is to tell no further commands should be set
                on_stop()
            except Exception:
                pass
        try:
            from safety.takeover import trigger_emergency_stop

            trigger_emergency_stop(f"Voice {label} emergency stop: {reason}")
        except Exception:
            pass
        
        import PyCSR
        ### this is the place where we break the actions. By setting evHold to the robot.
        ### this will terminate the running action in place.
        try:
            proxy.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evHold)
        except Exception:
            from safety.takeover import log_emergency_hold
            log_emergency_hold(source=f"watchdog:{label}", sent=False)
            raise
        from safety.takeover import log_emergency_hold
        log_emergency_hold(source=f"watchdog:{label}", sent=True, proxy=proxy)
        return True

    deadline = None
    timeout_deadline = None

    def read_reason():
        reason = emergency_reason()
        if reason:
            return reason
        if (timeout_deadline is not None and worker.is_alive()
                and time.monotonic() >= timeout_deadline):
            return f"{label} timed out after {float(timeout_sec):.1f} seconds."
        return None

    monitor = MotionStopWatchdog(read_reason, stop)

    def stopped_result():
        if not monitor.hold_sent:
            raise RuntimeError(f"{label}: Hold submission failed; stopping is unconfirmed. {monitor.reason}")
        message = f"Voice {label} stopped: {monitor.reason}"
        print(message, flush=True)
        return False, message

    # Check before dispatch; no extra watchdog-owned motion thread is created.
    if monitor.check():
        return stopped_result()
    from safety.arm_reset_guard import retain_reset_worker

    release_reset_worker = retain_reset_worker() if label == "reset" or motion_type == "calibration" else None
    worker = threading.Thread(target=run_motion, name="VoiceMotion", daemon=True)
    try:
        worker.start()
    except BaseException:
        if release_reset_worker is not None:
            release_reset_worker()
        raise
    deadline = time.monotonic() + max(0.0, float(duration_sec))
    timeout_deadline = (
        None if timeout_sec is None
        else time.monotonic() + max(0.1, float(timeout_sec))
    )
    monitor.watch_until(lambda: not worker.is_alive() and time.monotonic() >= deadline)
    # Check once more before reporting success, including very short movements.
    if monitor.check():
        return stopped_result()
    worker.join(timeout=0)
    if "error" in result:
        raise result["error"]
    return True, result.get("value")


def _check_psa4_voice_control_available():
    try:
        from robot.manipulator_core import supervisor
        from safety.takeover import read_psa_control_status

        status = read_psa_control_status(supervisor, arm_index=3)
    except Exception as exc:
        message = "PSA4 voice control blocked: unable to verify the arm state."
        print(f"[VOICE_ARM_PREFLIGHT] {message} error={exc}", flush=True)
        return False, message

    if not bool(status.get("is_ready")):
        message = "PSA4 voice control blocked: PSA4 is not Ready."
    elif bool(status.get("is_under_control")):
        message = "PSA4 voice control blocked: PSA4 is controlled by the surgeon."
    elif not bool(status.get("is_swappable")):
        message = "PSA4 voice control blocked: PSA4 is not swappable."
    else:
        print(
            "[VOICE_ARM_PREFLIGHT] PSA4 is Ready, swappable, and released for voice control.",
            flush=True,
        )
        return True, ""

    print(f"[VOICE_ARM_PREFLIGHT] {message}", flush=True)
    return False, message


def handle_voice_command(player, viz, text: str, *, expected_context=None, reset_origin="voice"):
    from contextlib import nullcontext
    from safety.arm_reset_guard import ArmResetBusy, arm_reset_operation, arm_reset_in_progress

    # Do not queue GUI/voice reset or a confirmation behind a running motion.
    if not _VOICE_ACTION_LOCK.acquire(blocking=False):
        return "return_to_wake_word", "An arm command is already running. Please wake again."
    previous_suppression = getattr(_VOICE_CALL_CONTEXT, "suppress_indicator", False)
    _VOICE_CALL_CONTEXT.suppress_indicator = reset_origin == "gui"
    try:
        try:
            if arm_reset_in_progress():
                raise ArmResetBusy("Arm reset is still running. Wait for it to finish.")
            with arm_reset_operation() if "reset" in text.lower() else nullcontext():
                context = voice_command_context(player)
                if expected_context is None:
                    expected_context = context
                if expected_context != context:
                    return "return_to_wake_word", "Task state changed; discarded the old voice command."
                return _handle_voice_command(
                    player, viz, text, reset_origin=reset_origin, expected_context=expected_context,
                )
        except ArmResetBusy as exc:
            return "return_to_wake_word", str(exc)
    finally:
        _VOICE_CALL_CONTEXT.suppress_indicator = previous_suppression
        _VOICE_ACTION_LOCK.release()


def _handle_voice_command(player, viz, text: str, *, reset_origin="voice", expected_context=None):
    """Parse and execute one recognized voice command.

    Called by ``RuntimeManager._handle_voice_command_if_session_enabled`` and
    directly by the GUI final-confirmation reset endpoint. Handles movement,
    confirmation, cancellation, and guarded arm reset; it does not bypass the
    shared task or takeover safety gates.
    """
    text_lower = text.lower()
    accept_confirm = "confirm" in text_lower and "not" not in text_lower
    command_words = re.findall(r"[a-z0-9]+", text_lower)
    # Trajectory review has its own gate and never signals final grasp approval.
    if trajectory_confirmation_pending(player):
        if not accept_confirm:
            return "unhandled", "Trajectory confirmation accepts only confirm."
        gate = player._trajectory_confirmation
        try:
            confirm_trajectory_once(
                player, preview_id=gate.context[0], expected_context=expected_context,
            )
        except RuntimeError as exc:
            return "return_to_wake_word", str(exc)
        _set_voice_phase(player, "arm_activated")
        return "move", "Trajectory confirmed. Executing the planned trajectory."

    # Validate and normalize reset aliases before reserving a reset or cancelling a task.
    reset_arm_command = False
    if "reset" in command_words:
        reset_arm_words = {"please", "reset", "the", "arm", "psm", "psa", "psm4", "psa4", "4", "four"}
        reset_arm_command = (
            any(word in command_words for word in ("arm", "psm", "psa", "psm4", "psa4"))
            and all(word in reset_arm_words for word in command_words)
        )
        if not reset_arm_command:
            return "unhandled", "Unrecognized reset command; no movement was sent."
        text_lower = "reset arm"
        command_words = ["reset", "arm"]
    reset_during_confirmation = False
    if reset_origin not in {"voice", "gui"}:
        reset_origin = "voice"
    reset_source = f"interaction.voice_service.{reset_origin}_reset"

    if getattr(player, "_awaiting_task_confirmation", False):
        if (player._task_confirm_event.is_set() or player._task_cancel_event.is_set()
                or (get_task_flags_snapshot() or {}).get("arm_reset_requested")):
            return "return_to_wake_word", "This task confirmation is no longer pending."
        if accept_confirm:
            try:
                confirm_task_once(player, expected_context=expected_context)
            except RuntimeError as exc:
                return "return_to_wake_word", str(exc)
            _set_voice_phase(player, "arm_activated")
            return "move", "Final manipulation confirmed."
        # Reset cancels the pending final action, then continues through the
        # existing reset implementation below.
        if reset_arm_command:
            if not claim_arm_reset(
                getattr(player, "task", None),
                source=reset_source,
            ):
                message = "Arm reset has already been used for this task trial. Start a new task trial before resetting again."
                _publish_voice_gui_warning(player, message)
                print(f"{viz.status_indicator('warning', message)}" if viz is not None else message)
                _set_voice_phase(player, "wake_word")
                return "return_to_wake_word", message
            reset_during_confirmation = True
            player._tissue_directional_voice_control_active = False
            try:
                player._task_cancel_event.set()
                handed_off = _wait_for_task_reset_handoff(player)
            except Exception as exc:
                handed_off = False
                message = f"Task cancellation failed; arm reset was not started: {exc}"
            else:
                message = "Task cancellation did not finish; arm reset was not started."
            if not handed_off:
                mark_arm_reset(
                    getattr(player, "task", None),
                    "failed",
                    source=reset_source,
                    error=message,
                )
                _publish_voice_gui_warning(player, message)
                _set_voice_phase(player, "wake_word")
                return "return_to_wake_word", message
        else:
            message = "Final confirmation accepts only confirm or reset arm."
            is_directional_arm_command = bool(
                _DIRECTIONAL_VOICE_COMMAND_WORDS.intersection(command_words)
                and any(word in command_words for word in ("arm", "psm", "psa", "psm4", "psa4"))
            )
            if is_directional_arm_command:
                _publish_voice_gui_warning(player, message)
            print(f"{viz.status_indicator('warning', message)}" if viz is not None else message)
            return "unhandled", message

    if "arm" in text_lower or "psm" in text_lower or "psa" in text_lower or "jaw" in text_lower:
        intersections = _DIRECTIONAL_VOICE_COMMAND_WORDS.intersection(command_words)
        # Report ambiguity before the generic single-action guard rejects it.
        if len(intersections) > 1:
            message = "Multiple directional voice arm commands are not allowed."
            _publish_voice_gui_warning(player, message)
            print(f"{viz.status_indicator('warning', message)}" if viz is not None else message)
            return "unhandled", message
        actions = (_DIRECTIONAL_VOICE_COMMAND_WORDS | {"open", "reset"}).intersection(command_words)
        allowed_words = _DIRECTIONAL_VOICE_COMMAND_WORDS | {
            "open", "reset", "please", "move", "the", "arm", "psm", "psa",
            "psm4", "psa4", "jaw", "lift", "shift"
        }
        if len(actions) != 1 or any(word not in allowed_words for word in command_words):
            return "unhandled", "Unrecognized arm command; no movement was sent."
        is_directional_command = bool(
            intersections
        )
        if is_directional_command and not _tissue_directional_voice_control_allowed(player):
            message = (
                "Directional voice arm commands are available only after final "
                "confirmation for tissue retraction."
            )
            _publish_voice_gui_warning(player, message)
            print(f"{viz.status_indicator('warning', message)}")
            _set_voice_phase(player, "wake_word")
            return "return_to_wake_word", message
        arm_id = player.voice_player.select_arm_from_text(text_lower)
        print(f"{viz.status_indicator('info', f'Voice selected arm: {arm_id}')}")

        if str(arm_id or "").strip().lower() in ("psm4", "psa4"):
            voice_allowed, voice_warning = _check_psa4_voice_control_available()
            if not voice_allowed:
                if reset_during_confirmation:
                    mark_arm_reset(
                        getattr(player, "task", None),
                        "failed",
                        source="interaction.voice_service.psa4_preflight",
                        error=voice_warning,
                    )
                _publish_voice_gui_warning(player, voice_warning)
                print(f"{viz.status_indicator('warning', voice_warning)}")
                return "move", voice_warning

        if "reset" in text_lower or (
            "open" in command_words
            and str(getattr(player, "task", "") or "").strip().lower() in _TISSUE_TASK_NAMES
        ):
            player._tissue_directional_voice_control_active = False

        if "reset" in text_lower:
            if not reset_during_confirmation and not _task_reset_allowed(player):
                message = (
                    "Arm reset is unavailable while the task is still active. "
                    "Wait for final confirmation or task completion."
                )
                _publish_voice_gui_warning(player, message)
                print(f"{viz.status_indicator('warning', message)}")
                _set_voice_phase(player, "wake_word")
                return "return_to_wake_word", message
            if not reset_during_confirmation and not claim_arm_reset(
                getattr(player, "task", None),
                source=reset_source,
            ):
                message = "Arm reset has already been used for this task trial. Start a new task trial before resetting again."
                _publish_voice_gui_warning(player, message)
                print(f"{viz.status_indicator('warning', message)}")
                _set_voice_phase(player, "wake_word")
                return "return_to_wake_word", message
            clear_reset_motion_abort()
            if getattr(player, "task", None) in ("tissue_demo", "tissue_1"):
                proxy = player.voice_player.get_proxy_by_id(arm_id)
                if proxy is None:
                    mark_arm_reset(
                        getattr(player, "task", None),
                        "failed",
                        source="interaction.voice_service.tissue_proxy_lookup",
                        error=f"Unable to locate proxy for {arm_id}.",
                    )
                    print(f"{viz.status_indicator('error', f'Unable to locate proxy for {arm_id}.')}")
                    return "unhandled", f"Sorry, I can't find {arm_id}."
                try:
                    player.play_wav_file()
                    current_pose = read_command_cp(proxy)
                    _set_voice_phase(player, "arm_activated")
                    motion_ok, motion_result = _run_voice_motion_with_emergency_stop(
                        player, proxy, arm_id,
                        lambda: move_cp_limited(
                            proxy,
                            current_pose,
                            acc=1.0,
                            duration=1.0,
                            jaw=0.65,
                            cancel_check=is_reset_motion_aborted,
                        ),
                        1.0, "reset",
                    )
                    if not motion_ok:
                        mark_arm_reset(
                            getattr(player, "task", None), "failed",
                            source="interaction.voice_service.tissue_reset",
                            error=motion_result,
                        )
                        return "move", motion_result
                    mark_arm_reset(
                        getattr(player, "task", None),
                        "completed",
                        source="interaction.voice_service.tissue_reset",
                    )
                    print(f"{viz.status_indicator('success', 'Tissue retraction reset: jaw opened, arm released in place.')}")
                except Exception as exc:
                    mark_arm_reset(
                        getattr(player, "task", None),
                        "failed",
                        source="interaction.voice_service.tissue_reset",
                        error=exc,
                    )
                    print(f"{viz.status_indicator('warning', f'Failed to release arm for tissue retraction reset: {exc}')}")
                return "move", f"Resetting {arm_id}."

            if hasattr(player, "manipulator") and player.manipulator is not None:
                print(f"{viz.status_indicator('robot', 'Replaying trajectory backward to reset arm...')}")
                player.play_wav_file()
                _set_voice_phase(player, "arm_activated")
                motion_ok, reset_success = _run_voice_motion_with_emergency_stop(
                    player,
                    getattr(player.manipulator, "p", None),
                    arm_id,
                    lambda: player.manipulator.replay_trajectory_backward(
                        acc=1.0, duration_per_step=1.5, open_jaw_first=True
                    ),
                    1.5,
                    "reset",
                )
                if not motion_ok:
                    mark_arm_reset(
                        getattr(player, "task", None),
                        "failed",
                        source="interaction.voice_service.trajectory_reset",
                        error=reset_success,
                    )
                    return "move", reset_success
                if reset_success:
                    mark_arm_reset(
                        getattr(player, "task", None),
                        "completed",
                        source="interaction.voice_service.trajectory_reset",
                    )
                    print(f"{viz.status_indicator('success', 'Arm reset complete!')}")
                    return "move", f"Reset complete for {arm_id}."
                message = "Recorded Cartesian reset failed; no alternate reset motion was started."
                mark_arm_reset(
                    getattr(player, "task", None),
                    "failed",
                    source="interaction.voice_service.trajectory_reset",
                    error=message,
                )
                return "move", message

            proxy = player.voice_player.get_proxy_by_id(arm_id)
            if proxy is None:
                mark_arm_reset(
                    getattr(player, "task", None),
                    "failed",
                    source="interaction.voice_service.proxy_lookup",
                    error=f"Unable to locate proxy for {arm_id}.",
                )
                print(f"{viz.status_indicator('error', f'Unable to locate proxy for {arm_id}.')}")
                return "unhandled", f"Sorry, I can't find {arm_id}."

            player.p = proxy
            if not hasattr(player, "initial_pose") or player.initial_pose is None:
                try:
                    player.initial_pose = read_command_cp(proxy)
                except Exception as exc:
                    mark_arm_reset(
                        getattr(player, "task", None),
                        "failed",
                        source="interaction.voice_service.initial_pose_read",
                        error=exc,
                    )
                    print(f"{viz.status_indicator('error', f'Unable to read current pose for reset: {exc}')}")
                    return "unhandled", "Sorry, I couldn't read the current pose to reset."

            player.play_wav_file()
            _set_voice_phase(player, "arm_activated")
            motion_ok, reset_success = _run_voice_motion_with_emergency_stop(
                player,
                proxy,
                arm_id,
                lambda: reset_arm_to_initial_pose(player),
                3.0,
                "reset",
            )
            if not motion_ok:
                mark_arm_reset(
                    getattr(player, "task", None),
                    "failed",
                    source="interaction.voice_service.direct_reset",
                    error=reset_success,
                )
                return "move", reset_success
            if reset_success:
                mark_arm_reset(
                    getattr(player, "task", None),
                    "completed",
                    source="interaction.voice_service.direct_reset",
                )
                return "move", f"Resetting {arm_id}."
            mark_arm_reset(
                getattr(player, "task", None),
                "failed",
                source="interaction.voice_service.direct_reset",
            )
            return "handled", f"Attempted reset for {arm_id}."

        if arm_id:
            current_pos, current_rot = player.voice_player.read_current_pose_with_camTworld(arm_id)
            if current_pos is None or current_rot is None:
                print("Cannot read arm pose. Please try again.")
                return "unhandled", "Sorry, I couldn't read the arm pose."

            move_goal, jaw = player.voice_player.get_action_cam_frame(text_lower, current_pos, current_rot)
            if move_goal is not None:
                proxy = player.voice_player.get_proxy_by_id(arm_id)
                if proxy is not None:
                    # Reject targets outside the configured workspace before sending
                    # a directional tissue-retraction movement to the controller.
                    # CSR warning monitoring remains the fallback for controller-side
                    # joint/motion limits encountered during an executed movement.
                    target_pos = np.array([move_goal.p[0], move_goal.p[1], move_goal.p[2]])
                    current_pos_np = np.array([current_pos[0], current_pos[1], current_pos[2]])
                    is_reachable, warning_msg = player.voice_player.check_reachability(
                        target_pos, current_pos_np, arm_id
                    )
                    if not is_reachable:
                        gui_warning = (
                            f"{arm_id.upper()} Cannot perform the movement, check the arm joint states."
                            # f"{warning_msg}"
                        )
                        _publish_voice_gui_warning(player, gui_warning)
                        print(f"{viz.status_indicator('error', f'REACHABILITY CHECK FAILED: {warning_msg}')}")
                        print(f"{viz.status_indicator('error', 'Movement BLOCKED - target position is out of workspace limits.')}")
                        player.play_wav_file(
                            os.path.join(
                                os.path.dirname(__file__),
                                "..",
                                "interactable_voice",
                                "Reachedworkspa.mp3",
                            )
                        )
                        return "move", "Reached workspace limits."

                    player.play_wav_file()
                    _set_voice_phase(player, "arm_activated")
                    motion_ok, motion_result = _run_voice_motion_with_emergency_stop(
                        player, proxy, arm_id,
                        lambda: move_command_cp(proxy, move_goal, acc=1, duration=2, jaw=jaw),
                        2, "directional motion",
                    )
                    if not motion_ok:
                        return "move", motion_result
                    return "move", f"Moving {arm_id}."
                print("Arm proxy not available. Please try again.")
                return "unhandled", "Sorry, the arm proxy is not available."

            print("Skipping invalid command. Please try again.")
            return "unhandled", "Sorry, that command wasn't valid."

        print("Invalid arm selection. Please try again.")
        return "unhandled", "Sorry, I couldn't select an arm."

    # if "camera" in text_lower or "cam" in text_lower or "镜头" in text_lower or "内镜" in text_lower:
    #     moved = False
    #     for _ in range(2):
    #         current_pos, current_rot = player.voice_player.read_current_pose_by_id("PSM2")
    #         if current_pos is None or current_rot is None:
    #             print("Cannot read camera pose. Please try again.")
    #             break

    #         move_goal = player.voice_player.get_action(text_lower, current_pos, current_rot)
    #         if move_goal is not None:
    #             print(move_goal)
    #             if not moved:
    #                 player.play_wav_file()
    #                 _set_voice_phase(player, "arm_activated")
    #             player.voice_player.p2.move_cp(move_goal, acc=1, duration=3, jaw=-1.0)
    #             moved = True
    #         else:
    #             print("Skipping invalid camera command. Please try again.")

    #     if moved:
    #         return "move", "Moving the camera."
    #     return "unhandled", "Sorry, I couldn't move the camera."

    print(f"{viz.status_indicator('warning', f'Unrecognized voice command: {text}')}")
    return "unhandled", "Sorry, I didn't recognize that command."


def voice_assistant_loop(player, viz, voice_stop_event, handle_voice_command_fn):
    """Continuously listen for wake words and dispatch recognized commands.

    Started by ``RuntimeManager._start_voice_thread_if_needed``. The supplied
    ``handle_voice_command_fn`` normally points back to
    ``RuntimeManager._handle_voice_command_if_session_enabled``.
    """
    """Background thread: listen for wake word then parse a command."""
    vp = player.voice_player

    config_path = os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml")
    keyboard_enabled = True  # Default to enabled
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        keyboard_enabled = config.get("keyboard_backdoor", {}).get("enabled", True)
    except Exception:
        pass  # Use default if config can't be loaded

    keyboard = KeyboardBackdoor(default_arm="psa4") if keyboard_enabled else None

    try:
        print(f"{viz.status_indicator('loading', 'Starting voice assistant...')}")
        vp.load_oow_model()
        if keyboard_enabled:
            print(f"{viz.status_indicator('success', 'Voice assistant ready. Say the wake word or press E to begin.')}")
            print(f"{viz.status_indicator('info', 'After wake word: use voice OR keyboard (WASD/IO) for commands')}")
            keyboard.print_help()
        else:
            print(f"{viz.status_indicator('success', 'Voice assistant ready. Say the wake word to begin.')}")
            print(f"{viz.status_indicator('info', 'Keyboard backdoor is DISABLED in config.yaml')}")
    except Exception as load_err:
        print(f"{viz.status_indicator('error', f'Failed to initialize voice assistant: {load_err}')}")
        return

    def session_changed(context):
        changed = voice_stop_event.is_set() or context != voice_command_context(player)
        if changed:
            _set_voice_phase(player, "wake_word")
            print("[VOICE_SESSION] Task state changed; discard captured speech and wake again.")
        return changed

    def run_confirmation_command_session(context) -> None:
        _set_voice_phase(player, "command")
        commands = ("confirm" if trajectory_confirmation_pending(player)
                    else "confirm or reset arm")
        prompt = f"Task confirmation pending. Say {commands}."
        print(f"{viz.status_indicator('info', prompt)}")
        failed_attempt_count = 0

        def register_failed_attempt(message: str) -> bool:
            nonlocal failed_attempt_count
            failed_attempt_count += 1
            player.play_wav_file(_UNRECOGNIZED_AUDIO, block=False)
            if failed_attempt_count >= CONFIRMATION_MAX_FAILED_ATTEMPTS:
                _set_voice_phase(player, "wake_word")
                print(
                    f"{viz.status_indicator('info', 'Confirmation attempt limit reached. Say the wake word to try again.')}"
                )
                return False
            attempts_left = CONFIRMATION_MAX_FAILED_ATTEMPTS - failed_attempt_count
            print(f"{viz.status_indicator('warning', f'{message} {attempts_left} attempt(s) left.')}")
            _set_voice_phase(player, "command")
            return True

        while (
            not voice_stop_event.is_set()
            and (getattr(player, "_awaiting_task_confirmation", False)
                 or trajectory_confirmation_pending(player))
        ):
            if session_changed(context):
                return
            try:
                result = vp._listen_for_command()
            except Exception as listen_err:
                print(f"{viz.status_indicator('error', f'Confirmation listening error: {listen_err}')}")
                _set_voice_phase(player, "wake_word")
                return
            if session_changed(context):
                return

            if not result:
                if register_failed_attempt("Confirmation command timed out."):
                    continue
                return

            command_text, audio = result
            print(f"{viz.status_indicator('success', f'Confirmation command recognized: {command_text}')}")
            if vp.stream:
                try:
                    vp.stream.stop_stream()
                    vp.stream.close()
                except Exception:
                    pass
                vp.stream = None

            from safety.csrk_logger import log_behavior
            log_behavior("VOICE_COMMAND_RECEIVED", text=command_text, context="confirmation")
            command_status, _ = handle_voice_command_fn(command_text, expected_context=context)
            log_behavior("VOICE_COMMAND_RESULT", text=command_text, result=command_status)
            voice_recording.command_result(vp, command_status, command_text)
            if command_status == "move":
                # A rejected reset may also return "move". Never wait forever
                # on an unchanged confirmation flag with the microphone idle.
                if context != voice_command_context(player) and not voice_stop_event.is_set():
                    _set_voice_phase(player, "arm_activated")
                    voice_stop_event.wait(1.0)
                return
            if command_status == "return_to_wake_word":
                _set_voice_phase(player, "wake_word")
                return

            if register_failed_attempt(
                f"Confirmation command not recognized. Say {commands}."
            ):
                continue
            return

    try:
        while not voice_stop_event.is_set():
            # Expose phase for GUI status pill rendering.
            # "wake_word"     => waiting to detect the wake word
            # "command"       => wake word detected, waiting for a command
            # "arm_activated" => an arm/camera command is executing
            _set_voice_phase(player, "wake_word")
            print(f"{viz.status_indicator('loading', 'Voice assistant listening for wake word...')}")
            wake_detected = False

            if keyboard:
                keyboard.clear_queue()

            while not voice_stop_event.is_set():
                if keyboard:
                    key = keyboard.check_for_input(timeout=0.002)
                    if key == "e":
                        wake_detected = True
                        print(f"{viz.status_indicator('success', 'Wake word triggered via keyboard (E key)!')}")
                        player.play_wav_file()
                        break

                try:
                    if vp._detect_wake_word():
                        
                        from safety.csrk_logger import log_behavior
                        log_behavior("VOICE_WAKEUP_RECEIVED", context="wake_word")
                        wake_detected = True
                        print(f"{viz.status_indicator('success', 'Wake word detected!')}")
                        player.play_wav_file()
                        break
                except Exception as detect_err:
                    print(f"{viz.status_indicator('error', f'Wake word detection error: {detect_err}')}")
                    break

            if voice_stop_event.is_set() or not wake_detected:
                continue

            context = voice_command_context(player)
            if (getattr(player, "_awaiting_task_confirmation", False)
                    or trajectory_confirmation_pending(player)):
                run_confirmation_command_session(context)
                continue

            if keyboard:
                keyboard.clear_queue()
                print(f"{viz.status_indicator('info', 'Say a command or press WASD/IO keys (Q to quit waked state)...')}")
            else:
                print(f"{viz.status_indicator('info', 'Say a command...')}")
            _set_voice_phase(player, "command")

            command_status = "unhandled"
            failed_command_attempts = 0

            def register_failed_command_attempt(message: str) -> bool:
                nonlocal failed_command_attempts
                failed_command_attempts += 1
                player.play_wav_file(_UNRECOGNIZED_AUDIO, block=False)
                if failed_command_attempts >= CONFIRMATION_MAX_FAILED_ATTEMPTS:
                    _set_voice_phase(player, "wake_word")
                    print(
                        f"{viz.status_indicator('info', 'Command attempt limit reached. Say the wake word to try again.')}"
                    )
                    return False
                attempts_left = CONFIRMATION_MAX_FAILED_ATTEMPTS - failed_command_attempts
                print(f"{viz.status_indicator('warning', f'{message} {attempts_left} attempt(s) left.')}")
                _set_voice_phase(player, "command")
                return True

            while not voice_stop_event.is_set() and command_status != "move":
                if session_changed(context):
                    break
                if keyboard:
                    key = keyboard.check_for_input(timeout=0.02)
                    if key:
                        if key == "q":
                            print(f"{viz.status_indicator('info', 'Quitting waked state. Returning to wake word detection...')}")
                            keyboard.clear_queue()
                            break

                        cmd = keyboard.key_to_command(key)
                        if cmd:
                            print(f"{viz.status_indicator('success', f'Keyboard input: [{key.upper()}] → {cmd}')}")
                            player.play_wav_file()
                            if session_changed(context):
                                break
                            command_status, _ = handle_voice_command_fn(cmd, expected_context=context)
                            if command_status == "move":
                                print(f"{viz.status_indicator('success', 'Keyboard command executed. Returning to wake word detection...')}")
                                keyboard.clear_queue()
                                _set_voice_phase(player, "wake_word")
                                break
                            elif command_status == "return_to_wake_word":
                                print(f"{viz.status_indicator('warning', 'Command blocked. Returning to wake word detection...')}")
                                keyboard.clear_queue()
                                _set_voice_phase(player, "wake_word")
                                break
                            elif command_status == "handled":
                                print(f"{viz.status_indicator('info', 'Keyboard command processed.')}")
                                command_status = "unhandled"
                                _set_voice_phase(player, "wake_word")
                                break
                            else:
                                print(f"{viz.status_indicator('warning', 'Keyboard command not recognized.')}")
                                command_status = "unhandled"
                                _set_voice_phase(player, "command")
                                continue

                try:
                    result = vp._listen_for_command()
                except Exception as listen_err:
                    print(f"{viz.status_indicator('error', f'Command listening error: {listen_err}')}")
                    break
                if session_changed(context):
                    break
                if result:
                    command_text, audio = result
                    print(f"{viz.status_indicator('success', f'Command recognized: {command_text}')}")
                    if vp.stream:
                        try:
                            vp.stream.stop_stream()
                            vp.stream.close()
                        except Exception:
                            pass
                        vp.stream = None

                    from safety.csrk_logger import log_behavior
                    log_behavior("VOICE_COMMAND_RECEIVED", text=command_text, context="voice_control")
                    command_status, _ = handle_voice_command_fn(command_text, expected_context=context)
                    log_behavior("VOICE_COMMAND_RESULT", text=command_text, result=command_status)
                    voice_recording.command_result(vp, command_status, command_text)
                    if command_status == "return_to_wake_word":
                        print(f"{viz.status_indicator('warning', 'Command blocked. Returning to wake word detection...')}")
                        _set_voice_phase(player, "wake_word")
                        break
                    if command_status == "unhandled":
                        if register_failed_command_attempt("Command did not match any action."):
                            continue
                        break
                    if command_status == "handled":
                        print(f"{viz.status_indicator('info', 'Command processed. Awaiting further instructions...')}")
                        command_status = "unhandled"
                        # After a valid command is processed, go back to wake-word waiting.
                        _set_voice_phase(player, "wake_word")
                        break
                    if command_status == "move" and audio is not None:
                        # After action performed, go back to wake-word waiting.
                        _set_voice_phase(player, "wake_word")
                else:
                    if register_failed_command_attempt("Command timed out."):
                        continue
                    break
    except Exception as e:
        print(f"{viz.status_indicator('error', f'Voice assistant error: {e}')}")
        try:
            player._voice_assistant_phase = "disabled"
        except Exception:
            pass
        voice_stop_event.set()
        return
    finally:
        if keyboard:
            keyboard.stop_listener()
        if vp.stream:
            try:
                vp.stream.stop_stream()
                vp.stream.close()
            except Exception:
                pass
            vp.stream = None
        try:
            player._voice_assistant_phase = "disabled"
        except Exception:
            pass

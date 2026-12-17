import select
import os
import sys
import time
from typing import Optional

from audio_playback import play_prerecorded_audio
from task_status_flags import (
    mark_final_confirmation_requested,
    mark_final_confirmation_resolved,
)
from visualizer import viz


def get_task_confirmation_pose_audio_path() -> str:
    """Same clip as trajectory planning: plays while waiting for confirm/cancel (voice or GUI)."""
    return os.path.normpath(
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "interactable_voice",
                "IHaveReachedTheTargetPosition2.mp3",
            )
        )
    )


def confirm_execution(
    task_name: str,
    confirm_fn=None,
    tts_prompt: Optional[str] = None,
    audio_prompt_path: Optional[str] = None,
    audio_confirmation_path: Optional[str] = None,
) -> bool:
    """
    Ask for yes/no confirmation.
    Prefer external callback, otherwise use terminal fallback.
    """
    mark_final_confirmation_requested(
        None,
        task_name,
        source="safety.confirmation.confirm_execution",
    )
    try:
        if callable(confirm_fn):
            confirmed = bool(confirm_fn(task_name))
            if confirmed: 
                if audio_confirmation_path:
                    ap = os.path.normpath(os.path.abspath(audio_confirmation_path))
                    play_prerecorded_audio(ap, block=False)
            mark_final_confirmation_resolved(
                None,
                task_name,
                "confirmed" if confirmed else "cancelled",
                source="safety.confirmation.confirm_execution.confirm_fn",
            )
            return confirmed
    except Exception as exc:
        print(f"{viz.status_indicator('error', f'Confirmation callback failed; cancelling: {exc}')}")
        mark_final_confirmation_resolved(
            None,
            task_name,
            "confirmation_error_cancelled",
            source="safety.confirmation.confirm_execution.confirm_fn",
        )
        return False

    if audio_prompt_path:
        ap = os.path.normpath(os.path.abspath(audio_prompt_path))
        play_prerecorded_audio(ap, block=False)

    if tts_prompt:
        print(tts_prompt)
    print(f"{viz.status_indicator('info', 'Confirm: type y and Enter. Cancel: type n and Enter.')}")
    while True:
        try:
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
        except Exception:
            r = []
        if not r:
            continue
        line = sys.stdin.readline()
        if line == "":
            mark_final_confirmation_resolved(
                None,
                task_name,
                "stdin_eof_cancelled",
                source="safety.confirmation.confirm_execution.terminal",
            )
            return False
        ans = line.strip().lower()
        if ans == "confirm":
            mark_final_confirmation_resolved(
                None,
                task_name,
                "confirmed",
                source="safety.confirmation.confirm_execution.terminal",
            )
            if audio_confirmation_path:
                ap = os.path.normpath(os.path.abspath(audio_confirmation_path))
                play_prerecorded_audio(ap, block=False)
            return True
        if ans in ("n", "no", "cancel", "abort", "stop", "quit"):
            mark_final_confirmation_resolved(
                None,
                task_name,
                "cancelled",
                source="safety.confirmation.confirm_execution.terminal",
            )
            return False
        print(f"{viz.status_indicator('warning', f'Unrecognized input: {ans!r}. Type y/n.')}")


def wait_for_player_task_confirmation(player, task_name: str) -> bool:
    """Player-level confirmation flow using voice events plus terminal fallback."""
    cfg = player._load_task_confirmation_config()
    if not cfg.get("enabled", True):
        return True

    prompt = cfg.get(
        "prompt",
        "I have planned the trajectory. Waiting for your confirmation.",
    )
    prompt = str(prompt).replace("{task}", str(task_name))
    _ = prompt
    timeout_s = float(cfg.get("timeout_seconds", 0) or 0)
    player._task_confirm_event.clear()
    player._task_cancel_event.clear()
    player._awaiting_task_confirmation = True
    mark_final_confirmation_requested(
        getattr(player, "task", None),
        task_name,
        source="safety.confirmation.wait_for_player_task_confirmation",
    )
    try:
        print(f"{viz.status_indicator('info', 'Trajectory planned and visualized.')}")
        print(
            f"{viz.status_indicator('info', 'Confirm to execute: say wake word then *confirm*, or type y and press Enter.')}"
        )
        print(f"{viz.status_indicator('info', 'Cancel: say wake word then *cancel*, or type n and press Enter.')}")
        # Non-blocking: same mechanism as trajectory "IHavePlanned..." in main.py (playsound / mpv/ffplay).
        player.play_wav_file(get_task_confirmation_pose_audio_path(), block=False)

        start_t = time.time()
        stdin_eof_seen = False
        while True:
            if player._task_confirm_event.is_set():
                mark_final_confirmation_resolved(
                    getattr(player, "task", None),
                    task_name,
                    "confirmed",
                    source="safety.confirmation.wait_for_player_task_confirmation",
                )
                return True
            if player._task_cancel_event.is_set():
                mark_final_confirmation_resolved(
                    getattr(player, "task", None),
                    task_name,
                    "cancelled",
                    source="safety.confirmation.wait_for_player_task_confirmation",
                )
                return False

            try:
                r, _, _ = select.select([sys.stdin], [], [], 0.1)
            except Exception:
                r = []
            if r:
                line = sys.stdin.readline()
                if line == "":
                    if not stdin_eof_seen:
                        stdin_eof_seen = True
                        print(
                            f"{viz.status_indicator('info', 'stdin closed; waiting for voice or GUI task confirmation.')}"
                        )
                    time.sleep(0.1)
                    continue
                ans = line.strip().lower()
                if ans == "confirm":
                    mark_final_confirmation_resolved(
                        getattr(player, "task", None),
                        task_name,
                        "confirmed",
                        source="safety.confirmation.wait_for_player_task_confirmation.terminal",
                    )
                    return True
                if ans in ("n", "no", "cancel", "abort", "stop", "quit"):
                    mark_final_confirmation_resolved(
                        getattr(player, "task", None),
                        task_name,
                        "cancelled",
                        source="safety.confirmation.wait_for_player_task_confirmation.terminal",
                    )
                    return False
                print(f"{viz.status_indicator('warning', f'Unrecognized input: {ans!r}. Type y/n.')}")

            if timeout_s > 0 and (time.time() - start_t) >= timeout_s:
                print(f"{viz.status_indicator('warning', 'Confirmation timed out; cancelling task.')}")
                mark_final_confirmation_resolved(
                    getattr(player, "task", None),
                    task_name,
                    "timeout_cancel",
                    source="safety.confirmation.wait_for_player_task_confirmation",
                )
                return False
    finally:
        player._awaiting_task_confirmation = False

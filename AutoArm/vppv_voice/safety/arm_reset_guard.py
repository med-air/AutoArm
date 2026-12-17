"""Serialize reset and task transitions without relying on per-task flags."""

import threading
from contextlib import contextmanager


class ArmResetBusy(RuntimeError):
    pass


_GATE = threading.RLock()
_STATE_LOCK = threading.Lock()
_IDLE = threading.Event()
_IDLE.set()
_USERS = 0


def arm_reset_in_progress():
    return not _IDLE.is_set()


def wait_for_arm_reset_idle(timeout_sec):
    return _IDLE.wait(max(0.0, float(timeout_sec)))


def retain_reset_worker():
    """Register before dispatch; release only when the physical worker exits."""
    global _USERS
    with _STATE_LOCK:
        _USERS += 1
        _IDLE.clear()

    def release():
        global _USERS
        with _STATE_LOCK:
            _USERS -= 1
            if not _USERS:
                _IDLE.set()

    return release


@contextmanager
def task_transition():
    # Keep the check and mutation atomic against a new GUI/voice reset.
    if not _GATE.acquire(blocking=False):
        raise ArmResetBusy("An arm reset or task transition is running. Please wait.")
    try:
        if arm_reset_in_progress():
            raise ArmResetBusy("Arm reset is still running. Wait for it to finish.")
        yield
    finally:
        _GATE.release()


@contextmanager
def arm_reset_operation():
    with task_transition():
        release = retain_reset_worker()
        try:
            yield
        finally:
            release()

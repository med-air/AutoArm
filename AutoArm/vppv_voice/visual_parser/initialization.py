"""Bounded initialization bookkeeping, independent of robot motion."""

import threading
import time


class InitialDepthCache:
    """Reuse native depth only for the identical captured stereo-pair object."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pair = None
        self._depth = None

    def get(self, pair, calculate, is_current):
        while not self._lock.acquire(timeout=.1):
            if not is_current():
                raise RuntimeError("Task initialization was cancelled or its captured frame changed.")
        try:
            if pair is None or not is_current():
                raise RuntimeError("Task initialization was cancelled or its captured frame changed.")
            if self._pair is pair:
                return self._depth
            depth = calculate()
            # CUDA inference cannot be interrupted safely. Discard a late result
            # instead of publishing it into a cancelled or newer task.
            if not is_current():
                raise RuntimeError("Task initialization was cancelled or its captured frame changed.")
            self._pair, self._depth = pair, depth
            return depth
        finally:
            self._lock.release()


class InitializationProgress:
    def __init__(self):
        self._lock = threading.Lock()
        self._status = {}

    def set(self, stage, message):
        now = time.monotonic()
        with self._lock:
            previous = self._status
            self._status = {"task_initialization_stage": stage,
                            "task_initialization_message": message,
                            "task_initialization_stage_started": now}
        # Best-effort queued logging; no disk I/O on the inference thread.
        try:
            from safety.csrk_logger import log_behavior
            log_behavior("TASK_INITIALIZATION_STAGE", stage=stage, message=message,
                         previous_stage=previous.get("task_initialization_stage"),
                         previous_duration_s=round(now - previous.get("task_initialization_stage_started", now), 3))
        except Exception:
            pass

    def status(self):
        with self._lock:
            status = dict(self._status)
        if status:
            status["task_initialization_stage_elapsed_s"] = round(
                time.monotonic() - status["task_initialization_stage_started"], 1)
        return status

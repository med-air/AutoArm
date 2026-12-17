"""Task-side Hold monitoring using the existing supervisor's flag snapshot."""

import threading

from safety.motion_watchdog import MotionStopWatchdog, takeover_stop_reason


class TaskStopWatchdog:
    """Monitor beside the task; never move task execution to an untracked thread.

    ``request_stop`` must latch cancellation and submit Hold without reading DDS
    or building GUI status. Its boolean result means submission, not physical stop.
    """

    def __init__(self, read_flags, request_stop, *, interval=0.05, stop_reason_check=None):
        self._read_flags = read_flags
        self._stop_reason_check = stop_reason_check
        self._monitor = MotionStopWatchdog(self._stop_reason, request_stop, interval=interval)
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name="TaskStopWatchdog", daemon=True)

    @property
    def reason(self):
        return self._monitor.reason

    @property
    def hold_sent(self):
        return self._monitor.hold_sent

    def check(self):
        return self._monitor.check()

    def is_alive(self):
        return self._thread.is_alive()

    def _stop_reason(self):
        try:
            reason = takeover_stop_reason(self._read_flags())
            if reason:
                return reason
            if self._stop_reason_check is not None:
                return self._stop_reason_check()
        except Exception as exc:
            return f"Task watchdog cannot read safety flags: {exc}"
        return None

    def start(self):
        if self.check():
            raise RuntimeError(f"Task motion blocked: {self.reason}")
        self._thread.start()

    def _run(self):
        if not self._monitor.watch_until(self._done.is_set, wait=self._done.wait):
            # Retain ownership until the task unwinds, including confirmation.
            self._done.wait()

    def close(self, timeout=1.0):
        self._done.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=timeout)
        return not self.is_alive()

"""Shared stop detection and monitoring; callers own motion and thread lifetime."""

import threading
import time


def takeover_stop_reason(flags, *, include_control_flags=True):
    """Interpret a flag snapshot; callers choose when control handoffs apply."""
    if flags.get("emergency_stop"):
        return flags.get("emergency_reason") or "Emergency stop is active."
    if not include_control_flags:
        return None
    if flags.get("arm4_under_control"):
        return "PSA4 is under surgeon control during task execution."
    if flags.get("swappable_arm3"):
        return "Surgeon requested the PSA3-to-PSA4 control handoff."
    return None


def csr_stop_reason(warning, arm_id, started_at):
    """Only controller warnings for this arm and this motion can stop it."""
    if (not warning.get("active")
            or str(warning.get("arm_id") or "").lower() != str(arm_id).lower()
            or float(warning.get("received_monotonic") or 0.0) < started_at):
        return None
    return str(warning.get("reason") or "CSR controller warning.")


class MotionStopWatchdog:
    """Run in the caller or a caller-owned monitor thread; never launch motion."""

    def __init__(self, read_reason, request_stop, *, interval=0.01):
        self._read_reason = read_reason
        self._request_stop = request_stop
        self.interval = interval
        self.reason = None
        self.hold_sent = False
        self._check_lock = threading.Lock()

    def check(self):
        """Latch the first stop reason and submit Hold, with bounded retries."""
        # The owner may be unwinding while the monitor is still submitting Hold.
        # Do not join a possibly blocked controller write at the task boundary.
        if self.reason is not None:
            return True
        with self._check_lock:
            if self.reason is not None:
                return True
            try:
                reason = self._read_reason()
            except Exception as exc:
                reason = f"Motion watchdog cannot read safety state: {exc}"
            if not reason:
                return False
            self.reason = str(reason)
            for attempt in range(3):
                try:
                    self.hold_sent = bool(self._request_stop(self.reason))
                except Exception as exc:
                    print(f"[MOTION_WATCHDOG] stop attempt={attempt + 1} failed: {exc}", flush=True)
                if self.hold_sent:
                    break
                if attempt < 2:
                    time.sleep(self.interval)
            if not self.hold_sent:
                print("[MOTION_WATCHDOG] Hold submission failed; stopping is unconfirmed.", flush=True)
            return True

    def watch_until(self, finished, *, wait=time.sleep):
        """Return False on a stop request; the owner decides how to unwind."""
        while not finished():
            if self.check():
                return False
            wait(self.interval)
        return self.reason is None

"""Optional, passive pairing of browser mouse presses and pedal-state edges.

Robot callbacks only enqueue samples. No robot commands, GUI navigation, or disk
operations run on the callback path. All times used for pairing are mapped to
the backend's monotonic clock.
"""

import copy
import json
import math
from pathlib import Path
import queue
import threading
import time
import uuid


class InputTimingRecorder:
    def __init__(self, directory=None, *, clock=time.monotonic, background=True):
        self.directory = Path(directory or Path(__file__).resolve().parents[2] / "logs" / "input_timing")
        self.clock = clock
        self.background = background
        self.lock = threading.Lock()
        self.events = queue.Queue(maxsize=256)
        self.enabled = threading.Event()
        self.data_loss = threading.Event()
        self.shutdown = threading.Event()
        self.worker = None
        self.trial = None
        self.seen_mouse = set()

    def start(self, timeout_seconds=15.0):
        timeout_seconds = float(timeout_seconds)
        if not math.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 120:
            raise ValueError("timeout_seconds must be between 1 and 120")
        with self.lock:
            if self.trial and self.trial["status"] in {"awaiting_browser", "ready"}:
                raise ValueError("A timing trial is already active")
            trial_id = uuid.uuid4().hex
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / (trial_id + ".jsonl")
            trial = dict(
                trial_id=trial_id, status="awaiting_browser", timeout_seconds=timeout_seconds,
                requested_monotonic_ms=self.clock() * 1000, requested_unix=time.time(),
                log_path=str(path), pedal=None, mouse=None, mouse_minus_pedal_ms=None,
                persisted=False, persistence_error=None,
                measurement="browser_pointerdown_vs_local_pedal_state_callback",
            )
            # File creation is on the API path, never the robot callback.
            path.write_text(json.dumps(dict(event="trial_requested", **trial)) + "\n")
            self.trial = trial
            self.seen_mouse.clear()
            self.data_loss.clear()
            self.enabled.clear()
            if self.background and (self.worker is None or not self.worker.is_alive()):
                self.worker = threading.Thread(target=self._run, name="InputTimingRecorder", daemon=True)
                self.worker.start()
            return copy.deepcopy(trial)

    def ready(self, trial_id, client_id, offset_ms, uncertainty_ms, rect, viewport, page):
        if not all(math.isfinite(v) for v in (offset_ms, uncertainty_ms)) or not 0 <= uncertainty_ms <= 500:
            raise ValueError("Invalid clock calibration; retry with round-trip time below 1 second")
        if not rect or not all(math.isfinite(rect.get(k, float('nan'))) for k in ("left", "top", "right", "bottom")):
            raise ValueError("Emergency-stop button bounds are unavailable")
        if rect["right"] <= rect["left"] or rect["bottom"] <= rect["top"]:
            raise ValueError("Emergency-stop button must be visible")
        with self.lock:
            trial = self.trial
            if not trial or trial["trial_id"] != trial_id or trial["status"] != "awaiting_browser":
                raise ValueError("Trial is no longer waiting for a browser")
            now = self.clock() * 1000
            trial.update(status="ready", client_id=client_id, browser_offset_ms=offset_ms,
                         clock_uncertainty_ms=uncertainty_ms, original_stop_rect=rect,
                         original_viewport=viewport, original_page=page,
                         armed_monotonic_ms=now, deadline_monotonic_ms=now + trial["timeout_seconds"] * 1000)
            self.enabled.set()
            self._enqueue(dict(event="trial_ready", trial_id=trial_id, details=copy.deepcopy(trial)))
            return copy.deepcopy(trial)

    def status(self):
        with self.lock:
            return copy.deepcopy(self.trial) if self.trial else {"status": "idle"}

    def cancel(self, trial_id):
        self._enqueue(dict(event="cancel", trial_id=trial_id))

    def _enqueue(self, event):
        try:
            self.events.put_nowait(event)
        except queue.Full:
            self.data_loss.set()

    def observe_pedal_state(self, arm_index, previous, current, observed_mono, observed_unix):
        """Enqueue raw rising edges even if stop/AI-control flags are already off."""
        if not self.enabled.is_set() or not previous:
            return
        fields = [("is_cam_arm", "camera")]
        if arm_index == 2:
            fields.append(("is_swappable", "psa3_to_psa4_swap"))
        if arm_index == 3:
            fields.append(("is_under_control", "psa4_under_control"))
        for field, signal in fields:
            if previous.get(field) is False and current.get(field) is True:
                self._enqueue(dict(event="pedal", monotonic_ms=observed_mono * 1000,
                                   observed_unix=observed_unix, arm="psa" + str(arm_index + 1),
                                   signal=signal, field=field))

    def mouse(self, trial_id, client_id, payload):
        if not all(math.isfinite(payload[key]) for key in ("browser_press_ms", "listener_delay_ms", "x", "y")):
            raise ValueError("Mouse timestamps and coordinates must be finite")
        self._enqueue(dict(event="mouse", trial_id=trial_id, client_id=client_id,
                           received_monotonic_ms=self.clock() * 1000, **payload))

    def _write(self, path, event):
        try:
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            return None
        except Exception as exc:
            return str(exc)

    def process_pending(self):
        """Drain samples and expire trials; called only by the recording worker."""
        writes = []
        with self.lock:
            trial = self.trial
            if trial is None:
                return
            while True:
                try:
                    event = self.events.get_nowait()
                except queue.Empty:
                    break
                if event.get("trial_id", trial["trial_id"]) != trial["trial_id"]:
                    continue
                if event["event"] == "trial_ready":
                    writes.append(event)
                    continue
                if trial["status"] not in {"ready", "awaiting_browser"}:
                    continue
                if event["event"] == "cancel":
                    trial["status"] = "cancelled"
                    continue
                if trial["status"] != "ready":
                    continue
                if event["event"] == "mouse":
                    if event["client_id"] != trial["client_id"] or event["event_id"] in self.seen_mouse:
                        continue
                    if len(self.seen_mouse) >= 256:
                        self.data_loss.set()
                        continue
                    self.seen_mouse.add(event["event_id"])
                    event["monotonic_ms"] = event["browser_press_ms"] + trial["browser_offset_ms"]
                    event["clock_uncertainty_ms"] = trial["clock_uncertainty_ms"]
                stamp = event["monotonic_ms"]
                if not trial["armed_monotonic_ms"] <= stamp <= trial["deadline_monotonic_ms"]:
                    continue
                event["trial_id"] = trial["trial_id"]
                writes.append(event)
                eligible = event["event"] == "pedal" or event.get("target_kind") in {"stop_control", "original_stop_area"}
                field = event["event"]
                if eligible and (trial[field] is None or stamp < trial[field]["monotonic_ms"]):
                    trial[field] = copy.deepcopy(event)

            now = self.clock() * 1000
            if trial["status"] == "ready":
                if trial["pedal"] and trial["mouse"]:
                    trial["status"] = "complete"
                    trial["mouse_minus_pedal_ms"] = trial["mouse"]["monotonic_ms"] - trial["pedal"]["monotonic_ms"]
                    delta = trial["mouse_minus_pedal_ms"]
                    trial["ordering"] = ("within_clock_uncertainty" if abs(delta) <= trial["clock_uncertainty_ms"]
                                         else "mouse_later" if delta > 0 else "pedal_later")
                # Allow two seconds for a press captured before the deadline to upload.
                elif now >= trial["deadline_monotonic_ms"] + 2000:
                    trial["status"] = "timed_out"
            elif trial["status"] == "awaiting_browser" and now >= trial["requested_monotonic_ms"] + 30000:
                trial["status"] = "browser_unavailable"
            terminal = trial["status"] not in {"ready", "awaiting_browser"}
            if terminal and not trial.get("finalized"):
                self.enabled.clear()
                trial["finalized"] = True
                trial["data_loss"] = self.data_loss.is_set()
                if trial["data_loss"]:
                    trial.update(status="invalid_data_loss", mouse_minus_pedal_ms=None, ordering=None)
                trial["missing"] = [key for key in ("pedal", "mouse") if trial[key] is None]
                result = dict(event="trial_result", **copy.deepcopy(trial))
                result.pop("persisted")  # Completion of this write is reported by /status.
                writes.append(result)
            path, trial_id = trial["log_path"], trial["trial_id"]
        # Slow/unavailable disks never hold the state lock or delay robot callbacks.
        for event in writes:
            error = self._write(path, event)
            with self.lock:
                if self.trial["trial_id"] == trial_id:
                    if error:
                        self.trial["persistence_error"] = error
                    if event["event"] == "trial_result":
                        self.trial["persisted"] = not self.trial["persistence_error"]

    def _run(self):
        while not self.shutdown.wait(0.02 if self.enabled.is_set() else 0.5):
            self.process_pending()


recorder = InputTimingRecorder()

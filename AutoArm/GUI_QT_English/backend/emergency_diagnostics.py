"""Read-only clearance tracing; never acquire robot/runtime locks or cancel work."""

from contextlib import contextmanager
import sys
import threading
import time
import traceback
import uuid

from safety.csrk_logger import log_action


_local = threading.local()


def request_id(value=None):
    # Browser input is only a correlation label, never a path or command.
    return "".join(c for c in str(value or uuid.uuid4().hex)[:100]
                   if c.isalnum() or c in "-_.") or uuid.uuid4().hex


def event(identifier, stage, **fields):
    try:
        log_action("EMERGENCY_DIAG", request_id=identifier, stage=stage,
                   thread=threading.current_thread().name,
                   thread_id=threading.get_ident(), **fields)
    except Exception:
        pass


class Trace:
    def __init__(self, identifier, scope, *, thresholds=(10.0, 30.0)):
        self.identifier = identifier
        self.scope = scope
        self.started = time.monotonic()
        self.stage_started = self.started
        self.current_stage = "entered"
        self.owner_id = threading.get_ident()
        self.done = threading.Event()
        event(identifier, "entered", scope=scope)
        try:
            threading.Thread(target=self._watch, args=(thresholds,),
                             name="emergency-diag", daemon=True).start()
        except Exception as exc:
            event(identifier, "diagnostic_watch_failed", scope=scope, error=str(exc))

    def stage(self, name, **fields):
        now = time.monotonic()
        previous = self.current_stage
        previous_elapsed = now - self.stage_started
        self.current_stage = name
        self.stage_started = now
        event(self.identifier, name, scope=self.scope, elapsed_sec=round(now - self.started, 3),
              previous_stage=previous, previous_stage_sec=round(previous_elapsed, 3), **fields)

    def finish(self, outcome):
        self.done.set()
        self.stage(outcome)

    def _watch(self, thresholds):
        for threshold in thresholds:
            if self.done.wait(max(0.0, threshold - (time.monotonic() - self.started))):
                return
            self.dump_stacks()

    def dump_stacks(self):
        try:
            event(self.identifier, "stalled", scope=self.scope, waiting_stage=self.current_stage,
                  elapsed_sec=round(time.monotonic() - self.started, 3), owner_id=self.owner_id)
            frames = sys._current_frames()
            for thread in threading.enumerate():
                frame = frames.get(thread.ident)
                if frame is None or thread.ident == threading.get_ident():
                    continue
                # Locations only: do not capture locals, payloads, or hardware state.
                stack = " | ".join(f"{item.filename}:{item.lineno}:{item.name}"
                                   for item in traceback.extract_stack(frame, limit=24))
                event(self.identifier, "thread_stack", scope=self.scope,
                      waiting_stage=self.current_stage, target_thread=thread.name,
                      target_id=thread.ident, stack=stack)
        except Exception as exc:
            event(self.identifier, "stack_capture_failed", scope=self.scope, error=str(exc))


@contextmanager
def worker_trace(identifier):
    previous = getattr(_local, "trace", None)
    trace = Trace(identifier, "worker")
    _local.trace = trace
    try:
        yield trace
    finally:
        trace.finish("worker_exited")
        _local.trace = previous


def stage(name, **fields):
    trace = getattr(_local, "trace", None)
    if trace is not None:
        trace.stage(name, **fields)

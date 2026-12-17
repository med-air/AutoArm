"""Demand-driven, bounded JPEG production outside HTTP request workers."""

import threading
import time


class LatestFrameCache:
    def __init__(self, producer, generation, *, max_age=0.15, interval=1.0 / 30.0):
        self.producer = producer
        self.generation = generation
        self.max_age = max_age
        self.interval = interval
        self._lock = threading.Lock()
        self._requests = {}
        self._frames = {}
        self._thread = None
        self._stop = threading.Event()

    def get(self, key):
        now = time.monotonic()
        generation = self.generation()
        with self._lock:
            self._requests[key] = now
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="gui-jpeg-cache", daemon=True)
                self._thread.start()
            cached = self._frames.get(key)
        if cached and cached[0] is generation and now - cached[1] < self.max_age:
            return cached[2]
        raise RuntimeError("Fresh camera image unavailable.")

    def _run(self):
        while not self._stop.is_set():
            cycle_started = time.monotonic()
            with self._lock:
                now = time.monotonic()
                self._requests = {key: stamp for key, stamp in self._requests.items() if now - stamp < 2.0}
                self._frames = {key: value for key, value in self._frames.items() if key in self._requests}
                keys = tuple(self._requests)
            for key in keys:
                generation = self.generation()
                started = time.monotonic()
                try:
                    frame = self.producer(key)
                except Exception:
                    continue
                # Slow work and frames from a replaced runtime must never appear fresh.
                if self.generation() is generation and time.monotonic() - started < self.max_age:
                    with self._lock:
                        self._frames[key] = (generation, started, frame)
            # Include JPEG work in the frame budget; never overlap producers.
            self._stop.wait(max(0.001, self.interval - (time.monotonic() - cycle_started)))

    def stop(self):
        self._stop.set()

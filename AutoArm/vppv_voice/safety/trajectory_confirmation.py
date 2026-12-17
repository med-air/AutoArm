"""One explicit approval per trajectory preview, independent of final grasp."""

import threading
import uuid


class TrajectoryConfirmationGate:
    def __init__(self):
        self.lock = threading.RLock()
        self.event = threading.Event()
        self._preview_id = None
        self._decision = False

    @property
    def context(self):
        with self.lock:
            return self._preview_id, self._decision

    @property
    def pending(self):
        with self.lock:
            return self._preview_id is not None and self._decision is None

    def open(self):
        with self.lock:
            self._preview_id = uuid.uuid4().hex
            self._decision = None
            self.event.clear()
            return self._preview_id

    def _resolve(self, preview_id, accepted):
        with self.lock:
            if not preview_id or preview_id != self._preview_id or not self.pending:
                raise RuntimeError("This trajectory preview is no longer waiting for confirmation.")
            self._decision = accepted
            self.event.set()

    def confirm(self, preview_id):
        self._resolve(preview_id, True)

    def reject(self, preview_id):
        self._resolve(preview_id, False)

    def cancel(self):
        with self.lock:
            self._decision = False
            self.event.set()

    def reset(self):
        with self.lock:
            self._preview_id = None
            self.cancel()

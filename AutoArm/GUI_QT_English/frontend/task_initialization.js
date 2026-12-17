/* Wait for the stereo snapshot captured after the initialization button. */
(function (root) {
  'use strict';
  async function waitForPicker({ clientRunId, signal, onStatus = () => {} }, env = {}) {
    const request = env.fetch || fetch;
    const pause = env.pause || (ms => new Promise(resolve => setTimeout(resolve, ms)));
    const controller = new AbortController();
    const abort = () => controller.abort();
    signal?.addEventListener('abort', abort, { once: true });
    if (signal?.aborted) controller.abort();
    // First initialization can include loading the segmentation backend.
    const timeout = setTimeout(abort, 120000);
    try {
      for (;;) {
        if (controller.signal.aborted) throw new Error('Stereo capture cancelled or timed out.');
        const res = await request('/api/status', { cache: 'no-store', signal: controller.signal });
        if (!res.ok) throw new Error(`Unable to check stereo capture (${res.status}).`);
        const status = await res.json();
        if (controller.signal.aborted) throw new Error('Stereo capture cancelled or timed out.');
        if (status.runtime_task_client_id && status.runtime_task_client_id !== clientRunId) {
          throw new Error('Task selection changed while capturing the frame.');
        }
        onStatus(status);
        if (status.task_point_picker_error || status.task_flags?.task_failed || status.state === 'error' || status.state === 'emergency_stop') {
          throw new Error(status.task_point_picker_error || status.message || 'Stereo capture failed.');
        }
        if (status.task_point_picker_active && status.task_point_picker_has_frame) return status;
        await pause(100);
      }
    } finally {
      clearTimeout(timeout);
      signal?.removeEventListener('abort', abort);
    }
  }
  const api = { waitForPicker };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.TaskInitialization = api;
})(typeof window !== 'undefined' ? window : globalThis);

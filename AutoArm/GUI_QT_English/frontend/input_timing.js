/* Passive trial recorder. Never dispatches stop commands or changes routes. */
(() => {
  'use strict';
  const clientId = `input-timing-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  let active = null;
  let polling = false;
  let uploading = false;
  let sequence = 0;
  const pending = [];
  window.__INPUT_TIMING_EVENTS__ = [];

  async function request(path, body) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 2000);
    try {
      const response = await fetch(`/api/input-timing/${path}`, {
        method: body === undefined ? 'GET' : 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body),
        cache: 'no-store', signal: controller.signal,
      });
      if (!response.ok) throw new Error(`Timing ${path}: HTTP ${response.status}`);
      return await response.json();
    } finally {
      clearTimeout(timeout);
    }
  }

  async function arm(trial) {
    const button = document.querySelector('.ebar-stop');
    if (!button) return;
    const bounds = button.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) return;
    const rect = { left: bounds.left, top: bounds.top, right: bounds.right, bottom: bounds.bottom };
    const viewport = { width: window.innerWidth, height: window.innerHeight };
    const page = window.location.hash;
    let best = null;
    for (let i = 0; i < 5; i += 1) {
      const before = performance.now();
      const sample = await request('clock');
      const after = performance.now();
      const rtt = after - before;
      if (!best || rtt < best.rtt) best = { rtt, offset: sample.monotonic_ms - (before + after) / 2 };
    }
    if (window.location.hash !== page || viewport.width !== window.innerWidth || viewport.height !== window.innerHeight) return;
    active = await request('ready', {
      trial_id: trial.trial_id, client_id: clientId, offset_ms: best.offset,
      uncertainty_ms: best.rtt / 2, rect, viewport, page,
    });
    console.info('[INPUT_TIMING_READY]', active);
  }

  async function flush() {
    if (uploading || !pending.length) return;
    uploading = true;
    try {
      while (pending.length) {
        await request('mouse', pending[0]);
        pending.shift();
      }
    } catch (error) {
      // Retry the original time and ID, so an upload retry is not another press.
      console.warn('[INPUT_TIMING_UPLOAD_RETRY]', error.message);
    } finally {
      uploading = false;
    }
  }

  document.addEventListener('pointerdown', event => {
    if (!active || event.button !== 0 || event.isPrimary === false || !event.isTrusted) return;
    const now = performance.now();
    const stamp = Number(event.timeStamp);
    if (!Number.isFinite(stamp) || stamp < 0 || stamp > now + 1 || now - stamp > 60000) {
      console.warn('[INPUT_TIMING] Unsupported event timestamp; press not used.');
      return;
    }
    const backendStamp = stamp + active.browser_offset_ms;
    if (backendStamp < active.armed_monotonic_ms || backendStamp > active.deadline_monotonic_ms) return;
    const rect = active.original_stop_rect;
    const viewportChanged = window.innerWidth !== active.original_viewport.width || window.innerHeight !== active.original_viewport.height;
    const onControl = Boolean(event.target?.closest?.('.ebar-stop'));
    const inOriginalArea = !viewportChanged && event.clientX >= rect.left && event.clientX <= rect.right && event.clientY >= rect.top && event.clientY <= rect.bottom;
    const payload = {
      trial_id: active.trial_id, client_id: clientId, event_id: `${clientId}:${++sequence}`,
      browser_press_ms: stamp, listener_delay_ms: Math.max(0, now - stamp),
      page: window.location.hash, x: event.clientX, y: event.clientY,
      target_kind: onControl ? 'stop_control' : inOriginalArea ? 'original_stop_area' : 'elsewhere',
      viewport_changed: viewportChanged, pointer_type: event.pointerType || 'mouse',
    };
    window.__INPUT_TIMING_EVENTS__.push(payload);
    if (window.__INPUT_TIMING_EVENTS__.length > 256) window.__INPUT_TIMING_EVENTS__.shift();
    if (pending.length >= 256) {
      console.error('[INPUT_TIMING] Upload buffer full; cancelling measurement.');
      void request('cancel', { trial_id: active.trial_id }).catch(() => {});
      active = null;
      return;
    }
    pending.push(payload);
    // Capture only: never preventDefault, stopPropagation, or invoke the button.
    void flush();
  }, true);

  async function poll() {
    if (polling) return;
    polling = true;
    try {
      const trial = await request('status');
      if (trial.status === 'awaiting_browser') {
        active = null;
        if (document.hasFocus()) await arm(trial);
      } else if (trial.status !== 'ready' || trial.client_id !== clientId) {
        active = null;
      }
    } catch (_) {
      // The ordinary GUI remains usable when recording is unavailable.
    } finally {
      polling = false;
    }
    void flush();
  }
  setInterval(poll, 500);
  void poll();
})();

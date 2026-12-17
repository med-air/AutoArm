/* Record actual emergency-button clicks; the existing handler sends the stop. */
(() => {
  'use strict';
  const clientId = `stop-click-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  let sequence = 0;
  let uploading = false;
  const pending = [];

  function unixClickSeconds(event) {
    const unixNowMs = Date.now();
    const monotonicNowMs = performance.now();
    const stamp = Number(event.timeStamp);
    // Map the event's monotonic time onto this host's current Unix clock.
    // Subtract dispatch delay so a busy UI does not turn it into handler time.
    if (Number.isFinite(stamp) && stamp > 0 && stamp <= monotonicNowMs) {
      return (unixNowMs - (monotonicNowMs - stamp)) / 1000;
    }
    // Older browsers may supply an epoch-based event timestamp.
    if (Number.isFinite(stamp) && stamp > 1e12 && stamp <= unixNowMs) {
      return stamp / 1000;
    }
    console.warn('[EMERGENCY_CLICK_LOG] Event time unavailable; using click-handler time.');
    return unixNowMs / 1000;
  }

  async function flush() {
    if (uploading || !pending.length) return;
    uploading = true;
    try {
      while (pending.length) {
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 3000);
        try {
          const response = await fetch('/api/emergency-clicks', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(pending[0]),
            keepalive: true,
            signal: controller.signal,
          });
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          const result = await response.json();
          if (result.saved !== true) throw new Error('Timestamp was not acknowledged');
          pending.shift();
        } finally {
          clearTimeout(timeout);
        }
      }
    } catch (error) {
      // Retry with the original event ID and timestamp; never resample time.
      console.error('[EMERGENCY_CLICK_LOG] Save failed; retrying while GUI is open:', error.message);
    } finally {
      uploading = false;
    }
  }

  document.addEventListener('click', event => {
    if (!event.isTrusted || event.button !== 0 || !event.target?.closest?.('.ebar-stop')) return;
    pending.push({ event_id: `${clientId}:${++sequence}`, unix_seconds: unixClickSeconds(event) });
    // Defer the upload until after the existing click handler dispatches stop.
    // Never preventDefault, stopPropagation, issue a stop, or change the page.
    setTimeout(flush, 0);
  }, { capture: true, passive: true });

  setInterval(flush, 1000);
})();

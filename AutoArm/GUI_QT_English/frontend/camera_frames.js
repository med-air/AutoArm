/* Decode off-screen; publish only complete frames. No live DOM image src churn. */
(function (root) {
  'use strict';

  async function loadFrame(url, signal) {
    const response = await fetch(url, { cache: 'no-store', signal });
    if (!response.ok) throw new Error(`Camera frame unavailable (${response.status})`);
    const blob = await response.blob();
    if (signal.aborted) throw new Error('Frame cancelled');
    return new Promise((resolve, reject) => {
      const image = new Image();
      const objectUrl = URL.createObjectURL(blob);
      let finished = false;
      const cleanup = () => {
        image.onload = image.onerror = null;
        signal.removeEventListener('abort', abort);
        URL.revokeObjectURL(objectUrl);
      };
      const fail = () => {
        if (finished) return;
        finished = true;
        cleanup();
        image.src = '';
        reject(new Error('Frame decode failed or cancelled'));
      };
      const abort = fail;
      signal.addEventListener('abort', abort, { once: true });
      image.onerror = fail;
      image.onload = async () => {
        try {
          await image.decode();
          if (finished) return;
          if (signal.aborted || !image.naturalWidth || !image.naturalHeight) return fail();
          finished = true;
          cleanup();
          resolve({ image, width: image.naturalWidth, height: image.naturalHeight,
            close() { image.src = ''; } });
        } catch (_) { fail(); }
      };
      image.src = objectUrl;
      if (signal.aborted) fail();
    });
  }

  function start({ src, present, onStatus = () => {}, live = true }, env = {}) {
    const now = env.now || (() => performance.now());
    const later = env.setTimeout || setTimeout;
    const cancel = env.clearTimeout || clearTimeout;
    const load = env.loadFrame || loadFrame;
    let stopped = false, nextTimer, staleTimer, requestTimer, request;
    let status, sequence = 0;
    const report = value => {
      if (!stopped && status !== value) { status = value; onStatus(value); }
    };
    const tick = async () => {
      if (stopped) return;
      const started = now();
      request = new AbortController();
      const current = request;
      requestTimer = later(() => current.abort(), 1500);
      let frame, success = false;
      try {
        const url = `${src}${src.includes('?') ? '&' : '?'}frame=${++sequence}`;
        frame = await load(url, current.signal);
        if (stopped || current.signal.aborted) return;
        present(frame);
        success = true;
        report('live');
        cancel(staleTimer);
        if (live) staleTimer = later(() => report('paused'), 1000);
      } catch (_) {
        // Retain the last complete image, including its matching overlay.
      } finally {
        if (frame) frame.close();
        cancel(requestTimer);
        request = null;
        if (!stopped && (live || !success)) {
          nextTimer = later(tick, success ? Math.max(0, 1000 / 30 - (now() - started)) : 250);
        }
      }
    };
    report('waiting');
    tick();
    return () => {
      stopped = true;
      cancel(nextTimer);
      cancel(staleTimer);
      cancel(requestTimer);
      if (request) request.abort();
    };
  }

  const api = { start, loadFrame };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CameraFrames = api;
})(typeof window !== 'undefined' ? window : globalThis);

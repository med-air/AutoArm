(function installGuiConnectivityMonitor(global) {
  'use strict';

  /* 20 Hz poll of GET /api/system/connectivity. Does not command hardware.
     SimpleApp posts /api/system/connectivity/failure and routes to p2. */

  const MONITOR_HZ = 20;
  const POLL_INTERVAL_MS = 1000 / MONITOR_HZ;
  const DEFAULT_OPERATIONAL_PAGES = new Set(['p3', 'p4', 'p5', 'p7', 'p8']);

  function backendFailure(error) {
    const detail = error && error.message ? error.message : String(error || 'Backend unavailable');
    return {
      component: 'runtime',
      id: 'backend',
      label: 'GUI backend',
      detail: `Connectivity endpoint is unavailable: ${detail}`,
    };
  }

  function create(options) {
    const config = options || {};
    const getPage = typeof config.getPage === 'function' ? config.getPage : () => null;
    const onFailure = typeof config.onFailure === 'function' ? config.onFailure : () => {};
    const onWarning = typeof config.onWarning === 'function' ? config.onWarning : () => {};
    const filterFailures = typeof config.filterFailures === 'function'
      ? config.filterFailures
      : (failures) => failures;
    const fetchSnapshot = typeof config.fetchSnapshot === 'function'
      ? config.fetchSnapshot
      : async () => {
          const response = await fetch('/api/system/connectivity', { cache: 'no-store' });
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          return response.json();
        };
    const operationalPages = config.operationalPages || DEFAULT_OPERATIONAL_PAGES;
    const failuresBeforeRoute = Math.max(1, Number(config.failuresBeforeRoute) || 3);

    let timer = null;
    let inFlight = false;
    let consecutiveFailures = 0;
    let failureReported = false;
    let warningReportedKey = '';

    const resetFailureState = () => {
      consecutiveFailures = 0;
      failureReported = false;
    };

    const sample = async () => {
      const page = String(getPage() || '');
      if (!operationalPages.has(page)) {
        resetFailureState();
        return;
      }
      if (inFlight) return;
      inFlight = true;

      let snapshot;
      try {
        snapshot = await fetchSnapshot();
      } catch (error) {
        snapshot = {
          checked_at: Date.now() / 1000,
          healthy: false,
          failures: [backendFailure(error)],
        };
      } finally {
        inFlight = false;
      }

      const rawFailures = Array.isArray(snapshot && snapshot.failures) ? snapshot.failures : [];
      const rawWarnings = Array.isArray(snapshot && snapshot.warnings) ? snapshot.warnings : [];
      const activeFailures = (filterFailures(rawFailures, snapshot) || []).filter(
        (failure) => {
          const kind = String(failure && failure.failure_kind || '').toLowerCase();
          const severity = String(failure && failure.severity || '').toLowerCase();
          return severity !== 'warning'
            && kind !== 'tool_disconnected'
            && kind !== 'arm_not_ready';
        }
      );
      const warningKey = rawWarnings
        .map((item) => `${item && item.id}:${item && item.failure_kind}`)
        .sort()
        .join('|');
      if (warningKey !== warningReportedKey) {
        const hadWarning = Boolean(warningReportedKey);
        warningReportedKey = warningKey;
        if (warningKey || hadWarning) {
          onWarning({
            snapshot,
            warnings: rawWarnings,
            page,
          });
        }
      }
      if (!Array.isArray(activeFailures) || activeFailures.length === 0) {
        resetFailureState();
        return;
      }

      consecutiveFailures += 1;
      const immediateFailure = activeFailures.some(
        (failure) => String(failure && failure.failure_kind || '').toLowerCase() === 'psa_fault'
      );
      if ((!immediateFailure && consecutiveFailures < failuresBeforeRoute) || failureReported) return;
      failureReported = true;
      onFailure({
        snapshot,
        failures: activeFailures,
        consecutiveFailures,
        page,
      });
    };

    return {
      start() {
        if (timer !== null) return;
        sample();
        timer = global.setInterval(sample, POLL_INTERVAL_MS);
      },
      stop() {
        if (timer !== null) global.clearInterval(timer);
        timer = null;
        resetFailureState();
        warningReportedKey = '';
      },
      sample,
      getState() {
        return { inFlight, consecutiveFailures, failureReported };
      },
    };
  }

  global.GUIConnectivityMonitor = {
    MONITOR_HZ,
    POLL_INTERVAL_MS,
    OPERATIONAL_PAGES: DEFAULT_OPERATIONAL_PAGES,
    create,
  };
})(window);

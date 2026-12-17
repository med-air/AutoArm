(function () {
  /* Page 5 vessel targeting. Two left-clicks (center, direction), then
     POST /api/tasks/points and POST /api/tasks/start/vessel.
     Runtime: VisPlayer.init_run -> tasks/vessel.py execute
     -> Manipulator.vessel_clip_corrected */
  const { useState, useRef, useEffect } = React;

  const PREVIEW_BOX = { left: 24, top: 80 };
  const PREVIEW_FRAME = { left: 14, top: 14, width: 1364, height: 640 };

  function taskDebugLog(label, payload = {}) {
    try {
      fetch('/api/debug/log', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ label, payload }),
      }).catch((_err) => {});
    } catch (_err) {}
  }

  function runtimeOverlayReady(overlay) {
    const hasWaypoints = Boolean(overlay && overlay.kind === '2d' && Array.isArray(overlay.waypoints) && overlay.waypoints.length > 0);
    const hasRl = Boolean(overlay && overlay.kind === '2d' && Array.isArray(overlay.rl_waypoints) && overlay.rl_waypoints.length > 0);
    return hasWaypoints || hasRl;
  }

  function renderRuntimeTrajectoryOverlay(overlay, fallbackChildren = null) {
    if (!runtimeOverlayReady(overlay)) return fallbackChildren;
    const imageW = Math.max(1, Number(overlay.image_width || PREVIEW_FRAME.width));
    const imageH = Math.max(1, Number(overlay.image_height || PREVIEW_FRAME.height));
    const scale = Math.min(PREVIEW_FRAME.width / imageW, PREVIEW_FRAME.height / imageH);
    const ox = (PREVIEW_FRAME.width - imageW * scale) / 2;
    const oy = (PREVIEW_FRAME.height - imageH * scale) / 2;
    const renderedShortSide = Math.min(imageW * scale, imageH * scale);
    const visualScale = Math.max(1, Math.min(1.5, renderedShortSide / 480));
    const sw = (value) => value * visualScale;
    const project = (p) => ({ x: ox + Number(p.u) * scale, y: oy + Number(p.v) * scale });
    const path = Array.isArray(overlay.path) ? overlay.path.filter(p => Number.isFinite(Number(p.u)) && Number.isFinite(Number(p.v))).map(project) : [];
    const waypoints = (overlay.waypoints || []).filter(p => p && p.valid && Number.isFinite(Number(p.u)) && Number.isFinite(Number(p.v)));
    const anyUnreachable = waypoints.some((p) => p.reachable === false);
    const target = overlay.target && overlay.target.valid && Number.isFinite(Number(overlay.target.u)) && Number.isFinite(Number(overlay.target.v)) ? project(overlay.target) : null;
    const tool = overlay.tool && Number.isFinite(Number(overlay.tool.u)) && Number.isFinite(Number(overlay.tool.v)) ? project(overlay.tool) : null;
    const pathStroke = anyUnreachable ? 'var(--red)' : 'var(--green)';
    const rlPoints = Array.isArray(overlay.rl_waypoints)
      ? overlay.rl_waypoints.filter((p) => p && Number.isFinite(Number(p.u)) && Number.isFinite(Number(p.v))).map(project)
      : [];
    const servoFirst = waypoints.length ? project(waypoints[0]) : (path.length ? path[0] : null);
    const rlToServo = (rlPoints.length && servoFirst) ? { from: rlPoints[rlPoints.length - 1], to: servoFirst } : null;
    const orientationSource = waypoints.find(p => Array.isArray(p.orientation_axes) && p.orientation_axes.length) || null;

        return (
          <svg style={{ position: 'absolute', left: PREVIEW_BOX.left + PREVIEW_FRAME.left, top: PREVIEW_BOX.top + PREVIEW_FRAME.top, pointerEvents: 'none', zIndex: 4 }} width={PREVIEW_FRAME.width} height={PREVIEW_FRAME.height} viewBox={`0 0 ${PREVIEW_FRAME.width} ${PREVIEW_FRAME.height}`}>
            <defs>
              <marker id="runtimePathArrowVessel" viewBox="0 0 10 10" refX="8" refY="5" markerWidth={sw(7)} markerHeight={sw(7)} orient="auto">
                <path d="M 0 0 L 10 5 L 0 10 z" fill={pathStroke} />
              </marker>
              <marker id="runtimeAxisArrowVessel" viewBox="0 0 10 10" refX="8" refY="5" markerWidth={sw(6)} markerHeight={sw(6)} orient="auto">
                <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor" />
              </marker>
            </defs>
            {path.length > 1 && <polyline points={path.map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke="rgba(5,7,9,0.75)" strokeWidth={sw(9)} strokeLinecap="round" strokeLinejoin="round" style={{ mixBlendMode: 'multiply' }} />}
            {path.length > 1 && <polyline points={path.map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke={pathStroke} strokeWidth={sw(4)} strokeLinecap="round" strokeLinejoin="round" markerEnd="url(#runtimePathArrowVessel)" />}
            {rlPoints.length > 1 && <polyline points={rlPoints.map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke="rgba(5,7,9,0.75)" strokeWidth={sw(7)} strokeLinecap="round" strokeLinejoin="round" style={{ mixBlendMode: 'multiply' }} />}
            {rlPoints.length > 1 && <polyline points={rlPoints.map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke="var(--blue)" strokeWidth={sw(3)} strokeLinecap="round" strokeLinejoin="round" />}
            {rlToServo && <line x1={rlToServo.from.x} y1={rlToServo.from.y} x2={rlToServo.to.x} y2={rlToServo.to.y} stroke="rgba(5,7,9,0.75)" strokeWidth={sw(7)} strokeLinecap="round" style={{ mixBlendMode: 'multiply' }} />}
            {rlToServo && <line x1={rlToServo.from.x} y1={rlToServo.from.y} x2={rlToServo.to.x} y2={rlToServo.to.y} stroke="#ffe14a" strokeWidth={sw(3)} strokeLinecap="round" />}
            {rlPoints.map((q, i) => (
              <circle key={`rl-${i}`} cx={q.x} cy={q.y} r={sw(6)} fill="var(--blue)" stroke="#050709" strokeWidth={sw(2)} />
            ))}
        {waypoints.map((p) => { const q = project(p); const unreachable = p.reachable === false; return (
          <g key={`wp-${p.index}`} transform={`translate(${q.x},${q.y})`}>
            <circle r={sw(unreachable ? 12 : (p.index === 0 ? 10 : 8))} fill={unreachable ? 'var(--red)' : (p.index === 0 ? 'var(--amber)' : 'var(--green)')} stroke="#050709" strokeWidth={sw(2.5)} />
            <text x={sw(14)} y={-sw(11)} fill={unreachable ? 'var(--red)' : 'var(--ink-1)'} stroke="#050709" strokeWidth={sw(3.5)} paintOrder="stroke" fontSize={sw(14)} fontWeight="800">W{p.index + 1}</text>
          </g>
        ); })}
        {target && <g transform={`translate(${target.x},${target.y}) scale(${visualScale})`}><circle r="18" fill="none" stroke={(overlay.target && overlay.target.reachable === false) ? 'var(--red)' : 'var(--amber)'} strokeWidth="3" /><path d="M -27 0 H -12 M 12 0 H 27 M 0 -27 V -12 M 0 12 V 27" stroke={(overlay.target && overlay.target.reachable === false) ? 'var(--red)' : 'var(--amber)'} strokeWidth="3" /></g>}
        {orientationSource?.orientation_axes?.map((axis) => {
          const color = axis.axis === 'x' ? 'var(--red)' : axis.axis === 'y' ? 'var(--green)' : 'var(--blue)';
          return <line key={`axis-${axis.axis}`} x1={ox + Number(axis.u) * scale} y1={oy + Number(axis.v) * scale} x2={ox + Number(axis.u2) * scale} y2={oy + Number(axis.v2) * scale} stroke={color} strokeWidth={sw(4)} markerEnd="url(#runtimeAxisArrowVessel)" />;
        })}
        {tool && <g transform={`translate(${tool.x},${tool.y}) scale(${visualScale})`}><path d="M 0 -15 L 13 11 L -13 11 Z" fill="var(--blue)" stroke="#050709" strokeWidth="3" /><text x="17" y="6" fill="var(--blue)" stroke="#050709" strokeWidth="4" paintOrder="stroke" fontSize="15" fontWeight="800">TOOL</text></g>}
      </svg>
    );
  }

  function VesselTargeting({ goto, taskSelection, taskTargets, onTaskTargets, onReturnToTaskSelectionAfterCancel, components }) {
    // Page 5 UI for vessel clipping: click two points, start AI, goto p7.
    const { Box, UI, Btn, Stripes, ParamRow, EmergencyBar, TopBar, PageShell, ArmPreflightWarningDialog, LIVE_LEFT_FRAME_SRC, CameraFrame, waitForTaskPicker } = components;
    const task = { id: 'vessel', runtime: 'vessel', title: 'Vessel clipping', targetLabel: 'Vessel center point', directionLabel: 'Vessel direction point' };
    const [points, setPoints] = useState(Array.isArray(taskTargets?.points) ? taskTargets.points : []);
    const [hover, setHover] = useState(null);
    const [cameraOk, setCameraOk] = useState(false);
    const [pickerFrameOk, setPickerFrameOk] = useState(false);
    const [selectionSource, setSelectionSource] = useState(null);
    const [runtimeStatus, setRuntimeStatus] = useState(null);
    const [submitState, setSubmitState] = useState('');
    const [submitBusy, setSubmitBusy] = useState(false);
    const [preflightWarning, setPreflightWarning] = useState(null);
    const [pointSelectionWarning, setPointSelectionWarning] = useState(null);
    const ref = useRef(null);
    const initControllerRef = useRef(null);
    const submittedRef = useRef(false);
    const capturedRef = useRef(null);
    const shownRejectionsRef = useRef(new Set());
    const rejectedPlanPendingRef = useRef(false);
    const startedRef = useRef(false);
    const startPromiseRef = useRef(null);
    const commitBusyRef = useRef(false);
    const runNonceRef = useRef(`${Date.now()}-${Math.random().toString(36).slice(2)}`);
    const [frameSize, setFrameSize] = useState({ w: 800, h: 600 });

    const taskErrorMessage = (err) => {
      const raw = String(err?.message || err || 'Task initialization failed.');
      try {
        const parsed = JSON.parse(raw);
        return String(parsed?.detail || parsed?.message || raw);
      } catch (_err) {
        return raw;
      }
    };
    const handlePsa4ControlWarning = (err, retryAction = null) => {
      const detail = taskErrorMessage(err);
      if (!detail.includes('[PSA2_UNDER_SURGEON_CONTROL]') && !detail.includes('[PSA2_NOT_READY]') && !detail.includes('[PSA4_NOT_READY]') && !detail.includes('[PSA4_UNDER_SURGEON_CONTROL]') && !detail.includes('[PSA4_CONTROL_CHECK_FAILED]') && !detail.includes('[PSA4_TOOL_TYPE_MISMATCH]') && !detail.includes('[PSA2_CAMERA_ANGLE_CHANGED]') && !detail.includes('[PSA2_CAMERA_ZOOM_CHANGED]') && !detail.includes('[PSA2_CAMERA_DISPARITY_CHANGED]') && !detail.includes('[PSA2_CAMERA_POSITION_CHANGED]') && !detail.includes('[GOAL_DEPTH_EXCEEDED]') && !detail.includes('[STEREO_POINT_OUT_OF_VIEW]')) {
        return false;
      }
      const message = detail.replace(/^\[(?:PSA2_UNDER_SURGEON_CONTROL|PSA2_NOT_READY|PSA4_NOT_READY|PSA4_UNDER_SURGEON_CONTROL|PSA4_CONTROL_CHECK_FAILED|PSA4_TOOL_TYPE_MISMATCH|PSA2_CAMERA_ANGLE_CHANGED|PSA2_CAMERA_ZOOM_CHANGED|PSA2_CAMERA_DISPARITY_CHANGED|PSA2_CAMERA_POSITION_CHANGED|GOAL_DEPTH_EXCEEDED|STEREO_POINT_OUT_OF_VIEW)\]\s*/, '');
      const needsRecalibration = detail.includes('[PSA2_CAMERA_POSITION_CHANGED]') || detail.includes('[PSA2_CAMERA_ANGLE_CHANGED]');
      setSubmitState(message);
      setPreflightWarning({
        title: needsRecalibration ? 'Recalibration required' : 'Unable to initialize the AI task',
        message,
        reselect: detail.includes('[GOAL_DEPTH_EXCEEDED]') || detail.includes('[STEREO_POINT_OUT_OF_VIEW]'),
        retryAction: needsRecalibration ? 'return-p3' : retryAction,
      });
      return true;
    };

    const showPointSelectionWarning = (detail) => {
      const message = String(detail || 'The selected vessel points are too close or produce invalid trajectory geometry.');
      setSubmitState(message);
      setPointSelectionWarning(message);
    };

    useEffect(() => {
      let cancelled = false;
      const refresh = async () => {
        try {
          const res = await fetch('/api/status', { cache: 'no-store' });
          if (!res.ok) return;
          const data = await res.json();
          if (!cancelled) {
            setRuntimeStatus(data);
            const flags = data.task_flags || {};
            const rejectionKey = String(flags.task_started_at || data.runtime_task_started_at || 'current');
            if ((data.task_visualization_rejected || flags.trajectory_preview_rejected)
                && !shownRejectionsRef.current.has(rejectionKey)) {
              shownRejectionsRef.current.add(rejectionKey);
              rejectedPlanPendingRef.current = true;
              showPointSelectionWarning(
                'The vessel trajectory could not be calculated from these points. Please reselect the vessel center and direction points farther apart.'
              );
            }
          }
        } catch (_err) {}
      };
      refresh();
      const id = setInterval(refresh, 1000);
      return () => { cancelled = true; clearInterval(id); };
    }, []);

    const toLocal = (e) => {
      const rect = ref.current.getBoundingClientRect();
      const scale = Math.min(rect.width / frameSize.w, rect.height / frameSize.h);
      const drawW = frameSize.w * scale;
      const drawH = frameSize.h * scale;
      const ox = (rect.width - drawW) / 2;
      const oy = (rect.height - drawH) / 2;
      return {
        x: Math.max(0, Math.min(frameSize.w - 1, (e.clientX - rect.left - ox) / scale)),
        y: Math.max(0, Math.min(frameSize.h - 1, (e.clientY - rect.top - oy) / scale)),
      };
    };
    const toDisplay = (p) => {
      if (!p) return null;
      const scale = Math.min(790 / frameSize.w, 520 / frameSize.h);
      const drawW = frameSize.w * scale;
      const drawH = frameSize.h * scale;
      return {
        x: (790 - drawW) / 2 + p.x * scale,
        y: (520 - drawH) / 2 + p.y * scale,
      };
    };
    const p1 = points[0];
    const p2 = points[1];
    const dir = p1 && p2 ? { x: p2.x - p1.x, y: p2.y - p1.y } : null;
    const dirLen = dir ? Math.hypot(dir.x, dir.y) : 1;
    const pipelineFrame = {
      w: Math.max(1, Number(runtimeStatus?.task_point_picker_frame_width) || 320),
      h: Math.max(1, Number(runtimeStatus?.task_point_picker_frame_height) || 240),
    };
    const pipelineScale = Math.min(pipelineFrame.w / Math.max(1, frameSize.w), pipelineFrame.h / Math.max(1, frameSize.h));
    const pipelineDirLen = dirLen * pipelineScale;
    const angle = dir ? Math.atan2(dir.y, dir.x) * 180 / Math.PI : 0;
    const pickerReady = Boolean(runtimeStatus?.task_point_picker_active && runtimeStatus?.task_point_picker_has_frame);
    const usePickerFrame = selectionSource === 'picker';
    const selectionReady = !submitBusy && !submittedRef.current && (usePickerFrame ? pickerFrameOk : cameraOk);
    const readyToInitialize = Boolean(p1 && p2 && selectionReady);
    const activeStep = !p1 ? 1 : 2;
    const stepInstruction = !selectionReady
      ? 'Preparing the targeting view.'
      : activeStep === 1
        ? 'Step 1: Click the vessel center point.'
        : !p2
          ? 'Step 2: Click the vessel direction point.'
          : 'Vessel center and direction points are complete. Click Start Task on the right.';
    const pickerFrameSrc = usePickerFrame
      ? `/api/tasks/point-picker/frame?v=${runtimeStatus?.task_point_picker_frame_version || 0}&run=${encodeURIComponent(runNonceRef.current)}`
      : null;
    const liveFallbackSrc = `${LIVE_LEFT_FRAME_SRC}?overlay=none&view=page5-vessel&run=${encodeURIComponent(runNonceRef.current)}`;
    const progressMessage = runtimeStatus?.task_initialization_message;
    const progressAge = runtimeStatus?.task_initialization_stage_elapsed_s || 0;
    const pointPrompt = (submittedRef.current && progressMessage
      ? `${progressMessage}${progressAge >= 10 ? ` (${Math.floor(progressAge)}s; Cancel Task is available)` : ''}` : '') || submitState || runtimeStatus?.task_point_prompt || runtimeStatus?.task_point_picker_message || 'Select the vessel center point, then the vessel direction point.';
    const submitRuntimePoints = async (signal) => {
      if (submittedRef.current) {
        taskDebugLog('VESSEL_POINTS_SUBMIT_SKIPPED_ALREADY_SUBMITTED', { run: runNonceRef.current });
        return;
      }
      if (points.length < 2) {
        taskDebugLog('VESSEL_POINTS_SUBMIT_SKIPPED_NOT_ENOUGH_POINTS', { run: runNonceRef.current, points: points.length });
        return;
      }
      taskDebugLog('VESSEL_POINTS_SUBMIT_REQUEST', { run: runNonceRef.current, points, frame_width: frameSize.w, frame_height: frameSize.h });
      const controller = new AbortController();
      const abort = () => controller.abort();
      signal?.addEventListener('abort', abort, { once: true });
      if (signal?.aborted) controller.abort();
      const timeoutId = window.setTimeout(abort, 120000);
      let res;
      try {
        res = await fetch('/api/tasks/points', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: controller.signal,
          body: JSON.stringify({
            points,
            frame_width: frameSize.w,
            frame_height: frameSize.h,
            client_run_id: window.GUI_RUNTIME_TASK_CLIENT_ID || runNonceRef.current,
            frame_version: capturedRef.current?.task_point_picker_frame_version,
            expires_at: Date.now() / 1000 + 120,
          }),
        });
      } catch (err) {
        if (err?.name === 'AbortError') throw new Error('Target depth check timed out after 120 seconds. Cancel Task before starting a fresh capture.');
        throw err;
      } finally {
        window.clearTimeout(timeoutId);
        signal?.removeEventListener('abort', abort);
      }
      if (controller.signal.aborted) return;
      if (!res.ok) {
        const text = await res.text();
        throw new Error(text || `Point submission failed (${res.status})`);
      }
      submittedRef.current = true;
      taskDebugLog('VESSEL_POINTS_SUBMIT_RESPONSE', { run: runNonceRef.current, ok: true, status: res.status });
    };
    const getSelectionClientId = () => {
      let id = window.GUI_TASK_SELECTION_CLIENT_ID || null;
      try {
        id = id || window.sessionStorage.getItem('gui_qt_task_selection_client_id');
      } catch (_err) {}
      if (!id) {
        id = `${task.id}-selection-${Date.now()}-${Math.random().toString(36).slice(2)}`;
      }
      window.GUI_TASK_SELECTION_CLIENT_ID = id;
      try {
        window.sessionStorage.setItem('gui_qt_task_selection_client_id', id);
      } catch (_err) {}
      return id;
    };
    const parseTaskResponse = async (res, fallbackMessage) => {
      let data = null;
      try {
        data = await res.json();
      } catch (_err) {}
      if (!res.ok) {
        throw new Error(data?.detail || data?.message || fallbackMessage);
      }
      return data || {};
    };
    const isWorkspaceLimitError = (err) => {
      const msg = String(err?.message || err || '').toLowerCase();
      return msg.includes('workspace limit') || msg.includes('reachability check failed') || msg.includes('unreachable positions') || msg.includes('out of range') || msg.includes('max arm length');
    };
    const handleWorkspaceLimitError = (err) => {
      const detail = String(err?.message || err || 'Workspace limit reached during task initialization.');
      const message = detail.includes('Workspace limit reached')
        ? detail
        : `Workspace limit reached during task initialization. ${detail}`;
      setSubmitState(message);
      setPreflightWarning({
        title: 'Task target unreachable',
        message,
        retryAction: 'return-p4',
      });
    };
    const selectBackendTask = async (signal) => {
      const selectionClientId = getSelectionClientId();
      const res = await fetch('/api/tasks/select/vessel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal,
        body: JSON.stringify({ selection_client_id: selectionClientId }),
      });
      const data = await parseTaskResponse(res, 'Task selection failed before runtime start.');
      if (data.task_selection_client_id) {
        window.GUI_TASK_SELECTION_CLIENT_ID = String(data.task_selection_client_id);
        try {
          window.sessionStorage.setItem('gui_qt_task_selection_client_id', String(data.task_selection_client_id));
        } catch (_err) {}
      }
      return data;
    };
    const postRuntimeStart = async (signal) => {
      taskDebugLog('VESSEL_RUNTIME_START_REQUEST', {
        run: runNonceRef.current,
        selection_client_id: getSelectionClientId(),
        href: window.location.href,
        hash: window.location.hash,
      });
      const res = await fetch('/api/tasks/start/vessel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal,
        body: JSON.stringify({
          client_run_id: runNonceRef.current,
          selection_client_id: getSelectionClientId(),
        }),
      });
      const data = await parseTaskResponse(res, 'Task start failed.');
      taskDebugLog('VESSEL_RUNTIME_START_RESPONSE', {
        run: runNonceRef.current,
        status: res.status,
        task_launch_phase: data.task_launch_phase,
        current_task: data.current_task,
        runtime_task_active: data.runtime_task_active,
        task_selection_pending: data.task_selection_pending,
        task_point_picker_active: data.task_point_picker_active,
      });
      return data;
    };
    const startRuntimeTask = async (signal) => {
      if (startedRef.current) return;
      if (startPromiseRef.current) return startPromiseRef.current;
      startPromiseRef.current = (async () => {
        try {
          window.GUI_RUNTIME_TASK_CLIENT_ID = runNonceRef.current;
          window.sessionStorage.setItem('gui_qt_runtime_task_client_id', runNonceRef.current);
        } catch (_err) {}
        let data = await postRuntimeStart(signal);
        if (data.task_launch_phase === 'ignored_stale_start') {
          await selectBackendTask(signal);
          data = await postRuntimeStart(signal);
        }
        const launchPhase = String(data.task_launch_phase || '');
        if (launchPhase.startsWith('ignored')) {
          throw new Error(data.message || `Task start ignored by backend (${launchPhase}).`);
        }
        if (data.runtime_task_started_at) {
          window.GUI_RUNTIME_TASK_STARTED_AT = data.runtime_task_started_at;
          try {
            window.sessionStorage.setItem('gui_qt_runtime_task_started_at', String(data.runtime_task_started_at));
          } catch (_err) {}
        }
        if (data.runtime_task_client_id) {
          window.GUI_RUNTIME_TASK_CLIENT_ID = String(data.runtime_task_client_id);
          try {
            window.sessionStorage.setItem('gui_qt_runtime_task_client_id', String(data.runtime_task_client_id));
          } catch (_err) {}
        }
        startedRef.current = true;
      })().finally(() => {
        startPromiseRef.current = null;
      });
      return startPromiseRef.current;
    };
    // Opening targeting must not start init_run or freeze a camera frame.
    useEffect(() => () => initControllerRef.current?.abort(), []);
    const commitTargets = async () => {
      if (!selectionReady) {
        setSubmitState('Preparing point-selection view before task initialization.');
        return;
      }
      if (!p1 || !p2 || commitBusyRef.current) return;
      if (runtimeStatus?.runtime_task_active && !usePickerFrame) {
        setSubmitState('An earlier initialization is still active. Cancel the task and select it again to capture a fresh frame.');
        return;
      }
      if (pipelineDirLen < 5) {
        showPointSelectionWarning(
          `The vessel center and direction points are too close (${pipelineDirLen.toFixed(1)} px). Please reselect them farther apart.`
        );
        return;
      }
      commitBusyRef.current = true;
      const controller = new AbortController();
      initControllerRef.current = controller;
      const overallTimeout = window.setTimeout(() => {
        controller.abort();
        setSubmitState('Initialization timed out. Use Cancel Task, then select the task again for a fresh capture.');
      }, 180000);
      setSubmitBusy(true);
      console.log('[VESSEL_TASK_INITIALIZE_CLICK]', { points, frameSize, pickerReady });
      setSubmitState('Capturing the stereo frame and selected points...');
      try {
        if (!runtimeStatus?.runtime_task_active) {
          startedRef.current = false;
          await startRuntimeTask(controller.signal);
        }
        // Wait for this run's frozen stereo pair before depth checks or point submission.
        const captured = await waitForTaskPicker({
          clientRunId: window.GUI_RUNTIME_TASK_CLIENT_ID || runNonceRef.current,
          signal: controller.signal,
          onStatus: setRuntimeStatus,
        });
        if (controller.signal.aborted) return;
        setRuntimeStatus(captured);
        capturedRef.current = captured;
        setSelectionSource('picker');
        onTaskTargets({
          kind: 'vessel_clipping',
          task,
          points,
          direction: dir,
          angle,
          source: 'left',
          frame: { width: frameSize.w, height: frameSize.h },
        });
        setSubmitState('Checking target depth; the first model load may take longer...');
        await submitRuntimePoints(controller.signal);
        if (controller.signal.aborted) return;
        taskDebugLog('VESSEL_POINTS_SUBMITTED_WAIT_FOR_ROUTE', { run: runNonceRef.current, pickerReady, points: points.length });
        setSubmitState('Points submitted. Calculating trajectory...');
      } catch (err) {
        if (controller.signal.aborted) return;
        console.warn('Task initialization failed:', err);
        if (handlePsa4ControlWarning(err)) return;
        if (isWorkspaceLimitError(err)) {
          handleWorkspaceLimitError(err);
          return;
        }
        setSubmitState(`Task initialization failed: ${taskErrorMessage(err)}`);
      } finally {
        window.clearTimeout(overallTimeout);
        if (initControllerRef.current === controller) initControllerRef.current = null;
        commitBusyRef.current = false;
        setSubmitBusy(false);
      }
    };

    return (
      <PageShell>
        <TopBar phase={`Targeting - ${task.title}`} role="Assistant" control={{ label: 'Vessel targeting', tone: 'blue' }} />
        <Box x={24} y={88} w={272} h={730}>
          <div style={{ padding: 18 }}>
            <div style={{ fontSize: 18, fontWeight: 800 }}>Vessel clipping targeting</div>
            <div style={{ fontSize: 12, color: 'var(--ink-3)', marginTop: 4, marginBottom: 18 }}>Complete 2 targeting points in order, then start the task</div>
            <div style={{ marginBottom: 16, padding: 10, borderRadius: 8, border: '1px solid rgba(255,182,73,0.38)', background: 'rgba(255,182,73,0.07)', color: 'var(--amber)', fontSize: 12, lineHeight: 1.5, fontWeight: 700 }}>
              Pick two points from top to bottom of the image. If the second point is above the first, the system will prompt and let you restore the original order.
            </div>
            <div className={`step-row ${points.length >= 1 ? 'done' : 'active'}`}>
              <div className="step-num">{points.length >= 1 ? '✓' : '1'}</div>
              <div className="step-label">Select vessel center</div>
            </div>
            <div style={{ height: 12, marginLeft: 16, borderLeft: `2px ${points.length >= 1 ? 'solid' : 'dashed'} var(--green)` }} />
            <div className={`step-row ${points.length >= 2 ? 'done' : points.length >= 1 ? 'active' : ''}`}>
              <div className="step-num">{points.length >= 2 ? '✓' : '2'}</div>
              <div className="step-label">Select vessel direction</div>
            </div>
            <div style={{ marginTop: 22, background: 'rgba(76,201,255,0.06)', border: '1px solid rgba(76,201,255,0.25)', borderRadius: 10, padding: 14 }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--blue)', textTransform: 'uppercase', letterSpacing: 0.6, marginBottom: 6 }}>Current action</div>
              <div style={{ fontSize: 13, color: 'var(--ink-2)', lineHeight: 1.5 }}>{stepInstruction}</div>
            </div>
            <div style={{ display: 'flex', gap: 8, marginTop: 16 }}>
              <Btn x={0} y={0} w={114} h={40} label="Undo" onClick={() => setPoints(p => p.slice(0, -1))} style={{ position: 'static' }} />
              <Btn x={0} y={0} w={114} h={40} label="Reset" disabled={submitBusy || submittedRef.current} onClick={() => { setPoints([]); }} style={{ position: 'static' }} />
            </div>
          </div>
        </Box>

        <UI x={314} y={100} size={20} weight={800}>Vessel clipping - left VideoCapture targeting</UI>
        <div
          ref={ref}
          onClick={(e) => {
            if (!selectionReady || commitBusyRef.current || submittedRef.current) {
              setSubmitState('Preparing point-selection view before selecting points.');
              return;
            }
            setSelectionSource(usePickerFrame ? 'picker' : 'live');
            const p = toLocal(e);
            if (points.length === 1 && p.y < points[0].y) {
              showPointSelectionWarning(
                'The direction point must be below the center point. Follow the point prompt and click the vessel center first, then the vessel direction point below it, then reselect both points.'
              );
              return;
            }
            setPoints(prev => prev.length >= 2 ? [p] : [...prev, p]);
          }}
          onMouseMove={(e) => setHover(toLocal(e))}
          onMouseLeave={() => setHover(null)}
          style={{ position: 'absolute', left: 314, top: 140, width: 790, height: 520, cursor: selectionReady ? 'crosshair' : 'wait' }}
        >
          <CameraFrame
            src={liveFallbackSrc}
            active={!usePickerFrame}
            onStatus={status => setCameraOk(status === 'live')}
            onFrame={({ width, height }) => {
              if (!usePickerFrame && !commitBusyRef.current) {
                setFrameSize(current => current.w === width && current.h === height ? current : { w: width, h: height });
              }
            }}
            alt="Live targeting camera"
            style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain', opacity: usePickerFrame ? 0 : 1, pointerEvents: 'none', borderRadius: 10, background: '#050709' }}
          />
          {pickerFrameSrc && <CameraFrame
            live={false}
            src={pickerFrameSrc}
            alt="Captured task initialization frame"
            onStatus={status => setPickerFrameOk(status === 'live')}
            style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain', pointerEvents: 'none', borderRadius: 10, background: '#050709' }}
          />}
          {selectionReady && hover && (() => { const h = toDisplay(hover); return <><div className="crosshair-h" style={{ top: h.y }} /><div className="crosshair-v" style={{ left: h.x }} /></>; })()}
          {points.map((p, i) => { const d = toDisplay(p); return <div key={i} className={`taskpoint ${i === 1 ? 'green' : 'blue'}`} style={{ left: d.x, top: d.y }}><span>{i + 1}</span></div>; })}
          {p1 && p2 && (
            <svg style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }} width="790" height="520">
              <defs>
                <marker id="vesselDirectionArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="var(--green)" /></marker>
                <marker id="vesselClipArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="var(--blue)" /></marker>
              </defs>
              {(() => {
                const d1 = toDisplay(p1);
                const d2 = toDisplay(p2);
                const dx = d2.x - d1.x;
                const dy = d2.y - d1.y;
                const length = Math.max(1, Math.hypot(dx, dy));
                const perpendicular = { x: -dy / length, y: dx / length };
                const center = d1;
                const halfLength = 56;
                const start = { x: center.x - perpendicular.x * halfLength, y: center.y - perpendicular.y * halfLength };
                const end = { x: center.x + perpendicular.x * halfLength, y: center.y + perpendicular.y * halfLength };
                return <>
                  <line x1={d1.x} y1={d1.y} x2={d2.x} y2={d2.y} stroke="var(--green)" strokeWidth="2" strokeDasharray="6 4" markerEnd="url(#vesselDirectionArr)" />
                  <line x1={start.x} y1={start.y} x2={end.x} y2={end.y} stroke="var(--blue)" strokeWidth="3" strokeLinecap="round" markerEnd="url(#vesselClipArr)" />
                  <text x={d1.x + 10} y={d1.y - 12} fill="var(--blue)" fontSize="12" fontWeight="800" paintOrder="stroke" stroke="#050709" strokeWidth="3">Clipping direction</text>
                </>;
              })()}
            </svg>
          )}
        </div>

        <Box x={1124} y={88} w={292} h={420} style={{ overflow: 'hidden' }}>
          <div style={{ padding: 18, height: '100%', boxSizing: 'border-box', display: 'flex', flexDirection: 'column' }}>
            <div style={{ fontSize: 18, fontWeight: 800, marginBottom: 16 }}>Vessel parameters</div>
            <div style={{ flex: '1 1 auto', minHeight: 0, overflowY: 'auto', paddingRight: 4 }}>
              <ParamRow label="P1 (px)" value={p1 ? `${p1.x.toFixed(0)} / ${p1.y.toFixed(0)}` : '—'} />
              <ParamRow label="P2 (px)" value={p2 ? `${p2.x.toFixed(0)} / ${p2.y.toFixed(0)}` : '—'} />
              <ParamRow label="Direction vector" value={dir ? `${(dir.x / dirLen).toFixed(2)} / ${(dir.y / dirLen).toFixed(2)}` : '—'} />
              <ParamRow label="Fitted angle" value={dir ? `${angle.toFixed(1)}°` : '—'} />
              <ParamRow label="Runtime" value={runtimeStatus?.message || 'loading...'} />
              <ParamRow label="Targeting hint" value={pointPrompt} />
            </div>
            <Btn
              x={0}
              y={0}
              w={256}
              h={42}
              label="Cancel task"
              sub="Back to task selection"
              variant="warning"
              onClick={() => onReturnToTaskSelectionAfterCancel ? onReturnToTaskSelectionAfterCancel('page5-cancel-task-return-task-selection') : goto('p4', 'page5-cancel-task-return-task-selection')}
              style={{ position: 'static', flex: '0 0 auto', width: '100%', marginTop: 10, zIndex: 20 }}
            />
            <Btn
              x={0}
              y={0}
              w={256}
              h={58}
              label={submitBusy ? 'Submitting...' : !selectionReady ? 'Preparing targeting view' : readyToInitialize ? 'Start Task' : `Finish point ${activeStep}`}
              sub={submitBusy ? 'Sending selected points to the runtime' : !selectionReady ? 'Waiting for the left-eye targeting frame' : readyToInitialize ? 'Submit vessel center / direction and open execution monitoring' : 'Click vessel center first, then vessel direction'}
              variant={readyToInitialize ? 'success' : ''}
              big
              disabled={!readyToInitialize || submitBusy}
              onClick={commitTargets}
              style={{
                position: 'static',
                flex: '0 0 auto',
                width: '100%',
                marginTop: 10,
                boxShadow: readyToInitialize ? '0 0 26px rgba(52,211,153,0.28)' : undefined,
              }}
            />
          </div>
        </Box>
        <EmergencyBar onStop={() => goto('p9')} />
        <ArmPreflightWarningDialog
          title={preflightWarning?.title || 'Unable to initialize the AI task'}
          message={preflightWarning?.message || null}
          primaryLabel={preflightWarning?.reselect ? 'Reselect points' : undefined}
          onPrimary={() => {
            setPoints([]);
            submittedRef.current = false;
            onTaskTargets(null);
            setSubmitState('Reselect on the captured frame and click Start Task, or Cancel Task for a new frame.');
            setPreflightWarning(null);
          }}
          closeLabel={preflightWarning?.reselect ? 'Cancel task' : 'Close'}
          onClose={() => {
            if (preflightWarning?.reselect) {
              onReturnToTaskSelectionAfterCancel?.('page5-preflight-cancel-task');
            } else setPreflightWarning(null);
          }}
        />
        <ArmPreflightWarningDialog
          title="Unable to compute vessel targeting"
          message={pointSelectionWarning}
          primaryLabel="Reselect points"
          showClose={false}
          onPrimary={async () => {
            if (commitBusyRef.current) return;
            commitBusyRef.current = true;
            try {
              if (rejectedPlanPendingRef.current) {
                const res = await fetch('/api/tasks/visualization/reject', { method: 'POST' });
                const data = await parseTaskResponse(res, 'Unable to prepare point reselection.');
                if (data.prompt_reselection_ready !== true) {
                  throw new Error('Point reselection is not ready. Please retry.');
                }
                setRuntimeStatus(data);
                startedRef.current = false;
                rejectedPlanPendingRef.current = false;
              }
              submittedRef.current = false;
              onTaskTargets(null);
              setPoints([]);
              setSelectionSource(null);
              setSubmitState('Reselect a vessel center and direction point that are farther apart.');
              setPointSelectionWarning(null);
            } catch (err) {
              setPointSelectionWarning(taskErrorMessage(err));
            } finally {
              commitBusyRef.current = false;
            }
          }}
        />
      </PageShell>
    );
  }

  function VesselCheck({ goto, taskSelection, taskTargets, components }) {
    const { Box, UI, Btn, Stripes, ParamRow, EmergencyBar, TopBar, PageShell } = components;
    const task = { id: 'vessel', runtime: 'vessel', title: 'Vessel clipping', targetLabel: 'Vessel center point', directionLabel: 'Vessel direction point' };
    const [runtimeStatus, setRuntimeStatus] = useState(null);
    const [previewOk, setPreviewOk] = useState(false);
    const [previewVersion, setPreviewVersion] = useState(Date.now());
    const [continueBusy, setContinueBusy] = useState(false);
    const [rejectBusy, setRejectBusy] = useState(false);
    const [continueError, setContinueError] = useState('');
    const points = Array.isArray(taskTargets?.points) ? taskTargets.points : [];
    const p1 = points[0] || { x: 360, y: 220 };
    const p2 = points[1] || { x: 580, y: 320 };
    const dir = { x: p2.x - p1.x, y: p2.y - p1.y };
    const dirLen = Math.max(1, Math.hypot(dir.x, dir.y));
    const angle = Math.atan2(dir.y, dir.x) * 180 / Math.PI;
    const depth = 180 + Math.min(80, Math.abs(p1.x - p2.x) * 0.18);
    const checks = [
      { label: '2D point count', ok: points.length >= 2, detail: `${points.length} / 2` },
      { label: '2D direction length', ok: dirLen >= 20, detail: `${dirLen.toFixed(1)} px` },
      { label: '2D image bounds', ok: points.every(p => p.x >= 0 && p.x <= 790 && p.y >= 0 && p.y <= 520), detail: '790 x 520 ROI' },
      { label: '3D depth estimate', ok: depth > 0, detail: `${depth.toFixed(1)} mm` },
      { label: '3D vessel direction', ok: true, detail: `${(dir.x / dirLen).toFixed(2)} / ${(dir.y / dirLen).toFixed(2)} / 0.45` },
    ];
    const ok = checks.every(c => c.ok);
    const hasRuntimePreview = Boolean(runtimeStatus?.task_visualization_has_frame);
    const vizKind = String(runtimeStatus?.task_visualization_kind || 'preview').toUpperCase();
    const previewFrameSrc = hasRuntimePreview
      ? `/api/tasks/visualization/frame?v=${encodeURIComponent(previewVersion)}`
      : runtimeStatus?.task_point_picker_has_frame
        ? `/api/tasks/point-picker/frame?v=${runtimeStatus?.task_point_picker_frame_version || 0}&preview=${encodeURIComponent(previewVersion)}`
        : `/api/system/camera/rectified-stream/left?view=task-preview&run=${encodeURIComponent(previewVersion)}`;
    const overlay = runtimeStatus?.task_visualization_overlay;
    const overlayReady = runtimeOverlayReady(overlay);
    const frame = taskTargets?.frame || { width: 790, height: 520 };
    const sourceW = Math.max(1, Number(frame.width || 790));
    const sourceH = Math.max(1, Number(frame.height || 520));
    const fallbackScale = Math.min(PREVIEW_FRAME.width / sourceW, PREVIEW_FRAME.height / sourceH);
    const fallbackOx = (PREVIEW_FRAME.width - sourceW * fallbackScale) / 2;
    const fallbackOy = (PREVIEW_FRAME.height - sourceH * fallbackScale) / 2;
    const fallbackP1 = { x: fallbackOx + p1.x * fallbackScale, y: fallbackOy + p1.y * fallbackScale };
    const fallbackP2 = { x: fallbackOx + p2.x * fallbackScale, y: fallbackOy + p2.y * fallbackScale };

    useEffect(() => {
      let cancelled = false;
      const refresh = async () => {
        try {
          const res = await fetch('/api/tasks/visualization/status', { cache: 'no-store' });
          if (!res.ok) return;
          const data = await res.json();
          if (!cancelled) {
            setRuntimeStatus(data);
            if (data.task_visualization_has_frame) {
              setPreviewVersion(data.task_visualization_updated_at || Date.now());
            }
          }
        } catch (_err) {}
      };
      refresh();
      const id = setInterval(refresh, 1000);
      return () => { cancelled = true; clearInterval(id); };
    }, []);

    const previewReady = Boolean(hasRuntimePreview && runtimeStatus?.task_visualization_waiting_confirmation);
    const continueRuntime = async () => {
      if (!previewReady || continueBusy || rejectBusy) return;
      setContinueBusy(true);
      setContinueError('');
      try {
        const res = await fetch(`/api/tasks/visualization/continue?preview_id=${encodeURIComponent(runtimeStatus?.task_visualization_preview_id || '')}`, { method: 'POST' });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data?.detail || data?.message || `Preview confirmation failed (${res.status}).`);
        if (window.opener && !window.opener.closed) {
          window.opener.postMessage(
            { type: 'GUI_QT_PAGE6_CONFIRMED', task: task.runtime, confirmedAt: Date.now() },
            window.location.origin,
          );
          window.close();
        } else {
          goto('p7', 'page6-preview-confirmed');
        }
      } catch (err) {
        setContinueError(err?.message || String(err));
        setContinueBusy(false);
      }
    };
    const rejectPlanning = async () => {
      if (!previewReady || continueBusy || rejectBusy) return;
      setRejectBusy(true);
      setContinueError('');
      try {
        const res = await fetch(`/api/tasks/visualization/reject?preview_id=${encodeURIComponent(runtimeStatus?.task_visualization_preview_id || '')}`, { method: 'POST' });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || data?.prompt_reselection_ready !== true) {
          throw new Error(data?.detail || data?.message || `Preview rejection failed (${res.status}).`);
        }
        if (window.opener && !window.opener.closed) {
          window.opener.postMessage(
            { type: 'GUI_QT_PAGE6_REJECTED', task: task.runtime, rejectedAt: Date.now() },
            window.location.origin,
          );
          window.close();
        } else {
          window.GUI_TASK_TARGETS = null;
          try { window.sessionStorage.removeItem('gui_qt_task_targets'); } catch (_err) {}
          goto('p5', 'page6-preview-rejected-reselect');
        }
      } catch (err) {
        setContinueError(err?.message || String(err));
        setRejectBusy(false);
      }
    };

    return (
      <PageShell>
        <TopBar phase={`2D preview - ${task.title}`} role="Assistant" control={{ label: hasRuntimePreview ? '2D visualization' : 'Generating', tone: hasRuntimePreview ? 'green' : 'amber' }} />
        <Box x={PREVIEW_BOX.left} y={PREVIEW_BOX.top} w={1392} h={668} elev>
          <div style={{ position: 'relative', width: '100%', height: '100%' }}>
            <Stripes x={PREVIEW_FRAME.left} y={PREVIEW_FRAME.top} w={PREVIEW_FRAME.width} h={PREVIEW_FRAME.height} label="RUNTIME 2D TRAJECTORY VISUALIZATION" sublabel={runtimeStatus?.task_visualization_window || 'waiting for runtime preview'} live={!hasRuntimePreview} style={{ position: 'absolute' }} />
            <img
              src={previewFrameSrc}
              alt=""
              onLoad={() => setPreviewOk(true)}
              onError={() => setPreviewOk(false)}
              style={{ position: 'absolute', left: PREVIEW_FRAME.left, top: PREVIEW_FRAME.top, width: PREVIEW_FRAME.width, height: PREVIEW_FRAME.height, objectFit: 'contain', opacity: previewOk ? 1 : 0, background: '#050709', borderRadius: 6, zIndex: 2 }}
            />
            {!hasRuntimePreview && <div style={{ position: 'absolute', left: 40, top: 320, width: 1312, textAlign: 'center', color: 'var(--ink-2)', fontSize: 18, fontWeight: 800, zIndex: previewOk ? 3 : 1 }}>Waiting for runtime to render 2D trajectory visualization...</div>}
          </div>
        </Box>
        {overlayReady && renderRuntimeTrajectoryOverlay(overlay)}
        {continueError && <div role="alert" style={{ position: 'absolute', left: 24, top: 750, width: 1392, color: 'var(--red)', fontSize: 12, textAlign: 'center' }}>{continueError}</div>}
        <Btn x={308} y={continueError ? 770 : 756} w={360} h={48} label={rejectBusy ? 'Returning to targeting...' : 'Reject plan - reselect points'} variant="warning" disabled={!previewReady || continueBusy || rejectBusy} onClick={rejectPlanning} />
        <Btn x={772} y={continueError ? 770 : 756} w={360} h={48} label={continueBusy ? 'Confirming...' : 'Confirm preview - start execution'} variant={previewReady ? 'success' : ''} disabled={!previewReady || continueBusy || rejectBusy} onClick={continueRuntime} />
        <EmergencyBar onStop={() => goto('p9')} />
      </PageShell>
    );
  }

  window.GUI_TASK_MODULES = window.GUI_TASK_MODULES || {};
  window.GUI_TASK_MODULES.vessel = { Page5: VesselTargeting };
  window.GUI_TASK_MODULES.vessel_clipping = window.GUI_TASK_MODULES.vessel;
  console.log('[GUI_TASK_MODULE_REGISTERED]', { module: 'vessel', keys: Object.keys(window.GUI_TASK_MODULES) });
})();

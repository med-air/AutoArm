(function () {
  /* Page 5 tissue targeting. Circle + radius + left-click tangent,
     then POST /api/tasks/points and POST /api/tasks/start/tissue.
     Runtime: VisPlayer.init_run -> tasks/tissue.py execute
     -> Manipulator.tissue_grasp_corrected */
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
      ? overlay.rl_waypoints.filter((p) => p && Number.isFinite(Number(p.u)) && Number.isFinite(Number(p.v))).map((p) => ({ ...project(p), reachable: p.reachable !== false }))
      : [];
    const rlStroke = rlPoints.some((p) => !p.reachable) ? 'var(--red)' : 'var(--blue)';
    const servoFirst = waypoints.length ? project(waypoints[0]) : (path.length ? path[0] : null);
    const rlToServo = (rlPoints.length && servoFirst) ? { from: rlPoints[rlPoints.length - 1], to: servoFirst } : null;
    const orientationSource = waypoints.find(p => Array.isArray(p.orientation_axes) && p.orientation_axes.length) || null;

        return (
          <svg style={{ position: 'absolute', left: PREVIEW_BOX.left + PREVIEW_FRAME.left, top: PREVIEW_BOX.top + PREVIEW_FRAME.top, pointerEvents: 'none', zIndex: 4 }} width={PREVIEW_FRAME.width} height={PREVIEW_FRAME.height} viewBox={`0 0 ${PREVIEW_FRAME.width} ${PREVIEW_FRAME.height}`}>
            <defs>
              <marker id="runtimePathArrowTissue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth={sw(7)} markerHeight={sw(7)} orient="auto">
                <path d="M 0 0 L 10 5 L 0 10 z" fill={pathStroke} />
              </marker>
              <marker id="runtimeAxisArrowTissue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth={sw(6)} markerHeight={sw(6)} orient="auto">
                <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor" />
              </marker>
            </defs>
            {path.length > 1 && <polyline points={path.map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke="rgba(5,7,9,0.75)" strokeWidth={sw(9)} strokeLinecap="round" strokeLinejoin="round" style={{ mixBlendMode: 'multiply' }} />}
            {path.length > 1 && <polyline points={path.map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke={pathStroke} strokeWidth={sw(4)} strokeLinecap="round" strokeLinejoin="round" markerEnd="url(#runtimePathArrowTissue)" />}
            {rlPoints.length > 1 && <polyline points={rlPoints.map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke="rgba(5,7,9,0.75)" strokeWidth={sw(7)} strokeLinecap="round" strokeLinejoin="round" style={{ mixBlendMode: 'multiply' }} />}
            {rlPoints.length > 1 && <polyline points={rlPoints.map(p => `${p.x},${p.y}`).join(' ')} fill="none" stroke={rlStroke} strokeWidth={sw(3)} strokeLinecap="round" strokeLinejoin="round" />}
            {rlToServo && <line x1={rlToServo.from.x} y1={rlToServo.from.y} x2={rlToServo.to.x} y2={rlToServo.to.y} stroke="rgba(5,7,9,0.75)" strokeWidth={sw(7)} strokeLinecap="round" style={{ mixBlendMode: 'multiply' }} />}
            {rlToServo && <line x1={rlToServo.from.x} y1={rlToServo.from.y} x2={rlToServo.to.x} y2={rlToServo.to.y} stroke="#ffe14a" strokeWidth={sw(3)} strokeLinecap="round" />}
            {rlPoints.map((q, i) => (
              <circle key={`rl-${i}`} cx={q.x} cy={q.y} r={sw(6)} fill={q.reachable ? 'var(--blue)' : 'var(--red)'} stroke="#050709" strokeWidth={sw(2)} />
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
          return <line key={`axis-${axis.axis}`} x1={ox + Number(axis.u) * scale} y1={oy + Number(axis.v) * scale} x2={ox + Number(axis.u2) * scale} y2={oy + Number(axis.v2) * scale} stroke={color} strokeWidth={sw(4)} markerEnd="url(#runtimeAxisArrowTissue)" />;
        })}
        {tool && <g transform={`translate(${tool.x},${tool.y}) scale(${visualScale})`}><path d="M 0 -15 L 13 11 L -13 11 Z" fill="var(--blue)" stroke="#050709" strokeWidth="3" /><text x="17" y="6" fill="var(--blue)" stroke="#050709" strokeWidth="4" paintOrder="stroke" fontSize="15" fontWeight="800">TOOL</text></g>}
      </svg>
    );
  }

  function TissueTargeting({ goto, taskSelection, taskTargets, onTaskTargets, onReturnToTaskSelectionAfterCancel, components }) {
    // Page 5 UI for tissue retraction: circle+tangent, start AI, goto p7.
    const { Box, UI, Btn, Stripes, ParamRow, EmergencyBar, TopBar, PageShell, ArmPreflightWarningDialog, LIVE_LEFT_FRAME_SRC, CameraFrame, waitForTaskPicker } = components;
    const task = { id: 'lift', runtime: 'tissue', title: 'Tissue retraction', targetLabel: 'Tissue retraction point', directionLabel: 'Retraction direction point' };
    const initial = taskTargets?.kind === 'tissue_retraction' ? taskTargets : {};
    const [center, setCenter] = useState(initial.center || null);
    const [tangent, setTangent] = useState(initial.tangent || null);
    const [radius, setRadius] = useState(Math.max(1, Number(initial.radiusPx || 42)));
    const [radiusConfirmed, setRadiusConfirmed] = useState(Boolean(initial.radiusPx));
    const [hover, setHover] = useState(null);
    const [cameraOk, setCameraOk] = useState(false);
    const [pickerFrameOk, setPickerFrameOk] = useState(false);
    const [selectionSource, setSelectionSource] = useState(null);
    const [runtimeStatus, setRuntimeStatus] = useState(null);
    const [submitState, setSubmitState] = useState('');
    const [submitBusy, setSubmitBusy] = useState(false);
    const [preflightWarning, setPreflightWarning] = useState(null);
    const ref = useRef(null);
    const initControllerRef = useRef(null);
    const radiusInitializedRef = useRef(Boolean(initial.radiusPx));
    const submittedRef = useRef(false);
    const capturedRef = useRef(null);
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

    useEffect(() => {
      let cancelled = false;
      const refresh = async () => {
        try {
          const res = await fetch('/api/status', { cache: 'no-store' });
          if (!res.ok) return;
          const data = await res.json();
          if (!cancelled) setRuntimeStatus(data);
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
        r: scale,
      };
    };
    const pickerReady = Boolean(runtimeStatus?.task_point_picker_active && runtimeStatus?.task_point_picker_has_frame);
    const usePickerFrame = selectionSource === 'picker';
    const selectionReady = !submitBusy && !submittedRef.current && (usePickerFrame ? pickerFrameOk : cameraOk);
    const pickerFrameSrc = usePickerFrame
      ? `/api/tasks/point-picker/frame?v=${runtimeStatus?.task_point_picker_frame_version || 0}&run=${encodeURIComponent(runNonceRef.current)}`
      : null;
    const liveFallbackSrc = `${LIVE_LEFT_FRAME_SRC}?overlay=none&view=page5-tissue&run=${encodeURIComponent(runNonceRef.current)}`;
    const progressMessage = runtimeStatus?.task_initialization_message;
    const progressAge = runtimeStatus?.task_initialization_stage_elapsed_s || 0;
    const pointPrompt = (submittedRef.current && progressMessage
      ? `${progressMessage}${progressAge >= 10 ? ` (${Math.floor(progressAge)}s; Cancel Task is available)` : ''}` : '') || submitState || runtimeStatus?.task_point_prompt || runtimeStatus?.task_point_picker_message || 'Select the tissue grasp center, confirm the radius, then left-click to choose the grasp direction.';
    const centerReady = Boolean(center);
    const radiusReady = centerReady && radiusConfirmed;
    const directionReady = radiusReady && Boolean(tangent);
    const readyToInitialize = directionReady && selectionReady;
    const activeStep = !centerReady ? 1 : !radiusReady ? 2 : !directionReady ? 3 : 4;
    const stepInstruction = !selectionReady
      ? 'Preparing the targeting view.'
      : activeStep === 1
        ? 'Step 1: Left-click the grasp target. This is where the jaws contact the tissue.'
        : activeStep === 2
          ? 'Step 2: Adjust the sample radius so it covers only the tissue surface, not instruments or background.'
          : activeStep === 3
            ? 'Step 3: Left-click the direction point. The line from center to that point is the grasp direction.'
            : 'Step 4: Inputs are complete. Click Start Task on the right.';
    const pointGuidance = [
      'If you select two points, pick them from top to bottom of the image; the tissue center must come first, then the direction point.',
      'First left-click: grasp target.',
      'Sample radius: cover only the tissue surface.',
      'Left-click a direction point: define the grasp direction.',
    ];
    const submitRuntimePoints = async (signal) => {
      if (submittedRef.current) return;
      const selectedPoints = [center].concat(tangent ? [tangent] : []);
      if (!center) return;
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
            points: selectedPoints,
            radius_px: radius,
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
      taskDebugLog('TISSUE_POINTS_SUBMIT_RESPONSE', { run: runNonceRef.current, ok: true, status: res.status });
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
      const res = await fetch('/api/tasks/select/tissue', {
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
      taskDebugLog('TISSUE_RUNTIME_START_REQUEST', {
        run: runNonceRef.current,
        selection_client_id: getSelectionClientId(),
        href: window.location.href,
        hash: window.location.hash,
      });
      const res = await fetch('/api/tasks/start/tissue', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal,
        body: JSON.stringify({
          client_run_id: runNonceRef.current,
          selection_client_id: getSelectionClientId(),
        }),
      });
      const data = await parseTaskResponse(res, 'Task start failed.');
      taskDebugLog('TISSUE_RUNTIME_START_RESPONSE', {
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
      if (!directionReady || commitBusyRef.current) return;
      if (runtimeStatus?.runtime_task_active && !usePickerFrame) {
        setSubmitState('An earlier initialization is still active. Cancel the task and select it again to capture a fresh frame.');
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
      console.log('[TISSUE_TASK_INITIALIZE_CLICK]', { frameSize, pickerReady });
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
          kind: 'tissue_retraction',
          task,
          center,
          tangent,
          radiusPx: radius,
          source: 'left',
          frame: { width: frameSize.w, height: frameSize.h },
        });
        setSubmitState('Checking target depth; the first model load may take longer...');
        await submitRuntimePoints(controller.signal);
        if (controller.signal.aborted) return;
        taskDebugLog('TISSUE_POINTS_SUBMITTED_WAIT_FOR_ROUTE', { run: runNonceRef.current, pickerReady, directionReady });
        setSubmitState('Points submitted. Calculating trajectory...');
      } catch (err) {
        if (controller.signal.aborted) return;
        console.warn('Task initialization failed:', err);
        if (handlePsa4ControlWarning(err, 'commit')) return;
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
        <TopBar phase={`Targeting - ${task.title}`} role="Assistant" control={{ label: 'Tissue targeting', tone: 'blue' }} />
        <Box x={24} y={88} w={272} h={730}>
          <div style={{ padding: 18 }}>
            <div style={{ fontSize: 18, fontWeight: 800 }}>Tissue retraction targeting</div>
            <div style={{ fontSize: 12, color: 'var(--ink-3)', marginTop: 4, marginBottom: 18 }}>Complete the 4 steps in order, then start the task</div>
            <div style={{ marginBottom: 16, padding: 10, borderRadius: 8, border: '1px solid rgba(255,182,73,0.38)', background: 'rgba(255,182,73,0.07)', color: 'var(--amber)', fontSize: 12, lineHeight: 1.5, fontWeight: 700 }}>
              If you select two points, pick them from top to bottom of the image; the tissue center must come first, then the direction point.
            </div>
            <div className={`step-row ${centerReady ? 'done' : 'active'}`}><div className="step-num">{centerReady ? '✓' : '1'}</div><div className="step-label">Click the tissue grasp center</div></div>
            <div style={{ height: 12, marginLeft: 16, borderLeft: `2px ${center ? 'solid' : 'dashed'} var(--green)` }} />
            <div className={`step-row ${radiusReady ? 'done' : centerReady ? 'active' : ''}`}><div className="step-num">{radiusReady ? '✓' : '2'}</div><div className="step-label">Adjust and confirm the sample radius</div></div>
            <div style={{ height: 12, marginLeft: 16, borderLeft: `2px ${radiusReady ? 'solid' : 'dashed'} ${radiusReady ? 'var(--green)' : 'var(--ink-4)'}` }} />
            <div className={`step-row ${directionReady ? 'done' : radiusReady ? 'active' : ''}`}><div className="step-num">{directionReady ? '✓' : '3'}</div><div className="step-label">Left-click to choose grasp direction</div></div>
            <div style={{ height: 12, marginLeft: 16, borderLeft: `2px ${directionReady ? 'solid' : 'dashed'} ${directionReady ? 'var(--green)' : 'var(--ink-4)'}` }} />
            <div className={`step-row ${readyToInitialize ? 'active' : ''}`}><div className="step-num">4</div><div className="step-label">Click Start Task</div></div>
            <div style={{ marginTop: 22, background: 'rgba(76,201,255,0.06)', border: '1px solid rgba(76,201,255,0.25)', borderRadius: 10, padding: 14 }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--blue)', textTransform: 'uppercase', letterSpacing: 0.6, marginBottom: 6 }}>Current action</div>
              <div style={{ fontSize: 13, color: 'var(--ink-2)', lineHeight: 1.5 }}>{stepInstruction}</div>
            </div>
            <div style={{ display: 'flex', gap: 8, marginTop: 18 }}>
              <Btn x={0} y={0} w={114} h={40} label="Clear direction" disabled={submitBusy || submittedRef.current} onClick={() => setTangent(null)} style={{ position: 'static' }} />
              <Btn x={0} y={0} w={114} h={40} label="Reset" disabled={submitBusy || submittedRef.current} onClick={() => { setCenter(null); setTangent(null); setRadiusConfirmed(false); }} style={{ position: 'static' }} />
            </div>
          </div>
        </Box>

        <UI x={314} y={100} size={20} weight={800}>Tissue retraction - left VideoCapture targeting</UI>
        <div
          ref={ref}
          onClick={(e) => {
            if (!selectionReady || commitBusyRef.current || submittedRef.current) {
              setSubmitState('Preparing point-selection view before selecting points.');
              return;
            }
            setSelectionSource(usePickerFrame ? 'picker' : 'live');
            const point = toLocal(e);
            if (radiusReady) {
              setTangent(point);
            } else {
              setCenter(point);
              setTangent(null);
              setRadiusConfirmed(false);
            }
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
                if (!radiusInitializedRef.current) {
                  radiusInitializedRef.current = true;
                  setRadius(Math.max(1, Math.round(42 * width / 320)));
                }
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
          {center && (
            <>
              {(() => { const c = toDisplay(center); return <div className="taskpoint letter blue" style={{ left: c.x, top: c.y }}><span>C</span></div>; })()}
              <svg style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }} width="790" height="520">
                {(() => { const c = toDisplay(center); const t = toDisplay(tangent); return <><circle cx={c.x} cy={c.y} r={radius * c.r} fill="rgba(76,201,255,0.08)" stroke="var(--blue)" strokeWidth="2" strokeDasharray="6 4" />{t && <line x1={c.x} y1={c.y} x2={t.x} y2={t.y} stroke="var(--green)" strokeWidth="2" strokeDasharray="6 4" />}</>; })()}
              </svg>
              {!radiusConfirmed && (() => {
                const c = toDisplay(center);
                const panelW = 236;
                const panelH = 96;
                const left = Math.max(8, Math.min(790 - panelW - 8, c.x + 18));
                const top = Math.max(8, Math.min(520 - panelH - 8, c.y - 12));
                return (
                  <div
                    onClick={(e) => e.stopPropagation()}
                    onMouseDown={(e) => e.stopPropagation()}
                    style={{ position: 'absolute', left, top, width: panelW, height: panelH, zIndex: 30, padding: 10, borderRadius: 10, background: 'transparent', border: '1px solid rgba(76,201,255,0.45)', boxShadow: 'none', boxSizing: 'border-box' }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11, color: 'var(--ink-2)', marginBottom: 6 }}>
                      <span>Sample radius</span>
                      <span className="mono" style={{ color: radiusConfirmed ? 'var(--green)' : 'var(--blue)', fontWeight: 800 }}>{radius}px</span>
                    </div>
                    <input
                      type="range"
                      min="1"
                      max={Math.max(120, Math.round(120 * frameSize.w / 320))}
                      value={radius}
                      disabled={!centerReady || submitBusy || submittedRef.current}
                      onChange={(e) => { setRadius(Number(e.target.value)); setRadiusConfirmed(false); }}
                      style={{ width: '100%', opacity: centerReady ? 1 : 0.45 }}
                    />
                    <Btn
                      x={0}
                      y={0}
                      w={214}
                      h={32}
                      label={radiusConfirmed ? 'Radius confirmed' : 'Confirm current radius'}
                      variant={radiusConfirmed ? 'success' : centerReady ? 'primary' : ''}
                      disabled={!centerReady || submitBusy || submittedRef.current}
                      onClick={() => setRadiusConfirmed(true)}
                      style={{ position: 'static', marginTop: 6 }}
                    />
                  </div>
                );
              })()}
            </>
          )}
          {tangent && (() => { const t = toDisplay(tangent); return <div className="taskpoint letter green" style={{ left: t.x, top: t.y }}><span>T</span></div>; })()}
        </div>

        <Box x={1124} y={88} w={292} h={474} style={{ overflow: 'hidden' }}>
          <div style={{ padding: 18, height: '100%', boxSizing: 'border-box', display: 'flex', flexDirection: 'column' }}>
            <div style={{ fontSize: 18, fontWeight: 800, marginBottom: 16 }}>Tissue parameters</div>
            <div style={{ flex: '1 1 auto', minHeight: 0, overflowY: 'auto', paddingRight: 4 }}>
              <ParamRow label="Center (px)" value={center ? `${center.x.toFixed(0)} / ${center.y.toFixed(0)}` : '—'} />
              <ParamRow label="Sample radius" value={radiusConfirmed ? `${radius}px - confirmed` : `${radius}px - unconfirmed`} />
              <ParamRow label="Grasp direction point" value={tangent ? `${tangent.x.toFixed(0)} / ${tangent.y.toFixed(0)}` : 'Not selected'} />
              <ParamRow label="Runtime" value={runtimeStatus?.message || 'loading...'} />
              <ParamRow label="Targeting hint" value={pointPrompt} />
              <div style={{ marginTop: 14, padding: 12, borderRadius: 10, border: '1px solid rgba(76,201,255,0.25)', background: 'rgba(76,201,255,0.06)' }}>
                <div style={{ fontSize: 12, fontWeight: 800, color: 'var(--blue)', marginBottom: 8 }}>Targeting notes</div>
                {pointGuidance.map((text, index) => (
                  <div key={text} style={{ display: 'flex', gap: 8, fontSize: 12, color: 'var(--ink-2)', lineHeight: 1.45, marginTop: index ? 6 : 0 }}>
                    <span style={{ color: 'var(--blue)', fontWeight: 800 }}>{index + 1}.</span>
                    <span>{text}</span>
                  </div>
                ))}
              </div>
              <div style={{ marginTop: 16, padding: 12, borderRadius: 10, border: `1px solid ${readyToInitialize ? 'rgba(52,211,153,0.45)' : 'rgba(255,182,73,0.35)'}`, background: readyToInitialize ? 'rgba(52,211,153,0.08)' : 'rgba(255,182,73,0.06)', fontSize: 12, color: readyToInitialize ? 'var(--green)' : 'var(--amber)', lineHeight: 1.45, fontWeight: 700 }}>{readyToInitialize ? 'Inputs complete: click Start Task below.' : stepInstruction}</div>
            </div>
            <Btn x={0} y={0} w={256} h={42} label="Cancel task" sub="Back to task selection" variant="warning" onClick={() => onReturnToTaskSelectionAfterCancel ? onReturnToTaskSelectionAfterCancel('page5-cancel-task-return-task-selection') : goto('p4', 'page5-cancel-task-return-task-selection')} style={{ position: 'static', flex: '0 0 auto', width: '100%', marginTop: 10, zIndex: 20 }} />
            <Btn x={0} y={0} w={256} h={58} label={submitBusy ? 'Submitting...' : !selectionReady ? 'Preparing targeting view' : readyToInitialize ? 'Start Task' : `Finish step ${activeStep} before initializing`} sub={submitBusy ? 'Sending selected points to the runtime' : !selectionReady ? 'Waiting for the left-eye targeting frame' : readyToInitialize ? 'Submit center / radius / direction and open execution monitoring' : 'Complete every step on the left first'} variant={readyToInitialize ? 'success' : ''} big disabled={!readyToInitialize || submitBusy} onClick={commitTargets} style={{ position: 'static', flex: '0 0 auto', width: '100%', marginTop: 10, boxShadow: readyToInitialize ? '0 0 30px rgba(52,211,153,0.34)' : undefined }} />
          </div>
        </Box>
        <EmergencyBar onStop={() => goto('p9')} />
        <ArmPreflightWarningDialog
          title={preflightWarning?.title || 'Unable to initialize the AI task'}
          message={preflightWarning?.message || null}
          primaryLabel={preflightWarning?.reselect ? 'Reselect points' : undefined}
          onPrimary={() => {
            setCenter(null); setTangent(null); setRadiusConfirmed(false);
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
      </PageShell>
    );
  }

  function TissueCheck({ goto, taskSelection, taskTargets, components }) {
    const { Box, Btn, Stripes, ParamRow, EmergencyBar, TopBar, PageShell } = components;
    const task = { id: 'lift', runtime: 'tissue', title: 'Tissue retraction', targetLabel: 'Tissue retraction point', directionLabel: 'Retraction direction point' };
    const [runtimeStatus, setRuntimeStatus] = useState(null);
    const [previewOk, setPreviewOk] = useState(false);
    const [previewVersion, setPreviewVersion] = useState(Date.now());
    const [continueBusy, setContinueBusy] = useState(false);
    const [rejectBusy, setRejectBusy] = useState(false);
    const [continueError, setContinueError] = useState('');
    const center = taskTargets?.center || { x: 395, y: 260 };
    const tangent = taskTargets?.tangent || null;
    const radius = Math.max(1, Number(taskTargets?.radiusPx || 42));
    const depth = 170 + Math.min(60, radius * 0.35);
    const checks = [
      { label: '2D center', ok: Boolean(taskTargets?.center), detail: `${center.x.toFixed(0)} / ${center.y.toFixed(0)}` },
      { label: '2D radius', ok: radius >= 1, detail: `${radius}px` },
      { label: '2D image bounds', ok: center.x >= 0 && center.x <= 790 && center.y >= 0 && center.y <= 520, detail: '790 x 520 ROI' },
      { label: '3D grasp depth', ok: depth > 0, detail: `${depth.toFixed(1)} mm` },
      { label: '3D retraction direction', ok: true, detail: tangent ? 'direction provided' : 'center-only' },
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
    const fallbackCenter = { x: fallbackOx + center.x * fallbackScale, y: fallbackOy + center.y * fallbackScale };
    const fallbackTangent = tangent ? { x: fallbackOx + tangent.x * fallbackScale, y: fallbackOy + tangent.y * fallbackScale } : null;
    const fallbackRadius = radius * fallbackScale;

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
  window.GUI_TASK_MODULES.lift = { Page5: TissueTargeting };
  window.GUI_TASK_MODULES.tissue = window.GUI_TASK_MODULES.lift;
  window.GUI_TASK_MODULES.tissue_retraction = window.GUI_TASK_MODULES.lift;
  console.log('[GUI_TASK_MODULE_REGISTERED]', { module: 'lift', keys: Object.keys(window.GUI_TASK_MODULES) });
})();

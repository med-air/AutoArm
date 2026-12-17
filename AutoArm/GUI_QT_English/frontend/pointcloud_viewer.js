/* Local canvas viewer for a captured 3D scene. No motion or approval requests. */
(function (root) {
  'use strict';
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const vector = p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite);
  const initialYaw = 32 * Math.PI / 180, initialPitch = -24 * Math.PI / 180;
  const fingerColors = { front: '#22d3ee', back: '#fb923c' };
  const cadSources = new Map([
    ['large_clip_applier', '/static/models/large_clip_applier.json?v=3'],
    ['cdf', '/static/models/cdf_head.json?v=1'],
  ]);
  const cachedCad = new Map();
  const validatedCad = new WeakSet();

  function validateCad(asset) {
    if (validatedCad.has(asset)) return;
    if (asset?.version !== 2 || asset.units !== 'm' || !asset.mesh) {
      throw new Error('The preassembled instrument CAD mesh is invalid.');
    }
    const { vertices, triangles, normals, materials } = asset.mesh;
    if (!Array.isArray(vertices) || !vertices.length || vertices.length > 60000 || !vertices.every(vector)
        || !Array.isArray(triangles) || !triangles.length || triangles.length > 100000
        || !triangles.every(face => Array.isArray(face) && face.length === 3
          && face.every(i => Number.isInteger(i) && i >= 0 && i < vertices.length))
        || !Array.isArray(normals) || normals.length !== triangles.length
        || !normals.every(n => vector(n) && Math.abs(Math.hypot(...n) - 1) < 1e-5)
        || !Array.isArray(materials) || materials.length !== triangles.length
        || !materials.every(id => Number.isInteger(id) && id >= 0 && id <= 2)) {
      throw new Error('The preassembled instrument CAD mesh contains invalid geometry.');
    }
    if (!Array.isArray(asset.fingers) || asset.fingers.length !== 2
        || !asset.fingers.every((finger, i) => finger.material === i + 1 && vector(finger.tip)
          && materials.includes(finger.material))) {
      throw new Error('The CAD mesh must label two jaw fingers.');
    }
    validatedCad.add(asset);
  }
  const localTool = [[0, 0, -.025], [0, 0, -.008], [-.004, 0, -.006], [-.0015, 0, 0],
    [.004, 0, -.006], [.0015, 0, 0], [.010, 0, 0], [0, .010, 0], [0, 0, .010]];

  function createModel(scene, cadAsset = null) {
    if (!Array.isArray(scene?.points) || !scene.points.length || scene.points.length > 30000 || !scene.points.every(vector)) {
      throw new Error('The captured point cloud is unavailable or invalid.');
    }
    const points = scene.points.map(p => p.slice());
    const targetMask = points.map((_, i) => scene.target_mask?.length === points.length && scene.target_mask[i] === true);
    const colors = points.map((_, i) => {
      const c = scene.colors?.[i];
      return vector(c) ? `rgb(${c.map(v => Math.round(clamp(v, 0, 255))).join(',')})` : '#75b7dc';
    });
    const target = vector(scene.target) ? scene.target.slice() : null;
    const rotation = target && Array.isArray(scene.rotation) && scene.rotation.length === 3 && scene.rotation.every(vector) ? scene.rotation : null;
    const rotate = p => rotation.map(row => p.reduce((sum, x, j) => sum + row[j] * x, 0));
    const toCamera = p => rotate(p).map((v, i) => v + target[i]);
    const useCad = cadSources.has(scene.tool_model);
    const tool = rotation && !useCad ? localTool.map(toCamera) : [];
    const axes = rotation ? [[.010, 0, 0], [0, .010, 0], [0, 0, .010]].map(toCamera) : [];
    // Front/back describe the initial viewing depth, not a hardware jaw identity.
    // Assign once so a finger keeps its color when the operator rotates the view.
    const initialDepth = p => -Math.cos(initialPitch) * Math.sin(initialYaw) * p[0]
      + Math.sin(initialPitch) * p[1] + Math.cos(initialPitch) * Math.cos(initialYaw) * p[2];
    const fingers = tool.length ? [[1, 2, 3], [1, 4, 5]]
      .sort((a, b) => initialDepth(tool[a[2]]) - initialDepth(tool[b[2]]))
      .map((indices, i) => ({ indices, color: i === 0 ? fingerColors.front : fingerColors.back })) : [];
    let mesh = [], cadFingers = [];
    if (rotation && useCad && cadAsset) {
      validateCad(cadAsset);
      if (cadAsset.tool_model && cadAsset.tool_model !== scene.tool_model) {
        throw new Error('The CAD model does not match the selected instrument.');
      }
      // This is one complete, preassembled mesh. Only apply its planned rigid
      // pose here; STEP placement and normal generation happen in the build tool.
      const vertices = cadAsset.mesh.vertices.map(toCamera);
      const triangles = cadAsset.mesh.triangles.map((indices, i) => ({
        indices, normal: rotate(cadAsset.mesh.normals[i]), material: cadAsset.mesh.materials[i],
      }));
      cadFingers = cadAsset.fingers.map(finger => ({ ...finger, tip: toCamera(finger.tip) }));
      const jaws = cadFingers.slice().sort((a, b) => initialDepth(a.tip) - initialDepth(b.tip));
      jaws[0].color = [34, 211, 238]; jaws[1].color = [251, 146, 60];
      const colors = [[190, 200, 215]];
      for (const jaw of jaws) colors[jaw.material] = jaw.color;
      const shades = colors.map(color => Array.from({ length: 16 }, (_, i) =>
        `rgb(${color.map(v => Math.round(v * (.35 + .65 * i / 15))).join(',')})`));
      mesh = [{ vertices, triangles, shades }];
    }
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (const p of [...points, ...tool, ...mesh.flatMap(part => part.vertices), ...(target ? [target] : [])]) {
      for (let i = 0; i < 3; i++) { low[i] = Math.min(low[i], p[i]); high[i] = Math.max(high[i], p[i]); }
    }
    const center = low.map((v, i) => (v + high[i]) / 2);
    const radius = Math.max(.005, Math.hypot(...high.map((v, i) => v - low[i])) / 2);
    return { points, colors, targetMask, toolVisible: true, target, tool, fingers, cadFingers, axes, mesh, center, radius,
      toolName: mesh.length ? cadAsset.name : null,
      toolKind: mesh.length ? 'cad' : tool.length ? 'schematic' : 'unavailable' };
  }

  function createView(model) {
    let yaw, pitch, zoom, pivot, pan;
    const reset = () => { yaw = initialYaw; pitch = initialPitch; zoom = 1; pivot = model.center.slice(); pan = [0, 0]; };
    reset();
    return {
      reset,
      focusTarget() {
        if (!model.target) return;
        pivot = model.target.slice(); pan = [0, 0]; zoom = clamp(model.radius / .020, .2, 40);
      },
      zoomBy(factor) { if (Number.isFinite(factor) && factor > 0) zoom = clamp(zoom * factor, .2, 40); },
      rotate(dx, dy) { yaw += dx * Math.PI * 2; pitch = clamp(pitch + dy * Math.PI, -1.48, 1.48); },
      panBy(dx, dy) { pan[0] += dx; pan[1] += dy; },
      projection(width, height) {
        const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
        const scale = Math.min(width, height) * .42 / model.radius * zoom;
        const cameraPivot = pivot.slice(), cameraPan = pan.slice();
        return p => {
          const x = p[0] - cameraPivot[0], y = p[1] - cameraPivot[1], z = p[2] - cameraPivot[2];
          return [width * (.5 + cameraPan[0]) + (cy * x + sy * z) * scale,
            height * (.5 + cameraPan[1]) + (sp * sy * x + cp * y - sp * cy * z) * scale,
            -cp * sy * x + sp * y + cp * cy * z];
        };
      },
    };
  }

  function paint(canvas, model, view, dpr) {
    const width = Math.max(1, canvas.clientWidth), height = Math.max(1, canvas.clientHeight);
    const pixelWidth = Math.round(width * dpr), pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) { canvas.width = pixelWidth; canvas.height = pixelHeight; }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0a1016'; ctx.fillRect(0, 0, width, height);
    const project = view.projection(width, height);
    const points = model.points.map((p, i) => ({ p: project(p), color: model.colors[i], target: model.targetMask[i] }));
    points.sort((a, b) => b.p[2] - a.p[2]);
    const size = width < 300 ? 1.3 : 2;
    for (const { p, color, target } of points) {
      if (p[0] < -size || p[0] > width || p[1] < -size || p[1] > height) continue;
      const pointSize = target ? size * 1.8 : size;
      ctx.fillStyle = color; ctx.fillRect(p[0], p[1], pointSize, pointSize);
    }
    // Render the planned CAD surface above the cloud for pose inspection.
    const faces = [], zeroDepth = project([0, 0, 0])[2];
    for (const part of model.toolVisible ? model.mesh : []) {
      const vertices = part.vertices.map(project);
      for (const triangle of part.triangles) {
        const p = triangle.indices.map(i => vertices[i]);
        if (p.every(v => v[0] < 0) || p.every(v => v[0] > width)
            || p.every(v => v[1] < 0) || p.every(v => v[1] > height)) continue;
        const lighting = Math.abs(project(triangle.normal)[2] - zeroDepth);
        faces.push({ p, depth: (p[0][2] + p[1][2] + p[2][2]) / 3,
          color: part.shades[triangle.material][Math.round(clamp(lighting, 0, 1) * 15)] });
      }
    }
    faces.sort((a, b) => b.depth - a.depth);
    for (const { p, color } of faces) {
      ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(p[0][0], p[0][1]);
      ctx.lineTo(p[1][0], p[1][1]); ctx.lineTo(p[2][0], p[2][1]); ctx.closePath(); ctx.fill();
    }
    // Other instruments retain their existing schematic until matching CAD is supplied.
    const line = (a, b, color, thickness) => {
      ctx.strokeStyle = color; ctx.lineWidth = thickness; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    };
    if (model.target) {
      const tip = project(model.target), tool = model.tool.map(project);
      if (tool.length && model.toolVisible) {
        line(tool[0], tool[1], '#f1f4f8', 5);
        const fingers = model.fingers.slice().sort((a, b) => tool[b.indices[2]][2] - tool[a.indices[2]][2]);
        for (const { indices: [base, joint, tip], color } of fingers) {
          line(tool[base], tool[joint], color, 4);
          line(tool[joint], tool[tip], color, 4);
        }
      }
      for (const [index, label, color] of [[0, 'X', '#ff6464'], [1, 'Y', '#70e882'], [2, 'Z', '#64b4ff']]) {
        if (!model.axes[index]) continue;
        const endpoint = project(model.axes[index]);
        line(tip, endpoint, color, 2);
        ctx.fillStyle = color; ctx.font = 'bold 12px sans-serif'; ctx.fillText(label, endpoint[0] + 3, endpoint[1] - 3);
      }
      ctx.strokeStyle = '#ffe14a'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(tip[0], tip[1], 5, 0, Math.PI * 2); ctx.stroke();
    }
  }

  function mount({ canvas, src, onStatus = () => {} }, env = {}) {
    const request = env.fetch || root.fetch.bind(root);
    const raf = env.requestAnimationFrame || root.requestAnimationFrame.bind(root);
    const cancelRaf = env.cancelAnimationFrame || root.cancelAnimationFrame.bind(root);
    const Observer = env.ResizeObserver || root.ResizeObserver;
    const controller = new AbortController();
    let disposed = false, model, view, pending = null, drag = null;
    const listeners = [];
    const draw = () => {
      if (disposed || !model || pending !== null) return;
      pending = raf(() => { pending = null; if (!disposed) paint(canvas, model, view, clamp(root.devicePixelRatio || 1, 1, 2)); });
    };
    const listen = (name, fn, options) => { canvas.addEventListener(name, fn, options); listeners.push([name, fn, options]); };
    const act = fn => { if (view && !disposed) { fn(view); draw(); } };
    listen('wheel', e => {
      e.preventDefault(); e.stopPropagation();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? canvas.clientHeight : 1;
      act(v => v.zoomBy(Math.exp(clamp(-e.deltaY * unit * .0015, -.5, .5))));
    }, { passive: false });
    listen('pointerdown', e => {
      if (!view || ![0, 2].includes(e.button) || drag) return;
      e.preventDefault(); canvas.focus(); canvas.setPointerCapture(e.pointerId);
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
    });
    listen('pointermove', e => {
      if (!drag || drag.id !== e.pointerId) return;
      const rect = canvas.getBoundingClientRect();
      const dx = (e.clientX - drag.x) / Math.max(1, rect.width), dy = (e.clientY - drag.y) / Math.max(1, rect.height);
      drag.x = e.clientX; drag.y = e.clientY;
      act(v => drag.pan ? v.panBy(dx, dy) : v.rotate(dx, dy));
    });
    const end = e => {
      if (drag?.id !== e.pointerId) return;
      drag = null;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    };
    listen('pointerup', end); listen('pointercancel', end); listen('lostpointercapture', end);
    listen('contextmenu', e => e.preventDefault());
    listen('dblclick', e => { e.preventDefault(); act(v => v.focusTarget()); });
    const observer = Observer ? new Observer(draw) : null;
    observer?.observe(canvas);
    const timeout = setTimeout(() => controller.abort(), 10000);
    const ready = (async () => {
      onStatus({ state: 'loading', message: 'Loading 3D scene…' });
      try {
        const response = await request(src, { cache: 'no-store', signal: controller.signal });
        if (!response.ok) {
          const error = await response.json().catch(() => ({}));
          throw new Error(error.detail || `3D scene unavailable (${response.status}).`);
        }
        const scene = await response.json();
        if (disposed) return;
        if (controller.signal.aborted) throw new Error('Loading the 3D scene timed out.');
        let cad = null, warning = '';
        if (cadSources.has(scene.tool_model) && scene.target && scene.rotation) {
          try {
            if (!cachedCad.has(scene.tool_model)) {
              const cadResponse = await request(cadSources.get(scene.tool_model), { cache: 'force-cache', signal: controller.signal });
              if (!cadResponse.ok) throw new Error(`CAD model unavailable (${cadResponse.status}).`);
              cad = await cadResponse.json();
            } else cad = cachedCad.get(scene.tool_model);
            if (disposed) return;
            if (controller.signal.aborted) throw new Error('Loading the CAD model timed out.');
            model = createModel(scene, cad);
            cachedCad.set(scene.tool_model, cad);
          } catch (error) {
            warning = String(error.message || error);
            model = createModel(scene); // Keep the scene without substituting a fake instrument.
          }
        } else model = createModel(scene);
        if (disposed) return;
        if (controller.signal.aborted) throw new Error('Loading the 3D scene timed out.');
        view = createView(model); view.focusTarget(); draw();
        onStatus({ state: 'ready', hasTarget: Boolean(model.target), hasPose: Boolean(model.axes.length),
          hasSegmentation: model.targetMask.some(Boolean),
          hasFingers: Boolean(model.fingers.length || model.mesh.length), toolKind: model.toolKind,
          toolName: model.toolName, warning });
      } catch (error) {
        if (!disposed) onStatus({ state: 'error', message: controller.signal.aborted ? 'Loading the 3D scene timed out.' : String(error.message || error) });
      } finally { clearTimeout(timeout); }
    })();
    return {
      ready, resize: draw,
      zoomIn: () => act(v => v.zoomBy(1.3)), zoomOut: () => act(v => v.zoomBy(1 / 1.3)),
      focusTarget: () => act(v => v.focusTarget()), reset: () => act(v => v.reset()),
      setToolVisible(visible) { if (model) { model.toolVisible = Boolean(visible); draw(); } },
      dispose() {
        disposed = true; controller.abort(); clearTimeout(timeout);
        if (pending !== null) cancelRaf(pending);
        observer?.disconnect();
        for (const [name, fn, options] of listeners) canvas.removeEventListener(name, fn, options);
        if (drag && canvas.hasPointerCapture(drag.id)) canvas.releasePointerCapture(drag.id);
        drag = null; model = view = null;
      },
    };
  }
  const api = { createModel, createView, mount, fingerColors };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.PointCloudViewer = api;
})(typeof window !== 'undefined' ? window : globalThis);

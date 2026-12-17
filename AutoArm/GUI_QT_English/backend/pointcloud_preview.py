"""Read-only, bounded scene snapshot for static and interactive illustrations."""

import threading

import cv2
import numpy as np


class PointCloudPreview:
    """Own a small planning snapshot for browser geometry and a cached JPEG."""

    def __init__(self, depth, intrinsics, color_rgb, waypoints, rotations, task_type=None, segmentation=None):
        task = str(task_type).strip().lower()
        self.tool_model = ('large_clip_applier' if task in {'vessel', 'vessel_clipping'} else
                           'cdf' if task in {'tissue', 'tissue_demo', 'tissue_retraction', 'lift', 'tissue_1', 'tissue_2'} else None)
        depth = np.asarray(depth)
        k = np.asarray(intrinsics, dtype=float)
        if depth.ndim != 2 or not depth.size:
            raise ValueError("No scene depth is available.")
        if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("Scene camera intrinsics are unavailable.")
        # Spend most of the extra detail on the segmented target. Reconstruct
        # only bounded samples; never change the planner's depth or mask.
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any():
            raise ValueError("No valid scene depth is available.")
        mask = np.asarray(segmentation)
        mask = (np.isfinite(mask) & (mask > 0)) if mask.shape == depth.shape else np.zeros(depth.shape, dtype=bool)
        target_indices = np.flatnonzero(mask & valid)
        if len(target_indices) > 16000:
            target_indices = target_indices[np.linspace(0, len(target_indices) - 1, 16000, dtype=int)]
        background_budget = 30000 - len(target_indices)
        step = max(1, int(np.ceil(np.sqrt(depth.size / background_budget))))
        v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
        background = valid[v, u] & ~mask[v, u]
        if background.any():
            lo, hi = np.percentile(depth[v, u][background], [1, 99])
            background &= (depth[v, u] >= lo) & (depth[v, u] <= hi)
        background_indices = v[background] * depth.shape[1] + u[background]
        if len(background_indices) > background_budget:
            background_indices = background_indices[np.linspace(0, len(background_indices) - 1, background_budget, dtype=int)]
        indices = np.concatenate((background_indices, target_indices))
        if not len(indices):
            indices = np.flatnonzero(valid)
            if len(indices) > 30000:
                indices = indices[np.linspace(0, len(indices) - 1, 30000, dtype=int)]
        v, u = np.unravel_index(indices, depth.shape)
        z = depth[v, u].astype(float, copy=True)
        self.points = np.column_stack(((u - k[0, 2]) * z / k[0, 0],
                                       (v - k[1, 2]) * z / k[1, 1], z))
        self.target_mask = mask[v, u].copy()
        color = np.asarray(color_rgb)
        self.colors = None
        if color.shape == depth.shape + (3,):
            self.colors = np.clip(color[v, u][:, ::-1], 0, 255).astype(np.uint8)
        if self.target_mask.any():
            if self.colors is None:
                self.colors = np.full((len(self.points), 3), 130, dtype=np.uint8)
            self.colors = (self.colors * .4).astype(np.uint8)
            self.colors[self.target_mask] = [70, 255, 110]  # BGR: bright green target.
        self.target = None
        self.rotation = None
        if waypoints is not None and len(waypoints):
            target = np.asarray(waypoints[-1], dtype=float).reshape(-1)
            if target.shape == (3,) and np.isfinite(target).all() and target[2] > 0:
                self.target = target.copy()
                if rotations is not None and len(rotations) == len(waypoints):
                    rotation = np.asarray(rotations[-1], dtype=float)
                    if (rotation.shape == (3, 3) and np.isfinite(rotation).all()
                            and np.allclose(rotation.T @ rotation, np.eye(3), atol=0.02)
                            and np.isclose(np.linalg.det(rotation), 1, atol=0.02)):
                        self.rotation = rotation.copy()
        self._lock = threading.Lock()
        self._jpeg = None

    def jpeg(self):
        with self._lock:
            if self._jpeg is None:
                ok, encoded = cv2.imencode('.jpg', self.render(), [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise RuntimeError("Point cloud preview encoding failed.")
                self._jpeg = encoded.tobytes()
            return self._jpeg

    def scene(self):
        """JSON-safe camera-frame geometry in meters, copied for the browser viewer."""
        return {
            "points": self.points.tolist(),
            "colors": self.colors[:, ::-1].tolist() if self.colors is not None else None,
            "target_mask": self.target_mask.tolist(),
            "target": self.target.tolist() if self.target is not None else None,
            "rotation": self.rotation.tolist() if self.rotation is not None else None,
            "tool_model": self.tool_model,
        }

    def render(self):
        """Oblique orthographic view; metric geometry with a schematic tool at the tip."""
        width, height = 480, 360
        frame = np.full((height, width, 3), (20, 15, 10), dtype=np.uint8)
        yaw, pitch = np.deg2rad([32, -24])
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        view = np.array([[cy, 0, sy], [sp * sy, cp, -sp * cy], [-cp * sy, sp, cp * cy]])
        points = self.points @ view.T
        geometry = []
        if self.target is not None:
            geometry.append(self.target)
            if self.rotation is not None:
                # Tool +Z is the shaft axis; X is the jaw-opening axis.
                local = np.array([[0, 0, -.025], [0, 0, -.008],
                                  [-.004, 0, -.006], [-.0015, 0, 0],
                                  [.004, 0, -.006], [.0015, 0, 0],
                                  [.010, 0, 0], [0, .010, 0], [0, 0, .010]])
                geometry.extend(self.target + local @ self.rotation.T)
        special = np.asarray(geometry).reshape(-1, 3) @ view.T
        low, high = np.percentile(points[:, :2], [1, 99], axis=0)
        if len(special):
            low = np.minimum(low, special[:, :2].min(axis=0))
            high = np.maximum(high, special[:, :2].max(axis=0))
        span = np.maximum(high - low, .005)
        scale = min((width - 64) / span[0], (height - 110) / span[1])
        center = (low + high) / 2

        def pixel(p):
            return tuple(np.rint((p[:2] - center) * scale + [width / 2, height / 2]).astype(int))

        pixels = np.rint((points[:, :2] - center) * scale + [width / 2, height / 2]).astype(int)
        # Paint far to near. Bound all pixels before indexing the thumbnail.
        order = np.argsort(points[:, 2])[::-1]
        for i in order:
            x, y = pixels[i]
            if 8 <= x < width - 8 and 42 <= y < height - 42:
                color = self.colors[i] if self.colors is not None else np.array([200, 145, 75])
                frame[y:y + 2, x:x + 2] = color * .85 + 25

        if len(special):
            tip = pixel(special[0])
            if self.rotation is not None:
                p = [pixel(q) for q in special]
                for a, b, thickness in [(1, 2, 7), (2, 3, 4), (3, 4, 4), (2, 5, 4), (5, 6, 4)]:
                    cv2.line(frame, p[a], p[b], (240, 240, 240), thickness, cv2.LINE_AA)
                for endpoint, label, color in [(7, 'X', (90, 90, 255)), (8, 'Y', (110, 235, 100)), (9, 'Z', (255, 160, 60))]:
                    cv2.arrowedLine(frame, tip, p[endpoint], color, 2, cv2.LINE_AA, tipLength=.2)
                    cv2.putText(frame, label, p[endpoint], cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
            cv2.circle(frame, tip, 6, (0, 225, 255), 2, cv2.LINE_AA)
        label = 'Planned pose (schematic)' if self.rotation is not None else 'Target orientation unavailable'
        cv2.putText(frame, '3D SCENE / TARGET POSE', (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, label, (12, height - 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (220, 225, 230), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (255, 255, 255), 2)
        return frame

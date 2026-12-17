"""Best-effort task records. No camera/DDS reads, motion, or inference here.

Control-path calls only copy bounded snapshots and offer them to a bounded
queue. All filesystem operations, rectification and encoding run on a daemon.
"""
from __future__ import annotations

import atexit
import copy
import datetime as dt
import json
import queue
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np


_active = None


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported recording value: {type(value).__name__}")


def _frame(frame):
    result = np.eye(4)
    result[:3, :3] = [[frame.M[r, c] for c in range(3)] for r in range(3)]
    result[:3, 3] = [frame.p[i] for i in range(3)]
    return result


class TaskSessionRecorder:
    def __init__(self, player, task, arm):
        self.player = player
        self.task, self.arm = task, arm
        self.started = time.time()
        self.monotonic_start = time.monotonic()
        self.critical = queue.Queue(maxsize=32)
        self.samples = queue.Queue(maxsize=64)
        self.lock = threading.Lock()
        self.last_observed = {}
        self.latest_transform = None
        self.dropped = {"critical": 0, "samples": 0, "stereo": 0}
        self.closing = threading.Event()
        self.reason = None
        self.disabled = False
        self.stage = "initialization"
        self.flags = {}
        self.saved = set()
        self.frame_index = 0
        self.maps = None
        self.last_pair = None
        self.fs_values = None
        self.initial_left = None
        self.initial_capture = None
        self.prompts = None
        self.proxies = {id(p): name for name in ("psa1", "psa2", "psa3", "psa4")
                        for p in [getattr(player, "p" + name[-1], None)] if p is not None}
        opts = player.player_opts
        self.image_interval = 1.0 / max(0.1, float(getattr(opts, "task_recording_image_fps", 1.0)))
        self.pose_interval = 1.0 / max(0.1, float(getattr(opts, "task_recording_pose_hz", 10.0)))
        root = getattr(opts, "task_recording_root", None)
        date = dt.datetime.now().strftime("%Y-%m-%d")
        base = Path(root) / date if root else Path(opts.save_dir)
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{task}_{arm}")
        self.path = base / "task_sessions" / (dt.datetime.now().strftime("%H%M%S_%f_") + name + "_" + uuid.uuid4().hex[:8])
        fields = ("fs_path", "intrinsics_matrix", "intrinsics_matrix_right", "mani_intrinsics_matrix",
                  "Q", "calibration_data", "kinematics_offset", "tool_offset", "tool_thickness_offset",
                  "tool_thickness_offset_by_tool_type", "shaft_correction_gain", "use_calibrated_function", "depth_inference_scale",
                  "video_left", "video_right", "goal_offset_x", "goal_offset_y", "goal_offset_z")
        self.options = copy.deepcopy({k: getattr(opts, k, None) for k in fields})
        # No imports of runtime_options here: importing it can initialize hardware.
        import sys
        runtime = sys.modules.get("config.runtime_options")
        self.camera_serial = getattr(runtime, "CAMERA_SN", None)
        camera_params = getattr(runtime, "camera_params", None)
        self.camera_parameters = copy.deepcopy({k: v for k, v in vars(camera_params).items()
                                               if not k.startswith("_") and isinstance(v, (np.ndarray, int, float, str, list, tuple, dict))}) if camera_params else {}
        calibrated_utils = sys.modules.get("utils.calibrated_utils")
        self.options["shaft_reference_angle_deg"] = getattr(calibrated_utils, "_shaft_angle_reference_deg", None)
        supervisor = getattr(sys.modules.get("robot.manipulator_core"), "supervisor", None)
        states = getattr(supervisor, "psa_states", None)
        tool_type = getattr(states[3], "toolType", None) if states is not None and len(states) > 3 else None
        self.options["installed_psa4_tool_type_cached"] = tool_type if isinstance(tool_type, (int, np.integer)) else None
        self.thread = threading.Thread(target=self._run, name="TaskSessionRecorder", daemon=True)
        self.thread.start()

    def offer(self, kind, data, critical=True):
        if self.disabled or self.closing.is_set():
            return
        target = self.critical if critical else self.samples
        category = "critical" if critical else "samples"
        if target.full():
            self.dropped[category] += 1
            return
        try:
            if kind == "event":
                self.stage = data.get("stage", self.stage)
            item = (kind, time.time(), time.monotonic() - self.monotonic_start, self.stage, copy.deepcopy(data))
            target.put_nowait(item)
        except queue.Full:
            self.dropped[category] += 1

    def close(self, reason):
        if not self.closing.is_set():
            self.reason = reason
            self.closing.set()  # Never join the writer from the control thread.

    def observe(self, proxy, kind, data):
        if self.disabled or self.closing.is_set():
            return
        arm = self.proxies.get(id(proxy), str(getattr(proxy, "arm_name", "")).lower())
        if arm not in (self.arm, "psa2") or not self.lock.acquire(blocking=False):
            return
        try:
            key, now = (arm, kind), time.monotonic()
            if now - self.last_observed.get(key, -float("inf")) < self.pose_interval:
                return
            self.last_observed[key] = now
            values = data()  # Copy only after rate limiting; never reads the robot.
            if kind == "cam_T_tool_corrected":
                self.latest_transform = copy.deepcopy(dict(observed_at_unix=time.time(), arm=arm, **values))
            self.offer("pose", {"arm": arm, "source": kind, "source_time_unix": None,
                                "freshness": "unknown; existing reader may return cached feedback",
                                **values}, critical=False)
        finally:
            self.lock.release()

    def _json(self, relative, data):
        path = self.path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(_plain(data), indent=2, allow_nan=False))
        temporary.replace(path)

    def _append(self, relative, data):
        path = self.path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps(_plain(data), allow_nan=False) + "\n")

    def _image(self, relative, image):
        import cv2
        path = self.path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Could not write {path}")

    def _array(self, relative, array):
        path = self.path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array, allow_pickle=False)

    def _summary(self, status):
        return dict(schema_version=1, task=self.task, arm=self.arm, camera_serial=self.camera_serial,
                    started_at_unix=self.started, ended_at_unix=time.time() if status != "open" else None,
                    status=status, ended_reason=self.reason, stage=self.stage,
                    task_flags=self.flags, saved_artifacts=sorted(self.saved),
                    stereo_frames_saved=self.frame_index, dropped=self.dropped,
                    image_fps=1.0 / self.image_interval, pose_max_hz_per_source=1.0 / self.pose_interval,
                    depth_units="m", depth_semantics="camera Z", depth_invalid="nonfinite or <= 0",
                    image_color_order="PNG BGR encoding; decoded RGB by standard image viewers",
                    unrectified_definition="pipeline image after camera side-border cropping",
                    pose_units="m", rotation_format="3x3 matrices; transform maps source to destination",
                    pose_sampling="observations of existing reads only, not guaranteed fresh or periodic",
                    complete=self.dropped["critical"] == 0 and status == "closed",
                    required_initial_artifacts_present={k: k in self.saved for k in
                        ("initial_raw", "initial_rectified", "prompts", "perception", "planning")})

    def _overlay(self):
        import cv2
        if self.initial_left is None or self.prompts is None:
            return
        overlay = self.initial_left.copy()
        for i, point in enumerate(self.prompts["effective_points_xy"]):
            xy = tuple(int(round(v)) for v in point[:2])
            cv2.circle(overlay, xy, 5, (0, 255, 255), 2)
            cv2.putText(overlay, str(i), (xy[0] + 7, xy[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
        self._image("initial/left_prompt_overlay.png", overlay)

    def _handle(self, item):
        kind, timestamp, elapsed, stage, data = item
        envelope = dict(observed_at_unix=timestamp, elapsed_s=elapsed, stage=stage)
        if kind == "initial_snapshot":
            self._write_retained_pair()
            for artifact, payload in data.items():
                self._handle((artifact, timestamp, elapsed, stage, payload))
        elif kind == "initial_raw":
            for side in ("left", "right"):
                self._image(f"initial/{side}_unrectified.png", data[side])
            self._json("initial/capture.json", dict(**envelope, source_timestamps=None,
                       note="Exact pair used for point selection; acquisition timestamps unavailable"))
            self.fs_values = data["rectification"]
            self._json("calibration/rectification.json", self.fs_values)
        elif kind == "initial_rectified":
            self.initial_left = data["left"]
            for side in ("left", "right"):
                self._image(f"initial/{side}_rectified.png", data[side])
            self._overlay()
        elif kind == "prompts":
            self.prompts = data
            self._json("initial/point_prompts.json", dict(**envelope, **data))
            self._overlay()
        elif kind == "perception":
            self._array("initial/depth_m.npy", data["depth"])
            self._array("initial/segmentation.npy", data["segmentation"])
            self._image("initial/segmentation_preview.png", (data["segmentation"] != 0).astype(np.uint8) * 255)
            depth = np.asarray(data["depth"])
            valid = np.isfinite(depth) & (depth > 0)
            preview = np.zeros(depth.shape, np.uint8)
            if valid.any():
                lo, hi = np.percentile(depth[valid], [1, 99])
                preview[valid] = np.clip((depth[valid] - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
            self._image("initial/depth_preview.png", preview)
            self._json("initial/geometry.json", dict(**envelope, intrinsics=data["intrinsics"],
                       depth_shape=depth.shape, depth_units="m", depth_semantics="camera Z",
                       coordinate_frame="rectified_left_camera", invalid="nonfinite or <= 0"))
        elif kind == "planning":
            self._json("trajectory/planned.json", dict(**envelope, **data))
            self._json("task_metadata.json", dict(**envelope, **self._task_metadata(data)))
            self._array("calibration/basePSM_T_cam.npy", data["basePSM_T_cam"])
            self._array("calibration/cam_T_basePSM.npy", data["cam_T_basePSM"])
        elif kind == "pose":
            self._append("trajectory/executed.jsonl", dict(**envelope, **data))
        elif kind == "event":
            self._append("events.jsonl", {**envelope, **data})
        else:
            self._json(f"{kind}.json", dict(**envelope, **data))
        self.saved.add(kind)

    def _task_metadata(self, data):
        """Writer-only metadata formatting; no hardware reads or planner changes."""
        plan = data.get("plan") or {}
        geometry = dict(plan.get("recording_geometry") or {})
        base_T_cam = np.asarray(data["basePSM_T_cam"])
        cam_T_base = np.asarray(data["cam_T_basePSM"])
        for name in ("anatomical_target", "vessel_axis", "vessel_tangent", "surface_normal", "tangent"):
            value = geometry.get(name + "_cam")
            if value is not None:
                geometry[name + "_rcm"] = base_T_cam[:3, :3] @ np.asarray(value)
                if name == "anatomical_target":
                    geometry[name + "_rcm"] += base_T_cam[:3, 3]
        command_grasp = plan.get("psm_goal")
        waypoints = data.get("waypoints_cam")
        grasp_tip = waypoints[-1] if waypoints is not None and len(waypoints) else None
        return dict(task=self.task, arm=self.arm, geometry=geometry,
                    units=dict(position="m", angle="deg"),
                    convention=data.get("convention"),
                    frame_note="camera is the planner camera frame; RCM is the command/PSM frame",
                    grasp_command_origin_rcm=command_grasp,
                    grasp_command_origin_cam=(cam_T_base[:3, :3] @ np.asarray(command_grasp)
                                              + cam_T_base[:3, 3]) if command_grasp is not None else None,
                    grasp_tip_preview_cam=grasp_tip,
                    grasp_tip_preview_rcm=(base_T_cam[:3, :3] @ np.asarray(grasp_tip)
                                           + base_T_cam[:3, 3]) if grasp_tip is not None else None,
                    final_rotation_cam=plan.get("rotation_cam"), final_rotation_rcm=plan.get("rotation_pose"),
                    approach_axis_rcm=plan.get("approach_axis_psm"),
                    pregrasp_command_origin_rcm=plan.get("psm_goal_pre"),
                    lift_command_origin_rcm=plan.get("psm_goal_lift"),
                    cam_T_rcm=data["cam_T_basePSM"], rcm_T_cam=data["basePSM_T_cam"],
                    initial_cam_T_tool=data.get("initial_tool_cam"),
                    initial_tip_cam=data.get("initial_tip_cam"),
                    transform_observation=data.get("transform_observation"),
                    transform_note="Latest existing transform observation at planning; tool_rcm/cam_rcm map RCM to world. Not a synchronized extra read.",
                    tool_offset=plan.get("tool_offset"),
                    pre_offset_distance=plan.get("pre_offset_distance"),
                    grasp_penetration=plan.get("grasp_penetration"))

    def _write_retained_pair(self):
        """Writer-only flush, also used when point selection was cancelled."""
        capture = self.initial_capture
        if capture is None:
            return
        timestamp, elapsed, data = capture
        for artifact, payload in data.items():
            self._handle((artifact, timestamp, elapsed, "initialization", payload))
        self.initial_capture = None

    def _stereo(self):
        import cv2
        caps = [getattr(self.player, name, None) for name in ("cap_0", "cap_2")]
        snapshots = [cap.latest_snapshot() if callable(getattr(cap, "latest_snapshot", None)) else None for cap in caps]
        if self.fs_values is None or any(s is None for s in snapshots):
            self.dropped["stereo"] += 1
            return
        (left, lt), (right, rt) = snapshots
        pair = (lt, rt)
        if pair == self.last_pair or max(time.time() - lt, time.time() - rt) > 2.0:
            self.dropped["stereo"] += 1
            return
        self.last_pair = pair
        size = left.shape[1], left.shape[0]
        if left.shape != right.shape:
            self.dropped["stereo"] += 1
            return
        if self.maps is None or self.maps[0] != size:
            # Match camera_utils.my_rectify: OpenCV requires consistent types.
            v = {key: np.asarray(value, dtype=np.float64) for key, value in self.fs_values.items()}
            v["T"] = v["T"].reshape(3, 1)
            r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(v["M1"], v["D1"], v["M2"], v["D2"], size,
                                                      v["R"], v["T"], flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
            maps = [cv2.initUndistortRectifyMap(v[m], v[d], r, p, size, cv2.CV_32FC1)
                    for m, d, r, p in (("M1", "D1", r1, p1), ("M2", "D2", r2, p2))]
            self.maps = size, maps
            self._json(f"calibration/rectified_geometry_{size[0]}x{size[1]}.json",
                       dict(size_wh=size, R1=r1, R2=r2, P1=p1, P2=p2, Q=q))
        rectified = [cv2.remap(img, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                     for img, maps in zip((left, right), self.maps[1])]
        index = f"{self.frame_index:06d}"
        for side, raw, rect in zip(("left", "right"), (left, right), rectified):
            self._image(f"images/{side}_unrectified/{index}.png", raw)
            self._image(f"images/{side}_rectified/{index}.png", rect)
        self._append("frames.jsonl", dict(frame_id=index, left_capture_unix=lt, right_capture_unix=rt,
                     capture_skew_s=abs(lt - rt), elapsed_s=time.monotonic() - self.monotonic_start, stage=self.stage,
                     size_wh=size, rectification_geometry=f"calibration/rectified_geometry_{size[0]}x{size[1]}.json"))
        self.frame_index += 1

    def _run(self):
        try:
            self._json("session.json", self._summary("open"))
            self._json("calibration/runtime_parameters.json", self.options)
            self._json("calibration/camera_parameters.json", self.camera_parameters)
            print(f"[TASK_RECORDING] Saving session: {self.path}", flush=True)
            next_image = time.monotonic()
            while not self.closing.is_set() or not self.critical.empty() or not self.samples.empty():
                item = None
                try:
                    item = self.critical.get_nowait()
                except queue.Empty:
                    try:
                        item = self.samples.get(timeout=.05)
                    except queue.Empty:
                        pass
                if item is not None:
                    self._handle(item)
                now = time.monotonic()
                if not self.closing.is_set() and now >= next_image:
                    next_image = now + self.image_interval
                    self._stereo()
            self._write_retained_pair()
            self._json("session.json", self._summary("closed"))
        except Exception as exc:
            self.disabled = True
            self.reason = f"recording_error: {exc}"
            self.closing.set()
            print(f"[TASK_RECORDING] Disabled recording only: {exc}", flush=True)
            try:
                self._json("session.json", self._summary("recording_error"))
            except Exception:
                pass
        finally:
            self.initial_capture = None
            # Release array snapshots even when a disk failure stopped draining.
            for pending in (self.critical, self.samples):
                while not pending.empty():
                    try:
                        pending.get_nowait()
                    except queue.Empty:
                        break


def start_session(player, task, arm):
    global _active
    try:
        close_session(reason="superseded_by_new_task")
        if not getattr(player.player_opts, "task_recording_enabled", False):
            return
        recorder = TaskSessionRecorder(player, task, arm)
        player.task_session_recorder = recorder
        _active = recorder
    except Exception as exc:
        print(f"[TASK_RECORDING] Could not start recording: {exc}", flush=True)


def record(player, kind, **data):
    try:
        recorder = getattr(player, "task_session_recorder", None)
        if recorder is not None:
            recorder.offer(kind, data)
    except Exception:
        pass


def retain_initial_pair(player, raw_pair, rectified_pair, fs):
    """Retain the exact capture once; no file submission or additional reads."""
    try:
        recorder = getattr(player, "task_session_recorder", None)
        if recorder is None or recorder.disabled or recorder.closing.is_set() or recorder.fs_values is not None:
            return
        data = copy.deepcopy({
            "initial_raw": dict(left=raw_pair[0], right=raw_pair[1],
                                rectification={key: fs.getNode(key).mat() for key in ("M1", "D1", "M2", "D2", "R", "T")}),
            "initial_rectified": dict(left=rectified_pair[0], right=rectified_pair[1]),
        })
        recorder.initial_capture = (time.time(), time.monotonic() - recorder.monotonic_start, data)
        # The 1 FPS worker can run while point selection/inference is pending.
        recorder.fs_values = data["initial_raw"]["rectification"]
    except Exception:
        pass


def save_initial_snapshot(player, submitted_points):
    """Submit prompts, depth and segmentation together once inference finishes."""
    try:
        recorder = getattr(player, "task_session_recorder", None)
        if recorder is None or recorder.disabled or recorder.closing.is_set():
            return
        points = player.point
        image_size = player.latest_frame1.shape[1::-1]
        segmentation_points = points if player.player_opts.multiple_prompt else [player.object_point, player.place_point]
        recorder.offer("initial_snapshot", {
            "initial/submitted_prompts": dict(points_xy=submitted_points, image_size_wh=image_size,
                                               coordinate_frame="rectified_left_camera"),
            "prompts": dict(effective_points_xy=points, image_size_wh=image_size,
                            coordinate_frame="rectified_left_camera", task=player.task,
                            point_roles=["target"] + ["direction" if player.task == "vessel" and i == 1
                                                     else "background" for i in range(1, len(points))],
                            segmentation_points_xy=segmentation_points,
                            segmentation_labels=[1] + [0] * (len(segmentation_points) - 1),
                            sample_radius_px=player.tissue_sample_radius_px),
            "perception": dict(depth=player.depth_img, segmentation=player.latest_seg_img,
                               intrinsics=player.intrinsics_matrix),
        })
    except Exception:
        pass


def save_plan(player, **preview):
    """Submit the runtime's existing plan and preview; never recalculate them."""
    try:
        record(player, "planning", plan=getattr(player.manipulator, "planned_trajectory", None),
               transform_observation=getattr(getattr(player, "task_session_recorder", None), "latest_transform", None),
               basePSM_T_cam=player.basePSM_T_cam, cam_T_basePSM=player.cam_T_basePSM,
               convention="T_A_B maps coordinates in B to A; psm is command/RCM frame", **preview)
    except Exception:
        pass


def observe_pose(proxy, api_name, frame):
    try:
        if _active is not None:
            _active.observe(proxy, api_name, lambda: dict(matrix=_frame(frame),
                            jaw_cached=getattr(proxy, "jaw", None), jaw_source_time_unix=None))
    except Exception:
        pass


def observe_transform(proxy, matrix, **inputs):
    try:
        if _active is not None:
            _active.observe(proxy, "cam_T_tool_corrected", lambda: dict(matrix=matrix, **inputs))
    except Exception:
        pass


def observe_feedback(proxy, sample):
    try:
        if _active is not None:
            _active.observe(proxy, "reset_verified_cp", lambda: dict(
                **sample, freshness="received after draining feedback queue"))
    except Exception:
        pass


def status_event(event, snapshot):
    try:
        recorder = _active
        if recorder is None or recorder.closing.is_set():
            return
        recorder.flags = dict(snapshot)
        recorder.offer("event", dict(event=event, flags=snapshot, stage=event.lower()))
        if event == "FINAL_CONFIRMATION_RESOLVED" and snapshot.get("final_confirmation_resolution") == "confirmed":
            recorder.close("task_end_confirmed")
        elif event in ("ARM_RESET_COMPLETED", "ARM_RESET_FAILED", "SESSION_FLAGS_RESET"):
            recorder.close(event.lower())
    except Exception:
        pass


def task_finished(player):
    try:
        from task_status_flags import get_task_flags_snapshot
        flags = get_task_flags_snapshot()
        record(player, "event", event="task_thread_finished", flags=flags,
               voice_handoff=bool(getattr(player, "_tissue_lift_voice_handoff", False)))
        # Accepted confirmation closes recording; otherwise retain the reset fallback.
        if not flags.get("arm_reset_requested") and not flags.get("task_completed"):
            close_session(player, "task_cancelled_or_failed")
    except Exception:
        pass


def close_session(player=None, reason="runtime_shutdown"):
    try:
        recorder = getattr(player, "task_session_recorder", None) if player is not None else _active
        if recorder is not None:
            recorder.close(reason)
    except Exception:
        pass


def _shutdown():
    close_session(reason="process_shutdown")
    # Only at interpreter exit; no wait in reset, emergency or task cleanup.
    if _active is not None and _active.thread is not threading.current_thread():
        _active.thread.join(timeout=1.0)


atexit.register(_shutdown)

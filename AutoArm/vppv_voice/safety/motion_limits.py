"""Cartesian command limiter for tool-arm motion."""

import math
import time

import numpy as np
from utils.calibrated_utils import move_command_cp, read_command_cp


MAX_TOOL_TRANSLATION_PER_COMMAND_M = 0.01
MAX_TOOL_ROTATION_PER_COMMAND_DEG = 30.0


def _frame_rotation_matrix(pose) -> np.ndarray:
    """Copy a PyCSR rotation into a 3x3 numpy matrix."""
    rot = pose.M
    return np.array(
        [
            [rot[0, 0], rot[0, 1], rot[0, 2]],
            [rot[1, 0], rot[1, 1], rot[1, 2]],
            [rot[2, 0], rot[2, 1], rot[2, 2]],
        ],
        dtype=float,
    )


def _slerp_rotation_matrix(start_rot: np.ndarray, end_rot: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate orientation from ``start_rot`` to ``end_rot`` at fraction ``alpha``."""
    from scipy.spatial.transform import Rotation as R

    start = R.from_matrix(np.asarray(start_rot, dtype=float).reshape(3, 3))
    end = R.from_matrix(np.asarray(end_rot, dtype=float).reshape(3, 3))
    relative = start.inv() * end
    return (start * R.from_rotvec(relative.as_rotvec() * float(alpha))).as_matrix()


def move_cp_limited(
    proxy,
    target_pose,
    *,
    acc,
    duration,
    jaw,
    max_segment_m=MAX_TOOL_TRANSLATION_PER_COMMAND_M,
    max_rotation_step_deg=MAX_TOOL_ROTATION_PER_COMMAND_DEG,
    safety_check=None,
    cancel_check=None,
):
    """Move to ``target_pose`` with translation and rotation segmented.

    Previously only translation was split into 1 cm steps while the full target
    orientation was commanded on every segment. Large undos (calibration Move
    Back, post-task reset) then under-converged in rotation. Segment count now
    also respects ``max_rotation_step_deg``, and each segment slerps orientation.
    """
    import PyCSR

    current_pose = read_command_cp(proxy)
    current = np.asarray([current_pose.p[0], current_pose.p[1], current_pose.p[2]], dtype=float)
    target = np.asarray([target_pose.p[0], target_pose.p[1], target_pose.p[2]], dtype=float)
    current_rot = _frame_rotation_matrix(current_pose)
    target_rot = _frame_rotation_matrix(target_pose)
    displacement = target - current
    distance_m = float(np.linalg.norm(displacement))
    relative_rot = current_rot.T @ target_rot
    rotation_cosine = float(
        np.clip((np.trace(relative_rot) - 1.0) / 2.0, -1.0, 1.0)
    )
    rotation_angle_deg = float(np.degrees(np.arccos(rotation_cosine)))
    translation_segments = max(1, int(math.ceil(distance_m / float(max_segment_m))))
    rotation_segments = max(
        1,
        int(math.ceil(rotation_angle_deg / max(1e-6, float(max_rotation_step_deg)))),
    )
    segment_count = max(translation_segments, rotation_segments)

    segment_duration = max(1, float(duration) / float(segment_count))

    if cancel_check is not None and cancel_check():
        raise RuntimeError("Motion cancelled before command dispatch.")
    if safety_check is not None:
        safety_check()
    for segment_index in range(1, segment_count + 1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Motion cancelled before next segment.")
        alpha = segment_index / float(segment_count)
        position = current + displacement * alpha
        rotation = _slerp_rotation_matrix(current_rot, target_rot, alpha)
        goal = PyCSR.Frame(
            PyCSR.Rotation(
                rotation[0, 0], rotation[0, 1], rotation[0, 2],
                rotation[1, 0], rotation[1, 1], rotation[1, 2],
                rotation[2, 0], rotation[2, 1], rotation[2, 2],
            ),
            PyCSR.Vector(position[0], position[1], position[2]),
        )
        move_command_cp(proxy, goal, acc=acc, duration=segment_duration, jaw=jaw)
        sleep_deadline = time.monotonic() + segment_duration
        while time.monotonic() < sleep_deadline:
            if cancel_check is not None and cancel_check():
                raise RuntimeError("Motion cancelled during segment.")
            time.sleep(max(0.0, min(0.05, sleep_deadline - time.monotonic())))
        if safety_check is not None:
            safety_check()

    return segment_count, segment_duration

from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R
from utils.calibrated_utils import read_command_cp


def check_rotation_reachability(rotation_matrix: np.ndarray, rotation_limits: dict) -> Tuple[bool, str]:
    """Check if a target rotation is within configured Euler RPY limits."""
    rpy = R.from_matrix(rotation_matrix).as_euler("xyz", degrees=False)
    roll, pitch, yaw = rpy[0], rpy[1], rpy[2]
    lim = rotation_limits
    warnings = []
    if not (lim["roll_min"] <= roll <= lim["roll_max"]):
        warnings.append(
            f"Roll {np.degrees(roll):.1f} deg out of range "
            f"[{np.degrees(lim['roll_min']):.1f}, {np.degrees(lim['roll_max']):.1f}] deg"
        )
    if not (lim["pitch_min"] <= pitch <= lim["pitch_max"]):
        warnings.append(
            f"Pitch {np.degrees(pitch):.1f} deg out of range "
            f"[{np.degrees(lim['pitch_min']):.1f}, {np.degrees(lim['pitch_max']):.1f}] deg"
        )
    if not (lim["yaw_min"] <= yaw <= lim["yaw_max"]):
        warnings.append(
            f"Yaw {np.degrees(yaw):.1f} deg out of range "
            f"[{np.degrees(lim['yaw_min']):.1f}, {np.degrees(lim['yaw_max']):.1f}] deg"
        )
    if warnings:
        return False, " | ".join(warnings)
    return True, ""


def check_state_alignment(proxy, desired_rotation: np.ndarray, angle_threshold_deg: float = 5.0) -> Tuple[bool, str]:
    """Check if current tool rotation is aligned with desired rotation."""
    try:
        current_pose = read_command_cp(proxy)
        current_rot = np.array(
            [
                [current_pose.M[0, 0], current_pose.M[0, 1], current_pose.M[0, 2]],
                [current_pose.M[1, 0], current_pose.M[1, 1], current_pose.M[1, 2]],
                [current_pose.M[2, 0], current_pose.M[2, 1], current_pose.M[2, 2]],
            ]
        )
    except Exception as e:
        return False, f"Failed to read current pose for alignment check: {e}"

    delta_R = current_rot.T @ desired_rotation
    cos_theta = (np.trace(delta_R) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    angle_deg = np.degrees(np.arccos(cos_theta))
    if angle_deg > angle_threshold_deg:
        return (
            False,
            f"Current rotation misaligned from desired by {angle_deg:.1f}° "
            f"(threshold {angle_threshold_deg:.1f}°).",
        )
    return True, ""

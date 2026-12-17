"""Fresh-feedback pose verification for Cartesian reset."""

import time

import numpy as np
from interaction.task_session_recorder import observe_feedback


POSITION_TOLERANCE_M = 0.001
ROTATION_TOLERANCE_DEG = 1.0


def capture_feedback(proxy, calibrated, cancel_check=lambda: False, timeout=1.0):
    """Drain queued CP, then require a newly received sample; copy mutable SDK state.

    The SDK exposes no CP source timestamp. Receipt after draining is a freshness
    check, not a guarantee about transport latency or physical tool accuracy.
    """
    suffix = "_calibrated" if calibrated else ""
    reader = getattr(proxy, "read_pose_twist_jaw_bTVMt" + suffix)
    reader()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cancel_check():
            raise RuntimeError("Reset feedback read cancelled.")
        if reader():
            pose = getattr(proxy, "pose_bTVMt" + suffix)
            position = np.array([pose.p[i] for i in range(3)], dtype=float)
            rotation = np.array([[pose.M[i, j] for j in range(3)] for i in range(3)], dtype=float)
            if not np.isfinite(position).all() or not np.isfinite(rotation).all():
                raise RuntimeError("Non-finite reset pose feedback.")
            sample = dict(position=position.tolist(), rotation=rotation.tolist(),
                          received_at_unix=time.time(), calibrated=bool(calibrated))
            observe_feedback(proxy, sample)
            return sample
        time.sleep(0.02)
    raise RuntimeError("Timed out waiting for fresh Cartesian feedback.")


def verify_return(proxy, target, calibrated, cancel_check, timeout=2.0):
    """Require three consecutive fresh samples within 1 mm and 1 degree."""
    target_position = np.asarray(target["position"], dtype=float).reshape(3)
    target_rotation = np.asarray(target["rotation"], dtype=float).reshape(3, 3)
    if not np.isfinite(target_position).all() or not np.isfinite(target_rotation).all():
        raise RuntimeError("Invalid reset target")
    if "calibrated" in target and target["calibrated"] != bool(calibrated):
        raise RuntimeError("Reset coordinate mode changed since recording")
    deadline = time.monotonic() + timeout
    consecutive = 0
    while time.monotonic() < deadline:
        sample = capture_feedback(proxy, calibrated, cancel_check,
                                  timeout=min(0.5, max(0.0, deadline - time.monotonic())))
        position_error = float(np.linalg.norm(np.asarray(sample["position"]) - target_position))
        relative = target_rotation.T @ np.asarray(sample["rotation"])
        angle = float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
        within = position_error <= POSITION_TOLERANCE_M and angle <= ROTATION_TOLERANCE_DEG
        consecutive = consecutive + 1 if within else 0
        if consecutive >= 3:
            if cancel_check():
                raise RuntimeError("Reset verification cancelled")
            return True
        time.sleep(0.1)
    return False

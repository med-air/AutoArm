"""Shared camera-frame projection; no robot or calibration initialization."""

import numpy as np


def project_camera_point(point, intrinsics, distortion_coeffs=None):
    """Return (u, v) as floats; raise ValueError for invalid projection inputs.

    Points must be finite and in front of the camera (Z > 1e-9 metres).
    Off-image pixels are valid. Only drawing callers should round pixels.
    """
    try:
        p = np.asarray(point, dtype=float).reshape(3)
        k = np.asarray(intrinsics, dtype=float).reshape(3, 3)
    except (TypeError, ValueError) as exc:
        raise ValueError("Projection requires a 3D point and 3x3 intrinsics.") from exc
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(k)):
        raise ValueError("Projection inputs must be finite.")
    if p[2] <= 1e-9:
        raise ValueError("Projection requires positive camera depth greater than 1e-9 m.")
    if distortion_coeffs is not None:
        import cv2

        try:
            distortion = np.asarray(distortion_coeffs, dtype=float).reshape(-1)
            if distortion.size not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(distortion)):
                raise ValueError("Invalid distortion coefficients.")
            pixels, _ = cv2.projectPoints(
                p.reshape(1, 1, 3), np.zeros(3), np.zeros(3), k, distortion
            )
            uv = pixels.reshape(2)
        except (TypeError, ValueError, cv2.error) as exc:
            raise ValueError("Invalid distorted projection.") from exc
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            uvw = k @ p
            if not np.all(np.isfinite(uvw)) or abs(uvw[2]) <= 1e-9:
                raise ValueError("Invalid homogeneous projection.")
            uv = uvw[:2] / uvw[2]
    if not np.all(np.isfinite(uv)):
        raise ValueError("Projected pixels must be finite.")
    return float(uv[0]), float(uv[1])

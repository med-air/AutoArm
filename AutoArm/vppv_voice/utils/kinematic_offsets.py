"""Validated per-arm calibration offsets, read from the live player options."""

from collections.abc import Mapping

import numpy as np


def get_arm_kinematic_offset(player_opts, arm_id):
    """Return a copied xyz offset in metres; invalid/missing calibration raises ValueError.

    Validation happens on lookup, never during GUI startup. A configured zero
    vector is valid; absent calibration is not silently replaced with zeros.
    """
    key = str(arm_id or "").strip().lower()
    if key not in {"psa1", "psa2", "psa3", "psa4"}:
        raise ValueError(f"Invalid calibration arm id: {arm_id!r}.")
    offsets = getattr(player_opts, "kinematics_offset", None)
    if not isinstance(offsets, Mapping) or key not in offsets:
        raise ValueError(f"Missing kinematic offset for {key.upper()}; configure its xyz calibration in metres.")
    try:
        offset = np.array(offsets[key], dtype=float, copy=True).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid kinematic offset for {key.upper()}: expected three finite numbers in metres.") from exc
    if offset.size != 3 or not np.all(np.isfinite(offset)):
        raise ValueError(f"Invalid kinematic offset for {key.upper()}: expected three finite numbers in metres.")
    return offset

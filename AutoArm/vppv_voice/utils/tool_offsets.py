"""Select the configured tool offset from the installed PSA4 tool type."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import numpy as np


# PSA4 clip-applier toolType to player_opts.tool_offset key.
VESSEL_CLIP_TOOL_OFFSET_KEYS = {
    41011: "vessel",  # Medium Large Clip Applier
    41012: "Vessel",  # Large Clip Applier
}

VESSEL_TASK_NAMES = {"vessel", "vessel_clipping"}


def coerce_tool_type(raw: Any) -> Optional[int]:
    try:
        if raw is None:
            return None
        return int(raw)
    except (TypeError, ValueError):
        return None


def _as_offset_vector(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    assert arr.shape[0] == 3
        # return np.array([0.0, 0.0, 0.0], dtype=float)
    return arr


def _normalize_clip_key_map(key_map: Mapping[Any, Any]) -> dict:
    normalized = {}
    for key, value in dict(key_map).items():
        coerced = coerce_tool_type(key)
        if coerced is None:
            continue
        normalized[coerced] = value
    return normalized


def resolve_task_tool_offset(
    player_opts: Any,
    task_name: Optional[str] = None,
    tool_type: Any = None,
) -> Tuple[np.ndarray, Optional[str], Optional[int]]:
    """Return the configured offset, selected key, and normalized tool type.

    Vessel tasks prefer the installed tool-type mapping. Other tasks use their
    task-name entry, with case and vessel-alias fallbacks for compatibility.
    """
    options = player_opts if player_opts is not None else None

    offsets = getattr(options, "tool_offset", {})
    if not isinstance(offsets, Mapping):
        offsets = {}

    configured_map = getattr(options, "vessel_clip_tool_offset_keys", None)
    if not isinstance(configured_map, Mapping) or not configured_map:
        configured_map = VESSEL_CLIP_TOOL_OFFSET_KEYS
    tool_map = _normalize_clip_key_map(configured_map)

    normalized_type = coerce_tool_type(tool_type)
    task_key = str(task_name or "").strip()
    task_lower = task_key.lower()
    offset_key = None

    is_vessel_task = not task_lower or task_lower in VESSEL_TASK_NAMES
    if is_vessel_task and normalized_type in tool_map:
        offset_key = tool_map[normalized_type]
    else:
        for candidate in (task_key, task_lower):
            if candidate in offsets:
                offset_key = candidate
                break

        # if (
        #     offset_key is None
        #     and task_lower in VESSEL_TASK_NAMES
        #     and "vessel" in offsets
        # ):
        #     offset_key = "vessel"

    value = offsets.get(offset_key) if offset_key is not None else None
    return _as_offset_vector(value), offset_key, normalized_type


def read_installed_psa4_tool_type(supervisor: Any = None) -> Optional[int]:
    """Read the live PSA4 ``toolType`` from the current supervisor snapshot."""
    try:
        if supervisor is None:
            from robot.manipulator_core import supervisor as default_supervisor

            supervisor = default_supervisor
        states = getattr(supervisor, "psa_states", None)
        if states is None or len(states) <= 3:
            return None
        raw = getattr(states[3], "toolType", None)
        if callable(raw):
            raw = raw()
        return coerce_tool_type(raw)
    except Exception:
        return None


def load_tool_thickness_offset(player_opts: Any, tool_type: Any = None) -> np.ndarray:
    """Load the installed tool's calibration thickness into the active options."""
    if tool_type is None:
        tool_type = read_installed_psa4_tool_type()
    offsets = getattr(player_opts, "tool_thickness_offset_by_tool_type", {})
    fallback = offsets.get("default", getattr(player_opts, "tool_thickness_offset", None))
    tool_type = coerce_tool_type(tool_type)
    value = offsets.get(tool_type, offsets.get(str(tool_type), fallback))
    offset = np.array(value, dtype=float, copy=True).reshape(-1)
    if offset.size != 3 or not np.all(np.isfinite(offset)):
        raise ValueError(f"Invalid tool thickness offset for PSA4 tool type {tool_type}.")
    player_opts.tool_thickness_offset = offset.tolist()
    return offset


def get_task_tool_offset(
    player_opts: Any,
    task_name: Optional[str] = None,
    tool_type: Any = None,
    supervisor: Any = None,
) -> np.ndarray:
    """Return the 3D tool offset, preferring the installed PSA4 clip-applier type."""
    if tool_type is None:
        tool_type = read_installed_psa4_tool_type(supervisor)
    offset, _key, _tool_type = resolve_task_tool_offset(
        player_opts,
        task_name=task_name,
        tool_type=tool_type,
    )
    return offset


def get_installed_tool_offset(player_opts: Any, supervisor: Any = None) -> np.ndarray:
    """Select the GUI tip offset by instrument type, defaulting to Cadiere."""
    tool_type = read_installed_psa4_tool_type(supervisor)
    tool_map = dict(VESSEL_CLIP_TOOL_OFFSET_KEYS)
    configured = getattr(player_opts, "vessel_clip_tool_offset_keys", None)
    if isinstance(configured, Mapping):
        tool_map.update(_normalize_clip_key_map(configured))
    tool_map.update({41004: "tissue_demo", 41041: "tissue_demo"})
    key = tool_map.get(tool_type, "tissue_demo")
    offsets = getattr(player_opts, "tool_offset", None)
    if not isinstance(offsets, Mapping) or key not in offsets:
        raise ValueError(f"Missing tool offset {key!r} for PSA4 tool type {tool_type}.")
    try:
        offset = np.array(offsets[key], dtype=float, copy=True).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid tool offset for PSA4 tool type {tool_type}.") from exc
    if offset.size != 3 or not np.all(np.isfinite(offset)):
        raise ValueError(f"Invalid tool offset for PSA4 tool type {tool_type}.")
    return offset

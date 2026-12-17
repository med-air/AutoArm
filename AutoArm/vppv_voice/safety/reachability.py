from typing import Dict, List, Tuple

import numpy as np
import yaml


_DEFAULT_LIMITS = {
    "x_min": -0.15,
    "x_max": 0.15,
    "y_min": -0.15,
    "y_max": 0.15,
    "z_min": -0.20,
    "z_max": 0.05,
    "max_arm_length": 0.25,
    "max_step_distance": 0.05,
}


def load_workspace_limits(config_path: str) -> dict:
    """Load workspace limits from config file."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config.get("workspace_limits", _DEFAULT_LIMITS.copy())
    except Exception as e:
        print(f"Warning: Failed to load workspace limits from config: {e}")
        print("Using default workspace limits")
        return _DEFAULT_LIMITS.copy()


def check_position_reachability(
    target_pos: np.ndarray,
    workspace_limits: dict,
    current_pos: np.ndarray = None,
) -> Tuple[bool, str]:
    """Check if a target position is reachable by workspace constraints."""
    warnings = []
    x, y, z = target_pos[0], target_pos[1], target_pos[2]
    limits = workspace_limits

    if not (limits["x_min"] <= x <= limits["x_max"]):
        warnings.append(
            f"X position {x*1000:.1f}mm out of range [{limits['x_min']*1000:.1f}, {limits['x_max']*1000:.1f}]mm"
        )
    if not (limits["y_min"] <= y <= limits["y_max"]):
        warnings.append(
            f"Y position {y*1000:.1f}mm out of range [{limits['y_min']*1000:.1f}, {limits['y_max']*1000:.1f}]mm"
        )
    if not (limits["z_min"] <= z <= limits["z_max"]):
        warnings.append(
            f"Z position {z*1000:.1f}mm out of range [{limits['z_min']*1000:.1f}, {limits['z_max']*1000:.1f}]mm"
        )

    distance_from_rcm = np.linalg.norm(target_pos)
    if distance_from_rcm > limits["max_arm_length"]:
        warnings.append(
            f"Target {distance_from_rcm*1000:.1f}mm from RCM exceeds max arm length {limits['max_arm_length']*1000:.1f}mm"
        )

    if current_pos is not None:
        delta_distance = np.linalg.norm(target_pos - current_pos)
        if delta_distance > limits["max_step_distance"]:
            warnings.append(
                f"Target too far from current position: {delta_distance*1000:.1f}mm > {limits['max_step_distance']*1000:.1f}mm max step"
            )

    if warnings:
        return False, " | ".join(warnings)
    return True, ""


def check_all_positions_reachable(
    positions: Dict[str, np.ndarray],
    workspace_limits: dict,
    current_pos: np.ndarray = None,
) -> Tuple[bool, List[str]]:
    """
    Check reachability for all named positions.

    NOTE:
    This planning-time check intentionally ignores current_pos delta constraint.
    `max_step_distance` is meant for per-execution-step motion constraints, not
    for rejecting a far-but-reachable target pose during planning.
    """
    failed_positions = []
    for pos_name, pos in positions.items():
        pos_np = np.array(pos) if not isinstance(pos, np.ndarray) else pos
        # Ignore delta-from-current here; keep workspace + arm-length checks only.
        is_reachable, warning = check_position_reachability(pos_np, workspace_limits, current_pos=None)
        if not is_reachable:
            failed_positions.append(pos_name)
            print(f"  ❌ {pos_name}: NOT REACHABLE - {warning}")
            print(f"     Position: [{pos_np[0]*1000:.1f}, {pos_np[1]*1000:.1f}, {pos_np[2]*1000:.1f}] mm")
        else:
            print(f"  ✓ {pos_name}: REACHABLE")

    return len(failed_positions) == 0, failed_positions


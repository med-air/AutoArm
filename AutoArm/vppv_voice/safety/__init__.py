"""Safety exports loaded on demand so the GUI can start before hardware is ready."""

from importlib import import_module

_EXPORTS = {
    "confirm_execution": "confirmation",
    "check_all_positions_reachable": "reachability",
    "check_position_reachability": "reachability",
    "load_workspace_limits": "reachability",
    "check_rotation_reachability": "rotation_checks",
    "check_state_alignment": "rotation_checks",
    "check_takeover_signal": "takeover",
    "get_takeover_flags_status": "takeover",
    "psa_state_updated_callback": "takeover",
    "read_psa_control_status": "takeover",
    "reset_takeover_flags": "takeover",
    "set_ai_control_active": "takeover",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


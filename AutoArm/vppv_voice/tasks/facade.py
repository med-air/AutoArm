from tasks.aspiration import execute as execute_aspiration
from tasks.gauze import execute as execute_gauze
from tasks.needle import execute as execute_needle
from tasks.tissue import execute as execute_tissue
from tasks.vessel import execute as execute_vessel


def execute_task(player, depth, seg, step_num, tool_offset):
    """Page 7 handoff: dispatch to vessel/tissue/gauze/aspiration execute()."""
    result = execute_vessel(player, seg, step_num, tool_offset)
    if result is not None:
        return result

    result = execute_aspiration(player, depth, seg, step_num, tool_offset)
    if result is not None:
        return result

    result = execute_gauze(player, seg, step_num, tool_offset)
    if result is not None:
        return result

    result = execute_tissue(player, depth, seg, step_num, tool_offset)
    if result is not None:
        return result

    result = execute_needle(player, seg, step_num, tool_offset)
    if result is not None:
        return result

    return False


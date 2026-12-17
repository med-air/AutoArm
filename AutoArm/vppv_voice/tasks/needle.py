from visualizer import viz
import numpy as np


def execute(player, seg, step_num, tool_offset):
    if player.task != "needle":
        return None
    print(f"{viz.status_indicator('target', 'Executing needle picking...')}")
    return player.manipulator.needle_pick(
        player.object_point,
        player.depth_img,
        seg,
        step_num,
        tool_offset,
        player.basePSM_T_cam,
        player.mani_rotation[player.task],
    )


def run_needle_pick(manipulator, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam, rotation):
    from robot.manipulator_core import (
        compute_pre_pose,
        convert_point_to_camera_axis,
        get_arm_kinematic_offset,
        player_opts,
        tool_rectify,
        calculate_average_gradient,
    )

    rotation_pose = rotation
    goal_x, goal_y = object_point[0], object_point[1]
    goal_depth = depth_img[goal_y][goal_x]
    cam_goal = convert_point_to_camera_axis(goal_x, goal_y, goal_depth, manipulator.intrinsics_matrix)
    arm_offset = get_arm_kinematic_offset(manipulator.player.player_opts, manipulator.arm_id)
    cam_goal = [cam_goal[0] - arm_offset[0], cam_goal[1] - arm_offset[1], cam_goal[2] - arm_offset[2]]
    psm_goal = tool_rectify(cam_goal, basePSM_T_cam, tool_offset, rotation_pose)
    psm_goal_pre = compute_pre_pose(psm_goal, rotation_pose)
    psm_goal_lift = [psm_goal[0], psm_goal[1], psm_goal[2] + player_opts.lift_height]
    print("\n" + "=" * 70)
    print("REACHABILITY CHECK: Checking all target positions...")
    print("=" * 70)
    positions_to_check = {
        "pre-grasp": psm_goal_pre,
        "final grasp": psm_goal,
        "post-grasp (lift)": psm_goal_lift,
    }
    all_reachable, failed_positions = manipulator.check_all_positions_reachable(positions_to_check)
    if not all_reachable:
        warning_msg = f"\n⚠️  REACHABILITY CHECK FAILED: Cannot proceed with manipulation!\n"
        warning_msg += f"Unreachable positions: {', '.join(failed_positions)}\n"
        warning_msg += "Planning aborted - returning to main menu.\n"
        print("=" * 70)
        print(warning_msg)
        print("=" * 70)
        input("Press Enter to return to menu...")
        return False
    print("=" * 70)
    print("✓ All positions are reachable - proceeding with manipulation")
    print("=" * 70 + "\n")
    seg_img = np.array(seg_img == True).astype(np.uint8)
    _ = calculate_average_gradient(seg_img, object_point, 25)
    manipulator.step_manipulate_lift(rotation_pose, psm_goal_pre, step_num)
    manipulator.step_manipulate_grasp(rotation_pose, psm_goal, step_num)
    manipulator.step_manipulate_lift(rotation_pose, psm_goal_lift, step_num)
    return True


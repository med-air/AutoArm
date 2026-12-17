from visualizer import viz
import numpy as np


def execute(player, depth, seg, step_num, tool_offset):
    if player.task != "aspiration":
        return None
    print(f"{viz.status_indicator('target', 'Executing aspiration...')}")
    return player.manipulator.aspiration(
        player.object_point, depth, seg, step_num, tool_offset, player.basePSM_T_cam
    )


def run_aspiration(manipulator, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam):
    from robot.manipulator_core import (
        convert_point_to_camera_axis,
        get_arm_kinematic_offset,
        player_opts,
        tool_rectify,
    )

    rotation_pose = player_opts.mani_rotation["aspiration"]
    goal_x, goal_y = object_point[0], object_point[1]
    goal_depth = float(depth_img[goal_y][goal_x])
    print("Aspiration goal_depth", goal_depth)

    cam_goal = convert_point_to_camera_axis(goal_x, goal_y, goal_depth, manipulator.intrinsics_matrix)
    arm_offset = get_arm_kinematic_offset(manipulator.player.player_opts, manipulator.arm_id)
    cam_goal = [cam_goal[0] - arm_offset[0], cam_goal[1] - arm_offset[1], cam_goal[2] - arm_offset[2]]

    psm_goal = np.asarray(tool_rectify(cam_goal, basePSM_T_cam, tool_offset, rotation_pose), dtype=float)
    psm_target = psm_goal.copy()
    aspiration_depth = 0.01
    psm_pre = psm_goal.copy()
    psm_pre[2] += aspiration_depth / 2
    psm_target[2] -= aspiration_depth

    seg_img = np.array(seg_img == True).astype(np.uint8)
    gradient_angle = 0.0
    R_z = np.array(
        [
            [np.cos(gradient_angle), -np.sin(gradient_angle), 0],
            [np.sin(gradient_angle), np.cos(gradient_angle), 0],
            [0, 0, 1],
        ]
    )
    rotation_pose = np.dot(rotation_pose, R_z)

    print("\n" + "=" * 70)
    print("REACHABILITY CHECK: Checking aspiration positions (pre-grasp and target)...")
    print("=" * 70)
    positions_to_check = {
        "pre-grasp (blood surface)": psm_pre.tolist(),
        "aspiration target (z-down)": psm_target.tolist(),
    }
    all_reachable, failed_positions = manipulator.check_all_positions_reachable(positions_to_check)
    if not all_reachable:
        warning_msg = f"\n⚠️  REACHABILITY CHECK FAILED: Cannot proceed with aspiration!\n"
        warning_msg += f"Unreachable positions: {', '.join(failed_positions)}\n"
        warning_msg += "Aspiration aborted - returning to main menu.\n"
        print("=" * 70)
        print(warning_msg)
        print("=" * 70)
        input("Press Enter to return to menu...")
        return False

    print("=" * 70)
    print("✓ Aspiration pre-grasp and target positions are reachable - proceeding")
    print("=" * 70 + "\n")

    manipulator.step_manipulate_pre_manip(rotation_pose, psm_pre.tolist(), step_num)
    print("Aspiration: Moved to blood surface (pre-grasp)")
    manipulator.step_manipulate_lift(rotation_pose, psm_target.tolist(), 1)
    print("Aspiration: Moved down in z to target area - start aspiration")
    current_joint = manipulator.p.measured_jp()
    current_joint_np = np.array(
        [
            current_joint[0],
            current_joint[1],
            current_joint[2],
            current_joint[3],
            current_joint[4],
            current_joint[5],
            current_joint[6],
            current_joint[7],
        ]
    )
    suction_joint = current_joint_np.copy()
    release_joint = current_joint_np.copy()
    suction_joint[6] = 0.8
    release_joint[6] = 0
    import time
    for _ in range(3):
        manipulator.p.move_jp(suction_joint)
        print("Simulated aspiration process: Suctioned")
        time.sleep(1)
    for _ in range(3):
        manipulator.p.move_jp(release_joint)
        print("Simulated aspiration process: Released suction")
        time.sleep(1)
    manipulator.step_manipulate_pre_manip(rotation_pose, psm_pre.tolist(), 3)
    return True


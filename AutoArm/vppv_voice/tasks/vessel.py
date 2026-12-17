import numpy as np

from visualizer import viz


def _task_cancel_requested(player) -> bool:
    """Return whether the owning task worker has been asked to stop."""
    cancel_event = getattr(player, "_task_cancel_event", None)
    is_set = getattr(cancel_event, "is_set", None)
    return bool(is_set()) if callable(is_set) else False


def execute(player, seg, step_num, tool_offset):
    """Page 7 vessel manipulation entry: Manipulator.vessel_clip_corrected."""
    if player.task == "vessel":
        print(f"{viz.status_indicator('target', 'Executing vessel clipping...')}")
        return player.manipulator.vessel_clip_corrected(
            player.object_point,
            player.assist_point,
            player.depth_img,
            seg,
            step_num,
            tool_offset,
            player.basePSM_T_cam,
            player=player,
        )

    return None


def _run_policy_to_pregrasp(player, psm_goal_pre, rotation_pose=None, plan=None):
    """Drive the RL policy toward the vessel pre-grasp pose (RCM/PSM frame)."""
    prev_policy_rotation = getattr(player, "policy_motion_rotation", None)

    try:
        manipulator = getattr(player, "manipulator", None)
        played = False
        play_fn = getattr(manipulator, "play_planned_rl_pregrasp", None) if manipulator is not None else None
        if callable(play_fn):
            played = bool(play_fn(plan, rotation_pose=rotation_pose))
        if played:
            player._finished = True
            print(
                f"{viz.status_indicator('success', 'Played planned RL path to pre-grasp.')}"
            )
        else:
            while not player._finished:
                player.run_step()
            print(f"{viz.status_indicator('success', 'Policy navigation to pre-grasp finished.')}")
    finally:
        player._suppress_manipulation_handoff = False
        player.policy_motion_rotation = prev_policy_rotation

    return True


def _ensure_planned_vessel_trajectory(
    manipulator,
    object_point,
    assist_point,
    depth_img,
    basePSM_T_cam,
    pre_offset_distance,
    grasp_penetration,
):
    """Return the stored vessel plan, planning it now if preview did not."""
    plan = manipulator.get_planned_trajectory("vessel")
    if plan is not None:
        return plan
    print(f"{viz.status_indicator('info', 'No stored vessel plan; planning trajectory now.')}")
    manipulator.calculate_vessel_waypoints(
        object_point,
        assist_point,
        depth_img,
        basePSM_T_cam,
        pre_offset_distance=pre_offset_distance,
        grasp_penetration=grasp_penetration,
    )
    return manipulator.get_planned_trajectory("vessel")


def _try_vessel_rotation_replan(
    manipulator,
    rotation_pose_base: np.ndarray,
    vessel_axis_psm: np.ndarray,
    approach_axis_psm: np.ndarray,
    cam_goal: np.ndarray,
    basePSM_T_cam: np.ndarray,
    tool_offset: list,
    step_num: int,
    pre_offset_distance: float = 0.01,
    grasp_penetration: float = 0.0,
    replan_adjust_deg: float = 20.0,
    player=None,
):
    """Adjust the vessel approach rotation and retry pre-grasp and grasp."""
    import time

    from robot.manipulator_core import calculate_goal, player_opts, tool_rectify
    from scipy.spatial.transform import Rotation as R
    from utils.calibrated_utils import move_command_cp, read_command_cp

    _ = grasp_penetration
    if _task_cancel_requested(player):
        return False, None, None
    should_stop, reason = manipulator.check_takeover()
    if should_stop:
        print(f"[TAKEOVER] Vessel rotation replan cancelled before motion: {reason}")
        return False, None, None

    print("\n" + "=" * 70)
    print(
        f"VESSEL REPLAN: 绕 vessel（Y）轴 yaw {replan_adjust_deg:.0f}°，然后对齐到目标姿态"
    )
    print("=" * 70)

    try:
        cur_pose = read_command_cp(manipulator.p)
        cur_pos = [float(cur_pose.p[0]), float(cur_pose.p[1]), float(cur_pose.p[2])]
        cur_M = np.array([
            [cur_pose.M[0, 0], cur_pose.M[0, 1], cur_pose.M[0, 2]],
            [cur_pose.M[1, 0], cur_pose.M[1, 1], cur_pose.M[1, 2]],
            [cur_pose.M[2, 0], cur_pose.M[2, 1], cur_pose.M[2, 2]],
        ])
    except Exception as exc:
        print(f"  ✗ 无法读取当前姿态：{exc}")
        return False, None, None

    y_planned = vessel_axis_psm / np.linalg.norm(vessel_axis_psm)
    y_meas = cur_M[:, 1] / np.linalg.norm(cur_M[:, 1])
    z_planned = approach_axis_psm / np.linalg.norm(approach_axis_psm)
    z_meas = cur_M[:, 2] / np.linalg.norm(cur_M[:, 2])
    print(f"  规划血管 Y（yaw 轴）(PSM): {np.round(y_planned, 4)}")
    print(
        f"  当前实测 Y' (PSM): {np.round(y_meas, 4)}  "
        f"(与规划夹角 {np.degrees(np.arccos(np.clip(np.dot(y_planned, y_meas), -1.0, 1.0))):.1f}°)"
    )
    print(f"  规划 approach Z (PSM): {np.round(z_planned, 4)}")
    print(
        f"  当前实测 Z' (PSM): {np.round(z_meas, 4)}  "
        f"(与规划夹角 {np.degrees(np.arccos(np.clip(np.dot(z_planned, z_meas), -1.0, 1.0))):.1f}°)"
    )
    print(
        f"  当前 euler(xyz): "
        f"{np.round(R.from_matrix(cur_M).as_euler('xyz', degrees=True), 2)}"
    )

    k = y_planned
    theta = np.radians(replan_adjust_deg)
    c, s = np.cos(theta), np.sin(theta)
    K = np.array([
        [0, -k[2], k[1]],
        [k[2], 0, -k[0]],
        [-k[1], k[0], 0],
    ])
    R_adjust = np.eye(3) * c + (1.0 - c) * np.outer(k, k) + s * K
    rotation_adjusted = R_adjust @ cur_M
    print(
        f"  命令姿态 euler(xyz): "
        f"{np.round(R.from_matrix(rotation_adjusted).as_euler('xyz', degrees=True), 2)}"
    )

    max_adjust_step_deg = 15.0
    adjust_segment_count = max(
        1, int(np.ceil(abs(float(replan_adjust_deg)) / max_adjust_step_deg))
    )
    adjust_step_theta = theta / adjust_segment_count
    step_c, step_s = np.cos(adjust_step_theta), np.sin(adjust_step_theta)
    R_adjust_step = (
        np.eye(3) * step_c
        + (1.0 - step_c) * np.outer(k, k)
        + step_s * K
    )
    adjust_step_duration = 2.0 / adjust_segment_count
    rotation_adjusted_step = cur_M.copy()
    for _segment_index in range(adjust_segment_count):
        if _task_cancel_requested(player):
            return False, None, None
        rotation_adjusted_step = R_adjust_step @ rotation_adjusted_step
        should_stop, reason = manipulator.check_takeover()
        if should_stop:
            print(f"[TAKEOVER] Vessel rotation command suppressed: {reason}")
            return False, None, None
        try:
            move_goal = calculate_goal(rotation_adjusted_step, cur_pos)
            move_command_cp(
                manipulator.p,
                move_goal,
                acc=2.0,
                duration=adjust_step_duration,
                jaw=0.65,
            )
        except Exception as exc:
            print(f"  ✗ 旋转调整命令失败：{exc}")
            return False, None, None
        time.sleep(adjust_step_duration)
        if _task_cancel_requested(player):
            return False, None, None

    try:
        after_pose = read_command_cp(manipulator.p)
        after_M = np.array([
            [after_pose.M[0, 0], after_pose.M[0, 1], after_pose.M[0, 2]],
            [after_pose.M[1, 0], after_pose.M[1, 1], after_pose.M[1, 2]],
            [after_pose.M[2, 0], after_pose.M[2, 1], after_pose.M[2, 2]],
        ])
        print(
            f"  调整后实测 euler(xyz): "
            f"{np.round(R.from_matrix(after_M).as_euler('xyz', degrees=True), 2)}"
        )
    except Exception as exc:
        print(f"  ✗ 读取调整后姿态失败：{exc}")
        return False, None, None

    target_rotation = R_adjust @ np.asarray(rotation_pose_base, dtype=float)
    print(
        f"  对齐目标 euler(xyz): "
        f"{np.round(R.from_matrix(target_rotation).as_euler('xyz', degrees=True), 2)}"
    )
    print("  → 尝试对齐到目标姿态...")
    aligned_ok, aligned_warning = manipulator.align_rotation_for_vessel_and_tissue(
        target_rotation,
        max_wait_time_s=6.0,
        check_interval_s=1.5,
        angle_threshold_deg=20.0,
        hard_abort_threshold_deg=None,
        min_improvement_deg=1.0,
        min_steps=2,
        acc=2.0,
    )
    if not aligned_ok:
        print(f"  ✗ 对齐失败：{aligned_warning}")
        return False, None, None
    if _task_cancel_requested(player):
        return False, None, None

    try:
        reached_pose = read_command_cp(manipulator.p)
        reached_M = np.array([
            [reached_pose.M[0, 0], reached_pose.M[0, 1], reached_pose.M[0, 2]],
            [reached_pose.M[1, 0], reached_pose.M[1, 1], reached_pose.M[1, 2]],
            [reached_pose.M[2, 0], reached_pose.M[2, 1], reached_pose.M[2, 2]],
        ])
    except Exception as exc:
        print(f"  ✗ 读取对齐后姿态失败：{exc}")
        return False, None, None

    new_approach = reached_M[:, 2]
    psm_clip_reached = np.asarray(
        tool_rectify(cam_goal, basePSM_T_cam, tool_offset, reached_M),
        dtype=float,
    )
    psm_goal_pre_candidate = (
        psm_clip_reached - new_approach * pre_offset_distance
    ).tolist()
    psm_goal_candidate = psm_clip_reached.tolist()

    # offset = np.array([player_opts.small_vessel_offset_x, 0.0, 0.0])
    # tip_rotation = read_command_cp(manipulator.p).M
    # tip_rotation_matrix = np.array([
    #     [tip_rotation[0, 0], tip_rotation[0, 1], tip_rotation[0, 2]],
    #     [tip_rotation[1, 0], tip_rotation[1, 1], tip_rotation[1, 2]],
    #     [tip_rotation[2, 0], tip_rotation[2, 1], tip_rotation[2, 2]],
    # ])
    # tip_offset = np.matmul(tip_rotation_matrix, offset)
    # for index in range(3):
    #     psm_goal_pre_candidate[index] += tip_offset[index]
    #     psm_goal_candidate[index] += tip_offset[index]

    print("  ✓ 对齐成功，执行 pre_manip → grasp...")
    pre_ok = manipulator.step_manipulate_pre_manip(
        reached_M, psm_goal_pre_candidate, step_num
    )
    if not pre_ok:
        print("  ✗ pre-manip 被中断")
        return False, None, None
    if _task_cancel_requested(player):
        return False, None, None

    grasp_ok = manipulator.step_manipulate_grasp(
        reached_M, psm_goal_candidate, step_num
    )
    if grasp_ok:
        if _task_cancel_requested(player):
            return False, None, None
        print("\n  ✓ REPLAN 成功")
        print("=" * 70 + "\n")
        return True, reached_M, psm_goal_candidate

    print("  ✗ grasp 被中断")
    return False, None, None


def run_vessel_clip_corrected(
    manipulator,
    object_point,
    assist_point,
    depth_img,
    seg_img,
    step_num,
    tool_offset,
    basePSM_T_cam,
    pre_offset_distance=0.012,
    grasp_penetration=0.0,
    visualize=False,
    player=None,
):
    from scipy.spatial.transform import Rotation as R

    _ = (seg_img, visualize)
    def cancel_requested() -> bool:
        cancel_event = getattr(player, "_task_cancel_event", None)
        is_set = getattr(cancel_event, "is_set", None)
        return bool(is_set()) if callable(is_set) else False

    if cancel_requested():
        return False
    warning_event = getattr(manipulator, "joint_limit_warning_event", None)
    if warning_event is not None:
        warning_event.clear()
        manipulator.joint_limit_warning_reason = None
    plan = _ensure_planned_vessel_trajectory(
        manipulator,
        object_point,
        assist_point,
        depth_img,
        basePSM_T_cam,
        pre_offset_distance=pre_offset_distance,
        grasp_penetration=grasp_penetration,
    )
    if plan is None:
        print(f"{viz.status_indicator('error', 'Vessel trajectory planning failed; nothing to play.')}")
        return False
    if cancel_requested():
        return False

    rotation_pose = np.asarray(plan["rotation_pose"], dtype=float)
    rl_rotation_pose = np.asarray(
        plan.get("rl_rotation_pose", rotation_pose), dtype=float
    )
    psm_goal_pre = np.asarray(plan["psm_goal_pre"], dtype=float).reshape(3).tolist()
    psm_goal = np.asarray(plan["psm_goal"], dtype=float).reshape(3).tolist()
    approach_axis_psm = np.asarray(plan["approach_axis_psm"], dtype=float).reshape(3)
    cam_goal = np.asarray(plan["cam_goal"], dtype=float).reshape(3)
    plan_tool_offset = plan.get("tool_offset", tool_offset)
    plan_pre_offset = float(plan.get("pre_offset_distance", pre_offset_distance))
    plan_penetration = float(plan.get("grasp_penetration", grasp_penetration))
    plan_base = plan.get("basePSM_T_cam", basePSM_T_cam)
    print("=" * 70)
    print("▶ Playing planned vessel trajectory (no geometry recompute)")
    print("=" * 70)
    print(
        f"  Pre-grasp PSM: [{psm_goal_pre[0]:+.6f}, {psm_goal_pre[1]:+.6f}, {psm_goal_pre[2]:+.6f}]"
    )
    print(f"  Grasp PSM:     [{psm_goal[0]:+.6f}, {psm_goal[1]:+.6f}, {psm_goal[2]:+.6f}]")

    if player is None:
        player = getattr(manipulator, "player", None)
    if player is not None:
        _run_policy_to_pregrasp(
            player, psm_goal_pre, rotation_pose=rl_rotation_pose, plan=plan
        )
    else:
        print(
            f"{viz.status_indicator('warning', 'No player available; skipping policy and going straight to servo.')}"
        )
    if cancel_requested():
        return False

    pre_manip_ok = manipulator.step_manipulate_pre_manip(
        rotation_pose,
        psm_goal_pre,
        step_num,
        rotation_align_task_label="vessel",
    )
    if cancel_requested():
        return False
    if not pre_manip_ok:
        should_stop, reason = manipulator.check_takeover()
        if should_stop:
            print(f"[TAKEOVER] Vessel replan suppressed: {reason}")
            return False
        if cancel_requested():
            return False
        # Execution-time rotation retries are disabled; shaft correction belongs
        # to planning, before the trajectory is previewed and confirmed.
        return False

        # print("\nThe robot is performing vessel replanning.")
        # vessel_axis_psm = np.asarray(plan.get("vessel_axis_psm", rotation_pose[:, 1]), dtype=float)
        # max_replan_attempts = 3
        # replan_attempts_used = 0
        # for replan_attempt in range(1, max_replan_attempts + 1):
        #     if cancel_requested():
        #         return False
        #     replan_attempts_used = replan_attempt
        #     if warning_event is not None:
        #         warning_event.clear()
        #     manipulator.joint_limit_warning_reason = None
        #     if replan_attempt > 1:
        #         print(
        #             f"The robot is performing vessel replanning, attempt "
        #             f"({replan_attempt}/{max_replan_attempts})..."
        #         )

        #     replan_ok, _, _ = _try_vessel_rotation_replan(
        #         manipulator,
        #         rotation_pose_base=rotation_pose,
        #         vessel_axis_psm=vessel_axis_psm,
        #         approach_axis_psm=approach_axis_psm,
        #         cam_goal=cam_goal,
        #         basePSM_T_cam=plan_base,
        #         tool_offset=plan_tool_offset,
        #         step_num=step_num,
        #         pre_offset_distance=plan_pre_offset,
        #         grasp_penetration=plan_penetration,
        #         replan_adjust_deg=30.0,
        #         player=player,
        #     )
        #     if replan_ok:
        #         if cancel_requested():
        #             return False
        #         return True
        #     if cancel_requested():
        #         return False
        #     should_stop, reason = manipulator.check_takeover()
        #     if should_stop:
        #         print(f"[TAKEOVER] Vessel replan stopped: {reason}")
        #         break

        # print("=" * 70)
        # print(
        #     f"\n⚠️  VESSEL REPLAN FAILED after {replan_attempts_used} attempts: "
        #     "绕 Y 轴 yaw 后仍无法对齐到目标姿态，planning aborted.\n"
        # )
        # print("=" * 70)
        # raise RuntimeError("The target pose is not reachable")

    print(rotation_pose)
    print(R.from_matrix(rotation_pose).as_euler("xyz", degrees=True))
    if cancel_requested():
        return False
    grasp_ok = bool(manipulator.step_manipulate_grasp(rotation_pose, psm_goal, 1))
    return grasp_ok and not cancel_requested()

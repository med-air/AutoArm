import time
import os

import numpy as np
import PyCSR

from utils.calibrated_utils import (
    compute_cam_T_rcmtool,
    move_command_cp,
    read_command_cp,
)
from utils.tool_offsets import read_installed_psa4_tool_type, resolve_task_tool_offset


MENU_YESNO_HOOK = None


def set_menu_yesno_hook(hook_fn):
    """
    Install GUI hook for yes/no prompts in menu flows.

    hook_fn signature: (title: str, message: str) -> bool
    """
    global MENU_YESNO_HOOK
    MENU_YESNO_HOOK = hook_fn


def _ask_yes_no_terminal(prompt: str) -> bool:
    ans = input(prompt).lower().strip()
    return ans == "y"


def _ask_yes_no(title: str, prompt: str) -> bool:
    if MENU_YESNO_HOOK is not None:
        try:
            return bool(MENU_YESNO_HOOK(title, prompt))
        except Exception:
            pass
    return _ask_yes_no_terminal(prompt)


def handle_choice_6_calibration(player, viz, image_save_pause_event, test_calibration_realtime_readapi_n, save_kinematic_offset_to_config):
    image_save_pause_event.set()
    time.sleep(0.2)

    viz.print_banner("CALIBRATION MODE", "yellow")
    print(f"{viz.status_indicator('info', 'Starting realtime calibration with API reading')}")
    print(f"{viz.status_indicator('info', 'Controls: WASD for XY, T/G for Z-axis, Q to quit')}")
    print(f"{viz.status_indicator('info', 'Current kinematic offsets:')}")
    for arm_id, offset in player.player_opts.kinematics_offset.items():
        print(f"  {arm_id}: {offset}")

    input_arm_id = "psa4"
    if input_arm_id not in player.player_opts.kinematics_offset:
        print(f"{viz.status_indicator('error', f'Invalid arm ID: {input_arm_id}. Available: {list(player.player_opts.kinematics_offset.keys())}')}")
        image_save_pause_event.clear()
        time.sleep(0.2)
        return
    current_offset = player.player_opts.kinematics_offset[input_arm_id]
    print(f"{viz.status_indicator('info', f'Starting calibration for {input_arm_id} with current offset: {current_offset}')}")
    if not hasattr(player, "depth_model") or player.depth_model is None:
        print("Loading IGEV depth model...")
        player.depth_service.load_depth_model()
    calibration_offset = test_calibration_realtime_readapi_n(
        current_offset,
        input_arm_id,
        cap_0=getattr(player, "cap_0", None),
        cap_1=getattr(player, "cap_2", None),
        tool_offset=[0.00, 0.016, 0.00],
        depth_fn=player.depth_service.get_depth,
        tool_radius=0.0045,
    )
    if calibration_offset is not None:
        print(f"{viz.status_indicator('success', f'Calibration completed! Final offset: {calibration_offset}')}")
        old_offset = player.player_opts.kinematics_offset[input_arm_id].copy()

        # Guard: when streams/timeouts make calibration effectively invalid, many paths
        # return the same offset; don't keep asking to save unchanged values.
        if np.allclose(np.array(calibration_offset, dtype=float), np.array(old_offset, dtype=float), atol=1e-6):
            print(
                viz.status_indicator(
                    "warning",
                    "Calibration result is unchanged from current offset; skipping save prompt."
                )
            )
            image_save_pause_event.clear()
            time.sleep(0.2)
            return

        if all(abs(x) < 1e-6 for x in calibration_offset):
            print(f"{viz.status_indicator('warning', 'No offset adjustments were made during calibration')}")
            apply_ok = _ask_yes_no(
                "Calibration",
                f"{viz.colors['cyan']}Apply zero offset anyway? (y/n): {viz.colors['end']}",
            )
            if not apply_ok:
                print(f"{viz.status_indicator('info', 'Calibration cancelled - keeping existing offset')}")
                image_save_pause_event.clear()
                time.sleep(0.2)
                return

        player.player_opts.kinematics_offset[input_arm_id] = calibration_offset
        print(f"Updated {input_arm_id} kinematics_offset from: {old_offset}")
        print(f"                            to: {player.player_opts.kinematics_offset[input_arm_id]}")
        time.sleep(0.1)
        save_ok = _ask_yes_no(
            "Calibration",
            "Do you want to save this offset to the config file for future use? (y/n): ",
        )
        if save_ok:
            save_kinematic_offset_to_config(input_arm_id, calibration_offset, player.player_opts)
        else:
            print("Offset applied for this session only. Will be reset on next startup.")

    image_save_pause_event.clear()
    time.sleep(0.2)


def handle_choice_8_read_pose(player, viz, read_current_tool_pose, node_):
    print(f"{viz.status_indicator('info', 'Reading current tool pose for psa4...')}")
    try:
        if hasattr(player, "p4"):
            read_current_tool_pose(arm=player.p4, arm_id="psa4", node_=node_)
        else:
            print(f"{viz.status_indicator('warning', 'Arm psa4 is not initialized in VisPlayer; falling back to direct connection.')}")
            read_current_tool_pose(arm=None, arm_id="psa4", node_=node_)
    except Exception as e:
        print(f"{viz.status_indicator('warning', f'Failed to read tool pose: {e}')}")
    input(f"{viz.colors['cyan']}Press Enter to return to main menu...{viz.colors['end']}")


def handle_choice_9_calibration_center(
    player,
    viz,
    image_save_pause_event,
    test_calibration_realtime_readapi_n,
    save_kinematic_offset_to_config,
):
    image_save_pause_event.set()
    time.sleep(0.2)

    viz.print_banner("CALIBRATION (MOVE TO CENTER)", "yellow")
    print(f"{viz.status_indicator('info', 'This mode moves the tool to the center of the scene for calibration.')}")
    print(f"{viz.status_indicator('info', 'After calibration you confirm, the tool returns to its initial pose.')}")

    print(f"{viz.status_indicator('info', 'Current kinematic offsets:')}")
    for arm_id, offset in player.player_opts.kinematics_offset.items():
        print(f"  {arm_id}: {offset}")

    input_arm_id = "psa4"
    if input_arm_id not in player.player_opts.kinematics_offset:
        print(f"{viz.status_indicator('error', f'Invalid arm ID: {input_arm_id}. Available: {list(player.player_opts.kinematics_offset.keys())}')}")
        image_save_pause_event.clear()
        time.sleep(0.2)
        return

    proxy = player.voice_player.get_proxy_by_id(input_arm_id)
    if proxy is None:
        print(f"{viz.status_indicator('error', f'Cannot find proxy for {input_arm_id}.')}")
        image_save_pause_event.clear()
        time.sleep(0.2)
        return

    try:
        saved_pose = read_command_cp(proxy)
    except Exception as e:
        print(f"{viz.status_indicator('error', f'Failed to read current pose: {e}')}")
        image_save_pause_event.clear()
        time.sleep(0.2)
        return

    try:
        if bool(getattr(player.player_opts, "use_calibrated_function", False)):
            proxy_ecm = getattr(player, "p2", None)
            if proxy_ecm is None:
                proxy_ecm = player.voice_player.get_proxy_by_id("psa2")
            if proxy_ecm is None:
                raise RuntimeError(
                    "PSA2 proxy is unavailable for the calibrated camera-to-RCM transform."
                )
            cam_t_base_psm_raw = compute_cam_T_rcmtool(
                proxy_tool=proxy,
                proxy_ecm=proxy_ecm,
            )
        else:
            proxy.read_pose_twist_jaw()
            ecm_pos = proxy.pose.p
            ecm_rot = proxy.pose.M
            tip_pose_psm = np.array(
                [
                    [ecm_rot[0, 0], ecm_rot[0, 1], ecm_rot[0, 2], ecm_pos[0]],
                    [ecm_rot[1, 0], ecm_rot[1, 1], ecm_rot[1, 2], ecm_pos[1]],
                    [ecm_rot[2, 0], ecm_rot[2, 1], ecm_rot[2, 2], ecm_pos[2]],
                    [0, 0, 0, 1],
                ]
            )

            psm_pose = read_command_cp(proxy)
            psm_pos = psm_pose.p
            psm_rot = psm_pose.M
            rcm_pose_psm = np.array(
                [
                    [psm_rot[0, 0], psm_rot[0, 1], psm_rot[0, 2], psm_pos[0]],
                    [psm_rot[1, 0], psm_rot[1, 1], psm_rot[1, 2], psm_pos[1]],
                    [psm_rot[2, 0], psm_rot[2, 1], psm_rot[2, 2], psm_pos[2]],
                    [0, 0, 0, 1],
                ]
            )
            cam_t_base_psm_raw = tip_pose_psm @ np.linalg.inv(rcm_pose_psm)
        base_psm_t_cam = np.linalg.inv(cam_t_base_psm_raw)

        cam_target = np.asarray(player.player_opts.calibration_center_pose_cam, dtype=float)
        rcm_target = base_psm_t_cam[:3, :3] @ cam_target + base_psm_t_cam[:3, 3]
        cam_rot = player.player_opts.calibration_center_rot_cam
        rcm_rot = base_psm_t_cam[:3, :3] @ cam_rot
        rot_goal = PyCSR.Rotation(
            rcm_rot[0, 0], rcm_rot[0, 1], rcm_rot[0, 2],
            rcm_rot[1, 0], rcm_rot[1, 1], rcm_rot[1, 2],
            rcm_rot[2, 0], rcm_rot[2, 1], rcm_rot[2, 2],
        )

        print(f"{viz.status_indicator('robot', f'Moving {input_arm_id} to scene center (cam frame {cam_target}) ...')}")
        move_goal = PyCSR.Frame(rot_goal, PyCSR.Vector(rcm_target[0], rcm_target[1], rcm_target[2]))
        move_command_cp(proxy, move_goal, acc=1.0, duration=3.0, jaw=0.5)
        time.sleep(3.0)
        print(f"{viz.status_indicator('success', 'Tool is now at the scene center.')}")
    except Exception as e:
        print(f"{viz.status_indicator('error', f'Failed to move to center: {e}')}")
        image_save_pause_event.clear()
        time.sleep(0.2)
        return

    current_offset = player.player_opts.kinematics_offset[input_arm_id]
    print(f"{viz.status_indicator('info', f'Starting calibration for {input_arm_id} with current offset: {current_offset}')}")

    if not hasattr(player, "depth_model") or player.depth_model is None:
        print("Loading IGEV depth model...")
        player.depth_service.load_depth_model()

    calibration_offset = test_calibration_realtime_readapi_n(
        current_offset,
        input_arm_id,
        cap_0=getattr(player, "cap_0", None),
        cap_1=getattr(player, "cap_2", None),
        tool_offset=[0.00, 0.016, 0.00],
        depth_fn=player.depth_service.get_depth,
        tool_radius=0.0045,
    )

    if calibration_offset is not None:
        print(f"{viz.status_indicator('success', f'Calibration completed! Final offset: {calibration_offset}')}")
        old_offset = player.player_opts.kinematics_offset[input_arm_id].copy()

        if np.allclose(np.array(calibration_offset, dtype=float), np.array(old_offset, dtype=float), atol=1e-6):
            print(
                viz.status_indicator(
                    "warning",
                    "Calibration result is unchanged from current offset; skipping save prompt."
                )
            )
            print(f"{viz.status_indicator('robot', f'Returning {input_arm_id} to initial pose ...')}")
            move_command_cp(proxy, saved_pose, acc=1.0, duration=3.0, jaw=0.5)
            time.sleep(3.0)
            image_save_pause_event.clear()
            time.sleep(0.2)
            return

        if all(abs(x) < 1e-6 for x in calibration_offset):
            print(f"{viz.status_indicator('warning', 'No offset adjustments were made during calibration')}")
            apply_ok = _ask_yes_no(
                "Calibration (Auto-centering)",
                f"{viz.colors['cyan']}Apply zero offset anyway? (y/n): {viz.colors['end']}",
            )
            if not apply_ok:
                print(f"{viz.status_indicator('info', 'Calibration cancelled - keeping existing offset')}")
                print(f"{viz.status_indicator('robot', f'Returning {input_arm_id} to initial pose ...')}")
                move_command_cp(proxy, saved_pose, acc=1.0, duration=3.0, jaw=0.5)
                time.sleep(3.0)
                image_save_pause_event.clear()
                time.sleep(0.2)
                return

        player.player_opts.kinematics_offset[input_arm_id] = calibration_offset
        print(f"Updated {input_arm_id} kinematics_offset from: {old_offset}")
        print(f"                            to: {player.player_opts.kinematics_offset[input_arm_id]}")
        save_ok = _ask_yes_no(
            "Calibration (Auto-centering)",
            "Do you want to save this offset to the config file for future use? (y/n): ",
        )
        if save_ok:
            save_kinematic_offset_to_config(input_arm_id, calibration_offset, player.player_opts)
        else:
            print("Offset applied for this session only. Will be reset on next startup.")
    else:
        print("Calibration was cancelled or did not return a valid offset.")

    print(f"{viz.status_indicator('robot', f'Returning {input_arm_id} to initial pose ...')}")
    try:
        move_command_cp(proxy, saved_pose, acc=1.0, duration=3.0, jaw=0.5)
        time.sleep(3.0)
        print(f"{viz.status_indicator('success', 'Tool returned to initial pose.')}")
    except Exception as e:
        print(f"{viz.status_indicator('warning', f'Failed to return to initial pose: {e}')}")

    image_save_pause_event.clear()
    time.sleep(0.2)


def handle_task_execution_choice(player, viz, ui_service, image_save_pause_event, choice):
    task_selection = {"1": "aspiration", "2": "gauze", "3": "tissue_demo", "4": "vessel"}
    selected_task = task_selection[choice]
    player.player_opts.task = selected_task
    player.task = player.player_opts.task
    player.threshold = player.player_opts.threshold.get(player.task, player.player_opts.threshold.get("vessel", 0.01))
    # Use a local active arm for this task instead of mutating psa_num,
    # so multi-arm startup (init_all_arms) still sees the full list.
    active_arm_id = "psa4"

    # A new explicit launch starts a fresh cancellation scope. init_run now
    # checks cancellation between its expensive stages.
    player._task_cancel_event.clear()
    image_save_pause_event.set()
    time.sleep(0.2)
    ui_service.show_task_start(selected_task, active_arm_id)

    try:
        init_result = player.init_run(active_arm_id)
    except Exception as init_err:
        print(f"{viz.status_indicator('error', f'Task initialization failed: {init_err}')}")
        init_result = None
    if init_result is None:
        print(f"{viz.status_indicator('info', 'Skipping execution (cancelled). Returning to main menu...')}")
        image_save_pause_event.clear()
        time.sleep(0.2)
        return

    finished = False
    if getattr(player, "task", None) == "vessel":
        from tasks.vessel import execute as execute_vessel

        tool_offset, offset_key, tool_type = resolve_task_tool_offset(
            player.player_opts,
            task_name=player.task,
            tool_type=read_installed_psa4_tool_type(),
        )
        print(
            viz.status_indicator(
                "info",
                f"Vessel clip toolType={tool_type} key={offset_key} offset={list(tool_offset)}",
            )
        )
        depth = getattr(player, "depth_img", None)
        if depth is None:
            raise RuntimeError("Vessel task requires depth_img from init_run.")
        seg = np.zeros(depth.shape[:2], dtype=int)
        player.manipulator.start_trajectory_recording()
        try:
            finished = bool(execute_vessel(player, seg, step_num=10, tool_offset=tool_offset))
        finally:
            player.manipulator.stop_trajectory_recording()
    elif getattr(player, "task", None) == "tissue_demo":
        from tasks.tissue import execute as execute_tissue

        tool_offset = player.player_opts.tool_offset[player.task]
        depth = getattr(player, "depth_img", None)
        if depth is None:
            raise RuntimeError("Tissue task requires depth_img from init_run.")
        seg = np.zeros(depth.shape[:2], dtype=int)
        player.manipulator.start_trajectory_recording()
        try:
            finished = bool(
                execute_tissue(player, depth, seg, step_num=10, tool_offset=tool_offset)
            )
        finally:
            player.manipulator.stop_trajectory_recording()
    else:
        while not finished:
            finished = player.run_step()

    time.sleep(0.1)
    print(f"{viz.status_indicator('success', 'Task execution completed!')}")
    image_save_pause_event.clear()
    time.sleep(0.2)

    while True:
        post_choice = viz.show_post_task_menu_and_get_choice()
        if post_choice == "1":
            print(f"{viz.status_indicator('info', 'Returning to main menu...')}")
            break
        elif post_choice == "2":
            if getattr(player, "task", None) in ("tissue_demo", "tissue_1"):
                print(f"{viz.status_indicator('robot', 'Releasing arm after tissue retraction (opening jaw in place)...')}")
                proxy = player.voice_player.get_proxy_by_id(player.player_opts.psa_num)
                if proxy is None:
                    print(f"{viz.status_indicator('error', f'Unable to locate proxy for {player.player_opts.psa_num}.')}")
                    continue
                try:
                    current_pose = read_command_cp(proxy)
                    move_command_cp(proxy, current_pose, acc=1.0, duration=1.0, jaw=0.65)
                    print(f"\n{viz.status_indicator('success', 'Arm released. Ready for next operation.')}")
                    print(f"{viz.status_indicator('info', 'You can now run another task or use voice control')}")
                except Exception as exc:
                    print(f"{viz.status_indicator('warning', f'Failed to release arm after tissue retraction: {exc}')}")
                continue

            print(f"{viz.status_indicator('robot', 'Replaying trajectory backward to reset arm...')}")
            reset_success = player.manipulator.replay_trajectory_backward(
                acc=1.0,
                duration_per_step=1.5,
                open_jaw_first=True,
            )
            if reset_success:
                print(f"\n{viz.status_indicator('success', 'Arm reset complete! Ready for next operation.')}")
                print(f"{viz.status_indicator('info', 'You can now run another task or use voice control')}")
            else:
                print(f"{viz.status_indicator('warning', 'No trajectory recorded or reset failed.')}")
                print(f"{viz.status_indicator('info', 'Trying direct reset to initial pose...')}")
                player.manipulator.reset_to_initial_pose()
            continue

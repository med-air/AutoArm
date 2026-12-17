import os
import re
import time

import numpy as np
from csrk.arm_proxy import ArmProxy
from utils.calibrated_utils import read_measured_cp


def save_kinematic_offset_to_config(arm_id: str, offset, player_opts, config_file_path: str = None) -> None:
    """
    Save the kinematic offset for a specific arm to the runtime options file.
    Updates both the in-memory player_opts.kinematics_offset and the file.
    """
    try:
        if config_file_path is None:
            config_file_path = os.path.join(os.path.dirname(__file__), "..", "config", "runtime_options.py")
            config_file_path = os.path.abspath(config_file_path)

        with open(config_file_path, "r", encoding="utf-8") as f:
            content = f.read()

        new_offset_dict = (
            "player_opts.kinematics_offset = {\n"
            f'    "psa1": {player_opts.kinematics_offset.get("psa1", [0, 0, 0])},\n'
            f'    "psa3": {player_opts.kinematics_offset.get("psa3", [0, 0, 0])}, \n'
            f'    "psa4": {player_opts.kinematics_offset.get("psa4", [0, 0, 0])}\n'
            "}"
        )

        if arm_id in player_opts.kinematics_offset:
            player_opts.kinematics_offset[arm_id] = offset
            print(f"Updated {arm_id} offset in memory: {offset}")

        pattern = r"player_opts\.kinematics_offset\s*=\s*\{[^}]*\}"
        if re.search(pattern, content, re.DOTALL):
            content = re.sub(pattern, new_offset_dict, content, flags=re.DOTALL)
            print("Updated existing kinematics_offset dictionary in config file")
        else:
            old_pattern = r"player_opts\.kinematics_offset\s*=\s*\[.*?\]"
            if re.search(old_pattern, content):
                content = re.sub(old_pattern, new_offset_dict, content)
                print("Converted old format to new dictionary format")
            else:
                content += f"\n{new_offset_dict}\n"
                print("Added new kinematics_offset dictionary to config file")

        with open(config_file_path, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"Successfully saved {arm_id} kinematic offset {offset} to {config_file_path}")
    except Exception as e:
        print(f"Failed to save kinematic offset to config file: {e}")
        print("You may need to manually update the runtime options file")


def read_current_tool_pose(
    arm=None,
    arm_id: str = "psa4",
    node_=None,
    update_player_config: bool = True,
    task_key: str = "tissue_demo",
    config_file_path: str = None,
):
    """
    Read the current tool pose for the specified arm and optionally
    update runtime options mani_rotation[task_key] with the rotation matrix.
    """
    print(f"Reading current tool pose for {arm_id}...")

    if arm is not None:
        p = arm
        print(f"Using existing proxy for {arm_id}")
    else:
        p = ArmProxy(node_, arm_id)
        print(f"Waiting for {arm_id} connection...")
        while not p.is_connected:
            print("Connecting...")
            read_measured_cp(p)
        print(f"{arm_id} connected successfully!")

    robot_pose = read_measured_cp(p)
    time.sleep(0.5)

    robot_pos = robot_pose.p
    robot_rot = robot_pose.M

    print(f"\n=== Current Tool Pose for {arm_id} ===")
    print(f"Position (x, y, z): [{robot_pos[0]:.6f}, {robot_pos[1]:.6f}, {robot_pos[2]:.6f}]")
    print(f"Position in mm: [{robot_pos[0]*1000:.2f}, {robot_pos[1]*1000:.2f}, {robot_pos[2]*1000:.2f}]")

    print("\nRotation Matrix:")
    rot_mat = np.array(
        [
            [robot_rot[0, 0], robot_rot[0, 1], robot_rot[0, 2]],
            [robot_rot[1, 0], robot_rot[1, 1], robot_rot[1, 2]],
            [robot_rot[2, 0], robot_rot[2, 1], robot_rot[2, 2]],
        ],
        dtype=float,
    )
    for i in range(3):
        print(f"[{rot_mat[i,0]:.6f}, {rot_mat[i,1]:.6f}, {rot_mat[i,2]:.6f}]")

    euler_angles = robot_rot.GetRPY()
    print(
        f"\nEuler Angles (RPY) in radians: "
        f"[{euler_angles[0]:.6f}, {euler_angles[1]:.6f}, {euler_angles[2]:.6f}]"
    )
    print(
        f"Euler Angles (RPY) in degrees: "
        f"[{np.degrees(euler_angles[0]):.2f}, {np.degrees(euler_angles[1]):.2f}, {np.degrees(euler_angles[2]):.2f}]"
    )

    try:
        joint_positions = p.measured_jp()
        print(f"\nJoint Positions (radians): {[f'{j:.6f}' for j in joint_positions]}")
        print(f"Joint Positions (degrees): {[f'{np.degrees(j):.2f}' for j in joint_positions]}")
    except Exception:
        print("\nCould not read joint positions")

    if config_file_path is None:
        config_file_path = os.path.join(os.path.dirname(__file__), "..", "config", "runtime_options.py")
        config_file_path = os.path.abspath(config_file_path)

    if update_player_config:
        try:
            with open(config_file_path, "r", encoding="utf-8") as f:
                content = f.read()

            new_block = (
                f'"{task_key}": np.array([[{rot_mat[0,0]:.6f}, {rot_mat[0,1]:.6f}, {rot_mat[0,2]:.6f}],\n'
                f'                                              [{rot_mat[1,0]:.6f}, {rot_mat[1,1]:.6f}, {rot_mat[1,2]:.6f}],\n'
                f'                                              [{rot_mat[2,0]:.6f}, {rot_mat[2,1]:.6f}, {rot_mat[2,2]:.6f}]]),'
            )

            pattern = rf'"{task_key}"\s*:\s*np\.array\(\[\[.*?\]\]\),'
            new_content, n_subs = re.subn(pattern, new_block, content, flags=re.DOTALL)
            if n_subs == 0:
                print(f"Warning: did not find existing mani_rotation['{task_key}'] block to replace.")
            else:
                with open(config_file_path, "w", encoding="utf-8") as f:
                    f.write(new_content)
                print(f"Updated mani_rotation['{task_key}'] in {config_file_path}")
        except Exception as e:
            print(f"Failed to update mani_rotation['{task_key}'] in config file: {e}")

    return robot_pos, robot_rot


def save_tool_offset_to_config(
    task_key: str,
    offset,
    player_opts,
    config_file_path: str = None,
) -> None:
    """
    Save a single `player_opts.tool_offset[task_key]` entry to runtime options.

    This updates the in-file dictionary entry (keeps the rest of the file intact).
    """
    try:
        offset_list = [float(offset[0]), float(offset[1]), float(offset[2])]

        if config_file_path is None:
            config_file_path = os.path.join(os.path.dirname(__file__), "..", "config", "runtime_options.py")
            config_file_path = os.path.abspath(config_file_path)

        with open(config_file_path, "r", encoding="utf-8") as f:
            content = f.read()

        start_marker = "player_opts.tool_offset"
        end_marker = "player_opts.small_vessel_offset_x"
        start_idx = content.find(start_marker)
        end_idx = content.find(end_marker, start_idx)
        if start_idx == -1 or end_idx == -1:
            print("Failed to locate player_opts.tool_offset block in config.")
            print("You may need to manually update the runtime options file")
            return

        tool_block = content[start_idx:end_idx]

        value_str = f"[{offset_list[0]}, {offset_list[1]}, {offset_list[2]}]"
        key_pattern = rf'("{re.escape(task_key)}"\s*:\s*)\[[^\]]*\]'
        if not re.search(key_pattern, tool_block):
            print(f"Failed to locate tool_offset['{task_key}'] inside tool_offset block.")
            print("You may need to manually update the runtime options file")
            return

        def _repl(m):
            return m.group(1) + value_str

        tool_block_new = re.sub(key_pattern, _repl, tool_block, count=1)
        content = content[:start_idx] + tool_block_new + content[end_idx:]

        with open(config_file_path, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"Successfully saved tool_offset['{task_key}'] = {offset_list} to {config_file_path}")
    except Exception as e:
        print(f"Failed to save tool offset to config file: {e}")
        print("You may need to manually update the runtime options file")

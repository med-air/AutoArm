import time

import cv2
import numpy as np
import PyCSR

from utils.calibrated_utils import move_command_cp
from utils.kinematic_offsets import get_arm_kinematic_offset
from visual_parser.camera_utils import my_rectify


class RobotClient:
    """Robot motion and transform helpers extracted from VisPlayer."""

    def __init__(self, player):
        self.player = player

    def convert_pos(self, pos, matrix):
        return np.matmul(matrix[:3, :3], pos) + matrix[:3, 3]

    def convert_rot(self, euler_angles, matrix):
        roll, pitch, yaw = euler_angles
        r_x = np.array(
            [[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]
        )
        r_y = np.array(
            [[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]]
        )
        r_z = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        )
        rotation_matrix = np.matmul(r_z, np.matmul(r_y, r_x))
        extrinsic_matrix_inv = np.linalg.inv(matrix)
        rotation_matrix_inv = extrinsic_matrix_inv[:3, :3]
        return np.matmul(rotation_matrix_inv, rotation_matrix)

    def rcm2tip(self, rcm_action):
        return np.matmul(rcm_action, self.player.tool_T_tip)

    def set_action(self, action, robot_pos, rot):
        action[:3] *= 0.01 * self.player.scaling
        ecm_pos = robot_pos + action[:3]

        psm_pose = np.zeros((4, 4))
        psm_pose[3, 3] = 1
        psm_pose[:3, :3] = rot
        rcm_pos = self.convert_pos(ecm_pos, self.player.basePSM_T_cam)
        psm_pose[:3, 3] = rcm_pos
        return psm_pose

    def clip_action_toward_goal(self, action, robot_pos_ecm, goal_ecm):
        """
        Constrain policy XYZ so motion only reduces distance to the goal.

        - Zero any axis component that points away from the remaining error
        - Cap each axis so the step cannot overshoot the goal on that axis
        Jaw / extra dims are left unchanged.
        """
        action = np.asarray(action, dtype=float).copy()
        if action.size < 3:
            return action
        pos = np.asarray(robot_pos_ecm, dtype=float).reshape(3)
        goal = np.asarray(goal_ecm, dtype=float).reshape(3)
        remaining = goal - pos
        scale = 0.01 * float(getattr(self.player, "scaling", 1.0))
        if scale <= 0.0:
            return action

        raw_xyz = action[:3].copy()
        clipped = raw_xyz.copy()
        for i in range(3):
            # Away from goal on this axis → do not move on this axis.
            if clipped[i] * remaining[i] < 0.0:
                clipped[i] = 0.0
                continue
            # Cap so we do not pass the goal on this axis.
            max_step = abs(remaining[i]) / scale
            if abs(clipped[i]) > max_step:
                clipped[i] = np.sign(clipped[i]) * max_step if max_step > 0.0 else 0.0

        if not np.allclose(raw_xyz, clipped, atol=1e-8):
            print(
                "Policy action clipped toward goal: "
                f"raw=[{raw_xyz[0]:.3f}, {raw_xyz[1]:.3f}, {raw_xyz[2]:.3f}] "
                f"-> [{clipped[0]:.3f}, {clipped[1]:.3f}, {clipped[2]:.3f}] "
                f"(remaining m=[{remaining[0]:+.4f}, {remaining[1]:+.4f}, {remaining[2]:+.4f}])"
            )
        action[:3] = clipped
        return action

    def get_arm_kinematic_offset(self, arm_id):
        return get_arm_kinematic_offset(self.player.player_opts, arm_id)

    @staticmethod
    def goal_distance(goal_a, goal_b):
        assert goal_a.shape == goal_b.shape
        return np.linalg.norm(goal_a - goal_b, axis=-1)

    def is_success(self, curr_pos, desired_goal):
        d = self.goal_distance(curr_pos, desired_goal)
        d3 = np.abs(curr_pos[2] - desired_goal[2])
        print("distance: ", d)
        # print("distance z-axis: ", d3)
        if d < self.player.threshold:
            return True
        return False

    def perform_action(self, action_split, robot_pos, np_m, i, action_len=15):
        frame1 = self.player.cap_0.read()
        frame2 = self.player.cap_2.read()
        frame1, frame2 = my_rectify(frame1, frame2, self.player.fs)
        frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
        frame1 = cv2.resize(frame1, self.player.img_size)

        state = self.set_action(action_split.copy(), robot_pos, np_m)

        psm2_pose = PyCSR.Vector(state[0, -1], state[1, -1], state[2, -1])
        curr_robot_pos = np.array([state[0, -1], state[1, -1], state[2, -1]])
        print("target pos : ", curr_robot_pos)

        init_rotation = getattr(self.player, "policy_motion_rotation", None)
        if init_rotation is None:
            init_rotation = self.player.player_opts.mani_rotation[self.player.task]
        retified_rotation = np.asarray(init_rotation, dtype=float).reshape(3, 3)
        self.player.mani_rotation = retified_rotation
        psm2_rotation = PyCSR.Rotation(
            retified_rotation[0][0],
            retified_rotation[0][1],
            retified_rotation[0][2],
            retified_rotation[1][0],
            retified_rotation[1][1],
            retified_rotation[1][2],
            retified_rotation[2][0],
            retified_rotation[2][1],
            retified_rotation[2][2],
        )
        self.player.Rz_rotation = retified_rotation
        move_goal = PyCSR.Frame(psm2_rotation, psm2_pose)

        if self.player.player_opts.task == "tissue_2":
            jaw_angle = -1.0
        else:
            jaw_angle = 0.85

        proxy = getattr(self.player, "p", None)
        if proxy is None:
            raise RuntimeError("Active robot proxy is not available; cannot execute policy action.")
        if not bool(getattr(proxy, "is_connected", False)):
            arm_id = getattr(self.player, "current_arm_id", "unknown")
            raise RuntimeError(f"Active robot proxy for {arm_id} is not connected; cannot execute policy action.")
        move_command_cp(proxy, move_goal, acc=1, duration=1, jaw=jaw_angle)

        if i == (action_len - 1):
            return robot_pos, curr_robot_pos
        time.sleep(1)
        robot_pos = self.convert_pos(curr_robot_pos, self.player.cam_T_basePSM)
        return robot_pos, curr_robot_pos


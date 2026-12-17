import os
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
import time
import sys
import select
from pathlib import Path
import yaml
from typing import Optional, Tuple, List, Dict
from playsound import playsound
from scipy.spatial.transform import Rotation as R
_VPPV_ROOT = Path(__file__).resolve().parent.parent
_PATH_PLANNER_DIR = str(_VPPV_ROOT.parent / "path_planner")
if _PATH_PLANNER_DIR not in sys.path:
    sys.path.append(_PATH_PLANNER_DIR)
from depth_to_pc import convert_pixel_to_camera_coords
from config.model_runtime import model_assets_dir
_COTRACKER_LOCAL_ROOT = _VPPV_ROOT / "Visual_Parsing" / "co-tracker"
try:
    import torch
except ImportError:
    torch = None
try:
    from cotracker.predictor import CoTrackerPredictor
except ImportError:
    CoTrackerPredictor = None
    if _COTRACKER_LOCAL_ROOT.exists():
        _cotracker_path = str(_COTRACKER_LOCAL_ROOT)
        if _cotracker_path not in sys.path:
            sys.path.append(_cotracker_path)
        try:
            from cotracker.predictor import CoTrackerPredictor  # type: ignore
        except ImportError:
            CoTrackerPredictor = None
from csrk.arm_proxy import ArmProxy
from csrk.node import Node
import PyCSR
from config.runtime_options import player_opts
from utils.calibrated_utils import move_command_cp, read_command_cp
from utils.kinematic_offsets import get_arm_kinematic_offset
from robot.reset_verification import capture_feedback, verify_return
from utils.tool_offsets import read_installed_psa4_tool_type, resolve_task_tool_offset
_vppv_dir = str(_VPPV_ROOT)
node_ = Node(os.path.join(_vppv_dir, "config", "NDDS_QOS_PROFILES.CSROS.xml")) # NOTE: path Where 
intrinsics_matrix=player_opts.intrinsics_matrix
Q = player_opts.Q
global stop_sign_detected
import threading
from safety.confirmation import confirm_execution
from task_status_flags import (
    mark_final_confirmation_requested,
    mark_final_confirmation_resolved,
    mark_final_grasp_started,
)
from safety.reachability import (
    check_all_positions_reachable as safety_check_all_positions_reachable,
    check_position_reachability as safety_check_position_reachability,
    load_workspace_limits,
)
from safety.rotation_checks import (
    check_rotation_reachability as safety_check_rotation_reachability,
    check_state_alignment as safety_check_state_alignment,
)
from safety.takeover import (
    log_emergency_hold,
    check_takeover_signal as safety_check_takeover_signal,
    get_takeover_flags_status as safety_get_takeover_flags_status,
    is_reset_motion_aborted as safety_is_reset_motion_aborted,
    psa_state_updated_callback as safety_psa_state_updated_callback,
    reset_takeover_flags as safety_reset_takeover_flags,
)
from safety.motion_limits import move_cp_limited
# Global flags for takeover signals (thread-safe)
# _takeover_lock = threading.Lock()
# _emergency_stop_flag = False      # Set when cam arm state detected (emergency stop)
# _swappable_arm3_flag = False      # Set when arm3 swappable detected (surgeon switching FROM arm3 TO arm4)
# _arm4_under_control_flag = False  # Set when surgeon takes direct control of arm4 (the automating arm)
stop_sign_detected = False
from csrk.supervisor_proxy import SupervisorProxy
supervisor = SupervisorProxy(node_)
from visualizer import viz
'''
isCamArm: Prints whether this PSA is configured as a camera arm (endoscope). True if it is the camera arm, False otherwise.
isUnderControl: Prints whether this PSA is currently under control. True if it is under control, False otherwise.
isSwappable: detect if the switch is pressed.
'''
def psa_state_updated_callback(armId, psa_state):
    return safety_psa_state_updated_callback(armId, psa_state)
supervisor.set_psa_state_updated_callback(psa_state_updated_callback)
def check_takeover_signal(current_arm_id=None):
    return safety_check_takeover_signal(supervisor, current_arm_id=current_arm_id)
def reset_takeover_flags():
    safety_reset_takeover_flags()
def get_takeover_flags_status():
    return safety_get_takeover_flags_status()
# Get orientation from gradient of segment image
def calculate_average_gradient(image, point, window_size = 20):
    x, y = point
    half_size = window_size // 2
    grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    gx = grad_x[y-half_size:y+half_size+1, x-half_size:x+half_size+1]
    gy = grad_y[y-half_size:y+half_size+1, x-half_size:x+half_size+1]
    avg_gx = np.mean(gx)
    avg_gy = np.mean(gy)
    gradient_angle = np.arctan2(avg_gy, avg_gx)  
    gradient_angle = gradient_angle - np.pi / 2
    # gradient_angle = np.pi / 4
    print('gradient_angle1',gradient_angle * 180 / np.pi)
    R_z = np.array([
        [np.cos(gradient_angle), -np.sin(gradient_angle), 0],
        [np.sin(gradient_angle),  np.cos(gradient_angle), 0],
        [0, 0, 1]
    ])
    print(R_z)
    return R_z
def convert_point_to_camera_axis(x, y, depth, intrinsics_matrix):
    """Reconstruct a camera point using the shared pixel/depth conversion."""
    return convert_pixel_to_camera_coords(x, y, depth, intrinsics_matrix)


def calculate_goal(rotation_pose, psm_goal, R_z = np.array([[1.0, 0.0, 0.0], 
                                                        [0.0, 1.0, 0.0], 
                                                        [0.0, 0.0, 1.0]])):
    rotation_pose = np.dot(rotation_pose, R_z)
    PSM_rotate=PyCSR.Rotation(rotation_pose[0][0],rotation_pose[0][1],rotation_pose[0][2],
                                rotation_pose[1][0],rotation_pose[1][1],rotation_pose[1][2],
                                rotation_pose[2][0],rotation_pose[2][1],rotation_pose[2][2])
    PSM_pose = PyCSR.Vector(psm_goal[0], psm_goal[1], psm_goal[2])
    move_goal = PyCSR.Frame(PSM_rotate, PSM_pose)
    return move_goal
def compute_pre_pose(psm_goal, rotation_pose, dz_m=-0.01):
    """Return a pre-manipulation pose 1 cm along tool z-axis: rotation_pose @ (0,0,1)."""
    z_axis = np.dot(rotation_pose, np.array([0.0, 0.0, dz_m]))
    pre = [
        psm_goal[0] + float(z_axis[0]),
        psm_goal[1] + float(z_axis[1]),
        psm_goal[2] + float(z_axis[2]),
    ]
    return pre
def tool_rectify(cam_goal, basePSM_T_cam, tool_offset, rotation_pose):
    ### transfer the goal position in the camera frame to the psm frame
    psm_goal_center = np.matmul(basePSM_T_cam[:3,:3],cam_goal)+basePSM_T_cam[:3,3]
    psm_goal = psm_goal_center.copy()
    j6_T_j6f  = np.array([[ 0.0, -1.0,  0.0,  tool_offset[0]], 
                        [ 0.0,  0.0,  1.0,  tool_offset[1]],
                        [-1.0,  0.0,  0.0,  tool_offset[2]],
                        [ 0.0,  0.0,  0.0,  1.0]])
    j6f_T_j6 = np.linalg.inv(j6_T_j6f)
    psm_pose = np.array([[rotation_pose[0,0], rotation_pose[0,1], rotation_pose[0,2], psm_goal[0]],
                    [rotation_pose[1,0], rotation_pose[1,1], rotation_pose[1,2], psm_goal[1]],
                    [rotation_pose[2,0], rotation_pose[2,1], rotation_pose[2,2], psm_goal[2]],
                    [0,0,0,1]])
    ### This will substract the tool offset to the psm pose position (along the tool rotation)
    psm_pose = np.matmul(psm_pose, j6f_T_j6)
    psm_goal = [psm_pose[0,3], psm_pose[1,3], psm_pose[2,3]]   
    ### This is the desired tool position under its rcm frame, to let the tip reach to the target goal position
    return psm_goal

def tool_rectify_inverse(psm_goal_rectified, tool_offset, rotation_pose):
    """Undo the j6 tool offset: given a rectified PSM position, recover the raw PSM position.

    Forward: output = rotation_pose @ j6f_T_j6[:3,3] + psm_goal_raw
    Inverse: psm_goal_raw = output - rotation_pose @ j6f_T_j6[:3,3]
    """
    j6_T_j6f = np.array([[ 0.0, -1.0,  0.0,  tool_offset[0]],
                          [ 0.0,  0.0,  1.0,  tool_offset[1]],
                          [-1.0,  0.0,  0.0,  tool_offset[2]],
                          [ 0.0,  0.0,  0.0,  1.0]])
    j6f_T_j6 = np.linalg.inv(j6_T_j6f)
    psm_goal_raw = np.asarray(psm_goal_rectified, dtype=float) - rotation_pose @ j6f_T_j6[:3, 3]
    return psm_goal_raw

class Manipulator:
    def __init__(self, arm_id) -> None:
        # self.p = dvrk.psm('PSM1')
        self.p= ArmProxy(node_, arm_id)
        self.arm_id = arm_id  # Store arm_id for later use
        self.img_size=(800,600)
        self.approach_offset = 0.005
        self.intrinsics_matrix = player_opts.intrinsics_matrix
        self.Q = player_opts.Q
        self._cotracker_predictor = None
        self._cotracker_device = None
        self._tracking_window_initialized = False

        
        # Trajectory recording for backward replay
        self.trajectory = []  # List of (position, rotation_matrix, jaw_angle) tuples
        self.is_recording = False
        
        # Load workspace limits from config for reachability checking
        self.workspace_limits = self._load_workspace_limits()
        self.rotation_limits = self._load_rotation_limits()
        
        # Optional confirmation callback (set by caller).
        # Signature: confirm_fn(task_name: str) -> bool
        # If not provided, we fall back to non-blocking terminal confirmation.
        self.confirm_fn = None
        # Geometric plan produced by calculate_*_waypoints and played at execute time.
        self.planned_trajectory = None
        self.joint_limit_warning_event = threading.Event()
        self.joint_limit_warning_reason = None

    def _confirm(
        self,
        task_name: str,
        tts_prompt: Optional[str] = None,
        audio_prompt_path: Optional[str] = None,
        audio_confirmation_path: Optional[str] = None,
    ) -> bool:
        return confirm_execution(
            task_name=task_name,
            confirm_fn=getattr(self, "confirm_fn", None),
            tts_prompt=tts_prompt,
            audio_prompt_path=audio_prompt_path,
            audio_confirmation_path=audio_confirmation_path,
        )

    def _store_planned_trajectory(self, task_name, **fields):
        """Keep the plan computed at preview time for execute-without-replan.

        Written once in ``calculate_*_waypoints``. Overlay code must not mutate
        these fields; it only reads them to draw.
        """
        plan = {"task": str(task_name), **fields}
        self.planned_trajectory = plan
        player = getattr(self, "player", None)
        if player is not None:
            player.planned_trajectory = plan
        print(
            f"{viz.status_indicator('success', f'Stored {task_name} planned trajectory for playback')}"
        )
        return plan

    def _simulate_rl_pregrasp_path(
        self,
        psm_goal_pre,
        basePSM_T_cam,
        depth_img,
        seg_img=None,
        start_tip_cam=None,
        task_name=None,
        rl_rotation_pose=None,
    ):
        """Task-side wrapper: call ``VisPlayer.simulate_policy_rollout`` for this pre-grasp.

        Converts geometric ``psm_goal_pre`` into the actor's ECM goal and starts
        from ``current_policy_tip_ecm``. Result is merged into the stored plan
        as ``rl_path_psm`` / ``rl_path_ecm``. No robot motion.
        """
        player = getattr(self, "player", None)
        rollout_fn = getattr(player, "simulate_policy_rollout", None) if player is not None else None
        if not callable(rollout_fn):
            return None
        try:
            # Geometric pre-grasp is planned in PSM/RCM. The actor's goal is ECM.
            pre_psm = np.asarray(psm_goal_pre, dtype=float).reshape(3)
            robot_client = getattr(player, "robot_client", None)
            cam_T = getattr(player, "cam_T_basePSM", None)
            if cam_T is None:
                cam_T = np.linalg.inv(np.asarray(basePSM_T_cam, dtype=float))
            if robot_client is not None and callable(getattr(robot_client, "convert_pos", None)):
                goal_ecm = np.asarray(
                    robot_client.convert_pos(pre_psm, cam_T), dtype=float
                ).reshape(3)
            else:
                cam_T = np.asarray(cam_T, dtype=float)
                goal_ecm = (cam_T[:3, :3] @ pre_psm) + cam_T[:3, 3]

            # Start at the live policy tip (command CP → rcm2tip → ECM), not the
            # overlay triangle. Fall back to the camera-frame tip if needed.
            start_pos = None
            current_tip_fn = getattr(player, "current_policy_tip_ecm", None)
            if callable(current_tip_fn):
                try:
                    start_pos = np.asarray(current_tip_fn(), dtype=float).reshape(3)
                except Exception:
                    start_pos = None
            if start_pos is None and start_tip_cam is not None:
                start_pos = np.asarray(start_tip_cam, dtype=float).reshape(3)
            if start_pos is None:
                print(
                    f"{viz.status_indicator('warning', 'RL rollout skipped: no current tip pose')}"
                )
                return None
            # psm_center = np.asarray(
            # tool_rectify(
            #                 start_pos.tolist(),
            #                 basePSM_T_cam,
            #                 tool_offset_vec.tolist(),
            #                 rotation_pose,
            #             ),
            #             dtype=float,
            #         )

            # Same step budget as live run_step for this task.
            max_step = None
            if task_name is not None:
                try:
                    max_step = int(player.player_opts.max_step[task_name])
                except (TypeError, ValueError, KeyError, AttributeError):
                    max_step = None

            robot_rot = None
            if rl_rotation_pose is not None:
                rl_rotation_pose = np.asarray(rl_rotation_pose, dtype=float).reshape(3, 3)
                rotation_ecm = (
                    np.asarray(cam_T, dtype=float).reshape(4, 4)[:3, :3]
                    @ rl_rotation_pose
                )
                robot_rot = R.from_matrix(rotation_ecm).as_euler("xyz")

            # Frozen seg/depth: one vision encode, then open-loop XYZ steps.
            return rollout_fn(
                goal_ecm=goal_ecm,
                rcm_goal_psm=pre_psm,
                seg=seg_img,
                depth=depth_img,
                start_pos_ecm=start_pos,
                basePSM_T_cam=basePSM_T_cam,
                max_step=max_step,
                robot_rot=robot_rot,
            )
        except Exception as exc:
            print(
                f"{viz.status_indicator('warning', f'RL rollout failed: {exc}')}"
            )
            return None

    def get_planned_trajectory(self, task_name=None):
        """Return the preview plan if it is complete for this task.
            This is for a thourough check of the plan. make sure the plan is complete and valid.
        Execute path uses this instead of recomputing geometry. Requires
        ``rotation_pose``, ``psm_goal_pre``, and ``psm_goal``.
        """
        plan = getattr(self, "planned_trajectory", None)
        if not isinstance(plan, dict):
            player = getattr(self, "player", None)
            plan = getattr(player, "planned_trajectory", None) if player is not None else None
        if not isinstance(plan, dict):
            return None
        if task_name is not None and plan.get("task") != str(task_name):
            return None
        for key in ("rotation_pose", "psm_goal_pre", "psm_goal"):
            if plan.get(key) is None:
                return None
        return plan

    def _try_midpath_rotation_align(
        self,
        rotation_pose,
        *,
        is_vessel: bool,
        rotation_align_kwargs: Optional[Dict] = None,
        rotation_align_abort: bool = True,
        rotation_align_task_label: str = "task",
    ) -> bool:
        """In-place rotation align at the current Cartesian pose (servo or RL)."""
        try:
            kwargs = rotation_align_kwargs or {}
            aligned_ok, aligned_warning = self.align_rotation_for_vessel_and_tissue(
                rotation_pose, **kwargs
            )
            if not aligned_ok:
                label = "vessel" if is_vessel else rotation_align_task_label
                print(
                    f"  ❌ rotation alignment failed ({label}): "
                    f"{aligned_warning}"
                )
                if is_vessel or rotation_align_abort:
                    return False
            return True
        except Exception as e:
            label = "vessel" if is_vessel else rotation_align_task_label
            print(
                f"  ❌ rotation alignment failed ({label}): "
                f"alignment check failed: {e}"
            )
            if is_vessel or rotation_align_abort:
                return False
            return True

    def play_planned_rl_pregrasp(self, plan, rotation_pose=None):
        """Execute the already-planned RL polyline (no live ``run_step``).

        Sends ``move_cp`` along stored ``rl_path_psm`` (skips index 0, current
        pose) using the planned rotation. Mid-path rotation alignment matches
        ``step_manipulate_pre_manip``. Returns False if there is no path so
        the caller can fall back to live policy.
        """
        if not isinstance(plan, dict):
            return False
        path = plan.get("rl_path_psm")
        if path is None:
            return False
        try:
            path = np.asarray(path, dtype=float).reshape(-1, 3)
        except Exception:
            return False
        if path.shape[0] < 1:
            return False

        if rotation_pose is None:
            rotation_pose = plan.get("rotation_pose")
        if rotation_pose is None:
            return False
        rotation_pose = np.asarray(rotation_pose, dtype=float).reshape(3, 3)

        player = getattr(self, "player", None)
        task = getattr(player, "task", None) if player is not None else None
        jaw_angle =  0.35
        waypoints = path[1:] if path.shape[0] > 1 else np.zeros((0, 3), dtype=float)
        n_steps = int(plan.get("rl_steps", len(waypoints)))
        reached = bool(plan.get("rl_reached", False))
        msg = (
            f"Playing planned RL path: {len(waypoints)} move(s), "
            f"planned_steps={n_steps}, reached={reached} (no live policy)"
        )
        print(viz.status_indicator("info", msg))
        if len(waypoints) == 0:
            return True
        try:
            import matplotlib.pyplot as plt

            save_dir = getattr(getattr(player, "player_opts", None), "save_dir", None)
            frame1 = getattr(player, "latest_frame1", None)
            frame2 = getattr(player, "latest_frame2", None)
            depth = getattr(player, "latest_depth_img", getattr(player, "depth_img", None))
            seg = getattr(player, "latest_seg_img", None)
            if save_dir and frame1 is not None:
                os.makedirs(save_dir, exist_ok=True)
                for subfolder in ("frame1", "frame2", "depth", "seg"):
                    os.makedirs(os.path.join(save_dir, subfolder), exist_ok=True)
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                plt.imsave(os.path.join(save_dir, "frame1", f"frame1_{timestamp}.png"), frame1)
                if frame2 is not None:
                    plt.imsave(os.path.join(save_dir, "frame2", f"frame2_{timestamp}.png"), frame2)
                if depth is not None:
                    plt.imsave(os.path.join(save_dir, "depth", f"depth_{timestamp}.png"), depth)
                    np.save(os.path.join(save_dir, "depth", f"depth_{timestamp}.npy"), np.asarray(depth))
                if seg is not None:
                    plt.imsave(os.path.join(save_dir, "seg", f"seg_{timestamp}.png"), seg)
                    np.save(os.path.join(save_dir, "seg", f"seg_{timestamp}.npy"), np.asarray(seg))
        except Exception as exc:
            print(f"{viz.status_indicator('warning', f'Playback artifact export failed: {exc}')}")

        is_vessel = str(task or plan.get("task") or "") == "vessel"
        if is_vessel:
            rotation_align_task_label = "vessel"
            rotation_align_kwargs = {
                "max_wait_time_s": 1.0,
                "check_interval_s": 0.2,
                "angle_threshold_deg": 20.0,
                "hard_abort_threshold_deg": 10.0,
                "hard_abort_after_checks": 2,
                "min_improvement_deg": 5.0,
                "min_steps": 3,
            }
        else:
            rotation_align_task_label = "tissue_surface_normal"
            rotation_align_kwargs = {
                "max_wait_time_s": 1.0,
                "check_interval_s": 0.2,
                "angle_threshold_deg": 20.0,
                "min_improvement_deg": 5.0,
                "min_steps": 3,
            }
        step_num = max(1, len(waypoints))
        rotation_align_step = min(4, max(0, step_num // 2))
        alignment_fraction = min(1.0, max(0.0, rotation_align_step / float(step_num)))
        alignment_index = min(
            len(waypoints) - 1,
            int(round(alignment_fraction * (len(waypoints) - 1))),
        )
        print(
            viz.status_indicator(
                "info",
                f"RL rotation align at waypoint {alignment_index + 1}/{len(waypoints)} "
                f"({rotation_align_task_label})",
            )
        )

        for i, psm_pos in enumerate(waypoints):
            if self.joint_limit_warning_event.is_set():
                print(
                    f"[CSR_WARNING] RL path stopped: {self.joint_limit_warning_reason}"
                )
                return True
            should_stop, reason = self.check_takeover()
            if should_stop:
                print(f"[TAKEOVER] RL path playback stopped: {reason}")
                return True
            print(
                f"  RL waypoint [{i + 1}/{len(waypoints)}] target pos: "
                f"[{psm_pos[0]:+.6f}, {psm_pos[1]:+.6f}, {psm_pos[2]:+.6f}]"
            )
            try:
                move_goal = calculate_goal(rotation_pose, psm_pos)
                move_cp_limited(
                                self.p,
                                move_goal,
                                acc=1,
                                duration=1,
                                jaw=jaw_angle,
                                cancel_check=lambda: (
                                    self.joint_limit_warning_event.is_set()
                                    or self.check_takeover()[0]
                                ),
                            )
            except Exception:
                if self.joint_limit_warning_event.is_set():
                    print(
                        f"[CSR_WARNING] RL path stopped: {self.joint_limit_warning_reason}"
                    )
                    return True
                raise
            time.sleep(1)
            if self.joint_limit_warning_event.is_set():
                print(
                    f"[CSR_WARNING] RL path stopped: {self.joint_limit_warning_reason}"
                )
                return True
            if i == alignment_index:
                aligned_ok = self._try_midpath_rotation_align(
                    rotation_pose,
                    is_vessel=is_vessel,
                    rotation_align_kwargs=rotation_align_kwargs,
                    rotation_align_abort=True,
                    rotation_align_task_label=rotation_align_task_label,
                )
                if not aligned_ok:
                    raise RuntimeError("The target pose is not reachable")
        return True

    def clear_planned_trajectory(self):
        """Drop the cached preview plan (both manipulator and player copies)."""
        self.planned_trajectory = None
        player = getattr(self, "player", None)
        if player is not None and hasattr(player, "planned_trajectory"):
            player.planned_trajectory = None

    def _planned_psm_to_viz_cam(
        self,
        psm_pose,
        rotation_pose,
        tool_offset,
        basePSM_T_cam,
        arm_offset,
    ):
        """Anatomical camera point of a tool-rectified command for planner overlay.

        Undo ``tool_rectify``, then camera-from-PSM + kinematic offset. This is
        what ``calculate_*_waypoints`` returns and what Page 7 plots for W1/W2.
        """
        psm_raw = np.asarray(
            tool_rectify_inverse(psm_pose, tool_offset, rotation_pose),
            dtype=float,
        ).reshape(3)
        cam_T = np.linalg.inv(np.asarray(basePSM_T_cam, dtype=float))
        cam = cam_T[:3, :3] @ psm_raw + cam_T[:3, 3]
        return cam + np.asarray(arm_offset, dtype=float).reshape(3)

    def _rl_plan_to_viz_cam(
        self,
        rl_plan,
        rotation_pose,
        tool_offset,
        basePSM_T_cam,
        arm_offset,
    ):
        """Camera-frame RL polyline for ``wp_result``, same convert as pre/grasp.

        Maps stored ``rl_path_psm`` through ``_planned_psm_to_viz_cam`` so Page 7
        can plot planner output only (no second overlay remap).
        """
        if not isinstance(rl_plan, dict):
            return None
        path = rl_plan.get("rl_path_psm")
        if path is None:
            return None
        try:
            path = np.asarray(path, dtype=float).reshape(-1, 3)
        except Exception:
            return None
        if path.shape[0] < 1:
            return None
        return [
            self._planned_psm_to_viz_cam(
                psm, rotation_pose, tool_offset, basePSM_T_cam, arm_offset
            )
            for psm in path
        ]

    def _rl_positions_for_reachability(self, rl_plan):
        """Named PSM poses for workspace/arm-length checks along the RL polyline."""
        if not isinstance(rl_plan, dict):
            return {}
        path = rl_plan.get("rl_path_psm")
        if path is None:
            return {}
        try:
            path = np.asarray(path, dtype=float).reshape(-1, 3)
        except Exception:
            return {}
        out = {}
        for index, psm in enumerate(path):
            if not np.all(np.isfinite(psm)):
                continue
            out[f"rl[{index}]"] = psm.copy()
        return out

    @staticmethod
    def _shaft_angle_deg(position_psm, rotation_pose):
        """Directed angle from the RCM-to-position shaft to the tool +Z axis."""
        position = np.asarray(position_psm, dtype=float).reshape(3)
        rotation = np.asarray(rotation_pose, dtype=float).reshape(3, 3)
        shaft_norm = float(np.linalg.norm(position))
        approach_axis = rotation[:, 2]
        approach_norm = float(np.linalg.norm(approach_axis))
        if (
            not np.all(np.isfinite(position))
            or not np.all(np.isfinite(rotation))
            or shaft_norm <= 1e-9
            or approach_norm <= 1e-9
        ):
            return float("inf")
        cosine = float(
            np.clip(
                np.dot(position / shaft_norm, approach_axis / approach_norm),
                -1.0,
                1.0,
            )
        )
        return float(np.degrees(np.arccos(cosine)))

    def _validate_shaft_trajectory(
        self,
        rl_plan,
        rl_rotation_pose,
        servo_positions,
        servo_rotation_pose,
        limit_deg,
    ):
        """Validate every planned tissue position with its execution rotation."""
        poses = []
        rl_path_available = False
        if isinstance(rl_plan, dict) and rl_plan.get("rl_path_psm") is not None:
            try:
                rl_path = np.asarray(rl_plan["rl_path_psm"], dtype=float).reshape(-1, 3)
            except (TypeError, ValueError):
                rl_path = np.empty((0, 3), dtype=float)
            rl_path_available = bool(rl_path.shape[0])
            poses.extend(
                (f"rl[{index}]", position, rl_rotation_pose)
                for index, position in enumerate(rl_path)
            )
        poses.extend(
            (label, position, servo_rotation_pose)
            for label, position in servo_positions.items()
        )

        limit = float(limit_deg)
        angles = []
        for label, position, rotation in poses:
            angle = self._shaft_angle_deg(position, rotation)
            position = np.asarray(position, dtype=float).reshape(3)
            rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
            lateral_tool_direction = None
            position_norm = float(np.linalg.norm(position))
            tool_z = rotation[:, 2]
            tool_z_norm = float(np.linalg.norm(tool_z))
            if (
                np.all(np.isfinite(position))
                and np.all(np.isfinite(rotation))
                and position_norm > 1e-9
                and tool_z_norm > 1e-9
            ):
                shaft = position / position_norm
                tool_z = tool_z / tool_z_norm
                descent_rcm = tool_z - float(np.dot(shaft, tool_z)) * shaft
                lateral_tool_direction = rotation.T @ descent_rcm
                lateral_tool_direction[2] = 0.0
                lateral_norm = float(np.linalg.norm(lateral_tool_direction))
                if lateral_norm > 1e-9:
                    lateral_tool_direction /= lateral_norm
                else:
                    lateral_tool_direction = None
            angles.append(
                {
                    "label": label,
                    "angle_deg": angle,
                    "accepted": bool(np.isfinite(angle) and angle <= limit),
                    "position_psm": position.tolist(),
                    "lateral_tool_direction": (
                        lateral_tool_direction.tolist()
                        if lateral_tool_direction is not None
                        else None
                    ),
                }
            )
        failed = [entry["label"] for entry in angles if not entry["accepted"]]
        if not rl_path_available:
            failed.insert(0, "rl trajectory unavailable")
        max_angle = max((entry["angle_deg"] for entry in angles), default=float("inf"))
        return {
            "accepted": bool(angles) and not failed,
            "max_angle_deg": float(max_angle),
            "angles": angles,
            "failed_waypoints": failed,
        }
    
    def _load_workspace_limits(self):
        config_path = os.path.join(_vppv_dir, "config", "config.yaml")
        return load_workspace_limits(config_path)
    
    def _load_rotation_limits(self):
        """Load rotation limits from config file."""
        config_path = os.path.join(_vppv_dir, "config", "config.yaml")
        defaults = {
            'roll_min': -np.pi, 'roll_max': np.pi,
            'pitch_min': -np.pi, 'pitch_max': np.pi,
            'yaw_min': -np.pi, 'yaw_max': np.pi,
        }
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config.get('rotation_limits', defaults)
        except Exception as e:
            print(f"Warning: Failed to load rotation limits from config: {e}")
            return defaults

    def check_rotation_reachability(self, rotation_matrix: np.ndarray) -> Tuple[bool, str]:
        return safety_check_rotation_reachability(rotation_matrix, self.rotation_limits)

    def check_state_alignment(self, desired_rotation: np.ndarray, angle_threshold_deg: float = 5.0) -> Tuple[bool, str]:
        return safety_check_state_alignment(self.p, desired_rotation, angle_threshold_deg)

    def align_rotation_for_vessel_and_tissue(
        self,
        desired_rotation: np.ndarray,
        max_wait_time_s: float = 1.0,
        check_interval_s: float = 0.2,
        angle_threshold_deg: float = 5.0,
        hard_abort_threshold_deg: Optional[float] = None,
        hard_abort_after_checks: int = 2,
        min_improvement_deg: float = 5.0,
        min_steps: int = 3,
        acc: float = 1.0,
    ) -> Tuple[bool, str]:
        """
        Vessel-only: attempt to align rotation in-place for a short duration, then
        warn if a large rotation error persists (practically unreachable / unstable).

        Returns:
            (aligned_ok, warning_message)
        """
        try:
            cur_pose = read_command_cp(self.p)
            cur_p = cur_pose.p
            cur_pos = [float(cur_p[0]), float(cur_p[1]), float(cur_p[2])]
        except Exception as e:
            return False, f"Failed to read current pose for rotation pre-alignment: {e}"

        if check_interval_s <= 0:
            check_interval_s = 0.2

        steps = int(np.ceil(max_wait_time_s / check_interval_s))
        steps = max(1, steps)

        if min_steps < 1:
            min_steps = 1

        def _rotation_error_deg() -> float:
            pose = read_command_cp(self.p)
            cur_R = np.array([
                [pose.M[0, 0], pose.M[0, 1], pose.M[0, 2]],
                [pose.M[1, 0], pose.M[1, 1], pose.M[1, 2]],
                [pose.M[2, 0], pose.M[2, 1], pose.M[2, 2]],
            ])
            dR = cur_R.T @ desired_rotation
            c = (np.trace(dR) - 1.0) / 2.0
            c = np.clip(c, -1.0, 1.0)
            return float(np.degrees(np.arccos(c)))

        try:
            initial_err = _rotation_error_deg()
        except Exception as e:
            return False, f"Failed to measure initial rotation error: {e}"

        last_err = initial_err
        best_err = initial_err
        print(f"  [vessel] rotation pre-align: initial error = {initial_err:.1f}° (target ≤ {angle_threshold_deg:.1f}°)")

        for step_i in range(steps):
            try:
                should_stop, _reason = self.check_takeover()
                if should_stop:
                    return False, "Rotation pre-alignment interrupted by takeover."
            except Exception:
                pass

            try:
                live_pose = read_command_cp(self.p)
                live_pos = [float(live_pose.p[0]), float(live_pose.p[1]), float(live_pose.p[2])]
                move_goal = calculate_goal(desired_rotation, live_pos)
                move_command_cp(
                    self.p,
                    move_goal,
                    acc=acc,
                    duration=check_interval_s,
                    jaw=0.65,
                )
            except Exception as e:
                return False, f"Failed to command rotation pre-alignment move: {e}"

            time.sleep(check_interval_s)

            try:
                err = _rotation_error_deg()
            except Exception as e:
                return False, f"Failed to measure rotation error after pre-align step: {e}"

            best_err = min(best_err, err)
            print(f"  [vessel] rotation pre-align step {step_i+1}/{steps}: error = {err:.1f}° (best {best_err:.1f}°)")

            if (
                hard_abort_threshold_deg is not None
                and (step_i + 1) >= max(1, hard_abort_after_checks)
                and err > float(hard_abort_threshold_deg)
            ):
                return (
                    False,
                    f"HARD ABORT: rotation error {err:.1f}° still > {float(hard_abort_threshold_deg):.1f}° "
                    f"after {step_i+1} checks (~{(step_i+1)*check_interval_s:.1f}s).",
                )

            if err <= angle_threshold_deg:
                return True, ""

            if (step_i + 1) >= min_steps:
                improvement = initial_err - best_err
                if improvement < min_improvement_deg:
                    return (
                        False,
                        f"Rotation not improving: initial {initial_err:.1f}°, best {best_err:.1f}° "
                        f"after {(step_i+1)*check_interval_s:.1f}s (< {min_improvement_deg:.1f}° improvement).",
                    )

            last_err = err

        return (
            False,
            f"Rotation still misaligned: initial {initial_err:.1f}°, best {best_err:.1f}° after {max_wait_time_s:.1f}s "
            f"(threshold {angle_threshold_deg:.1f}°).",
        )

    def check_reachability(self, target_pos: np.ndarray, current_pos: np.ndarray = None) -> Tuple[bool, str]:
        return safety_check_position_reachability(target_pos, self.workspace_limits, current_pos=current_pos)
    
    def check_all_positions_reachable(
        self,
        positions: Dict[str, np.ndarray],
        *,
        enforce_step_distance: bool = True,
    ) -> Tuple[bool, List[str]]:
        # Get current position once for all checks.
        # For task-level planning checks we can disable per-step distance enforcement
        # and only keep workspace/arm-length checks.
        current_pos = None
        if enforce_step_distance:
            try:
                current_pose = read_command_cp(self.p)
                current_pos = np.array([current_pose.p[0], current_pose.p[1], current_pose.p[2]])
            except Exception as e:
                print(f"Warning: Could not read current position for reachability check: {e}")
                current_pos = None
        return safety_check_all_positions_reachable(
            positions,
            workspace_limits=self.workspace_limits,
            current_pos=current_pos,
        )
    
    def check_takeover(self):
        """
        Check if a takeover signal has been detected for this arm.
        Returns True if AI should stop and give control to surgeon.
        Works exactly like emergency stop - immediate termination.
        """
        should_stop, reason = check_takeover_signal(self.arm_id)
        if should_stop:
            print('=' * 60)
            print(f'[TAKEOVER] *** {reason} ***')
            print(f'[TAKEOVER] Current AI-controlled arm: {self.arm_id}')
            print('[TAKEOVER] *** AI CONTROL TERMINATED - RETURNING CONTROL TO SURGEON ***')
            print('=' * 60)
        return should_stop, reason

    def start_trajectory_recording(self):
        """Save fresh pre-task feedback in the active command coordinate frame."""
        self.trajectory = []
        self.is_recording = False
        self._reset_verification_failed = False
        # A previous reset's abort latch must not cancel a new task's pose read.
        sample = capture_feedback(
            self.p, bool(player_opts.use_calibrated_function), lambda: self.check_takeover()[0]
        )
        self.trajectory.append(dict(sample, label="initial",
                                    position=np.asarray(sample["position"]),
                                    rotation=np.asarray(sample["rotation"])))
        self.is_recording = True
        print("Trajectory recording started")
    
    def stop_trajectory_recording(self):
        """Stop recording trajectory waypoints."""
        self.is_recording = False
        print(f"Trajectory recording stopped. Recorded {len(self.trajectory)} waypoints")
    
    def _record_current_pose(self, jaw_angle=None, label='unknown'):
        """Append raw measured_cp (read_command_cp). Reset later move_cp's this frame."""
        if not self.is_recording:
            return
        try:
            pose = read_command_cp(self.p)
            pos = np.array([pose.p[0], pose.p[1], pose.p[2]])
            rot = pose.M
            rot_matrix = np.array([
                [rot[0,0], rot[0,1], rot[0,2]],
                [rot[1,0], rot[1,1], rot[1,2]],
                [rot[2,0], rot[2,1], rot[2,2]]
            ])
            self.trajectory.append({
                'label': label,
                'position': pos.copy(),
                'rotation': rot_matrix.copy(),
                'jaw': jaw_angle if jaw_angle is not None else 0.5
            })
            print(f"  Recorded waypoint: {label}")
        except Exception as e:
            print(f"Failed to record pose: {e}")
    
    def record_waypoint(self, position, rotation_pose, jaw_angle=0.5, label='unknown'):
        """Manually record a waypoint to trajectory with a label."""
        if not self.is_recording:
            return
        self.trajectory.append({
            'label': label,
            'position': np.array(position).copy(),
            'rotation': np.array(rotation_pose).copy(),
            'jaw': jaw_angle
        })
        print(f"  Recorded waypoint: {label}")
    
    def _reset_motion_cancelled(self) -> bool:
        """Stop remaining reset waypoints after e-stop, including after Hold is released."""
        return bool(safety_is_reset_motion_aborted())

    def _verify_reset_return(self, waypoint):
        try:
            verified = verify_return(
                self.p, waypoint, bool(player_opts.use_calibrated_function),
                self._reset_motion_cancelled,
            )
        except Exception:
            self._reset_verification_failed = True
            raise
        self._reset_verification_failed = not verified
        return verified

    def replay_trajectory_backward(self, acc=1.0, duration_per_step=1.5, open_jaw_first=True, skip_grasp=True):
        """Default task reset opens the jaw and returns via pre_grasp to initial.

        Explicit skip_grasp=False retains the legacy full-replay option.
        """
        if self._reset_motion_cancelled():
            print("Reset aborted by emergency stop")
            return False
        if len(self.trajectory) < 1:
            print("No trajectory recorded")
            return False
        pre_grasp_wp = next(
            (wp for wp in reversed(self.trajectory) if wp.get("label") == "pre_grasp"),
            None,
        )
        if skip_grasp and pre_grasp_wp is None:
            self._reset_verification_failed = True
            print("Reset refused: no recorded pre-grasp pose")
            return False
        initial_wp = next(
            (wp for wp in self.trajectory if wp.get("label") == "initial"), None
        )
        if skip_grasp and initial_wp is None:
            self._reset_verification_failed = True
            print("Reset refused: no recorded initial pose")
            return False
        if self.trajectory[0].get("calibrated", bool(player_opts.use_calibrated_function)) != bool(player_opts.use_calibrated_function):
            self._reset_verification_failed = True
            print("Reset refused: coordinate mode changed since recording")
            return False
        
        # Print recorded waypoints with labels
        print(f"Recorded trajectory has {len(self.trajectory)} waypoints:")
        for i, wp in enumerate(self.trajectory):
            label = wp.get('label', 'unknown')
            print(f"  [{i}] {label}: pos={wp['position']}")
        
        # Open jaw first if requested (release any grasped object)
        if open_jaw_first:
            try:
                if self._reset_motion_cancelled():
                    print("Reset aborted by emergency stop")
                    return False
                cur_pose = read_command_cp(self.p)
                move_cp_limited(
                    self.p,
                    cur_pose,
                    acc=acc,
                    duration=1.0,
                    jaw=0.65,
                    cancel_check=self._reset_motion_cancelled,
                )
                print("Opened jaw for trajectory replay")
            except Exception as e:
                if self._reset_motion_cancelled():
                    print("Reset aborted by emergency stop")
                    return False
                self._reset_verification_failed = True
                print(f"Reset failed to open jaw: {e}")
                return False
        
        if skip_grasp:
            key_waypoints = [
                ("pre_grasp", pre_grasp_wp, float(duration_per_step)),
                ("initial", initial_wp, max(4.0, float(duration_per_step) * 2.5)),
            ]

            print(
                "Reset path: Current -> "
                + " -> ".join(name for name, _wp, _dur in key_waypoints)
            )

            for name, waypoint, step_duration in key_waypoints:
                try:
                    pos = waypoint["position"]
                    rot = waypoint["rotation"]
                    PSM_rotate = PyCSR.Rotation(
                        rot[0, 0], rot[0, 1], rot[0, 2],
                        rot[1, 0], rot[1, 1], rot[1, 2],
                        rot[2, 0], rot[2, 1], rot[2, 2],
                    )
                    PSM_pose = PyCSR.Vector(pos[0], pos[1], pos[2])
                    move_goal = PyCSR.Frame(PSM_rotate, PSM_pose)
                    print(f"  Moving to '{name}': pos={pos} duration={step_duration:.2f}s")
                    if self._reset_motion_cancelled():
                        print("Reset aborted by emergency stop")
                        return False
                    move_cp_limited(
                        self.p,
                        move_goal,
                        acc=acc,
                        duration=step_duration,
                        jaw=0.65,
                        cancel_check=self._reset_motion_cancelled,
                    )
                except Exception as e:
                    if self._reset_motion_cancelled():
                        print("Reset aborted by emergency stop")
                        return False
                    print(f"Error moving to '{name}': {e}")
                    # Never skip a failed retract and shortcut through its path.
                    self._reset_verification_failed = True
                    return False

            # Initial is the final target, including any verification retry.
            try:
                verified = self._verify_reset_return(initial_wp)
                target = np.asarray(initial_wp["position"], dtype=float).reshape(3)
                target_rot = np.asarray(initial_wp["rotation"], dtype=float).reshape(3, 3)
                if not verified:
                    print(
                        "Reset did not reach the recorded initial pose "
                        "within 1 mm / 1 degree; retrying once."
                    )
                    move_cp_limited(
                        self.p,
                        PyCSR.Frame(
                            PyCSR.Rotation(
                                target_rot[0, 0], target_rot[0, 1], target_rot[0, 2],
                                target_rot[1, 0], target_rot[1, 1], target_rot[1, 2],
                                target_rot[2, 0], target_rot[2, 1], target_rot[2, 2],
                            ),
                            PyCSR.Vector(target[0], target[1], target[2]),
                        ),
                        acc=acc,
                        duration=max(4.0, float(duration_per_step) * 2.5),
                        jaw=0.65,
                        cancel_check=self._reset_motion_cancelled,
                    )
                    if not self._verify_reset_return(initial_wp):
                        print("Reset failed final verification after retry")
                        return False
            except Exception as e:
                if self._reset_motion_cancelled():
                    print("Reset aborted by emergency stop")
                    return False
                print(f"Reset failed: could not verify reset-to-initial: {e}")
                return False
        else:
            # Full replay in reverse order (old behavior)
            reversed_trajectory = list(reversed(self.trajectory))
            for i, waypoint in enumerate(reversed_trajectory):
                
                pos = waypoint['position']
                rot = waypoint['rotation']
                label = waypoint.get('label', 'unknown')
                PSM_rotate = PyCSR.Rotation(
                    rot[0,0], rot[0,1], rot[0,2],
                    rot[1,0], rot[1,1], rot[1,2],
                    rot[2,0], rot[2,1], rot[2,2]
                )
                PSM_pose = PyCSR.Vector(pos[0], pos[1], pos[2])
                move_goal = PyCSR.Frame(PSM_rotate, PSM_pose)
                print(f"  Waypoint {i+1}/{len(reversed_trajectory)} ({label}): pos={pos}")
                if self._reset_motion_cancelled():
                    print("Reset aborted by emergency stop")
                    return False
                move_cp_limited(
                    self.p,
                    move_goal,
                    acc=acc,
                    duration=duration_per_step,
                    jaw=0.65,
                    cancel_check=self._reset_motion_cancelled,
                )
                
            if not self._verify_reset_return(self.trajectory[0]):
                return False
        print("Trajectory replay complete")
        return True

    def reset_to_initial_pose(self, acc=1.0, duration=2.0):
        """Fallback reset: move_cp the first recorded raw-CP waypoint if replay has no labels."""
        if getattr(self, "_reset_verification_failed", False):
            print("Reset fallback refused after failed feedback verification")
            return False
        if self._reset_motion_cancelled():
            print("Reset aborted by emergency stop")
            return False
        if len(self.trajectory) == 0:
            print("No trajectory recorded")
            return False
        
        # Get the first waypoint (initial pose)
        initial_waypoint = self.trajectory[0]
        if initial_waypoint.get("calibrated", bool(player_opts.use_calibrated_function)) != bool(player_opts.use_calibrated_function):
            print("Reset refused: coordinate mode changed since recording")
            return False
        pos = initial_waypoint['position']
        rot = initial_waypoint['rotation']
        print(f"Resetting to initial pose: {pos}")
        
        # Open jaw first
        try:
            cur_pose = read_command_cp(self.p)
            move_cp_limited(
                self.p,
                cur_pose,
                acc=acc,
                duration=1.0,
                jaw=0.65,
                cancel_check=self._reset_motion_cancelled,
            )
        except Exception as e:
            if self._reset_motion_cancelled():
                print("Reset aborted by emergency stop")
                return False
            print(f"Warning: Failed to open jaw: {e}")
        
        # Move to initial pose
        try:
            if self._reset_motion_cancelled():
                print("Reset aborted by emergency stop")
                return False
            PSM_rotate = PyCSR.Rotation(
                rot[0,0], rot[0,1], rot[0,2],
                rot[1,0], rot[1,1], rot[1,2],
                rot[2,0], rot[2,1], rot[2,2]
            )
            PSM_pose = PyCSR.Vector(pos[0], pos[1], pos[2])
            move_goal = PyCSR.Frame(PSM_rotate, PSM_pose)
            move_cp_limited(
                self.p,
                move_goal,
                acc=acc,
                duration=duration,
                jaw=0.65,
                cancel_check=self._reset_motion_cancelled,
            )
            if not self._verify_reset_return(initial_waypoint):
                print("Reset to initial pose failed verification")
                return False
            print("Reset to initial pose complete")
            return True
        except Exception as e:
            if self._reset_motion_cancelled():
                print("Reset aborted by emergency stop")
                return False
            print(f"Failed to reset to initial pose: {e}")
            return False
    
    def clear_trajectory(self):
        """Clear the recorded trajectory."""
        self.trajectory = []
        self.is_recording = False
        print("Trajectory cleared")
    def _ensure_cotracker(self):
        """Lazily instantiate CoTracker and return the predictor with its device."""
        if torch is None:
            raise RuntimeError("PyTorch is required for CoTracker but is not installed.")
        if CoTrackerPredictor is None:
            raise RuntimeError(
                "CoTrackerPredictor could not be imported. "
                "Check the CoTracker Python dependencies."
            )
        if self._cotracker_predictor is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            checkpoint = getattr(player_opts, "cotracker_checkpoint", None)
            checkpoint = checkpoint or model_assets_dir() / "tracking" / "scaled_offline.pth"
            predictor = CoTrackerPredictor(checkpoint=str(checkpoint))
            predictor = predictor.to(device)
            predictor.eval()
            self._cotracker_predictor = predictor
            self._cotracker_device = device
        return self._cotracker_predictor, self._cotracker_device
    def _prepare_rgb_sequence(self, rgb_sequence):
        """Normalize RGB frames input to a list of contiguous numpy arrays."""
        if rgb_sequence is None:
            return []
        if isinstance(rgb_sequence, np.ndarray):
            if rgb_sequence.ndim == 3:
                frames = [rgb_sequence]
            elif rgb_sequence.ndim == 4:
                frames = [frame for frame in rgb_sequence]
            else:
                raise ValueError("RGB array must have shape (H, W, 3) or (T, H, W, 3).")
        else:
            frames = list(rgb_sequence)
        normalized_frames = []
        for frame in frames:
            array_frame = np.asarray(frame)
            if array_frame.ndim != 3 or array_frame.shape[2] != 3:
                raise ValueError("Each RGB frame must have shape (H, W, 3).")
            normalized_frames.append(np.ascontiguousarray(array_frame))
        return normalized_frames
    def _track_point_with_cotracker(self, frames, initial_point):
        """Track the provided point through the RGB sequence using CoTracker."""
        if not frames:
            return list(initial_point)
        if len(frames) < 2:
            # Nothing to track; single frame scenario.
            return list(initial_point)
        try:
            predictor, device = self._ensure_cotracker()
        except RuntimeError as exc:
            print(f"CoTracker unavailable ({exc}); falling back to initial point.")
            return list(initial_point)
        try:
            stacked_frames = np.stack(frames)
        except ValueError as exc:
            print(f"CoTracker skipped due to inconsistent RGB frame shapes: {exc}")
            return list(initial_point)
        video_tensor = torch.from_numpy(stacked_frames).float()
        video_tensor = video_tensor.permute(0, 3, 1, 2).unsqueeze(0).to(device)
        query = torch.tensor(
            [[[0.0, float(initial_point[0]), float(initial_point[1])]]],
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            tracks, visibilities = predictor(video_tensor, queries=query)
        track_np = tracks[0, :, 0].detach().cpu().numpy()
        visibility_np = visibilities[0, :, 0].detach().cpu().numpy()
        for idx in range(track_np.shape[0] - 1, -1, -1):
            if visibility_np[idx]:
                return [float(track_np[idx][0]), float(track_np[idx][1])]
        return list(initial_point)
    def _display_tracked_point(self, frames, point, window_name="CoTracker Tracking"):
        """Render a window showing the tracked point over the last RGB frame."""
        if not frames:
            return
        frame = frames[-1]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame_bgr = cv2.cvtColor(frame.copy(), cv2.COLOR_RGB2BGR)
        if not self._tracking_window_initialized:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            self._tracking_window_initialized = True
        h, w = frame_bgr.shape[:2]
        px_f, py_f = float(point[0]), float(point[1])
        px, py = int(round(px_f)), int(round(py_f))
        in_bounds = 0 <= px < w and 0 <= py < h
        draw_x = int(np.clip(px, 0, w - 1))
        draw_y = int(np.clip(py, 0, h - 1))
        color = (0, 255, 0) if in_bounds else (0, 165, 255)
        cv2.circle(frame_bgr, (draw_x, draw_y), 6, color, 2)
        cv2.circle(frame_bgr, (draw_x, draw_y), 2, color, -1)
        cv2.putText(
            frame_bgr,
            f"({px_f:.1f}, {py_f:.1f})",
            (draw_x + 10, draw_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(window_name, frame_bgr)
        cv2.waitKey(1)
        # self.basePSM_T_cam = player_opts.basePSM_T_cam
        # self.cam_T_basePSM = player_opts.cam_T_basePSM

    def step_manipulate_lift(self, rotation_pose, psm_pos, step_num = 10):
        """
        Interpolate linearly from the current pose to psm_pos WITHOUT mutating the
        original PyCSR.Vector in-place. Each step is computed from the fixed start
        position, so the path is correct in both 2D and 3D.
        """
        cur_pose = read_command_cp(self.p)
        cur_p = cur_pose.p
        start_pos = np.array([cur_p[0], cur_p[1], cur_p[2]], dtype=float)

        dx = psm_pos[0] - start_pos[0]
        dy = psm_pos[1] - start_pos[1]
        dz = psm_pos[2] - start_pos[2]

        for i in range(step_num):
            # Check for takeover signal
            should_stop, reason = self.check_takeover()
            if should_stop:
                print('[TAKEOVER] Stopping lift movement')
                self.p.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evHold)
                log_emergency_hold(source="Manipulator.takeover", sent=True, proxy=self.p)
                if reason == "TAKEOVER: Surgeon is controlling arm4 - AI terminated":
                    self.p.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evTeleopInstrument)
                return False

            alpha = float(i + 1) / float(step_num)
            new_pos = [
                start_pos[0] + alpha * dx,
                start_pos[1] + alpha * dy,
                start_pos[2] + alpha * dz,
            ]

            move_goal = calculate_goal(rotation_pose, new_pos)
            move_command_cp(
                self.p,
                move_goal,
                acc=1,
                duration=1,
                jaw=-1,
            )
            time.sleep(1)
        return True
    def step_manipulate_grasp(self, rotation_pose, psm_pos, step_num = 5):
        mark_final_grasp_started(
            getattr(getattr(self, "player", None), "task", None),
            source="Manipulator.step_manipulate_grasp",
        )
        cur_pose = read_command_cp(self.p)
        cur_pos = np.array([cur_pose.p[0], cur_pose.p[1], cur_pose.p[2]], dtype=float)
        target_pos = np.asarray(psm_pos, dtype=float)

        # Record start waypoint for trajectory
        self.record_waypoint(cur_pos.tolist(), rotation_pose, jaw_angle=0.5, label='grasp_start')
        dx = float(target_pos[0] - cur_pos[0])
        dy = float(target_pos[1] - cur_pos[1])
        dz = float(target_pos[2] - cur_pos[2])
        print(
            f"[GRASP] Approach distance: {float(np.linalg.norm(target_pos - cur_pos)) * 1000:.1f} mm"
        )
        # jaw=1 is fully open; match pre-grasp jaw (0.65 in this module).
        print("Manipulation grasp approach")
        for i in range(step_num):
            # Check for takeover signal
            should_stop, reason = self.check_takeover()
            if should_stop:
                print('[TAKEOVER] Stopping lift movement')
                self.p.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evHold)
                log_emergency_hold(source="Manipulator.takeover", sent=True, proxy=self.p)
                if reason == "TAKEOVER: Surgeon is controlling arm4 - AI terminated":
                    self.p.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evTeleopInstrument)
                return False
            
            cur_pos[0] = cur_pos[0] + dx / step_num
            cur_pos[1] = cur_pos[1] + dy / step_num
            cur_pos[2] = cur_pos[2] + dz / step_num
            time.sleep(0.5)
            move_goal = calculate_goal(rotation_pose, cur_pos)
            move_command_cp(
                self.p,
                move_goal,
                acc=4,
                duration=4,
                jaw=0.5,
            )
        
        # Record grasp position waypoint
        self.record_waypoint([cur_pos[0], cur_pos[1], cur_pos[2]], rotation_pose, jaw_angle=0.5, label='grasp_end')
        time.sleep(4)
        if self.check_takeover()[0]: return False
        
        mark_final_confirmation_requested(
            None,
            "close jaw",
            source="robot.manipulator_core.step_manipulate_grasp",
        )
        print("waiting for confirmation")
        should_close_jaw = self._confirm(
            task_name="close jaw",
            tts_prompt=f"{viz.status_indicator('info', 'At grasp position. Confirm to close jaw, or cancel.')}",
            audio_prompt_path=os.path.join(
                _vppv_dir, "interactable_voice", "IHaveReachedTheTargetPosition2.mp3"
            ),
            audio_confirmation_path=os.path.join(
                _vppv_dir, "interactable_voice", "Confirmed-ExecutingFinalStep.mp3"
            ),
        )
        mark_final_confirmation_resolved(
            None,
            "close jaw",
            "confirmed" if should_close_jaw else "cancelled",
            source="robot.manipulator_core.step_manipulate_grasp",
        )
        if not should_close_jaw:
            return False

        cur_pose = read_command_cp(self.p)
        move_command_cp(self.p, cur_pose, acc=1, duration=1, jaw=-1.0)
        time.sleep(1)
        print("Manipulation close jaw")
        self.record_waypoint([cur_pos[0], cur_pos[1], cur_pos[2]], rotation_pose, jaw_angle=-1.0, label='grasp_closed')
        return True
    def step_manipulate_pre_manip(
        self,
        rotation_pose,
        psm_pos,
        step_num: int = 10,
        rotation_align_step: Optional[int] = None,
        rotation_align_kwargs: Optional[Dict] = None,
        rotation_align_abort: bool = False,
        rotation_align_task_label: str = "task",
    ):
        if self.joint_limit_warning_event.is_set():
            print(
                f"[CSR_WARNING] Pre-manipulation stopped: {self.joint_limit_warning_reason}"
            )
            return False

        cur_pose = read_command_cp(self.p)
        cur_pos = np.array([cur_pose.p[0], cur_pose.p[1], cur_pose.p[2]], dtype=float)
        current_rotation = np.array([
            [cur_pose.M[0, 0], cur_pose.M[0, 1], cur_pose.M[0, 2]],
            [cur_pose.M[1, 0], cur_pose.M[1, 1], cur_pose.M[1, 2]],
            [cur_pose.M[2, 0], cur_pose.M[2, 1], cur_pose.M[2, 2]],
        ], dtype=float)
        target_rotation = np.asarray(rotation_pose, dtype=float).reshape(3, 3)
        target_pos = np.asarray(psm_pos, dtype=float)

        is_vessel = rotation_align_task_label == "vessel"
        if is_vessel:
            start_jaw, move_jaw, end_jaw = 0.55, 0.55, 0.55
        else:
            start_jaw, move_jaw, end_jaw = 0.5, 0.5, 0.5

        # Record start waypoint for trajectory (initial pose before pre-manipulation)
        self.record_waypoint(
            [cur_pos[0], cur_pos[1], cur_pos[2]],
            current_rotation,
            jaw_angle=start_jaw,
            label='pre_grasp_start',
        )
        displacement = target_pos - cur_pos
        distance_m = float(np.linalg.norm(displacement))
        max_segment_m = 0.01
        if distance_m > 0.0:
            direction = displacement / distance_m
            full_segment_count = int(distance_m / max_segment_m)
            approach_positions = [
                cur_pos + direction * max_segment_m * segment_index
                for segment_index in range(1, full_segment_count + 1)
            ]
            # Preserve the final remainder, even when it is shorter than 1 cm.
            if not approach_positions or not np.allclose(approach_positions[-1], target_pos):
                approach_positions.append(target_pos.copy())
        else:
            approach_positions = [target_pos.copy()]

        relative_rotation = (
            R.from_matrix(current_rotation).inv()
            * R.from_matrix(target_rotation)
        )
        rotation_vector = relative_rotation.as_rotvec()
        rotation_angle_deg = float(np.degrees(np.linalg.norm(rotation_vector)))
        max_rotation_step_deg = 30.0
        rotation_segment_count = max(
            1, int(np.ceil(rotation_angle_deg / max_rotation_step_deg))
        )
        waypoint_count = max(len(approach_positions), rotation_segment_count)
        approach_positions = [
            cur_pos + displacement * (waypoint_index / float(waypoint_count))
            for waypoint_index in range(1, waypoint_count + 1)
        ]
        approach_rotations = [
            (
                R.from_matrix(current_rotation)
                * R.from_rotvec(
                    rotation_vector * (waypoint_index / float(waypoint_count))
                )
            ).as_matrix()
            for waypoint_index in range(1, waypoint_count + 1)
        ]

        intermediate_count = min(3, max(0, len(approach_positions) - 1))
        intermediate_indices = set(
            np.linspace(0, len(approach_positions) - 2, intermediate_count, dtype=int)
        ) if intermediate_count else set()
        alignment_index = None
        if rotation_align_step is not None:
            alignment_fraction = min(1.0, max(0.0, rotation_align_step / max(step_num, 1)))
            alignment_index = min(
                len(approach_positions) - 1,
                int(round(alignment_fraction * (len(approach_positions) - 1))),
            )

        print(
            f"[PRE_GRASP] Approach distance: {distance_m * 1000:.1f} mm, "
            f"{len(approach_positions)} segment(s), maximum 10.0 mm; "
            f"rotation change {rotation_angle_deg:.1f}° in steps ≤ {max_rotation_step_deg:.1f}°."
        )
        recorded_intermediate_count = 0
        for i, waypoint_pos in enumerate(approach_positions):
            waypoint_rotation = approach_rotations[i]
            if self.joint_limit_warning_event.is_set():
                print(
                    f"[CSR_WARNING] Pre-manipulation stopped: {self.joint_limit_warning_reason}"
                )
                return False
            # Check for takeover signal
            should_stop, reason = self.check_takeover()
            if should_stop:
                print('[TAKEOVER] Stopping lift movement')
                self.p.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evHold)
                log_emergency_hold(source="Manipulator.takeover", sent=True, proxy=self.p)
                if reason == "TAKEOVER: Surgeon is controlling arm4 - AI terminated":
                    self.p.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evTeleopInstrument)
                return False
            
            try:
                # the goal is within 10mm when the RL stops. 
                move_goal = calculate_goal(waypoint_rotation, waypoint_pos)
                move_command_cp(
                    self.p,
                    move_goal,
                    acc=1,
                    duration=1.5,
                    jaw=move_jaw,
                )
            except Exception:
                if self.joint_limit_warning_event.is_set():
                    print(
                        f"[CSR_WARNING] Pre-manipulation stopped: {self.joint_limit_warning_reason}"
                    )
                    return False
                raise
            # Do not send the next Cartesian target before this 1-second move completes.
            time.sleep(1.5)
            if self.joint_limit_warning_event.is_set():
                print(
                    f"[CSR_WARNING] Pre-manipulation stopped: {self.joint_limit_warning_reason}"
                )
                return False

            if alignment_index is not None and i == alignment_index:
                if not self._try_midpath_rotation_align(
                    waypoint_rotation,
                    is_vessel=is_vessel,
                    rotation_align_kwargs=rotation_align_kwargs,
                    rotation_align_abort=rotation_align_abort,
                    rotation_align_task_label=rotation_align_task_label,
                ):
                    return False
            if i in intermediate_indices:
                recorded_intermediate_count += 1
                self._record_current_pose(
                    jaw_angle=move_jaw,
                    label=f"pre_grasp_approach_{recorded_intermediate_count}",
                )
        # Confirm the robot actually reached the planned pre-grasp point before
        # the caller proceeds to the final grasp motion.
        try:
            reached_pose = read_command_cp(self.p)
            reached_pos = np.array(
                [reached_pose.p[0], reached_pose.p[1], reached_pose.p[2]], dtype=float
            )
            pre_grasp_error_m = float(np.linalg.norm(reached_pos - target_pos))
        except Exception as exc:
            print(f"[PRE_GRASP] Could not verify the pre-grasp position: {exc}")
            return False

        if pre_grasp_error_m > 0.002:
            print(
                f"[PRE_GRASP] Target not reached: {pre_grasp_error_m * 1000:.1f} mm "
                "from the planned pre-grasp position (2.0 mm tolerance)."
            )
            self.p.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evHold)
            return False

        reached_rotation = np.array(
            [[reached_pose.M[row, column] for column in range(3)] for row in range(3)]
        )
        
        # Record pre-grasp end waypoint - THIS IS THE KEY WAYPOINT FOR RESET
        self.record_waypoint(reached_pos, reached_rotation, jaw_angle=end_jaw, label='pre_grasp')
        return True
    def step_manipulate_place_lift(self, rotation_pose, psm_pos, step_num = 10):
        cur_pose = read_command_cp(self.p)
        cur_pos = cur_pose.p
        dx = psm_pos[0] - cur_pos[0]
        dy = psm_pos[1] - cur_pos[1]
        dz = psm_pos[2] - cur_pos[2]
        for i in range(step_num):
            # Check for takeover signal
            should_stop, reason = self.check_takeover()
            if should_stop:
                print('[TAKEOVER] Stopping lift movement')
                self.p.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evHold)
                log_emergency_hold(source="Manipulator.takeover", sent=True, proxy=self.p)
                if reason == "TAKEOVER: Surgeon is controlling arm4 - AI terminated":
                    self.p.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evTeleopInstrument)
                return False
            
            cur_pos[0] = cur_pos[0] + dx / step_num
            cur_pos[1] = cur_pos[1] + dy / step_num
            cur_pos[2] = cur_pos[2] + dz / step_num
            move_goal = calculate_goal(rotation_pose, cur_pos)
            move_command_cp(
                self.p,
                move_goal,
                acc=1,
                duration=1,
                jaw=1,
            )
            time.sleep(1)
        return True

    def tissue_grasp_corrected(
        self,
        surface_points,
        depth_img,
        seg_img,
        step_num,
        tool_offset,
        basePSM_T_cam,
        grasp_point=None,
        tangent_point=None,
        sample_radius_px=None,
        pre_offset_distance=0.010,
        grasp_penetration=0.00,
        lift_height=None,
        visualize=False,
        player=None,
    ):
        """Page 7 tissue: policy to pregrasp then grasp/lift (tasks/tissue.py)."""
        from tasks.tissue import run_tissue_grasp_corrected

        return run_tissue_grasp_corrected(
            self,
            surface_points,
            depth_img,
            seg_img,
            step_num,
            tool_offset,
            basePSM_T_cam,
            grasp_point=grasp_point,
            tangent_point=tangent_point,
            sample_radius_px=sample_radius_px,
            pre_offset_distance=pre_offset_distance,
            grasp_penetration=grasp_penetration,
            lift_height=lift_height,
            visualize=visualize,
            player=player,
        )

    # def grasp_tissue(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam):
    #     from tasks.tissue import run_grasp_tissue

    #     return run_grasp_tissue(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam)
    
    def grasp_gauze(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam):
        from tasks.gauze import run_grasp_gauze

        return run_grasp_gauze(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam)
    
    def needle_pick(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam, rotation):
        from tasks.needle import run_needle_pick

        return run_needle_pick(
            self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam, rotation
        )
    def visualize_gripper_geometry(self, cam_goal, cam_assist, vessel_direction_cam, 
                                    camera_to_goal_cam, gripper_approach_cam, 
                                    gripper_x_cam, gripper_y_cam, gripper_z_cam,
                                    cam_pre, cam_grasp, pre_offset_distance):
        """
        简化版可视化：血管、视线、法向量和抓取方式
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        import numpy as np
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # 1. 相机原点
        ax.scatter([0], [0], [0], color='black', s=150, label='Camera', marker='o', edgecolors='white', linewidths=2)
        
        # 2. 血管（assist到goal，加粗显示）
        ax.plot([cam_assist[0], cam_goal[0]], 
                [cam_assist[1], cam_goal[1]], 
                [cam_assist[2], cam_goal[2]], 
                color='darkred', linewidth=6, label='Vessel', zorder=10)
        ax.scatter([cam_assist[0]], [cam_assist[1]], [cam_assist[2]], 
                color='orange', s=100, marker='o', edgecolors='darkred', linewidths=2)
        ax.scatter([cam_goal[0]], [cam_goal[1]], [cam_goal[2]], 
                color='red', s=120, marker='o', edgecolors='darkred', linewidths=2)
        
        # 3. 相机视线向量（虚线）
        ax.plot([0, cam_goal[0]], 
                [0, cam_goal[1]], 
                [0, cam_goal[2]], 
                color='cyan', linewidth=3, linestyle='--', label='Camera View', alpha=0.7)
        
        # 4. 平面法向量（接近方向）
        scale = 0.03
        ax.quiver(cam_goal[0], cam_goal[1], cam_goal[2],
                gripper_approach_cam[0] * scale, 
                gripper_approach_cam[1] * scale, 
                gripper_approach_cam[2] * scale,
                color='magenta', arrow_length_ratio=0.3, linewidth=4, 
                label='Approach Direction', zorder=15)
        
        # 5. 绘制夹爪的抓取动作
        # 坐标系：
        # X轴 = jaw开合方向（垂直于血管和approach）
        # Y轴 = 沿血管方向
        # Z轴 = jaw延伸方向（approach方向，tip指向）
        
        jaw_opening_width = 0.010  # jaw之间的距离（开合方向）
        jaw_length = 0.015  # jaw从base到tip的长度（沿approach方向）
        
        # 5.1 预抓取位置的夹爪（张开）
        # 两个jaw沿X轴（开合方向）分开
        pre_jaw1_base = cam_pre - gripper_x_cam * jaw_opening_width / 2
        pre_jaw2_base = cam_pre + gripper_x_cam * jaw_opening_width / 2
        
        # jaw沿Z轴（approach方向）延伸到tip
        pre_jaw1_tip = pre_jaw1_base + gripper_z_cam * jaw_length
        pre_jaw2_tip = pre_jaw2_base + gripper_z_cam * jaw_length
        
        # 绘制预抓取的两个jaw
        ax.plot([pre_jaw1_base[0], pre_jaw1_tip[0]], 
                [pre_jaw1_base[1], pre_jaw1_tip[1]], 
                [pre_jaw1_base[2], pre_jaw1_tip[2]], 
                color='green', linewidth=5, alpha=0.6, label='Pre-grasp (open)')
        ax.plot([pre_jaw2_base[0], pre_jaw2_tip[0]], 
                [pre_jaw2_base[1], pre_jaw2_tip[1]], 
                [pre_jaw2_base[2], pre_jaw2_tip[2]], 
                color='green', linewidth=5, alpha=0.6)
        
        # 连接两个jaw的base
        ax.plot([pre_jaw1_base[0], pre_jaw2_base[0]], 
                [pre_jaw1_base[1], pre_jaw2_base[1]], 
                [pre_jaw1_base[2], pre_jaw2_base[2]], 
                color='green', linewidth=3, alpha=0.5)
        
        # 连接两个jaw的tip（显示tip连线垂直于血管）
        ax.plot([pre_jaw1_tip[0], pre_jaw2_tip[0]], 
                [pre_jaw1_tip[1], pre_jaw2_tip[1]], 
                [pre_jaw1_tip[2], pre_jaw2_tip[2]], 
                color='green', linewidth=3, alpha=0.5, linestyle='--')
        
        # 5.2 最终抓取位置的夹爪（闭合，夹住血管）
        jaw_closed_width = jaw_opening_width * 0.2  # 闭合时的距离
        grasp_jaw1_base = cam_grasp - gripper_x_cam * jaw_closed_width / 2
        grasp_jaw2_base = cam_grasp + gripper_x_cam * jaw_closed_width / 2
        grasp_jaw1_tip = grasp_jaw1_base + gripper_z_cam * jaw_length
        grasp_jaw2_tip = grasp_jaw2_base + gripper_z_cam * jaw_length
        
        # 绘制抓取的两个jaw
        ax.plot([grasp_jaw1_base[0], grasp_jaw1_tip[0]], 
                [grasp_jaw1_base[1], grasp_jaw1_tip[1]], 
                [grasp_jaw1_base[2], grasp_jaw1_tip[2]], 
                color='blue', linewidth=6, label='Grasp (closed)', zorder=20)
        ax.plot([grasp_jaw2_base[0], grasp_jaw2_tip[0]], 
                [grasp_jaw2_base[1], grasp_jaw2_tip[1]], 
                [grasp_jaw2_base[2], grasp_jaw2_tip[2]], 
                color='blue', linewidth=6, zorder=20)
        
        # 连接两个jaw的base
        ax.plot([grasp_jaw1_base[0], grasp_jaw2_base[0]], 
                [grasp_jaw1_base[1], grasp_jaw2_base[1]], 
                [grasp_jaw1_base[2], grasp_jaw2_base[2]], 
                color='blue', linewidth=4, zorder=20)
        
        # 连接两个jaw的tip（夹住血管）
        ax.plot([grasp_jaw1_tip[0], grasp_jaw2_tip[0]], 
                [grasp_jaw1_tip[1], grasp_jaw2_tip[1]], 
                [grasp_jaw1_tip[2], grasp_jaw2_tip[2]], 
                color='blue', linewidth=4, zorder=20)
        
        # 6. 运动轨迹箭头
        movement_vector = cam_grasp - cam_pre
        ax.quiver(cam_pre[0], cam_pre[1], cam_pre[2],
                movement_vector[0], movement_vector[1], movement_vector[2],
                color='orange', arrow_length_ratio=0.15, linewidth=3, 
                linestyle='--', label='Movement Path', alpha=0.8, zorder=5)
        
        # 7. 标注距离
        mid_point = (cam_pre + cam_grasp) / 2
        distance_text = f'{pre_offset_distance*1000:.1f}mm'
        ax.text(mid_point[0], mid_point[1], mid_point[2], distance_text, 
                fontsize=10, color='orange', fontweight='bold')
        
        # 8. 添加说明文字
        ax.text2D(0.02, 0.98, 
                'Jaw tips connect ⊥ to vessel\nTips point in approach direction\nJaws close to grasp vessel', 
                transform=ax.transAxes, fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 9. 设置坐标轴
        ax.set_xlabel('X (m)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Y (m)', fontsize=12, fontweight='bold')
        ax.set_zlabel('Z (m)', fontsize=12, fontweight='bold')
        ax.set_title('Vessel Clipping Visualization\n(Jaw tips ⊥ vessel, pointing in approach direction)', 
                    fontsize=13, fontweight='bold', pad=20)
        
        # 设置视角和范围
        max_range = max(
            np.abs(cam_goal[0]),
            np.abs(cam_goal[1]),
            np.abs(cam_goal[2])
        ) * 1.3
        mid_x = cam_goal[0] * 0.5
        mid_y = cam_goal[1] * 0.5
        mid_z = cam_goal[2] * 0.5
        ax.set_xlim(mid_x - max_range/2, mid_x + max_range/2)
        ax.set_ylim(mid_y - max_range/2, mid_y + max_range/2)
        ax.set_zlim(mid_z - max_range/2, mid_z + max_range/2)
        ax.view_init(elev=25, azim=45)
        ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('gripper_visualization.png', dpi=200, bbox_inches='tight', facecolor='white')
        print("Visualization saved to 'gripper_visualization.png'")
        plt.show()
    

    def calculate_task_waypoints(
        self,
        task_name,
        object_point,
        depth_img,
        basePSM_T_cam,
        assist_point=None,
        place_point=None,
        apply_kinematic_offset=False,
        current_tool_tip_cam=None,
        seg_img=None,
        surface_points=None,
        tangent_point=None,
        sample_radius_px=None,
        rl_policy=None,
        vismodel=None,
    ):
        """
        General method to calculate waypoints for any task WITHOUT executing manipulation.
        Used for visualization before actual manipulation.
        
        Args:
            task_name: Name of the task ('vessel', 'gauze', 'aspiration', etc.)
            object_point: Target point (x, y) pixel coordinates (pick/grasp position)
            depth_img: Depth image
            basePSM_T_cam: Transformation matrix from PSM base to camera
            assist_point: Optional second point for tasks that need direction (e.g., vessel)
            place_point: Optional placement point (x, y) for pick-and-place tasks (e.g., gauze)
            apply_kinematic_offset: If False (default), returns positions at anatomical location
            seg_img: Optional segmentation mask (tissue surface-normal preview)
            surface_points: Optional clicked surface samples for tissue
            tangent_point: Optional in-plane tangent click for tissue
            sample_radius_px: Optional local-patch radius for tissue auto-estimation
        
        Returns:
            (waypoints_pos, waypoints_rot) or
            (waypoints_pos, waypoints_rot, positions_to_check) when named PSM
            poses were produced, or
            (waypoints_pos, waypoints_rot, positions_to_check, rl_waypoints_cam)
            when an open-loop RL pre-grasp path was also rolled out.
        """
        # Reset cached visualization displacement info each call.
        self._last_waypoint_displacements_from_current_cam = None
        self.clear_planned_trajectory()

        # Dispatch to task-specific waypoint calculation
        if task_name == 'vessel':
                result = self.calculate_vessel_waypoints(
                    object_point, assist_point, depth_img, basePSM_T_cam,
                    apply_kinematic_offset=apply_kinematic_offset,
                    rl_policy=rl_policy,
                    vismodel=vismodel,
                    seg_img=seg_img,
                    current_tool_tip_cam=current_tool_tip_cam,
                )
        # Aspiration: use only the first point (blood area); second point is segmentation-only
        elif task_name == 'aspiration':
            result = self.calculate_aspiration_waypoints(
                object_point, depth_img, basePSM_T_cam,
                apply_kinematic_offset=apply_kinematic_offset,

            )

        elif task_name == "tissue_demo":
            result = self.calculate_tissue_waypoints(
                object_point,
                depth_img,
                basePSM_T_cam,
                seg_img=seg_img,
                assist_point=assist_point,
                place_point=place_point,
                apply_kinematic_offset=apply_kinematic_offset,
                surface_points=surface_points,
                tangent_point=tangent_point,
                sample_radius_px=sample_radius_px,
                rl_policy=rl_policy,
                vismodel=vismodel,
                current_tool_tip_cam=current_tool_tip_cam,
            )
        
        # For pick-and-place tasks (gauze), show both pick and place points
        elif task_name in ['gauze', 'gauze_demo'] and place_point is not None:
            result = self.calculate_pick_place_waypoints(
                object_point, place_point, depth_img, basePSM_T_cam,
                apply_kinematic_offset=apply_kinematic_offset,
              
            )
        
        # For other tasks, calculate a simple goal point with default orientation
        # else:
        #     result = self.calculate_simple_goal_waypoint(
        #         object_point, depth_img, basePSM_T_cam,
        #         apply_kinematic_offset=apply_kinematic_offset,
                
        #     )

        # Cache Cartesian displacement from current tool tip for visualization/debug.
        if (
            current_tool_tip_cam is not None
            and isinstance(result, tuple)
            and len(result) in (2, 3, 4)
            and result[0] is not None
        ):
            try:
                cur = np.asarray(current_tool_tip_cam, dtype=float).reshape(-1)[:3]
                waypoints_pos = result[0]
                self._last_waypoint_displacements_from_current_cam = [
                    np.asarray(wp, dtype=float).reshape(-1)[:3] - cur
                    for wp in waypoints_pos
                ]
            except Exception:
                self._last_waypoint_displacements_from_current_cam = None
        return result

    def calculate_aspiration_waypoints(self, object_point, depth_img, basePSM_T_cam,
                                       apply_kinematic_offset=False, aspiration_depth=0.01):
        """
        Calculate pre-grasp and target waypoints for aspiration, using a single clicked point.
        - First waypoint: blood area (surface) at the clicked point in 3D.
        - Second waypoint: move straight down along PSM z by aspiration_depth.
        The second click (used for segmentation) is intentionally ignored here.
        """
        goal_x, goal_y = object_point[0], object_point[1]
        goal_depth = depth_img[goal_y][goal_x]

        # Convert clicked point to camera coordinates (blood area)
        cam_goal = convert_point_to_camera_axis(
            goal_x, goal_y, goal_depth, self.intrinsics_matrix
        )

        # Optionally apply kinematic offset (for execution-like visualization)
        if apply_kinematic_offset:
            arm_offset = get_arm_kinematic_offset(self.player.player_opts, self.arm_id)
            cam_goal = np.array(
                [
                    cam_goal[0] - arm_offset[0],
                    cam_goal[1] - arm_offset[1],
                    cam_goal[2] - arm_offset[2],
                ],
                dtype=float,
            )

        # Map PSM z-down vector into camera frame using basePSM_T_cam rotation
        R_psm_from_cam = basePSM_T_cam[:3, :3]  # PSM = R * cam
        dz_psm = np.array([0.0, 0.0, -aspiration_depth], dtype=float)  # negative = down in PSM z
        dz_cam = R_psm_from_cam.T @ dz_psm  # transform direction into camera frame

        cam_pre = cam_goal.copy()              # blood surface (pre-grasp)
        cam_target = cam_goal + dz_cam         # z-down target

        print("\n" + "=" * 70)
        print("📍 Aspiration waypoints (camera frame, for 2D visualization)")
        print("=" * 70)
        print(f"  CLICKED PIXEL: ({goal_x}, {goal_y}), depth: {goal_depth:.6f} m")
        print(f"  PRE  (blood surface): [{cam_pre[0]:+.6f}, {cam_pre[1]:+.6f}, {cam_pre[2]:+.6f}]")
        print(f"  TARGET (z-down):      [{cam_target[0]:+.6f}, {cam_target[1]:+.6f}, {cam_target[2]:+.6f}]")

        # Identity rotations for 2D viz (orientation not critical there)
        R_identity = np.eye(3)
        waypoints_pos = [cam_pre.copy(), cam_target.copy()]
        waypoints_rot = [R_identity.copy(), R_identity.copy()]

        return waypoints_pos, waypoints_rot
    
    def calculate_pick_place_waypoints(self, pick_point, place_point, depth_img, basePSM_T_cam,
                                       apply_kinematic_offset=False):
        """
        Calculate pick and place waypoints for pick-and-place tasks (gauze).
        
        Returns:
            tuple: (waypoints_pos, waypoints_rot) - two points (pick, place) with camera-aligned orientation
        """
        pick_x, pick_y = pick_point[0], pick_point[1]
        pick_depth = depth_img[pick_y][pick_x]
        
        place_x, place_y = place_point[0], place_point[1]
        place_depth = depth_img[place_y][place_x]
        
        # Convert to camera coordinates
        cam_pick = convert_point_to_camera_axis(
            pick_x, pick_y, pick_depth, self.intrinsics_matrix
        )
        
        cam_place = convert_point_to_camera_axis(
            place_x, place_y, place_depth, self.intrinsics_matrix
        )
        
        # Optionally apply kinematic offset, this offset origins from the calibration step.
        if apply_kinematic_offset:
            arm_offset = get_arm_kinematic_offset(self.player.player_opts, self.arm_id)
            cam_pick = np.array([cam_pick[0] - arm_offset[0], 
                                cam_pick[1] - arm_offset[1], 
                                cam_pick[2] - arm_offset[2]])
            cam_place = np.array([cam_place[0] - arm_offset[0], 
                                 cam_place[1] - arm_offset[1], 
                                 cam_place[2] - arm_offset[2]])
        
        print(f"\n📍 Pick-and-place waypoints calculated:")
        print(f"  PICK:  Pixel ({pick_x}, {pick_y}), Depth: {pick_depth:.6f}m")
        print(f"         3D Position (camera): [{cam_pick[0]:+.6f}, {cam_pick[1]:+.6f}, {cam_pick[2]:+.6f}]")
        print(f"  PLACE: Pixel ({place_x}, {place_y}), Depth: {place_depth:.6f}m")
        print(f"         3D Position (camera): [{cam_place[0]:+.6f}, {cam_place[1]:+.6f}, {cam_place[2]:+.6f}]")
        
        # Create camera-aligned rotation (looking down camera Z-axis)
        R_identity = np.eye(3)
        
        # Return two waypoints: pick and place
        waypoints_pos = [cam_pick.copy(), cam_place.copy()]
        waypoints_rot = [R_identity.copy(), R_identity.copy()]
        
        return waypoints_pos, waypoints_rot
    
    def calculate_simple_goal_waypoint(self, object_point, depth_img, basePSM_T_cam,
                                       apply_kinematic_offset=False):
        """
        Calculate a simple goal waypoint (single point) for tasks without complex trajectories.
        
        Returns:
            tuple: (waypoints_pos, waypoints_rot) - single point with camera-aligned orientation
        """
        goal_x, goal_y = object_point[0], object_point[1]
        goal_depth = depth_img[goal_y][goal_x]
        
        # Convert to camera coordinates
        cam_goal = convert_point_to_camera_axis(
            goal_x, goal_y, goal_depth, self.intrinsics_matrix
        )
        
        # Optionally apply kinematic offset
        if apply_kinematic_offset:
            arm_offset = get_arm_kinematic_offset(self.player.player_opts, self.arm_id)
            cam_goal = np.array([cam_goal[0] - arm_offset[0], 
                                cam_goal[1] - arm_offset[1], 
                                cam_goal[2] - arm_offset[2]])
        
        print(f"\n📍 Simple goal waypoint calculated:")
        print(f"  Pixel: ({goal_x}, {goal_y}), Depth: {goal_depth:.6f}m")
        print(f"  3D Position (camera): [{cam_goal[0]:+.6f}, {cam_goal[1]:+.6f}, {cam_goal[2]:+.6f}]")
        
        # Create camera-aligned rotation (looking down camera Z-axis)
        R_identity = np.eye(3)
        
        # Return single waypoint
        waypoints_pos = [cam_goal.copy()]
        waypoints_rot = [R_identity.copy()]
        
        return waypoints_pos, waypoints_rot

    def calculate_tissue_waypoints(
        self,
        object_point,
        depth_img,
        basePSM_T_cam,
        seg_img=None,
        assist_point=None,
        place_point=None,
        apply_kinematic_offset=False,
        surface_points=None,
        tangent_point=None,
        sample_radius_px=None,
        pre_offset_distance=0.010,
        grasp_penetration=0.00,
        rl_policy=None,
        vismodel=None,
        current_tool_tip_cam=None,
    ):
        """Camera-frame tissue waypoints matching the surface-normal grasp geometry.

        Planning uses kinematic-offset camera points and ``tool_rectify`` (same as
        execution). Overlay points are converted back the vessel way: inverse
        rectify, then add the arm offset so markers sit on the image.
        """
        from tasks.tissue import estimate_surface_points_from_circle_patch

        player = getattr(self, "player", None)
        clicked = getattr(player, "point", None) if player is not None else None
        if tangent_point is None and clicked is not None and len(clicked) >= 2:
            tangent_point = list(clicked[1])
        if tangent_point is None:
            tangent_point = assist_point if assist_point is not None else place_point
        # if (surface_points is None or len(surface_points) < 3) and clicked is not None and len(clicked) >= 3:
        #     surface_points = list(clicked[:4])
        if surface_points is None or len(surface_points) < 3:
            if sample_radius_px is None and player is not None:
                sample_radius_px = getattr(player, "tissue_sample_radius_px", 25)
            sample_radius = 25
            if sample_radius_px is not None:
                try:
                    sample_radius = int(sample_radius_px)
                except (TypeError, ValueError):
                    sample_radius = 25
            ### sample the surface points from the circular area.
            surface_points = estimate_surface_points_from_circle_patch(
                object_point,
                tangent_point,
                depth_img,
                seg_img,
                radius_px=max(5, min(120, sample_radius)),
            )
        if surface_points is None or len(surface_points) < 3:
            print("⚠️  Tissue waypoint calculation failed (need at least 3 surface points).")
            return None, None
        ### get the arm offset, this kinematics offset origins from the calibration step.
        arm_offset = get_arm_kinematic_offset(self.player.player_opts, self.arm_id)
        cam_pts = []
        for px, py in surface_points:
            depth = float(depth_img[py][px])
            point = convert_point_to_camera_axis(px, py, depth, self.intrinsics_matrix)
            cam_pts.append(point - arm_offset)
        cam_pts = np.asarray(cam_pts, dtype=float)

        gx, gy = object_point[0], object_point[1]
        goal_depth = float(depth_img[gy][gx])
        anatomical_goal = convert_point_to_camera_axis(
            gx, gy, goal_depth, self.intrinsics_matrix
        )
        execution_goal = anatomical_goal - arm_offset
        goal_norm = np.linalg.norm(execution_goal) ### this is the distance from the camera to the goal
        if goal_norm < 1e-6:
            print("⚠️  Tissue waypoint calculation failed (grasp point too close to camera origin).")
            return None, None
        ### this gives us the direction from the camera to the goal. but this is not the tissue norm.
        camera_to_goal = execution_goal / goal_norm

        def unit_vector(vector):
            norm = np.linalg.norm(vector)
            return None if norm < 1e-6 else vector / norm

        try:
            ### this is the place we calculate the norm vector of the tissue surface. 
            ### 1. calculate the center of the sampled surgace
            ### 2. center all points around zero.
            ### 3. for points approximately lying on a plane, the direction with the smallest variance is perpendicular to that plane. 
            ### 4. we consider the direction with the least variation of points as the direction of norm. 
            # normal_cam = unit_vector(
            #     np.linalg.svd(
            #         cam_pts - cam_pts.mean(axis=0), full_matrices=False
            #     )[2][-1]
            # )
            u, s, Vt = np.linalg.svd(
                    cam_pts - cam_pts.mean(axis=0), full_matrices=False
                )
            print("Singular values:", s)
            print("Principal directions:\n", Vt)
            print("Normal:", Vt[-1])

            normal_cam = unit_vector(Vt[-1])

        except Exception as exc:
            print(f"⚠️  Tissue waypoint calculation failed (plane fit): {exc}")
            return None, None
        if normal_cam is None:
            print("⚠️  Tissue waypoint calculation failed (degenerate surface normal).")
            return None, None

        ### always let the norm to face to the camera,
        ### for cases of convex surface. 
        if np.dot(normal_cam, camera_to_goal) < 0:
            normal_cam = -normal_cam
        recording_surface_normal_cam = normal_cam.copy()
        ### calculate the tangent line from the clicked points
        tangent = cam_pts[1] - cam_pts[0]
        if np.linalg.norm(tangent) < 1e-6 and cam_pts.shape[0] >= 3:
            tangent = cam_pts[2] - cam_pts[0]
        if np.linalg.norm(tangent) < 1e-6 and cam_pts.shape[0] == 4:
            tangent = cam_pts[3] - cam_pts[0]
        ### for cases of noisy depth, we want to make sure that the tangent is lying on the surgace of the tissue.
        tangent -= np.dot(tangent, normal_cam) * normal_cam
        ### we let the gripper's y axis be the tangent. 
        gripper_y_cam = unit_vector(tangent)
        if gripper_y_cam is None:
            for fallback in np.eye(3)[:2]:
                tangent = fallback - np.dot(fallback, normal_cam) * normal_cam
                gripper_y_cam = unit_vector(tangent)
                if gripper_y_cam is not None:
                    break
        if gripper_y_cam is None:
            print("⚠️  Tissue waypoint calculation failed (degenerate in-plane tangent).")
            return None, None
        ### the x axis would be the third axis, calculated frm the y and z axis. 
        gripper_x_cam = unit_vector(np.cross(gripper_y_cam, normal_cam))
        if gripper_x_cam is None:
            print("⚠️  Tissue waypoint calculation failed (degenerate gripper x-axis).")
            return None, None
        ### make sure that the 3 axis are perpendicular to each other. 
        gripper_y_cam = np.cross(normal_cam, gripper_x_cam)

        ### This part os to tilt the gripper a little bit
        ### so that we are less likely to encounter the limit.
        if tangent_point is not None:
            tangent_px = (
                np.asarray(tangent_point, dtype=float)
                - np.asarray(object_point, dtype=float)
            )
        else:
            tangent_px = (
                np.asarray(surface_points[1], dtype=float)
                - np.asarray(surface_points[0], dtype=float)
            )
        theta = np.radians(-20.0)
        c, s = np.cos(theta), np.sin(theta)
        tilt_direction = (
            gripper_y_cam
            if abs(tangent_px[0]) >= abs(tangent_px[1])
            else gripper_x_cam
        )
        normal_cam = unit_vector(c * normal_cam + s * tilt_direction)
        tangent -= np.dot(tangent, normal_cam) * normal_cam
        gripper_y_cam = unit_vector(tangent)
        gripper_x_cam = unit_vector(np.cross(gripper_y_cam, normal_cam))
        gripper_y_cam = np.cross(normal_cam, gripper_x_cam)
        rotation_cam = np.column_stack([gripper_x_cam, gripper_y_cam, normal_cam])
        ### convert the orientation from camera frame to PSM frame.
        R_cam_in_basePSM = np.asarray(basePSM_T_cam[:3, :3], dtype=float)
        rotation_pose = R_cam_in_basePSM @ rotation_cam
        # Compare against measured orientation in the same frame as the move command.
        current_M = read_command_cp(self.p).M
        ### generate the alternative rotation, which is a equivalent 180 degree orientation difference along the local Z axis.
        alternate_rotation = rotation_pose @ np.diag([-1.0, -1.0, 1.0])
        current_rotation = R.from_matrix([[current_M[i, j] for j in range(3)] for i in range(3)])
        primary_error = (current_rotation.inv() * R.from_matrix(rotation_pose)).magnitude()
        ### this is a special feature for the tissue retraction task. 
        ### we calculate the rotation difference from the current pose to the target, and choose the target rotation with the smallest difference. 
        alternate_error = (current_rotation.inv() * R.from_matrix(alternate_rotation)).magnitude()
        if alternate_error < primary_error:
            rotation_pose = alternate_rotation
            rotation_cam = R_cam_in_basePSM.T @ rotation_pose
            print("[TISSUE_WAYPOINTS] selected the equivalent 180-degree in-plane orientation")

        tool_offset_vec, offset_key, tool_type = resolve_task_tool_offset(
            player_opts,
            task_name="tissue_demo",
            tool_type=read_installed_psa4_tool_type(supervisor),
        )
        print(
            f"[TISSUE_WAYPOINTS] toolType={tool_type} offset_key={offset_key} "
            f"offset={list(tool_offset_vec)}"
        )
        tissue_shaft_angle_limit_deg = float(player_opts.tissue_shaft_angle_limit_deg)
        tool_offset_list = tool_offset_vec.tolist()

        def build_candidate(candidate_rotation, replan_adjust_deg):
            candidate_rotation = np.asarray(candidate_rotation, dtype=float).reshape(3, 3)
            candidate_rotation_obj = R.from_matrix(candidate_rotation)
            print("\n[TISSUE_ROTATION_DIAGNOSTIC]")
            print(
                f"candidate Euler xyz [deg] = "
                f"{candidate_rotation_obj.as_euler('xyz', degrees=True)}"
            )
            print(
                f"candidate Euler zyx [deg] = "
                f"{candidate_rotation_obj.as_euler('zyx', degrees=True)}"
            )
            print(f"candidate rotation PSM:\n{candidate_rotation}")
            print(f"tool X / jaw-opening axis = {candidate_rotation[:, 0]}")
            print(f"tool Y / tangent axis      = {candidate_rotation[:, 1]}")
            print(f"tool Z / shaft axis        = {candidate_rotation[:, 2]}")
            print(f"replan adjustment [deg]    = {float(replan_adjust_deg):+.3f}")
            if not np.allclose(candidate_rotation, rotation_pose):
                relative_rotation = R.from_matrix(rotation_pose.T @ candidate_rotation)
                print(
                    f"relative Euler xyz [deg]   = "
                    f"{relative_rotation.as_euler('xyz', degrees=True)}"
                )
            print(f"det(R)                     = {np.linalg.det(candidate_rotation):.6f}")
            candidate_rotation_cam = R_cam_in_basePSM.T @ candidate_rotation
            approach_axis = candidate_rotation[:, 2].copy()
            psm_center = np.asarray(
                tool_rectify(
                    execution_goal.tolist(),
                    basePSM_T_cam,
                    tool_offset_list,
                    candidate_rotation,
                ),
                dtype=float,
            )
            grasp = psm_center + approach_axis * float(grasp_penetration)
            pre_grasp = grasp - approach_axis * float(pre_offset_distance)
            lift = grasp + np.array([0.0, 0.0, float(player_opts.lift_height)])
            servo_positions = {
                "pre-grasp": pre_grasp,
                "final grasp": grasp,
                "post-grasp (lift)": lift,
            }
            candidate_rl_plan = self._simulate_rl_pregrasp_path(
                pre_grasp,
                basePSM_T_cam,
                depth_img,
                seg_img=seg_img,
                start_tip_cam=current_tool_tip_cam,
                task_name="tissue_demo",
                rl_rotation_pose=candidate_rotation,
            )
            validation = self._validate_shaft_trajectory(
                candidate_rl_plan,
                candidate_rotation,
                servo_positions,
                candidate_rotation,
                tissue_shaft_angle_limit_deg,
            )
            positions = dict(servo_positions)
            positions.update(self._rl_positions_for_reachability(candidate_rl_plan))
            return {
                "rotation_pose": candidate_rotation,
                "rotation_cam": candidate_rotation_cam,
                "approach_axis_psm": approach_axis,
                "psm_goal_pre": pre_grasp,
                "psm_goal": grasp,
                "psm_goal_lift": lift,
                "positions_to_check": positions,
                "rl_plan": candidate_rl_plan,
                "shaft_validation": validation,
                "replan_adjust_deg": float(replan_adjust_deg),
            }

        candidate = build_candidate(rotation_pose, 0.0)
        validation = candidate["shaft_validation"]
        print(
            f"[TISSUE_WAYPOINTS] trajectory max shaft angle="
            f"{validation['max_angle_deg']:.2f} deg "
            f"(limit={tissue_shaft_angle_limit_deg:.2f} deg)"
        )
        if not validation["accepted"]:
            print(
                "[TISSUE_WAYPOINTS] shaft validation failed at "
                f"{', '.join(validation['failed_waypoints'])}; trying -30 deg replan"
            )
            tangent_axis_psm = np.asarray(rotation_pose[:, 1], dtype=float)
            adjustment = R.from_rotvec(
                np.radians(-20.0) * tangent_axis_psm / np.linalg.norm(tangent_axis_psm)
            ).as_matrix()
            candidate = build_candidate(adjustment @ rotation_pose, -20.0)
            validation = candidate["shaft_validation"]
            print(
                f"[TISSUE_WAYPOINTS] replanned trajectory max shaft angle="
                f"{validation['max_angle_deg']:.2f} deg "
                f"(limit={tissue_shaft_angle_limit_deg:.2f} deg)"
            )
            if not validation["accepted"]:
                print(
                    "⚠️  Tissue waypoint shaft validation failed at "
                    f"{', '.join(validation['failed_waypoints'])}; displaying as unreachable."
                )

        rotation_pose = candidate["rotation_pose"]
        rl_rotation_pose = rotation_pose.copy()
        rotation_cam = candidate["rotation_cam"]
        approach_axis_psm = candidate["approach_axis_psm"]
        psm_goal_pre = candidate["psm_goal_pre"]
        psm_goal = candidate["psm_goal"]
        psm_goal_lift = candidate["psm_goal_lift"]
        positions_to_check = candidate["positions_to_check"]
        rl_plan = candidate["rl_plan"]
        tissue_shaft_angle_deg = validation["max_angle_deg"]

        ### this is for the visualization function
        ### The use of the actual executed position is necessary to reduce the visualization gap
        pre_grasp_cam = self._planned_psm_to_viz_cam(
            psm_goal_pre, rotation_pose, tool_offset_list, basePSM_T_cam, arm_offset
        )
        grasp_cam = self._planned_psm_to_viz_cam(
            psm_goal, rotation_pose, tool_offset_list, basePSM_T_cam, arm_offset
        )

        print("\n📍 Tissue waypoints calculated (surface-normal grasp):")
        print(
            f"  PRE:   [{pre_grasp_cam[0]:+.6f}, {pre_grasp_cam[1]:+.6f}, {pre_grasp_cam[2]:+.6f}]"
        )
        print(
            f"  GRASP: [{grasp_cam[0]:+.6f}, {grasp_cam[1]:+.6f}, {grasp_cam[2]:+.6f}]"
        )
        self._store_planned_trajectory(
            "tissue_demo",
            recording_geometry=dict(surface_normal_cam=recording_surface_normal_cam,
                                    surface_points_execution_cam=cam_pts,
                                    tangent_cam=tangent, tilt_deg=-20.0,
                                    tangent_definition="unnormalized surface-sample tangent projected onto the tilted approach plane, before orientation selection/replanning",
                                    anatomical_target_cam=anatomical_goal),
            rotation_pose=np.asarray(rotation_pose, dtype=float).copy(),
            rl_rotation_pose=rl_rotation_pose.copy(),
            rotation_cam=np.asarray(rotation_cam, dtype=float).copy(),
            psm_goal_pre=np.asarray(psm_goal_pre, dtype=float).reshape(3).copy(),
            psm_goal=np.asarray(psm_goal, dtype=float).reshape(3).copy(),
            psm_goal_lift=np.asarray(psm_goal_lift, dtype=float).reshape(3).copy(),
            approach_axis_psm=approach_axis_psm.copy(),
            tissue_shaft_angle_deg=tissue_shaft_angle_deg,
            tissue_shaft_angle_limit_deg=tissue_shaft_angle_limit_deg,
            tissue_shaft_angles=validation["angles"],
            tissue_shaft_failed_waypoints=validation["failed_waypoints"],
            tissue_shaft_replanned=bool(candidate["replan_adjust_deg"]),
            tissue_shaft_replan_adjust_deg=candidate["replan_adjust_deg"],
            cam_goal=np.asarray(execution_goal, dtype=float).reshape(3).copy(),
            tool_offset=np.asarray(tool_offset_vec, dtype=float).reshape(3).copy(),
            pre_offset_distance=float(pre_offset_distance),
            grasp_penetration=float(grasp_penetration),
            positions_to_check=positions_to_check,
            basePSM_T_cam=np.asarray(basePSM_T_cam, dtype=float).copy(),
            **(rl_plan or {}),
        )
        rl_waypoints_cam = self._rl_plan_to_viz_cam(
            rl_plan,
            rl_rotation_pose,
            tool_offset_list,
            basePSM_T_cam,
            arm_offset,
        )
        return (
            [pre_grasp_cam, grasp_cam],
            [rotation_cam.copy(), rotation_cam.copy()],
            positions_to_check,
            rl_waypoints_cam,
        )
    
    def calculate_vessel_waypoints(self, object_point, assist_point, depth_img, basePSM_T_cam,  
                                   pre_offset_distance=0.012, grasp_penetration=0.0,
                                   apply_kinematic_offset=False,
                                   rl_policy=None,
                                   vismodel=None,
                                   seg_img=None,
                                   current_tool_tip_cam=None):
        """
        Calculate waypoints for vessel clipping WITHOUT executing manipulation.
        Used for visualization before actual manipulation.
        
        Args:
            apply_kinematic_offset: If False (default), returns positions at anatomical location
                                   If True, applies kinematic offset for robot execution
        
        Returns:
            tuple: (waypoints_pos, waypoints_rot) - positions and rotations for vessel task
        """
        """

        使用object_point和assist_point两点确定血管方向，通过血管方向和相机视线确定夹抓朝向

        

        改进点：

        1. 在PSM基座坐标系中定义参考方向为 [0, -1, 0]

        2. 将参考方向转换到相机坐标系后再使用

        3. 修正角度规范化逻辑

        """

        

         #========== 1. 获取两个点的深度和相机坐标 ==========

        goal_x, goal_y = object_point[0], object_point[1]

        assist_x, assist_y = assist_point[0], assist_point[1]

        

        goal_depth = depth_img[goal_y][goal_x]

        assist_depth = depth_img[assist_y][assist_x]

        

        print('='*60)

        print('Manipulation goal_depth:', goal_depth)

        print('Assist point depth:', assist_depth)

        

        # 转换到相机坐标系

        cam_goal = convert_point_to_camera_axis(
            goal_x, goal_y, goal_depth, self.intrinsics_matrix
        )

        cam_assist = convert_point_to_camera_axis(
            assist_x, assist_y, assist_depth, self.intrinsics_matrix
        )

        

        # 应用手臂偏移

        arm_offset = get_arm_kinematic_offset(self.player.player_opts, self.arm_id)

        cam_goal = np.array([cam_goal[0] - arm_offset[0], 

                            cam_goal[1] - arm_offset[1], 

                            cam_goal[2] - arm_offset[2]])

        cam_assist = np.array([cam_assist[0] - arm_offset[0], 

                            cam_assist[1] - arm_offset[1], 

                            cam_assist[2] - arm_offset[2]])

        

        # ========== 2. 计算两个方向向量 ==========

        vessel_direction_cam = cam_goal - cam_assist

        vessel_direction_cam = vessel_direction_cam / np.linalg.norm(vessel_direction_cam)

        

        camera_to_goal_cam = cam_goal.copy()

        camera_to_goal_cam = camera_to_goal_cam / np.linalg.norm(camera_to_goal_cam)

        cam_z_cam = np.array([0.0, 0.0, 1.0])
        vessel_vs_camz_dot = np.dot(vessel_direction_cam, cam_z_cam)
        vessel_camz_angle_deg = np.degrees(
            np.arccos(np.clip(abs(vessel_vs_camz_dot), -1.0, 1.0))
        )    
        print(f"  [vessel] vessel vs cam_z angle: {vessel_camz_angle_deg:.1f} deg")
        if vessel_camz_angle_deg < 30:
            raise RuntimeError("The vessel direction is too vertical to the camera Z-axis, please adjust the object/assist points.")

        # 诊断：depth 差异与 vessel 方向，用于检查 contact depth 是否影响 Z/approach 计算
        depth_diff = goal_depth - assist_depth
        vessel_dot_camera_to_goal = np.dot(vessel_direction_cam, camera_to_goal_cam)
        print(f'  [诊断] goal_depth-assist_depth={depth_diff:.6f}, vessel·camera_to_goal={vessel_dot_camera_to_goal:.6f} (正=血管朝远处)')

        

        # ========== 3. 计算平面法向量（接近方向） ==========

        gripper_approach_cam = np.cross(vessel_direction_cam, camera_to_goal_cam)

        

        if np.linalg.norm(gripper_approach_cam) < 0.1:

            print("Warning: vessel direction and camera view are nearly parallel, using fallback")

            cam_z = np.array([0, 0, 1])

            gripper_approach_cam = np.cross(vessel_direction_cam, cam_z)

        

        gripper_approach_cam = gripper_approach_cam / np.linalg.norm(gripper_approach_cam)

        

        # ========== 4. 构建夹抓坐标系 ==========

        gripper_z_cam = gripper_approach_cam

        gripper_y_cam = vessel_direction_cam

        gripper_x_cam = np.cross(gripper_y_cam, gripper_z_cam)

        gripper_x_cam = gripper_x_cam / np.linalg.norm(gripper_x_cam)

        

        R_gripper_in_cam = np.column_stack([gripper_x_cam, gripper_y_cam, gripper_z_cam])

        

        # ========== 5. 规范化Z轴旋转角度 ==========


        R_cam_in_basePSM = basePSM_T_cam[:3, :3]

        R_basePSM_in_cam = R_cam_in_basePSM.T

        

        # 在PSM基座坐标系中定义参考方向

        reference_direction_psm = np.array([0, -1, 0])  # PSM系中的Y轴负方向

        

        # 转换到相机坐标系

        reference_direction_cam = R_basePSM_in_cam @ reference_direction_psm

        

        print(f'\n参考方向 (PSM系): {reference_direction_psm}')

        print(f'参考方向 (相机系): {reference_direction_cam}')

        print(f'gripper_z (相机系): {gripper_z_cam}')

        

        # 将参考方向投影到垂直于gripper_z的平面

        proj_ref = reference_direction_cam - np.dot(reference_direction_cam, gripper_z_cam) * gripper_z_cam

        proj_ref_norm = np.linalg.norm(proj_ref)

        ref_dot_gripper_z = np.dot(reference_direction_cam, gripper_z_cam)

        print(f'  [诊断] proj_ref_norm={proj_ref_norm:.6f}, ref·gripper_z={ref_dot_gripper_z:.6f} (接近±1表示参考与Z几乎平行)')
        if proj_ref_norm < 0.05:
            print('='*60)
            print('⚠️ 处于退化区 (proj_ref_norm<0.05)，Z 轴旋转角不稳定，请重新选择 prompt（object/assist 两点）')
            print('='*60)
            self.clear_planned_trajectory()
            return False

        

        needs_flip = False

        

        if proj_ref_norm > 0.01:

            proj_ref = proj_ref / proj_ref_norm

            

            # 将gripper X轴投影到同一平面（垂直于 gripper_z）

            proj_x = gripper_x_cam - np.dot(gripper_x_cam, gripper_z_cam) * gripper_z_cam

            proj_x = proj_x / np.linalg.norm(proj_x)

            

            # 旋转角 = 在「垂直于 gripper_z 的平面」内，proj_x 到 proj_ref 的有符号夹角（绕 gripper_z 右手系）
            # cos = proj_x·proj_ref, sin = (proj_ref×proj_x)·gripper_z → 范围 [-π, π]
            cos_angle = np.dot(proj_x, proj_ref)

            sin_angle = np.dot(np.cross(proj_ref, proj_x), gripper_z_cam)

            rotation_angle = np.arctan2(sin_angle, cos_angle)

            

            print(f'\n🔄 Z轴旋转角度(相对参考方向): {np.degrees(rotation_angle):.2f}°')

            # 以 init 姿态为基准，将夹爪绕 approach 的旋转限制在 init ±90°（180° 区间），避免大范围翻转
            try:
                init_pose = read_command_cp(self.p)
                init_M = np.array([
                    [init_pose.M[0,0], init_pose.M[0,1], init_pose.M[0,2]],
                    [init_pose.M[1,0], init_pose.M[1,1], init_pose.M[1,2]],
                    [init_pose.M[2,0], init_pose.M[2,1], init_pose.M[2,2]]
                ])
                rotation_pose_tmp = R_cam_in_basePSM @ R_gripper_in_cam
                approach_psm = rotation_pose_tmp[:, 2]
                init_x = init_M[:, 0]
                target_x = rotation_pose_tmp[:, 0]
                proj_init_x = init_x - np.dot(init_x, approach_psm) * approach_psm
                proj_target_x = target_x - np.dot(target_x, approach_psm) * approach_psm
                n_init = np.linalg.norm(proj_init_x)
                n_target = np.linalg.norm(proj_target_x)
                if n_init > 0.01 and n_target > 0.01:
                    proj_init_x = proj_init_x / n_init
                    proj_target_x = proj_target_x / n_target
                    cos_init_to_target = np.dot(proj_init_x, proj_target_x)
                    sin_init_to_target = np.dot(np.cross(proj_init_x, proj_target_x), approach_psm)
                    angle_from_init = np.arctan2(sin_init_to_target, cos_init_to_target)
                    print(f'  相对 init 的绕 Z 角: {np.degrees(angle_from_init):.2f}° (限制在 ±90°)')
                    if angle_from_init > np.pi/2 or angle_from_init < -np.pi/2:
                        needs_flip = True
                        print(f'  → 超出 init±90°，翻转180°')
                    else:
                        needs_flip = False
                        print(f'  → 在 init±90° 内，不翻转')
                else:
                    # 退化：init 或 target 的 x 与 approach 几乎平行，沿用原区间逻辑
                    if rotation_angle >= 0 and rotation_angle <= np.pi:
                        needs_flip = False
                        print(f'  [退化] 沿用 [0°, 180°] 不翻转')
                    else:
                        needs_flip = True
                        print(f'  [退化] 沿用 (-180°, 0°) 翻转')
                    if goal_depth > assist_depth:
                        needs_flip = not needs_flip
                        print(f'  [prompt] goal_depth > assist_depth，flip 取反 → needs_flip={needs_flip}')
            except Exception as e:
                print(f'  [init 限制] 读取 init 失败 ({e})，沿用原 [0°, 180°] 逻辑')
                if rotation_angle >= 0 and rotation_angle <= np.pi:
                    needs_flip = False
                else:
                    needs_flip = True
                if goal_depth > assist_depth:
                    needs_flip = not needs_flip
                    print(f'  [prompt] goal_depth > assist_depth，flip 取反 → needs_flip={needs_flip}')

            # 执行翻转

            if needs_flip:

                R_flip_z = np.array([

                    [-1,  0, 0],

                    [ 0, -1, 0],

                    [ 0,  0, 1]

                ])

                R_gripper_in_cam = R_gripper_in_cam @ R_flip_z

                

                gripper_x_cam = R_gripper_in_cam[:, 0]

                gripper_y_cam = R_gripper_in_cam[:, 1]

                gripper_z_cam = R_gripper_in_cam[:, 2]

                

                # 验证

                proj_x_new = gripper_x_cam - np.dot(gripper_x_cam, gripper_z_cam) * gripper_z_cam

                proj_x_new = proj_x_new / np.linalg.norm(proj_x_new)

                cos_angle_new = np.dot(proj_x_new, proj_ref)

                sin_angle_new = np.dot(np.cross(proj_ref, proj_x_new), gripper_z_cam)

                rotation_angle_new = np.arctan2(sin_angle_new, cos_angle_new)

                print(f'   翻转后角度: {np.degrees(rotation_angle_new):.2f}°')

        else:

            print('⚠️ 警告: 参考方向几乎平行于gripper Z轴 (proj_ref_norm<=0.01)，无法用平面夹角决定翻转')
            # 退化情形：用 gripper_x 与参考方向的符号决定是否翻转，使夹爪开口尽量与参考同侧
            gripper_x_dot_ref = np.dot(gripper_x_cam, reference_direction_cam)
            print(f'  [诊断] 退化分支: gripper_x·ref={gripper_x_dot_ref:.6f}')
            if abs(gripper_x_dot_ref) > 0.01:
                needs_flip = (gripper_x_dot_ref < 0)
                if needs_flip:
                    print(f'  → gripper_x 与 ref 反向，执行 180° 翻转')
                    R_flip_z = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
                    R_gripper_in_cam = R_gripper_in_cam @ R_flip_z
                    gripper_x_cam = R_gripper_in_cam[:, 0]
                    gripper_y_cam = R_gripper_in_cam[:, 1]
                    gripper_z_cam = R_gripper_in_cam[:, 2]
                else:
                    print(f'  → 不翻转')
            else:
                print(f'  → gripper_x·ref 过小，不自动翻转')

        # tilt_deg = float(getattr(player_opts, "vessel_jaw_midline_tilt_deg", 0.0) or 0.0)
        # if abs(tilt_deg) > 1e-6:
        #     theta = np.radians(tilt_deg)
        #     c, s = np.cos(theta), np.sin(theta)
        #     R_x = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        #     R_gripper_in_cam = R_gripper_in_cam @ R_x
        #     gripper_x_cam = R_gripper_in_cam[:, 0]
        #     gripper_y_cam = R_gripper_in_cam[:, 1]
        #     gripper_z_cam = R_gripper_in_cam[:, 2]
        #     print(f"  [vessel] jaw midline tilt: {tilt_deg:.1f} deg around X (Z toward +Y)")

        # ========== 6. 计算抓取位置 ==========

        cam_grasp = cam_goal.copy()

        

        pre_offset_cam = -gripper_approach_cam * pre_offset_distance

        cam_pre = cam_goal + pre_offset_cam

    

        # ========== 8. 转换到PSM坐标系 ==========

        rotation_pose = R_cam_in_basePSM @ R_gripper_in_cam

        tool_offset, offset_key, tool_type = resolve_task_tool_offset(
            player_opts,
            task_name="vessel",
            tool_type=read_installed_psa4_tool_type(supervisor),
        )
        print(
            f"[VESSEL_WAYPOINTS] toolType={tool_type} offset_key={offset_key} "
            f"offset={list(tool_offset)}"
        )

        # ========== 9. 调试信息 ==========

        print('\n' + '='*60)

        print('最终Gripper坐标系 (相机坐标系):')

        print(f'  X (jaw opening): {gripper_x_cam}')

        print(f'  Y (along vessel): {gripper_y_cam}')

        print(f'  Z (jaw extension): {gripper_z_cam}')

        print('\n正交性验证:')

        print(f'  X · Y = {np.dot(gripper_x_cam, gripper_y_cam):.6f}')

        print(f'  X · Z = {np.dot(gripper_x_cam, gripper_z_cam):.6f}')

        print(f'  Y · Z = {np.dot(gripper_y_cam, gripper_z_cam):.6f}')

        print(f'  X · vessel = {np.dot(gripper_x_cam, vessel_direction_cam):.6f}')

        print('='*60 + '\n')

        

        # ========== 10. 执行操作 ==========

        offset = np.array([player_opts.small_vessel_offset_x, 0, 0])

        tip_rot = read_command_cp(self.p).M

        tip_rot_matrix = np.array([

            [tip_rot[0,0], tip_rot[0,1], tip_rot[0,2]],

            [tip_rot[1,0], tip_rot[1,1], tip_rot[1,2]],

            [tip_rot[2,0], tip_rot[2,1], tip_rot[2,2]]

        ])

        tip_rot_matrix_offset = np.matmul(tip_rot_matrix, offset)

        vessel_shaft_angle_limit_deg = float(player_opts.vessel_shaft_angle_limit_deg)

        def build_candidate(candidate_rotation):
            candidate_rotation = np.asarray(candidate_rotation, dtype=float).reshape(3, 3)
            candidate_rotation_obj = R.from_matrix(candidate_rotation)
            print("\n[VESSEL_ROTATION_DIAGNOSTIC]")
            print(
                f"candidate Euler xyz [deg] = "
                f"{candidate_rotation_obj.as_euler('xyz', degrees=True)}"
            )
            print(
                f"candidate Euler zyx [deg] = "
                f"{candidate_rotation_obj.as_euler('zyx', degrees=True)}"
            )
            print(f"candidate rotation PSM:\n{candidate_rotation}")
            print(f"tool X / jaw-opening axis = {candidate_rotation[:, 0]}")
            print(f"tool Y / tangent axis      = {candidate_rotation[:, 1]}")
            print(f"tool Z / shaft axis        = {candidate_rotation[:, 2]}")
            if not np.allclose(candidate_rotation, rotation_pose):
                relative_rotation = R.from_matrix(rotation_pose.T @ candidate_rotation)
                print(
                    f"relative Euler xyz [deg]   = "
                    f"{relative_rotation.as_euler('xyz', degrees=True)}"
                )
            print(f"det(R)                     = {np.linalg.det(candidate_rotation):.6f}")
            candidate_approach = candidate_rotation[:, 2]
            candidate_goal = np.asarray(
                tool_rectify(cam_goal, basePSM_T_cam, tool_offset, candidate_rotation),
                dtype=float,
            ) + tip_rot_matrix_offset
            candidate_pre = candidate_goal - candidate_approach * pre_offset_distance
            servo_positions = {
                "pre-grasp": candidate_pre,
                "final grasp": candidate_goal,
            }
            candidate_rl_plan = self._simulate_rl_pregrasp_path(
                candidate_pre,
                basePSM_T_cam,
                depth_img,
                seg_img=seg_img,
                start_tip_cam=current_tool_tip_cam,
                task_name="vessel",
                rl_rotation_pose=candidate_rotation,
            )
            validation = self._validate_shaft_trajectory(
                candidate_rl_plan,
                candidate_rotation,
                servo_positions,
                candidate_rotation,
                vessel_shaft_angle_limit_deg,
            )
            positions = dict(servo_positions)
            positions.update(self._rl_positions_for_reachability(candidate_rl_plan))
            return {
                "rotation_pose": candidate_rotation,
                "rotation_cam": R_cam_in_basePSM.T @ candidate_rotation,
                "approach_axis_psm": candidate_approach,
                "psm_goal_pre": candidate_pre,
                "psm_goal": candidate_goal,
                "rl_plan": candidate_rl_plan,
                "positions_to_check": positions,
                "shaft_validation": validation,
            }

        candidate = build_candidate(rotation_pose)
        vessel_shaft_validation = candidate["shaft_validation"]
        vessel_shaft_replanned = False
        print(
            f"[VESSEL_WAYPOINTS] trajectory max shaft angle="
            f"{vessel_shaft_validation['max_angle_deg']:.2f} deg "
            f"(limit={vessel_shaft_angle_limit_deg:.2f} deg)"
        )
        if not vessel_shaft_validation["accepted"]:
            print(
                "[VESSEL_WAYPOINTS] shaft validation failed at "
                f"{', '.join(vessel_shaft_validation['failed_waypoints'])}"
            )
            for entry in vessel_shaft_validation["angles"]:
                if entry["accepted"]:
                    continue
                direction = entry["lateral_tool_direction"]
                if direction is None:
                    print(
                        f"[VESSEL_SHAFT] waypoint={entry['label']} "
                        f"angle={entry['angle_deg']:.2f} deg exceeds "
                        f"limit={vessel_shaft_angle_limit_deg:.2f} deg; "
                        "optimal lateral direction is undefined"
                    )
                    continue
                direction = np.asarray(direction, dtype=float)
                dominant = int(np.argmax(np.abs(direction[:2])))
                dominant_axis = ("X_tool", "Y_tool")[dominant]
                dominant_sign = "+" if direction[dominant] >= 0.0 else "-"
                print(
                    f"[VESSEL_SHAFT] waypoint={entry['label']} "
                    f"angle={entry['angle_deg']:.2f} deg exceeds "
                    f"limit={vessel_shaft_angle_limit_deg:.2f} deg; "
                    f"optimize by moving in {dominant_sign}{dominant_axis}"
                )
            failing_entries = [
                entry
                for entry in vessel_shaft_validation["angles"]
                if not entry["accepted"] and np.isfinite(entry["angle_deg"])
            ]
            if failing_entries:
                worst = max(failing_entries, key=lambda entry: entry["angle_deg"])
                shaft = np.asarray(worst["position_psm"], dtype=float)
                shaft /= np.linalg.norm(shaft)
                tool_z = candidate["rotation_pose"][:, 2]
                tool_z /= np.linalg.norm(tool_z)
                replan_axis = np.cross(tool_z, shaft)
                replan_axis_norm = float(np.linalg.norm(replan_axis))
                if replan_axis_norm > 1e-9:
                    replan_axis /= replan_axis_norm
                    print(
                        f"[VESSEL_WAYPOINTS] replanning from {worst['label']}: "
                        f"rotate +Z_tool 20.00 deg toward its shaft about "
                        f"PSM axis {np.array2string(replan_axis, precision=6)}"
                    )
                    replanned_rotation = R.from_rotvec(
                        np.radians(20.0) * replan_axis
                    ).as_matrix() @ candidate["rotation_pose"]
                    replanned_candidate = build_candidate(replanned_rotation)
                    replan_validation = replanned_candidate["shaft_validation"]
                    print(
                        f"[VESSEL_WAYPOINTS] replanned trajectory max shaft angle="
                        f"{replan_validation['max_angle_deg']:.2f} deg "
                        f"(limit={vessel_shaft_angle_limit_deg:.2f} deg)"
                    )
                    if replan_validation["accepted"]:
                        candidate = replanned_candidate
                        vessel_shaft_validation = replan_validation
                        vessel_shaft_replanned = True
                        print("[VESSEL_WAYPOINTS] using shaft-angle-optimized replan")
                    else:
                        print(
                            "[VESSEL_WAYPOINTS] shaft-angle replan failed; "
                            "the vessel task cannot be done."
                        )
                else:
                    print(
                        "[VESSEL_WAYPOINTS] shaft-angle replan is undefined; "
                        "the vessel task cannot be done."
                    )
            else:
                print(
                    "[VESSEL_WAYPOINTS] shaft-angle replan is unavailable; "
                    "the vessel task cannot be done."
                )
        rotation_pose = candidate["rotation_pose"]
        rl_rotation_pose = rotation_pose.copy()
        R_gripper_in_cam = candidate["rotation_cam"]
        approach_axis_psm = candidate["approach_axis_psm"]
        psm_goal_pre = candidate["psm_goal_pre"]
        psm_goal = candidate["psm_goal"]
        rl_plan = candidate["rl_plan"]
        positions_to_check = candidate["positions_to_check"]
        pre_grasp_cam = self._planned_psm_to_viz_cam(
            psm_goal_pre, rotation_pose, tool_offset, basePSM_T_cam, arm_offset
        )
        grasp_cam = self._planned_psm_to_viz_cam(
            psm_goal, rotation_pose, tool_offset, basePSM_T_cam, arm_offset
        )
        self._store_planned_trajectory(
            "vessel",
            recording_geometry=dict(vessel_angle_to_camera_z_deg=vessel_camz_angle_deg,
                                    vessel_axis_cam=vessel_direction_cam,
                                    vessel_tangent_cam=vessel_direction_cam,
                                    tangent_definition="unit direction from assist to target",
                                    angle_definition="unsigned acute angle to camera Z",
                                    anatomical_target_cam=cam_goal + arm_offset,
                                    assist_execution_cam=cam_assist),
            rotation_pose=np.asarray(rotation_pose, dtype=float).copy(),
            rl_rotation_pose=rl_rotation_pose.copy(),
            rotation_cam=np.asarray(R_gripper_in_cam, dtype=float).copy(),
            psm_goal_pre=np.asarray(psm_goal_pre, dtype=float).reshape(3).copy(),
            psm_goal=np.asarray(psm_goal, dtype=float).reshape(3).copy(),
            approach_axis_psm=np.asarray(approach_axis_psm, dtype=float).reshape(3).copy(),
            vessel_axis_psm=np.asarray(rotation_pose[:, 1], dtype=float).reshape(3).copy(),
            cam_goal=np.asarray(cam_goal, dtype=float).reshape(3).copy(),
            tool_offset=np.asarray(tool_offset, dtype=float).reshape(3).copy(),
            pre_offset_distance=float(pre_offset_distance),
            grasp_penetration=float(grasp_penetration),
            positions_to_check=positions_to_check,
            vessel_shaft_angle_deg=vessel_shaft_validation["max_angle_deg"],
            vessel_shaft_angle_limit_deg=vessel_shaft_angle_limit_deg,
            vessel_shaft_angles=vessel_shaft_validation["angles"],
            vessel_shaft_failed_waypoints=vessel_shaft_validation["failed_waypoints"],
            vessel_shaft_replanned=vessel_shaft_replanned,
            basePSM_T_cam=np.asarray(basePSM_T_cam, dtype=float).copy(),
            **(rl_plan or {}),
        )
        rl_waypoints_cam = self._rl_plan_to_viz_cam(
            rl_plan,
            rl_rotation_pose,
            tool_offset,
            basePSM_T_cam,
            arm_offset,
        )
        return (
            [pre_grasp_cam, grasp_cam],
            [R_gripper_in_cam.copy(), R_gripper_in_cam.copy()],
            positions_to_check,
            rl_waypoints_cam,
        )
    
    def vessel_clip_corrected(self, object_point, assist_point, depth_img, seg_img, 

                            step_num, tool_offset, basePSM_T_cam, 

                            pre_offset_distance=0.012, grasp_penetration=0.0,

                            visualize=False, player=None):
        """Page 7 vessel: policy to pregrasp then clip sequence (tasks/vessel.py)."""
        from tasks.vessel import run_vessel_clip_corrected

        return run_vessel_clip_corrected(
            self,
            object_point,
            assist_point,
            depth_img,
            seg_img,
            step_num,
            tool_offset,
            basePSM_T_cam,
            pre_offset_distance=pre_offset_distance,
            grasp_penetration=grasp_penetration,
            visualize=visualize,
            player=player,
        )

    # ============================================================
    # 调试辅助函数 - 在vessel_clip开始处调用以验证坐标系
    # ============================================================
    def debug_coordinate_systems(basePSM_T_cam):
        """
        调试函数：打印坐标系关系信息
        在vessel_clip函数开始处调用此函数来理解坐标系
        """
        print("\n" + "🔍 " + "="*70)
        print("坐标系调试信息")
        print("="*70)
        
        R_cam_in_basePSM = basePSM_T_cam[:3, :3]
        t_cam_in_basePSM = basePSM_T_cam[:3, 3]
        R_basePSM_in_cam = R_cam_in_basePSM.T
        print("\n1. 变换矩阵 basePSM_T_cam (相机→PSM):")
        print(basePSM_T_cam)
        
        print("\n2. 相机在PSM中的位置:")
        print(f"   t = {t_cam_in_basePSM}")
        
        print("\n3. 坐标轴对应关系:")
        print("   PSM坐标系的各轴在相机坐标系中的表示:")
        psm_x = R_basePSM_in_cam @ np.array([1, 0, 0])
        psm_y = R_basePSM_in_cam @ np.array([0, 1, 0])
        psm_z = R_basePSM_in_cam @ np.array([0, 0, 1])
        print(f"      PSM X轴 → 相机系: {psm_x}")
        print(f"      PSM Y轴 → 相机系: {psm_y}")
        print(f"      PSM Z轴 → 相机系: {psm_z}")
        
        print("\n   相机坐标系的各轴在PSM坐标系中的表示:")
        cam_x = R_cam_in_basePSM @ np.array([1, 0, 0])
        cam_y = R_cam_in_basePSM @ np.array([0, 1, 0])
        cam_z = R_cam_in_basePSM @ np.array([0, 0, 1])
        print(f"      相机X轴 → PSM系: {cam_x}")
        print(f"      相机Y轴 → PSM系: {cam_y}")
        print(f"      相机Z轴 → PSM系: {cam_z}")
        
        print("\n4. 参考方向分析:")
        # 原方法：相机系中的[0, -1, 0]
        ref_cam_old = np.array([0, -1, 0])
        ref_psm_old = R_cam_in_basePSM @ ref_cam_old
        print(f"   原方法: 相机系[0, -1, 0] → PSM系{ref_psm_old}")
        
        # 新方法方案1：PSM系中的[0, 0, -1]
        ref_psm_new1 = np.array([0, 0, -1])
        ref_cam_new1 = R_basePSM_in_cam @ ref_psm_new1
        print(f"   方案1: PSM系[0, 0, -1] → 相机系{ref_cam_new1}")
        
        # 新方法方案2：PSM系中的[0, -1, 0]
        ref_psm_new2 = np.array([0, -1, 0])
        ref_cam_new2 = R_basePSM_in_cam @ ref_psm_new2
        print(f"   方案2: PSM系[0, -1, 0] → 相机系{ref_cam_new2}")
        
        print("\n5. 推荐:")
        print(f"   如果在标准相机位置时，原方法工作正常，")
        print(f"   那么应该使用:")
        print(f"   reference_direction_psm = PSM系的 {ref_psm_old / np.linalg.norm(ref_psm_old)}")
        
        print("="*70 + "\n")
    def aspiration(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam):
        from tasks.aspiration import run_aspiration

        return run_aspiration(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam)
    
    def place_tissue(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam):
        rotation_pose=player_opts.mani_rotation['tissue_2']
        goal_x, goal_y=object_point[0], object_point[1]
        goal_depth=depth_img[goal_y][goal_x]
        print('Manipulation goal_depth',goal_depth)
        cam_goal = convert_point_to_camera_axis(
            goal_x, goal_y, goal_depth, self.intrinsics_matrix
        )
        arm_offset = get_arm_kinematic_offset(self.player.player_opts, self.arm_id)
        cam_goal = [cam_goal[0] - arm_offset[0], cam_goal[1] - arm_offset[1], cam_goal[2] - arm_offset[2]]
        psm_goal = tool_rectify(cam_goal, basePSM_T_cam, tool_offset, rotation_pose)
        psm_goal_lift = [psm_goal[0], psm_goal[1], psm_goal[2] + player_opts.lift_height]
        seg_img = np.array(seg_img==True).astype(np.uint8)
        # R_z = calculate_average_gradient(seg_img, object_point, 25)
        R_z = np.array([[1.0,   0.0,    0.0],
                        [0.0,    1.0,   0.0],
                        [0.0,   0.0,   1.0]])
        rotation_pose = np.dot(rotation_pose, R_z)
        # Check all positions before starting manipulation
        print("\n" + "="*70)
        print("REACHABILITY CHECK: Checking all target positions...")
        print("="*70)
        positions_to_check = {
            'final grasp': psm_goal,
            'post-grasp (lift)': psm_goal_lift
        }
        all_reachable, failed_positions = self.check_all_positions_reachable(positions_to_check)
        if not all_reachable:
            warning_msg = f"\n⚠️  REACHABILITY CHECK FAILED: Cannot proceed with manipulation!\n"
            warning_msg += f"Unreachable positions: {', '.join(failed_positions)}\n"
            warning_msg += "Planning aborted - returning to main menu.\n"
            print("="*70)
            print(warning_msg)
            print("="*70)
            return False
        
        print("="*70)
        print("✓ All positions are reachable - proceeding with manipulation")
        print("="*70 + "\n")
        self.step_manipulate_lift(rotation_pose, psm_goal_lift, step_num)
        self.step_manipulate_lift(rotation_pose, psm_goal, step_num)
        self.step_manipulate_place_lift(rotation_pose, psm_goal_lift, step_num)
        return True
    
    def place_gauze(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam):
        from tasks.gauze import run_place_gauze

        return run_place_gauze(self, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam)
if __name__ == "__main__":
    p= ArmProxy(node_, player_opts.psa_num)
    while(not p.is_connected):
        read_command_cp(p)
    pose = read_command_cp(p)
    rotation_pose = pose.M
    Rotation = (rotation_pose[0,0],rotation_pose[0,1],rotation_pose[0,2],
                rotation_pose[1,0],rotation_pose[1,1],rotation_pose[1,2],
                rotation_pose[2,0],rotation_pose[2,1],rotation_pose[2,2])
    rot = np.array([[rotation_pose[0,0],rotation_pose[0,1],rotation_pose[0,2]],
                    [rotation_pose[1,0],rotation_pose[1,1],rotation_pose[1,2]],
                    [rotation_pose[2,0],rotation_pose[2,1],rotation_pose[2,2]]])
    print("player_opts.rotation = PyCSR.Rotation{}".format(repr(Rotation)))
    print("player_opts.mani_rotation = np.{}".format(repr(rot)))

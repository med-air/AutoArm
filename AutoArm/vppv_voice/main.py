"""
VPPV Voice Control System with VLM Support
Main control script for surgical robot voice-controlled manipulation.

Kept in sync with ``super_player_main_new.py``. The only additions here are
SAM2S segmentation via an external process (file daemon or TCP socket),
selected by ``player_opts.segmentation_backend`` in ``player_config.py``.
"""

# ========================================
# Standard Library Imports
# ========================================
import argparse
import os
import select
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

# ========================================
# Third-Party Imports
# ========================================
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from easydict import EasyDict as edict
from playsound import playsound
from scipy.spatial.transform import Rotation as R

# ========================================
# Path Setup for Local Modules
# ========================================
_vppv_dir = os.path.abspath(os.path.dirname(__file__))
from config.model_runtime import model_assets_dir

# SAM2S external daemon (file inbox or TCP) — paths only; no in-process ``import sam2`` here.
_SAM2S_IO_DIR = Path(_vppv_dir) / "Visual_Parsing/SAM2S_inference/SAM2S_inference/agent/io"
_DEFAULT_SAM2S_INBOX = str(_SAM2S_IO_DIR / "inbox")
_DEFAULT_SAM2S_WORK = str(_SAM2S_IO_DIR / "work")

# Prefer pip-installed ultralytics over vendored copies
import site as _site
for _p in _site.getsitepackages():
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ========================================
# Vision and ML Imports
# ========================================
from sam2s_file_trigger import export_sam2s_init_snapshot

# ========================================
# CSR Robot Control Imports
# ========================================
from csrk.arm_proxy import ArmProxy
from csrk.node import Node
from csrk.supervisor_proxy import SupervisorProxy

# ========================================
# Local Module Imports
# ========================================
from robot.manipulator_core import (
    Manipulator,
    calculate_average_gradient,
    convert_point_to_camera_axis,
    tool_rectify,
    tool_rectify_inverse,
)
from utils.kinematic_offsets import get_arm_kinematic_offset
from visual_parser.camera_utils import (
    SetPoints, VideoCapture, my_rectify,
)
from visual_parser.noise_utils import add_seg_MarkovNoise_random
from interaction.image_saving_service import (
    continuous_image_saving_loop as utils_continuous_image_saving_loop,
)
from interaction import task_session_recorder as session_records
from interaction.config_persistence import (
    save_kinematic_offset_to_config,
    read_current_tool_pose,
)
from interaction.calibration_runtime import (
    _j6_to_j6f_cam as calibration_j6_to_j6f_cam,
    test_calibration_realtime_readapi_n,
)
from voice_player import VoicePlayer
from visualizer import viz
from visual_parser.depth_service import DepthService
from visual_parser.initialization import InitialDepthCache, InitializationProgress
from visual_parser.segmentation_service import SegmentationService
from visual_parser.pointcloud_viz import visualize_waypoints_2d
from robot.robot_client import RobotClient
from robot.manipulation_service import ManipulationService
from interaction.ui_service import UIService
from interaction.voice_service import (
    handle_voice_command as moved_handle_voice_command,
    voice_assistant_loop as moved_voice_assistant_loop,
)
from interaction.menu_service import (
    handle_choice_6_calibration,
    handle_choice_8_read_pose,
    handle_choice_9_calibration_center,
    handle_task_execution_choice,
)
from audio_playback import play_prerecorded_audio
from safety.confirmation import wait_for_player_task_confirmation
from utils.calibrated_utils import (
    compute_cam_T_rcmtool,
    compute_cam_T_tool,
    read_command_cp,
)
from task_status_flags import (
    mark_point_selection_cancelled,
    mark_point_selection_requested,
    mark_point_selection_submitted,
    mark_trajectory_preview,
)

# ========================================
# Point Cloud Visualization Imports
# ========================================
import sys
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_path_planner_dir = os.path.join(_project_root, "path_planner")
if _path_planner_dir not in sys.path:
    sys.path.append(_path_planner_dir)
from depth_to_pc import (
    convert_depth_to_pointcloud_with_intrinsics,
    convert_pixel_to_camera_coords,
    transform_position_rcm_to_camera,
    transform_trajectory_to_camera_frame,
)
POINTCLOUD_VIZ_AVAILABLE = True
# ========================================
# CSR Node Initialization
# ========================================
node_ = Node(os.path.join(_vppv_dir, "config", "NDDS_QOS_PROFILES.CSROS.xml"))
class VisPlayer(nn.Module):
    """Core task player: stereo, depth, policy steps, point pick, overlay offsets.

    GUI path: RuntimeManager._run_task -> init_run (Page 5/7) -> run_step loop.

    Main function trace: ``__init__`` builds runtime services;
    ``init_all_arms`` connects robot arms; ``init_run`` prepares one task;
    ``run_step`` performs one vision/policy motion step; task modules and
    ``ManipulationService`` perform the final manipulation.
    """
    def __init__(self, player_opts, arm_initializer=None):
        """Build the task runtime used by ``RuntimeManager.initialize``.

        Creates depth, segmentation, robot, manipulation, and voice services,
        then connects the arms listed in ``player_opts.psa_num``.
        """
        super().__init__()
        self.player_opts=player_opts
        self.task=getattr(player_opts, 'task', 'tissue_demo')
        self.action_len=player_opts.action_len
        self.action_step_size = float(getattr(player_opts, "action_step_size", 0.005))
        self.device='cuda:0'
        
        # Input size expected by the trained visual policy. Camera geometry uses
        # the native rectified image resolution instead.
        self.img_size=(320,240)
        self.scaling=1. # for peg transfer
        # edit for csr camera
        self.calibration_data = player_opts.calibration_data
        # edit for csr camera end
        self.threshold=player_opts.threshold[self.task]
        self.intrinsics_matrix=player_opts.intrinsics_matrix
        self.depth_model = None

        self.tool_T_tip=np.array([[ 0. ,-1. , 0. , 0.],
                                    [ 0. , 0. , 1. , 0.],
                                    [-1. , 0. , 0. , 0.],
                                    [ 0. , 0. , 0. , 1.]])

        self.voice_player = VoicePlayer()
        self._voice_responses_cfg = self._load_voice_responses_config()
        self._tts_lock = threading.Lock()
        self._tts_engine = None
        # Final clip/grasp confirmation; trajectory approval uses a separate gate.
        self._task_confirm_event = threading.Event()
        self._task_cancel_event = threading.Event()
        self._awaiting_task_confirmation = False
        # The GUI attaches a separate gate for trajectory review.
        self._trajectory_confirmation = None
        self.depth_service = DepthService(self)
        self._initial_depth_cache = InitialDepthCache()
        self.initialization_progress = InitializationProgress()
        self.segmentation_service = SegmentationService(
            self, _DEFAULT_SAM2S_INBOX, _DEFAULT_SAM2S_WORK
        )
        self.robot_client = RobotClient(self)
        self.manipulation_service = ManipulationService(self)
        if arm_initializer is None:
            self.init_all_arms()
        else:
            arm_initializer(self)
        try:
            from utils.tool_offsets import load_tool_thickness_offset

            load_tool_thickness_offset(self.player_opts)
            print(f"[TOOL_THICKNESS] loaded={self.player_opts.tool_thickness_offset} m")
        except Exception as exc:
            print(f"[TOOL_THICKNESS] Could not load thickness: {exc}")
        # share initialized arms with voice player
        for arm_id, attr in (("psa1", "p1"), ("psa2", "p2"), ("psa3", "p3"), ("psa4", "p4")):
            if hasattr(self, attr):
                setattr(self.voice_player, attr, getattr(self, attr))
                print(f'initialized {attr} in voice player')


    
    
    
    def play_wav_file(self, file_path=None, *, block: bool = False) -> None:
        """
        Play a pre-recorded audio file (WAV/MP3) via playsound, then mpv/ffplay if needed.
        Raises FileNotFoundError or RuntimeError if the file cannot be played (no TTS fallback).
        """
        if file_path is None:
            file_path = os.path.join(_vppv_dir, "notification.wav")
        path = os.path.normpath(os.path.abspath(file_path))
        play_prerecorded_audio(path, block=block)

    def _load_voice_responses_config(self) -> dict:
        return self._load_config_section('voice_responses')

    def _load_task_confirmation_config(self) -> dict:
        return self._load_config_section('task_confirmation')

    def _load_config_section(self, section: str, config_path=None) -> dict:
        """Read one top-level section from ``config/config.yaml`` ({} on failure)."""
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.yaml')
        try:
            with open(config_path, 'r') as f:
                cfg = yaml.safe_load(f) or {}
            return cfg.get(section, {}) or {}
        except Exception:
            return {}


    def wait_for_task_confirmation(self, task_name: str) -> bool:
        """Page 7 confirm gate; GUI_QT patches this to _wait_for_gui_task_confirmation."""
        return wait_for_player_task_confirmation(self, task_name)

    # Compatibility shim: preserve legacy VisPlayer API after service extraction.
    def is_success(self, curr_pos, desired_goal):
        return self.robot_client.is_success(curr_pos, desired_goal)

    def speak(self, text: str, async_: Optional[bool] = None) -> None:
        """
        Speak a short response for interactivity.
        Falls back to printing if no TTS backend is available.
        """
        if text is None:
            return
        text = str(text).strip()
        if not text:
            return

        cfg = getattr(self, "_voice_responses_cfg", {}) or {}
        if not cfg.get("enabled", True):
            return

        if async_ is None:
            async_ = bool(cfg.get("async", True))

        if async_:
            threading.Thread(target=self._speak_blocking, args=(text,), daemon=True).start()
        else:
            self._speak_blocking(text)

    def _speak_blocking(self, text: str) -> None:
        cfg = getattr(self, "_voice_responses_cfg", {}) or {}
        engine_pref = cfg.get("engine_preference", ["pyttsx3", "speech_dispatcher", "espeak"])
        rate = int(cfg.get("rate", 180))
        volume = float(cfg.get("volume", 1.0))
        volume = max(0.0, min(1.0, volume))
        fallback_wav_path = cfg.get(
            "fallback_wav_path",
            os.path.join(os.path.dirname(__file__), "notification.wav"),
        )
        if fallback_wav_path and not os.path.isabs(fallback_wav_path):
            fallback_wav_path = os.path.join(os.path.dirname(__file__), fallback_wav_path)

        with self._tts_lock:
            if "pyttsx3" in engine_pref:
                try:
                    import pyttsx3  # type: ignore

                    if self._tts_engine is None:
                        self._tts_engine = pyttsx3.init()
                    try:
                        self._tts_engine.setProperty("rate", rate)
                        self._tts_engine.setProperty("volume", volume)
                    except Exception:
                        pass

                    self._tts_engine.say(text)
                    self._tts_engine.runAndWait()
                    return
                except Exception:
                    pass

            if "speech_dispatcher" in engine_pref:
                exe = shutil.which("spd-say")
                if exe:
                    try:
                        # Speech Dispatcher volume is 0-100
                        spd_vol = str(int(round(volume * 100)))
                        subprocess.run(
                            [exe, "-r", str(rate), "-v", spd_vol, text],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                        # Even if speechd fails, it often returns nonzero; treat it as "best effort".
                        return
                    except Exception:
                        pass

            if "espeak" in engine_pref:
                exe = shutil.which("espeak-ng") or shutil.which("espeak")
                if exe:
                    # espeak volume uses 0-200
                    amp = str(int(round(volume * 200)))
                    try:
                        subprocess.run(
                            [exe, "-s", str(rate), "-a", amp, text],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                        return
                    except Exception:
                        pass

        # Guaranteed-audio fallback (no TTS backend available).
        try:
            if fallback_wav_path and os.path.exists(fallback_wav_path):
                playsound(fallback_wav_path, block=False)
        except Exception:
            pass

        # Always show the response text.
        try:
            print(f"{viz.status_indicator('info', f'Response: {text}')}")
        except Exception:
            print(f"[Response] {text}")

    def _ensure_stereo_streams(self) -> None:
        """Ensure shared stereo captures are initialized once and reused."""
        if getattr(self, "cap_0", None) is None:
            self.cap_0 = VideoCapture(self.player_opts.video_left)
        if getattr(self, "cap_2", None) is None:
            self.cap_2 = VideoCapture(self.player_opts.video_right) # TODO change to cap_left and cap_right

    def _capture_rectified_rgb_pair(self, warmup_reads: int = 0, refresh_fs: bool = False, record_initial=False):
        """Grab one left/right pair and rectify with the stereo FileStorage map."""
        self._ensure_stereo_streams()
        if refresh_fs or not hasattr(self, "fs") or self.fs is None:
            self.fs = cv2.FileStorage(self.player_opts.fs_path, cv2.FILE_STORAGE_READ)

        frame1 = None
        frame2 = None
        for _ in range(max(0, int(warmup_reads))):
            time.sleep(0.02)

        latest_left = getattr(self.cap_0, "latest", None)
        latest_right = getattr(self.cap_2, "latest", None)
        if callable(latest_left):
            frame1 = latest_left()
        if callable(latest_right):
            frame2 = latest_right()

        if frame1 is None:
            frame1 = self.cap_0.read(timeout=2.0)
        if frame2 is None:
            frame2 = self.cap_2.read(timeout=2.0)
        if frame1 is None or frame2 is None:
            raise RuntimeError("Stereo camera capture returned an empty frame.")

        raw_pair = (frame1, frame2) if record_initial else None
        frame1, frame2 = my_rectify(frame1, frame2, self.fs)
        if record_initial:
            session_records.retain_initial_pair(self, raw_pair, (frame1, frame2), self.fs)
        frame1_bgr = frame1.copy()
        frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
        frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
        return frame1, frame2, frame1_bgr

    def _map_points_to_target(self, points, source_size, target_size):
        """Scale clicked points from the displayed frame into pipeline image coordinates."""
        if points is None:
            return None
        src_w, src_h = int(source_size[0]), int(source_size[1])
        dst_w, dst_h = int(target_size[0]), int(target_size[1])
        if src_w <= 0 or src_h <= 0 or (src_w, src_h) == (dst_w, dst_h):
            return points
        mapped = []
        for point in points:
            x = int(round(float(point[0]) * dst_w / src_w))
            y = int(round(float(point[1]) * dst_h / src_h))
            mapped.append([
                min(max(x, 0), dst_w - 1),
                min(max(y, 0), dst_h - 1),
            ])
        return mapped

    def _select_goal_points(self, window_name, frame_bgr, target_size=None):
        """Page 5: wait for GUI clicked pixels (or OpenCV picker in CLI), then scale to pipeline size."""
        display_h, display_w = frame_bgr.shape[:2]
        if target_size is None:
            target_w, target_h = display_w, display_h
        else:
            target_w, target_h = int(target_size[0]), int(target_size[1])
        try:
            from visual_parser import camera_utils as _cam_util

            hook = getattr(_cam_util, "POINT_PICKER_HOOK", None)
            if hook is not None:
                print(f"{viz.status_indicator('info', 'Browser GUI point picker is active on Page 5.')}")
                mark_point_selection_requested(
                    getattr(self, "task", None),
                    source="VisPlayer._select_goal_points",
                    window_name=window_name,
                )
                # Encode the sharp display frame; w/h are the pipeline coordinate space.
                return hook(window_name, frame_bgr, frame_bgr, 1.0, target_w, target_h)
        except Exception as exc:
            print(f"{viz.status_indicator('warning', f'GUI point picker hook unavailable: {exc}')}")
        mark_point_selection_requested(
            getattr(self, "task", None),
            source="VisPlayer._select_goal_points.legacy",
            window_name=window_name,
        )
        points = SetPoints(window_name, frame_bgr)
        return self._map_points_to_target(points, (display_w, display_h), (target_w, target_h))

    def _load_policy_model(self, filepath):
        rl_dir = Path(_vppv_dir) / "rl"
        ddpg_cfg_path = rl_dir / "configs/agent/ddpg.yaml"
        from rl.agents.ddpg import DDPG
        from vmodel import vismodel

        with open(ddpg_cfg_path, "r", encoding="utf-8") as f:
                agent_params=yaml.load(f.read(),Loader=yaml.FullLoader)
        agent_params=edict(agent_params)
        env_params = edict(
            obs=19,
            achieved_goal=3,
            goal=3,
            act=4,
            max_timesteps=10,
            max_action=1,
            act_rand_sampler=None,
        )
        

        self.agent=DDPG(env_params=env_params,agent_cfg=agent_params)
        checkpt_path=filepath
        # Checkpoints were pickled with `components.normalizer.Normalizer`.
        # Ensure `vppv_voice/rl` is importable as that package root.
        _rl_dir = str(rl_dir)
        if _rl_dir not in sys.path:
            sys.path.insert(0, _rl_dir)
        # Local RL checkpoints may embed Normalizer objects; PyTorch 2.6 defaults
        # weights_only=True and rejects those globals.
        checkpt = torch.load(checkpt_path, map_location='cpu', weights_only=False)
        if isinstance(checkpt, dict) and "state_dict" in checkpt:
            self.agent.load_state_dict(checkpt["state_dict"], strict=False)
            if checkpt.get("o_norm") is not None:
                self.agent.o_norm = checkpt["o_norm"]
            if checkpt.get("g_norm") is not None:
                self.agent.g_norm = checkpt["g_norm"]
        else:
            self.agent.load_state_dict(checkpt, strict=False)
            # Legacy checkpoints store normalizer stats as tensors on the agent.
            if hasattr(self.agent, "g_norm_v") and hasattr(self.agent, "g_norm_mean"):
                self.agent.g_norm.std = self.agent.g_norm_v.numpy()
                self.agent.g_norm.mean = self.agent.g_norm_mean.numpy()
            if hasattr(self.agent, "o_norm_v") and hasattr(self.agent, "o_norm_mean"):
                self.agent.o_norm.std = self.agent.o_norm_v.numpy()
                self.agent.o_norm.mean = self.agent.o_norm_mean.numpy()
       
        self.agent.cuda()
        self.agent.eval()

        opts = edict(device='cuda:0', img_size=(240, 320), use_exist_depth=True)
        ckpt_dir = model_assets_dir() / "policy" / self.player_opts.vmodel_file[self.task]
        self.v_model=vismodel(opts)
        ckpt=torch.load(ckpt_dir, map_location=opts.device, weights_only=False)
        self.v_model.load_state_dict(ckpt['state_dict'],strict=False)
        self.v_model.to(opts.device)
        self.v_model.eval()

    def _to_policy_tensor(self, value):
        if torch.is_tensor(value):
            return value.to(self.device).reshape(-1)
        return torch.tensor(value).to(self.device).reshape(-1)

    def encode_visual_obs(self, seg, depth):
        """Run ``v_model.get_obs`` on one seg/depth pair (no robot I/O)."""
        policy_seg = cv2.resize(
            np.asarray(seg),
            self.img_size,
            interpolation=cv2.INTER_NEAREST,
        )
        policy_depth = cv2.resize(
            np.asarray(depth),
            self.img_size,
            interpolation=cv2.INTER_NEAREST,
        )
        seg_t = torch.from_numpy(policy_seg).to("cuda:0").float()
        depth_t = torch.from_numpy(policy_depth).to("cuda:0").float()
        with torch.no_grad():
            return self.v_model.get_obs(seg_t.unsqueeze(0), depth_t.unsqueeze(0))[0]

    def _get_action_from_v_output(self, v_output, robot_pos, robot_rot, jaw, goal):
        """Actor query used by live ``_get_action`` and planning-time simulation."""
        robot_pos = self._to_policy_tensor(robot_pos)
        robot_rot = self._to_policy_tensor(robot_rot)
        jaw = self._to_policy_tensor(jaw)
        goal = self._to_policy_tensor(goal)
        if not torch.is_tensor(v_output):
            v_output = self._to_policy_tensor(v_output)
        else:
            v_output = v_output.to(self.device).reshape(-1)

        with torch.no_grad():
            rel_pos = v_output[:3]
            new_pos = robot_pos + rel_pos
            waypoint_pos_rot = v_output[3:]
            o_new = torch.cat([
                robot_pos, robot_rot, jaw,
                new_pos, rel_pos, waypoint_pos_rot
            ])
            o_norm = self.agent.o_norm.normalize(o_new, device=self.device)
            g_norm = self.agent.g_norm.normalize(goal, device=self.device)
            input_tensor = torch.cat((o_norm, g_norm), axis=0).to(torch.float32)
            action = self.agent.actor(input_tensor).cpu().data.numpy().flatten()
        return action

    def _get_action(self, seg, depth, robot_pos, robot_rot, jaw, goal):
        # the pos should be in ecm space
        '''
        input: seg (h,w); depth(h,w); robot_pos 3; robot_rot 3; jaw 1; goal 3
        '''
        v_output = self.encode_visual_obs(seg, depth)
        return self._get_action_from_v_output(v_output, robot_pos, robot_rot, jaw, goal)

    def simulate_policy_step(
        self,
        robot_pos,
        robot_rot,
        jaw,
        goal,
        seg=None,
        depth=None,
        v_output=None,
        clip=None,
    ):
        """One open-loop policy step: same actor/clip/scale as ``run_step``, no I/O.

        Applies the full scaled XYZ once (one policy query), not the live 5 mm
        ``move_cp`` sub-steps. Pass a frozen ``v_output`` to skip ``v_model``.
        Positions and ``goal`` are camera-frame (ECM), matching ``_get_action``.

        Returns ``(new_robot_pos_ecm, action, v_output)``. ``action`` stays in
        policy units; scaling is only used to update position.
        """
        if v_output is None:
            if seg is None or depth is None:
                raise ValueError(
                    "simulate_policy_step needs v_output or both seg and depth"
                )
            v_output = self.encode_visual_obs(seg, depth)

        action = self._get_action_from_v_output(
            v_output, robot_pos, robot_rot, jaw, goal
        )
        action = np.asarray(action, dtype=float).reshape(-1)
        if clip is None:
            clip = bool(getattr(self.player_opts, "clip_action_toward_goal", True))
        if clip:
            action = self.robot_client.clip_action_toward_goal(
                action, robot_pos, goal
            )

        pos = np.asarray(robot_pos, dtype=float).reshape(3)
        scale = 0.01 * float(self.scaling)
        new_pos = pos + action[:3] * scale
        return new_pos, action, v_output

    def current_policy_tip_ecm(self):
        """Policy start pose for open-loop RL planning (not the overlay triangle).

        Live ``run_step`` feeds the actor this ECM tip: command CP → ``rcm2tip``
        → ``cam_T_basePSM``. Planning must start from the same point so the
        stored ``rl_path_psm`` matches what live policy would have commanded.
        """
        robot_pose = read_command_cp(self.p)
        robot_pos = np.array(
            [robot_pose.p[0], robot_pose.p[1], robot_pose.p[2]], dtype=float
        )
        transform_2 = robot_pose.M
        np_m = np.array(
            [
                [transform_2[0, 0], transform_2[0, 1], transform_2[0, 2]],
                [transform_2[1, 0], transform_2[1, 1], transform_2[1, 2]],
                [transform_2[2, 0], transform_2[2, 1], transform_2[2, 2]],
            ]
        )
        tip_psm_pose = np.zeros((4, 4))
        tip_psm_pose[3, 3] = 1
        tip_psm_pose[:3, :3] = np_m
        tip_psm_pose[:3, 3] = robot_pos
        tip_psm_pose = self.robot_client.rcm2tip(tip_psm_pose)
        return np.asarray(
            self.robot_client.convert_pos(tip_psm_pose[:3, 3], self.cam_T_basePSM),
            dtype=float,
        ).reshape(3)

    def simulate_policy_rollout(
        self,
        goal_ecm,
        rcm_goal_psm,
        seg,
        depth,
        start_pos_ecm=None,
        robot_rot=None,
        jaw=None,
        max_step=None,
        basePSM_T_cam=None,
    ):
        """Plan the RL pre-grasp polyline once, without moving the robot.

        Needed so Page 7 can draw and later *play* the same path. Vision is
        encoded once (frozen seg/depth); each step is ``simulate_policy_step``.
        Stops on ``is_success`` vs geometric pre-grasp or ``max_step``.
        Returns ECM + PSM waypoints; execution uses ``rl_path_psm`` only.
        """
        if getattr(self, "agent", None) is None or getattr(self, "v_model", None) is None:
            print(
                f"{viz.status_indicator('warning', 'RL rollout skipped: policy/v_model not loaded')}"
            )
            return None
        if seg is None or depth is None:
            print(
                f"{viz.status_indicator('warning', 'RL rollout skipped: missing frozen seg/depth')}"
            )
            return None

        if start_pos_ecm is None:
            start_pos_ecm = self.current_policy_tip_ecm()
        pos = np.asarray(start_pos_ecm, dtype=float).reshape(3)
        if robot_rot is None:
            robot_rot = np.asarray(
                self.player_opts.init_rotate_ecm, dtype=float
            ).copy()
        if jaw is None:
            jaw = np.array([0.0], dtype=np.float64)
        goal_ecm = np.asarray(goal_ecm, dtype=float).reshape(3)
        rcm_goal = np.asarray(rcm_goal_psm, dtype=float).reshape(3)
        if basePSM_T_cam is None:
            basePSM_T_cam = self.basePSM_T_cam
        if max_step is None:
            try:
                max_step = int(self.player_opts.max_step[self.task])
            except (TypeError, ValueError, KeyError, AttributeError):
                max_step = 10
        max_step = int(max_step)

        # Encode once from the Page 7 snapshot; later steps reuse this v_output.
        v_output = self.encode_visual_obs(seg, depth)
        # Index 0 is the current tip (not a move). Later points are policy steps.
        path_ecm = [pos.copy()]
        path_psm = [
            np.asarray(
                self.robot_client.convert_pos(pos, basePSM_T_cam), dtype=float
            ).reshape(3)
        ]
        reached = False
        steps = 0
        for steps in range(1, max(0, max_step) + 1):
            # One actor query per step; apply the full scaled XYZ (no 5 mm sub-steps).
            pos, _action, v_output = self.simulate_policy_step(
                pos, robot_rot, jaw, goal_ecm, v_output=v_output
            )
            psm = np.asarray(
                self.robot_client.convert_pos(pos, basePSM_T_cam), dtype=float
            ).reshape(3)
            # psm_rot = read_command_cp(self.p).M
            # psm_rot_np = np.array([[psm_rot[0,0], psm_rot[0,1], psm_rot[0,2]],
            #                        [psm_rot[1,0], psm_rot[1,1], psm_rot[1,2]],
            #                        [psm_rot[2,0], psm_rot[2,1], psm_rot[2,2]]])
            # psm_tip = tool_rectify_inverse(psm, self._get_task_tool_offset(), psm_rot_np)
            path_ecm.append(np.asarray(pos, dtype=float).reshape(3).copy())
            path_psm.append(psm)
            # Stop when the simulated tip is close enough to geometric pre-grasp.
            if self.robot_client.is_success(psm, rcm_goal):
                reached = True
                print(f"RL stopped after {steps} policy steps (goal reached)")
                break

        final_psm = path_psm[-1]
        dist_m = float(self.robot_client.goal_distance(final_psm, rcm_goal))
        status = "success" if reached else "warning"
        msg = (
            f"RL open-loop rollout: {steps}/{max_step} steps, "
            f"reached={reached}, final dist={dist_m * 1000:.1f} mm"
        )
        print(viz.status_indicator(status, msg))
        # Execution plays ``rl_path_psm``; overlay converts the same path to camera.
        return {
            "rl_path_ecm": np.asarray(path_ecm, dtype=float),
            "rl_path_psm": np.asarray(path_psm, dtype=float),
            "rl_reached": bool(reached),
            "rl_steps": int(steps),
            "rl_max_step": int(max_step),
            "rl_goal_ecm": goal_ecm.copy(),
            "rl_rcm_goal": rcm_goal.copy(),
        }

    def get_euler_from_matrix(self, mat):
        """
        :param mat: rotation matrix (3*3)
        :return: rotation in 'xyz' euler
        """
        rot = R.from_matrix(mat)
        return rot.as_euler('xyz', degrees=False)
    
    def _convert_depth_to_pointcloud(self, depth_map, mask=None):
        """
        Convert depth map to point cloud using camera intrinsics.
        Depth and masks remain in the native rectified-image coordinate space.
        """
        if not POINTCLOUD_VIZ_AVAILABLE:
            return None
        return convert_depth_to_pointcloud_with_intrinsics(
            depth_map, self.intrinsics_matrix, mask=mask
        )
    
    # def _transform_trajectory_to_camera_frame(self, trajectory):
    #     """Transform trajectory waypoints from RCM frame to camera frame."""
    #     if not hasattr(self, 'cam_T_basePSM'):
    #         print(f"{viz.status_indicator('warning', 'Cannot transform trajectory: cam_T_basePSM not available')}")
    #         if trajectory is not None and len(trajectory) > 0:
    #             return np.array([wp['position'] for wp in trajectory])
    #         return None
    #     return transform_trajectory_to_camera_frame(trajectory, self.cam_T_basePSM)

    @staticmethod
    def _j6_to_j6f_cam(cam_R_j6f, calibrated_pos, tool_offset):
        """Use the shared calibration projection with existing input normalization."""
        cam_R_j6f = np.asarray(cam_R_j6f, dtype=float).reshape(3, 3)
        calibrated_pos = np.asarray(calibrated_pos, dtype=float).reshape(-1)[:3]
        tool_offset = np.asarray(tool_offset, dtype=float).reshape(-1)
        if tool_offset.shape[0] != 3:
            tool_offset = np.zeros(3, dtype=float)
        return calibration_j6_to_j6f_cam(cam_R_j6f, calibrated_pos, tool_offset)

    def _get_task_tool_offset(self):
        """Clip/cadiere tip offset for the current task and installed PSA4 tool type."""
        from utils.tool_offsets import get_task_tool_offset

        return get_task_tool_offset(
            self.player_opts,
            task_name=getattr(self, "task", None),
        )

    def _get_current_arm_kinematic_offset(self, arm_id=None):
        """Resolve the task arm and read its validated live calibration offset."""
        key = arm_id if arm_id is not None else getattr(self, "current_arm_id", None)
        return get_arm_kinematic_offset(self.player_opts, key)

    def _to_execution_space_waypoints(
        self,
        waypoints_cam,
        waypoints_rot,
        task_tool_offset,
        *,
        arm_offset_for_rectify=None,
    ):
        """
        Visualization-only conversion:
        Convert anatomical camera-frame waypoints to the execution-space camera-frame
        points that include tool offset compensation (same logic as tool_rectify).
        """
        if waypoints_cam is None or waypoints_rot is None:
            return waypoints_cam
        if not hasattr(self, "basePSM_T_cam") or not hasattr(self, "cam_T_basePSM"):
            return waypoints_cam
        out = []
        for i, cam_wp in enumerate(waypoints_cam):
            if i >= len(waypoints_rot):
                out.append(np.asarray(cam_wp, dtype=float).reshape(-1)[:3])
                continue
            cam_wp_3 = np.asarray(cam_wp, dtype=float).reshape(-1)[:3]
            if arm_offset_for_rectify is not None:
                cam_wp_3 = cam_wp_3 - np.asarray(arm_offset_for_rectify, dtype=float).reshape(-1)[:3]
            rot_3 = np.asarray(waypoints_rot[i], dtype=float).reshape(3, 3)
            psm_exec = np.asarray(
                tool_rectify(cam_wp_3, self.basePSM_T_cam, task_tool_offset, rot_3),
                dtype=float,
            ).reshape(-1)[:3]
            cam_exec = np.asarray(
                transform_position_rcm_to_camera(psm_exec, self.cam_T_basePSM),
                dtype=float,
            ).reshape(-1)[:3]
            out.append(cam_exec)
        return out

    # @staticmethod
    # def _reconstruct_waypoints_from_current_tip(current_tip_cam, waypoints_cam):
    #     """
    #     Compute Cartesian displacement vectors from current tool tip to each waypoint
    #     and reconstruct absolute waypoints as: current_tip + displacement.
    #     This is visualization-only and helps verify where the tool will go.
    #     """
    #     if current_tip_cam is None or waypoints_cam is None:
    #         return waypoints_cam, None
    #     cur = np.asarray(current_tip_cam, dtype=float).reshape(-1)[:3]
    #     rec = []
    #     disp = []
    #     for wp in waypoints_cam:
    #         w = np.asarray(wp, dtype=float).reshape(-1)[:3]
    #         d = w - cur
    #         disp.append(d)
    #         rec.append(cur + d)
    #     return rec, disp

    def convert_point_to_camera_axis(self, x, y, depth, intrinsics_matrix, offset_x=0, offset_y=0):
        """Convert pixel coordinates (x, y) with depth to 3D camera coordinates."""
        return convert_pixel_to_camera_coords(x, y, depth, intrinsics_matrix, offset_x, offset_y)

    def init_all_arms(self):
        """Page 1: connect each arm in player_opts.psa_num (GUI uses psa2+psa4)."""
        ### init all arms with cool visualization
        viz.print_banner("INITIALIZING ROBOTIC ARMS", 'blue')
        
        arm_connections = {}
        arms_to_init = []
        arm_attrs = {"psa1": "p1", "psa2": "p2", "psa3": "p3", "psa4": "p4"}
        arms_to_init = [arm_id for arm_id in arm_attrs if arm_id in self.player_opts.psa_num]
            
        total_arms = len(arms_to_init)
        
        for i, arm_id in enumerate(arms_to_init):
            print(f"\n{viz.status_indicator('loading', f'Connecting to {arm_id.upper()}...')}")
            
            # Initialize arm proxy.
            proxy = ArmProxy(node_, arm_id)
            setattr(self, arm_attrs[arm_id], proxy)
                
            # Connection loop with spinner
            connection_attempts = 0
            max_attempts = 50
            
            while not proxy.is_connected and connection_attempts < max_attempts:
                print(f"\r{viz.spinning_loader(f'Attempting connection to {arm_id.upper()}')} (attempt {connection_attempts + 1})", end='', flush=True)
                read_command_cp(proxy)
                connection_attempts += 1
                time.sleep(0.1)
                
            if proxy.is_connected:
                # Read arm state
                if arm_id in ['psa1', 'psa2', 'psa4']:
                    proxy.read_rtrk_arm_state()
                    
                arm_connections[arm_id] = True
                print(f"\r{viz.status_indicator('success', f'{arm_id.upper()} connected successfully!')}")
                
                # Show progress
                progress = viz.progress_bar(i + 1, total_arms, "Arms Initialized", "Complete")
                print(progress)
            else:
                arm_connections[arm_id] = False
                print(f"\r{viz.status_indicator('error', f'Failed to connect to {arm_id.upper()}')}")
                
        # Display final arm status table
        viz.print_arm_status(arm_connections)
        
        # Summary
        connected_count = sum(arm_connections.values())
        if connected_count == total_arms:
            print(f"\n{viz.status_indicator('success', f'All {total_arms} arms initialized successfully!')}")
        else:
            print(f"\n{viz.status_indicator('warning', f'{connected_count}/{total_arms} arms connected')}")
        # end edit for csr
    def get_initial_depth(self):
        """One native depth inference shared by preflight and planning."""
        pair = getattr(self, "_init_stereo_pair", None)

        def calculate():
            self.initialization_progress.set("depth", "Calculating target depth...")
            if self.depth_model is None:
                self.depth_service.load_depth_model()
            return self.depth_service.get_depth(pair[0], pair[1])

        return self._initial_depth_cache.get(
            pair, calculate,
            lambda: pair is getattr(self, "_init_stereo_pair", None) and not self._task_cancel_event.is_set(),
        )

    def _initialization_checkpoint(self, stage, message):
        if self._task_cancel_event.is_set():
            return False
        self.initialization_progress.set(stage, message)
        return True

    def init_run(self, arm_id):
        """Initialize one task after GUI target selection.

        Called by ``RuntimeManager._run_task``. Captures stereo data, obtains
        target points, computes depth/segmentation, prepares policy state, and
        builds the trajectory before autonomous motion begins.
        """
        self.current_arm_id = arm_id
        if not self._initialization_checkpoint("capture", "Capturing the stereo frame..."):
            return None
        ### Load the arms, arm_id is psa4 by default
        if arm_id == 'psa1':
            self.p = self.p1
        elif arm_id == 'psa2':
            self.p = self.p2
        elif arm_id == 'psa3':
            self.p = self.p3
        elif arm_id == 'psa4':
            self.p = self.p4

        # Raw command CP for later reset/move_cp. Overlay uses measured_cp_calibrated.
        print(f"Reading initial pose for {arm_id}...")
        initial_pose = read_command_cp(self.p)
        self.initial_pose = initial_pose
        print(f"Initial pose stored for {arm_id}")
        
        self._finished = False
        self.count = 0
        self.depth_img = None
        ### read the left and right images, and rectify them according to the intrinsic parameters
        print(f"{viz.status_indicator('camera', 'Capturing stereo frames for GUI point selection...')}")
        ### the frame1_bgr is the same as rect_frame1. we are assigning different instances
        ### here for easier later point selection and
        depth_frame1, depth_frame2, frame1_bgr = self._capture_rectified_rgb_pair(
            warmup_reads=10,
            refresh_fs=True,
            record_initial=True,
        )
        ### these are rectified frames, not depth frames.
        self._init_stereo_pair = (depth_frame1, depth_frame2)
        if not self._initialization_checkpoint("points", "Waiting for target points..."):
            return None

        ### check what task we are calling.
        is_tissue_task = self.task in ("tissue_demo", "tissue_1", "tissue_2")
        try:
            from visual_parser import camera_utils as _cam_util

            picker_mode = "tissue" if is_tissue_task else "legacy_two_point"
            _cam_util.set_point_picker_ui_mode(picker_mode)
        except Exception:
            _cam_util = None

        print(f"{viz.status_indicator('info', 'Waiting for GUI point selection...')}")
        try:
            point = self._select_goal_points(
                "Goal Selection",
                frame1_bgr,
            )
        finally:
            if _cam_util is not None:
                try:
                    _cam_util.set_point_picker_ui_mode("legacy_two_point")
                except Exception:
                    pass

        if point is None:
            mark_point_selection_cancelled(self.task, source="VisPlayer.init_run")
            print(f"{viz.status_indicator('warning', 'Task point selection cancelled or empty.')}")
            return None
        ### once prompts are made, we initialize the task. 
        mark_point_selection_submitted(self.task, len(point), source="VisPlayer.init_run")
        submitted_points = point  # Keep the original list when tissue generates another prompt.
        frame1 = depth_frame1
        frame2 = depth_frame2
        self.point = point

        raw_height, raw_width = frame1.shape[:2]
        policy_width, policy_height = self.img_size
        raw_pixel_scale = min(
            raw_width / float(policy_width),
            raw_height / float(policy_height),
        )
        default_sample_radius_px = max(1, int(round(25 * raw_pixel_scale)))
        try:
            from visual_parser.camera_utils import get_last_sample_radius_px

            self.tissue_sample_radius_px = int(
                get_last_sample_radius_px(default=default_sample_radius_px)
            )
        except Exception:
            self.tissue_sample_radius_px = default_sample_radius_px

        ### Vessel specific points
        if self.task == "vessel":
            self.object_point = point[0]
            self.assist_point = point[1]
            self.place_point = point[1]

        ### Tissue specific points
        else:
            self.object_point = point[0]
            if is_tissue_task and len(point) == 1:
                frame_height, frame_width = frame1.shape[:2]
                point_x, point_y = map(int, self.object_point[:2])
                sample_radius = max(
                    int(round(8 * raw_pixel_scale)),
                    min(int(round(120 * raw_pixel_scale)), self.tissue_sample_radius_px),
                )
                negative_x = min(frame_width - 1, point_x + sample_radius)
                negative_y = min(frame_height - 1, max(0, point_y))
                self.place_point = [negative_x, negative_y]
                self.point = [self.object_point, self.place_point]
                point = self.point
                print(
                    viz.status_indicator(
                        "info",
                        "Tissue: auto-generated negative prompt point at "
                        f"({negative_x},{negative_y}), sample_radius={sample_radius}px",
                    )
                )
            else:
                self.place_point = point[1]

        ### load the depth model
        if not self._initialization_checkpoint("models", "Preparing depth and trajectory models..."):
            return None
        if self.depth_model is None:
            self.depth_service.load_depth_model()
        ### load the RL policy model
        policy_path = model_assets_dir() / "policy" / self.player_opts.policy_file[self.task]
        self._load_policy_model(filepath=policy_path)
        if not self._initialization_checkpoint("segmentation_model", "Preparing segmentation..."):
            return None
        
        ### load the segmentation model
        uses_sam2s = self.segmentation_service.uses_sam2s_segmentation()
        if uses_sam2s:
            self.segmentation_service.load_sam2s()
        else:
            self.segmentation_service.load_fastsam()

        # Keep depth in the native rectified-image coordinate space. It is
        # resized only at the visual-policy boundary in encode_visual_obs().
        self.depth_img = self.get_initial_depth()
        if not self._initialization_checkpoint("segmentation", "Segmenting the target..."):
            return None

        os.makedirs(self.player_opts.save_dir, exist_ok=True)
        for subfolder in ("frame1", "frame2", "depth", "seg"):
            os.makedirs(os.path.join(self.player_opts.save_dir, subfolder), exist_ok=True)

        export_dir = getattr(self.player_opts, "sam2s_export_dir", None) or os.path.join(
            self.player_opts.save_dir,
            "sam2s_init",
        )
        if self.segmentation_service.seg_backend_norm() == "sam2s_file":
            if self.player_opts.multiple_prompt:
                export_points = [[float(p[0]), float(p[1])] for p in point]
            else:
                export_points = [
                    [float(self.object_point[0]), float(self.object_point[1])],
                    [float(self.place_point[0]), float(self.place_point[1])],
                ]
            export_sam2s_init_snapshot(
                frame1,
                export_dir=export_dir,
                points=export_points,
                labels=[1] + [0] * (len(export_points) - 1),
                obj_id=1,
            )

        if self.player_opts.multiple_prompt:
            if uses_sam2s:
                seg = self.segmentation_service.seg_with_sam2s_multiP(frame1, point)
            else:
                seg = self.segmentation_service.seg_with_fastsam_multiP(frame1, point)
        elif uses_sam2s:
            seg = self.segmentation_service.seg_with_sam2s(
                frame1,
                self.object_point,
                self.place_point,
            )
        else:
            seg = self.segmentation_service.seg_with_fastsam(
                frame1,
                self.object_point,
                self.place_point,
            )

        seg = np.asarray(seg, dtype=bool).astype(np.uint8)
        if not self._initialization_checkpoint("planning", "Calculating the trajectory..."):
            return None
        if seg.shape[:2] != self.depth_img.shape[:2]:
            seg = cv2.resize(
                seg,
                (self.depth_img.shape[1], self.depth_img.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        # if self.player_opts.add_seg_MarkovNoise:
        #     seg = add_seg_MarkovNoise_random(
        #         seg,
        #         self.player_opts.Markov_T,
        #         self.player_opts.Markov_theta1,
        #         self.player_opts.Markov_theta2,
        #         self.player_opts.Markov_theta3,
        #     ).astype(np.uint8)
        # plt.imsave(os.path.join(self.player_opts.save_dir, f"seg_{self.count}.png"), seg)
        # np.save(os.path.join(self.player_opts.save_dir, f"seg_{self.count}.npy"), seg)

        self.latest_frame1 = frame1.copy()
        self.latest_frame2 = frame2.copy()
        self.latest_depth_img = self.depth_img.copy()
        self.latest_seg_img = seg.copy()
        session_records.save_initial_snapshot(self, submitted_points)

        goal_x, goal_y = map(int, self.object_point[:2])
        goal_depth = self.depth_img[goal_y, goal_x]

        if bool(getattr(self.player_opts, "use_calibrated_function", False)):
            cam_T_basePSM_raw = compute_cam_T_rcmtool(
                proxy_tool=self.p,
                proxy_ecm=self.p2,
            )
        else:
            psm_pose = read_command_cp(self.p)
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
            self.p.read_pose_twist_jaw()
            tip_pos = self.p.pose.p
            tip_rot = self.p.pose.M
            tip_pose_psm = np.array(
                [
                    [tip_rot[0, 0], tip_rot[0, 1], tip_rot[0, 2], tip_pos[0]],
                    [tip_rot[1, 0], tip_rot[1, 1], tip_rot[1, 2], tip_pos[1]],
                    [tip_rot[2, 0], tip_rot[2, 1], tip_rot[2, 2], tip_pos[2]],
                    [0, 0, 0, 1],
                ]
            )
            cam_T_basePSM_raw = tip_pose_psm @ np.linalg.inv(rcm_pose_psm)
        self.cam_T_basePSM = cam_T_basePSM_raw
        self.basePSM_T_cam = np.linalg.inv(self.cam_T_basePSM)

        self.goal = self.convert_point_to_camera_axis(
            goal_x,
            goal_y,
            goal_depth,
            self.intrinsics_matrix,
            self.player_opts.goal_offset_x[self.task],
            self.player_opts.goal_offset_y[self.task],
        )
        self.rcm_goal = self.robot_client.convert_pos(self.goal, self.basePSM_T_cam)

        print("\n" + "=" * 70)
        print("NAVIGATION GOAL")
        print("=" * 70)
        print(f"  Pixel coords (native {raw_width}x{raw_height}): ({goal_x}, {goal_y})")
        print(f"  Depth: {goal_depth:.6f} m")
        print(
            f"  Task offsets: X={self.player_opts.goal_offset_x[self.task]}, "
            f"Y={self.player_opts.goal_offset_y[self.task]}, "
            f"Z={self.player_opts.goal_offset_z[self.task]}"
        )
        print(
            "  3D Position (camera frame): "
            f"[{self.goal[0]:+.6f}, {self.goal[1]:+.6f}, {self.goal[2]:+.6f}]"
        )
        print("=" * 70 + "\n")
        print("Selected Goal ecm: ", self.goal)
        print("Selected Goal rcm: ", self.rcm_goal)

        # self.R_z = calculate_average_gradient(
        #     seg,
        #     self.object_point,
        #     default_sample_radius_px,
        # )
        self.manipulation_service.create_manipulator(arm_id)

        mark_trajectory_preview(self.task, "requested", source="VisPlayer.init_run")
        print(
            viz.status_indicator(
                "info",
                "GUI web mode: rendering the 2D trajectory preview for Page 7.",
            )
        )

        if bool(getattr(self.player_opts, "use_calibrated_function", False)):
            cam_T_tool_raw = compute_cam_T_tool(proxy_tool=self.p, proxy_ecm=self.p2)
        else:
            self.p.read_pose_twist_jaw()
            cam_T_tool_raw = np.eye(4, dtype=np.float64)
            cam_T_tool_raw[:3, :3] = np.array(
                [
                    [self.p.pose.M[row, column] for column in range(3)]
                    for row in range(3)
                ],
                dtype=np.float64,
            )
            cam_T_tool_raw[:3, 3] = np.array(
                [self.p.pose.p[index] for index in range(3)], dtype=np.float64
            )
        cam_T_tool = cam_T_tool_raw
        cam_pos = cam_T_tool[:3, 3]
        cam_rot = cam_T_tool[:3, :3]

        raw_tool_pos_cam = np.array([cam_pos[0], cam_pos[1], cam_pos[2]], dtype=float)
        tool_pos_cam = raw_tool_pos_cam + self._get_current_arm_kinematic_offset()
        tool_rot_matrix = np.array(
            [
                [cam_rot[0, 0], cam_rot[0, 1], cam_rot[0, 2]],
                [cam_rot[1, 0], cam_rot[1, 1], cam_rot[1, 2]],
                [cam_rot[2, 0], cam_rot[2, 1], cam_rot[2, 2]],
            ]
        )
        tool_tip_pos_cam = self._j6_to_j6f_cam(
            tool_rot_matrix,
            tool_pos_cam,
            self._get_task_tool_offset(),
        )

        wp_result = self.manipulator.calculate_task_waypoints(
            task_name=self.task,
            object_point=self.object_point,
            depth_img=self.depth_img,
            basePSM_T_cam=self.basePSM_T_cam,
            assist_point=getattr(self, "assist_point", None),
            place_point=getattr(self, "place_point", None),
            apply_kinematic_offset=True,
            current_tool_tip_cam=tool_tip_pos_cam,
            seg_img=seg,
            sample_radius_px=getattr(self, "tissue_sample_radius_px", None),
            rl_policy=self.agent,
            vismodel=self.v_model,
        )

        if (
            not isinstance(wp_result, tuple)
            or len(wp_result) not in (2, 3, 4)
            or wp_result[0] is None
        ):
            mark_trajectory_preview(self.task, "rejected", source="VisPlayer.init_run")
            print(
                viz.status_indicator(
                    "warning",
                    "Waypoint calculation failed (degenerate region or invalid result). "
                    "Returning to menu.",
                )
            )
            return None

        if not self._initialization_checkpoint("reachability", "Checking trajectory reachability..."):
            return None
        waypoints_cam, waypoints_rot = wp_result[:2]
        positions_to_check = wp_result[2] if len(wp_result) >= 3 else None
        rl_waypoints_cam = wp_result[3] if len(wp_result) == 4 else None
        if rl_waypoints_cam:
            rl_waypoints_cam[0] = np.asarray(tool_tip_pos_cam, dtype=float).copy()

        session_records.save_plan(self, initial_tip_cam=tool_tip_pos_cam, initial_tool_cam=cam_T_tool,
                                  waypoints_cam=waypoints_cam, waypoint_rotations_cam=waypoints_rot,
                                  rl_waypoints_cam=rl_waypoints_cam)

        all_reachable = True
        failed_positions = []
        if positions_to_check:
            all_reachable, failed_positions = self.manipulator.check_all_positions_reachable(
                positions_to_check,
                enforce_step_distance=False,
            )
        if self.task == "tissue_demo":
            tissue_plan = self.manipulator.get_planned_trajectory("tissue_demo") or {}
            shaft_angle = tissue_plan.get("tissue_shaft_angle_deg")
            shaft_failed_positions = list(
                tissue_plan.get("tissue_shaft_failed_waypoints") or []
            )
            shaft_limit = float(
                tissue_plan.get(
                    "tissue_shaft_angle_limit_deg",
                    self.player_opts.tissue_shaft_angle_limit_deg,
                )
            )
            if shaft_failed_positions or (
                shaft_angle is not None and float(shaft_angle) > shaft_limit
            ):
                all_reachable = False
                failed_positions.extend(
                    name for name in shaft_failed_positions if name not in failed_positions
                )
        if self.task == "vessel":
            vessel_plan = self.manipulator.get_planned_trajectory("vessel") or {}
            shaft_angle = vessel_plan.get("vessel_shaft_angle_deg")
            shaft_failed_positions = list(
                vessel_plan.get("vessel_shaft_failed_waypoints") or []
            )
            shaft_limit = float(
                vessel_plan.get(
                    "vessel_shaft_angle_limit_deg",
                    self.player_opts.vessel_shaft_angle_limit_deg,
                )
            )
            if shaft_failed_positions or (
                shaft_angle is not None and float(shaft_angle) > shaft_limit
            ):
                all_reachable = False
                failed_positions.extend(
                    name for name in shaft_failed_positions if name not in failed_positions
                )

        
        preview_frame1 = frame1
        preview_intrinsics = self.intrinsics_matrix
        preview_distortion = None

        try:
            if all_reachable:
                self.play_wav_file(os.path.join(_vppv_dir, "interactable_voice", "IHavePlannedTheTrajectoryWaiting.mp3"), block=False)
            else:
                self.play_wav_file(os.path.join(_vppv_dir, "interactable_voice", "target_pose_unreachable.mp3"), block=False)
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"[TRAJECTORY_AUDIO] Waiting audio unavailable: {exc}")
        if not self._initialization_checkpoint("preview", "Preparing trajectory and 3D previews..."):
            return None
        preview_result = visualize_waypoints_2d(
            color_img=preview_frame1,
            intrinsics_matrix=preview_intrinsics,
            distortion_coeffs=preview_distortion,
            waypoints_cam_frame=waypoints_cam,
            waypoints_rotations=waypoints_rot,
            tool_position_cam=tool_tip_pos_cam,
            window_name=f"{self.task.capitalize()} Task - 2D Trajectory Preview",
            task_type=self.task,
            failed_positions=failed_positions,
            rl_waypoints_cam_frame=rl_waypoints_cam,
        )
        if preview_result is None:
            mark_trajectory_preview(self.task, "rejected", source="VisPlayer.init_run")
            print(
                viz.status_indicator(
                    "warning",
                    "Trajectory visualization rejected; returning to point selection.",
                )
            )
            return None

        if not all_reachable:
            raise RuntimeError(
                "Workspace limit reached during task initialization. "
                f"Unreachable positions: {', '.join(failed_positions)}"
            )

        mark_trajectory_preview(self.task, "completed", source="VisPlayer.init_run")
        print(viz.status_indicator("success", "2D trajectory visualization confirmed"))
        try:
            self.play_wav_file(os.path.join(_vppv_dir, "interactable_voice", "ConfirmedExecuting.mp3"), block=True)
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"[TRAJECTORY_AUDIO] Confirmation audio unavailable: {exc}")
        return frame1
        #player=VisPlayer()

    #     start_time = time.time()
    #     self.count+=1
        
    #     # Cool step visualization
    #     # viz.print_task_progress(self.task, self.count, self.player_opts.max_step[self.task], "Processing vision and depth")
    #     print(f"{viz.status_indicator('info', f'Step {self.count} - Processing frame data...')}")
    #     #time.sleep(2)

    #     frame1, frame2, _ = self._capture_rectified_rgb_pair(warmup_reads=0, refresh_fs=False)
    #     '''
    #     plt.imsave( os.path.join(self.player_opts.save_dir,'frame1_{}_ori.png'.format(self.count)),frame1)
    #     plt.imsave( os.path.join(self.player_opts.save_dir,'frame2_{}_ori.png'.format(self.count)),frame2)
    #     '''
    #     #print(frame1)
    #     '''
    #     if self.player_opts.use_blur:

    #         frame1=gaussian_blur(frame1)#add_gaussian_noise(frame1, 0.3)
    #         frame2=gaussian_blur(frame2)#add_gaussian_noise(frame2, 0.3)
    #     '''
    #     print(f"{viz.status_indicator('camera', 'Computing stereo depth...')}")
    #     depth=self.depth_service.get_depth(frame1, frame2)

    #     depth=cv2.resize(depth, self.img_size, interpolation=cv2.INTER_NEAREST)
        
    #     #print(frame1.shape)
    #     target_depth = depth[self.object_point[1]][self.object_point[0]]
    #     print(f"{viz.status_indicator('info', f'Depth at target: {target_depth:.3f}m')}")
    #     np.save(os.path.join(self.player_opts.save_dir,'depth_{}.npy'.format(self.count)),depth)
        
    #     plt.imsave(os.path.join(self.player_opts.save_dir,'pred_depth_{}.png'.format(self.count)),depth)
        

    #     frame1=cv2.resize(frame1, self.img_size)
    #     frame2=cv2.resize(frame2, self.img_size)

        
        
        
    #     bn = self.segmentation_service.seg_backend_norm()
    #     if bn == "sam2s_remote":
    #         model_name = "SAM2S (remote)"
    #     elif bn == "sam2s_file":
    #         model_name = "SAM2S (file agent)"
    #     else:
    #         model_name = "FastSAM"
    #     print(f"{viz.status_indicator('target', f'Running {model_name} segmentation...')}")
    #     if self.player_opts.multiple_prompt:
    #         if self.segmentation_service.uses_sam2s_segmentation():
    #             seg = self.segmentation_service.seg_with_sam2s_multiP(frame1, self.point)
    #         else:
    #             seg = self.segmentation_service.seg_with_fastsam_multiP(frame1, self.point)
    #     else:
    #         if self.segmentation_service.uses_sam2s_segmentation():
    #             seg = self.segmentation_service.seg_with_sam2s(frame1, self.object_point, self.place_point)
    #         else:
    #             seg = self.segmentation_service.seg_with_fastsam(frame1, self.object_point, self.place_point)

    #     seg=np.array(seg==True).astype(int)
    #     timestamp = time.strftime("%Y%m%d_%H%M%S")
    #     plt.imsave( os.path.join(self.player_opts.save_dir,'frame1',f'frame1_{timestamp}.png'),frame1)
    #     plt.imsave( os.path.join(self.player_opts.save_dir,'frame2',f'frame2_{timestamp}.png'),frame2)
    #     plt.imsave(os.path.join(self.player_opts.save_dir, 'depth', f'depth_{timestamp}.png'), depth)
    #     plt.imsave(os.path.join(self.player_opts.save_dir, 'seg', f'seg_{timestamp}.png'), seg)
    #     np.save(os.path.join(self.player_opts.save_dir, 'depth', f'depth_{timestamp}.npy'), depth)
    #     np.save(os.path.join(self.player_opts.save_dir, 'seg', f'seg_{timestamp}.npy'), seg)
        
    #     # Store latest frame1 for point cloud visualization
    #     self.latest_frame1 = frame1.copy()
    #     if player_opts.add_seg_MarkovNoise:
    #         seg=add_seg_MarkovNoise_random(seg, player_opts.Markov_T, player_opts.Markov_theta1, player_opts.Markov_theta2, player_opts.Markov_theta3)
    #     # np.save(os.path.join(self.player_opts.save_dir,'seg_{}.npy'.format(self.count)),seg)
        
    #     # plt.imsave(os.path.join(self.player_opts.save_dir,'seg_{}.png'.format(self.count)),seg)
        
    #     # Count segmented pixels for feedback
    #     seg_pixels = np.sum(seg)
    #     print(f"{viz.status_indicator('success', f'Segmentation complete - {seg_pixels} pixels detected')}")
    #     #exit()
    #     print(f"{viz.status_indicator('robot', 'Reading current robot pose...')}")
    #     robot_pose=read_command_cp(self.p)
    #     robot_pos=robot_pose.p
    #     robot_pos=np.array([robot_pos[0],robot_pos[1],robot_pos[2]])
    #     pre_robot_pos=np.array([robot_pos[0],robot_pos[1],robot_pos[2]])
        
    #     # Show position tracking
    #     distance = self.robot_client.goal_distance(pre_robot_pos, self.rcm_goal)
    #     viz.print_position_tracking(pre_robot_pos, self.rcm_goal, distance)
    #     # can be replaced with robot_pose.M.GetRPY()
    #     # start
    #     transform_2=robot_pose.M
    #     np_m=np.array([[transform_2[0,0], transform_2[0,1], transform_2[0,2]],
    #                         [transform_2[1,0], transform_2[1,1], transform_2[1,2]],
    #                         [transform_2[2,0], transform_2[2,1], transform_2[2,2]]])
        
    #     tip_psm_pose=np.zeros((4,4))
        
    #     tip_psm_pose[3,3]=1
    #     tip_psm_pose[:3,:3]=np_m
    #     tip_psm_pose[:3,3]=robot_pos
    #     #print('tip_psm_pose before: ',tip_psm_pose)
    #     tip_psm_pose=self.robot_client.rcm2tip(tip_psm_pose)
    #     #print('tip_psm_pose aft: ',tip_psm_pose)
        
    #     np_m=tip_psm_pose[:3,:3]
    #     robot_pos=tip_psm_pose[:3,3]
    #     #print("pre action pos tip rcm: ",robot_pos)


    #     #robot_rot=np_m
    #     robot_rot=self.get_euler_from_matrix(np_m)
    #     robot_rot=self.robot_client.convert_rot(robot_rot, self.cam_T_basePSM)
    #     robot_rot=self.get_euler_from_matrix(robot_rot)
    #     robot_pos=self.robot_client.convert_pos(robot_pos,self.cam_T_basePSM)
    #     #print("pre action pos tip ecm: ",robot_pos)
    #     # end

    #     jaw=np.array([0.0]).astype(np.float64)
    #     # edit for csr
    #     # if you need the jaw value, uncomment the next line
    #     # jaw=[np.array(self.p.measured_jp())[6]-0.5]
        
    #     # edit for csr end
        
    #     robot_rot = self.player_opts.init_rotate_ecm.copy()
    #     print(f"{viz.status_indicator('loading', 'Computing next action with AI policy...')}")
    #     action=self._get_action(seg, depth ,robot_pos, robot_rot, jaw, self.goal)
        
    #     # Display action with nice formatting
    #     action_str = f"[{action[0]:6.3f}, {action[1]:6.3f}, {action[2]:6.3f}, {action[3]:6.3f}]"
    #     print(f"{viz.status_indicator('success', f'Action computed: {action_str}')}")

    #     action = np.asarray(action, dtype=float).reshape(-1)
    #     if bool(getattr(self.player_opts, "clip_action_toward_goal", True)):
    #         action = self.robot_client.clip_action_toward_goal(
    #             action, robot_pos, self.goal
    #         )
        
    #     # edit for csr
    #     # PSM2_rotate=self.player_opts.rotation
        
    #     execution_time = time.time()-start_time
    #     print(f"{viz.status_indicator('info', f'Step execution time: {execution_time:.2f}s')}")

    #     # Split the policy action by a fixed metric step size, not a constant
    #     # number of chunks. Larger actions take more sub-steps.
    #     scaled_delta = action[:3] * 0.01 * float(self.scaling)
    #     distance_m = float(np.linalg.norm(scaled_delta))
    #     step_size_m = max(1e-6, float(getattr(self, "action_step_size", 0.005)))
    #     n_steps = max(1, int(np.ceil(distance_m / step_size_m)))
    #     action_split = action / float(n_steps)
    #     print(
    #         viz.status_indicator(
    #             "info",
    #             f"Policy action split: distance={distance_m*1000:.1f} mm, "
    #             f"step_size={step_size_m*1000:.1f} mm, n_steps={n_steps}",
    #         )
    #     )

    #     for i in range(n_steps):
    #         robot_pos, curr_robot_pos = self.robot_client.perform_action(
    #             action_split,
    #             robot_pos,
    #             np_m,
    #             i,
    #             action_len=n_steps,
    #         )

    #     return self.manipulation_service.check_finished(curr_robot_pos, self.depth_img, seg)

    def run_step(self):
        """Perform one live vision/policy motion step as an execution fallback."""
        if self._finished:
            return True

        try:
            max_step = int(self.player_opts.max_step[self.task])
        except (TypeError, ValueError, KeyError, AttributeError):
            max_step = None
        if max_step is not None and self.count >= max_step:
            self._finished = True
            return True

        start_time = time.time()
        self.count += 1
        print(
            viz.status_indicator(
                "info",
                f"Step {self.count} - Processing frame data...",
            )
        )

        depth_frame1, depth_frame2, _ = self._capture_rectified_rgb_pair(
            warmup_reads=0,
            refresh_fs=False,
        )
        print(viz.status_indicator("camera", "Computing stereo depth..."))
        depth = self.depth_service.get_depth(depth_frame1, depth_frame2)

        target_x, target_y = map(int, self.object_point[:2])
        target_depth = depth[target_y, target_x]
        print(viz.status_indicator("info", f"Depth at target: {target_depth:.3f}m"))
        np.save(
            os.path.join(self.player_opts.save_dir, f"depth_{self.count}.npy"),
            depth,
        )
        plt.imsave(
            os.path.join(self.player_opts.save_dir, f"pred_depth_{self.count}.png"),
            depth,
        )

        frame1 = depth_frame1
        frame2 = depth_frame2
        backend = self.segmentation_service.seg_backend_norm()
        model_name = {
            "sam2s_remote": "SAM2S (remote)",
            "sam2s_file": "SAM2S (file agent)",
        }.get(backend, "FastSAM")
        print(viz.status_indicator("target", f"Running {model_name} segmentation..."))

        uses_sam2s = self.segmentation_service.uses_sam2s_segmentation()
        if self.player_opts.multiple_prompt:
            if uses_sam2s:
                seg = self.segmentation_service.seg_with_sam2s_multiP(frame1, self.point)
            else:
                seg = self.segmentation_service.seg_with_fastsam_multiP(frame1, self.point)
        elif uses_sam2s:
            seg = self.segmentation_service.seg_with_sam2s(
                frame1,
                self.object_point,
                self.place_point,
            )
        else:
            seg = self.segmentation_service.seg_with_fastsam(
                frame1,
                self.object_point,
                self.place_point,
            )
        seg = np.asarray(seg, dtype=bool).astype(np.uint8)
        if seg.shape[:2] != depth.shape[:2]:
            seg = cv2.resize(
                seg,
                (depth.shape[1], depth.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        plt.imsave(os.path.join(self.player_opts.save_dir, "frame1", f"frame1_{timestamp}.png"), frame1)
        plt.imsave(os.path.join(self.player_opts.save_dir, "frame2", f"frame2_{timestamp}.png"), frame2)
        plt.imsave(os.path.join(self.player_opts.save_dir, "depth", f"depth_{timestamp}.png"), depth)
        plt.imsave(os.path.join(self.player_opts.save_dir, "seg", f"seg_{timestamp}.png"), seg)
        np.save(os.path.join(self.player_opts.save_dir, "depth", f"depth_{timestamp}.npy"), depth)
        np.save(os.path.join(self.player_opts.save_dir, "seg", f"seg_{timestamp}.npy"), seg)

        self.latest_frame1 = frame1.copy()
        self.latest_frame2 = frame2.copy()
        self.latest_depth_img = depth.copy()
        self.latest_seg_img = seg.copy()
        if self.player_opts.add_seg_MarkovNoise:
            seg = add_seg_MarkovNoise_random(
                seg,
                self.player_opts.Markov_T,
                self.player_opts.Markov_theta1,
                self.player_opts.Markov_theta2,
                self.player_opts.Markov_theta3,
            ).astype(np.uint8)

        print(
            viz.status_indicator(
                "success",
                f"Segmentation complete - {int(np.sum(seg))} pixels detected",
            )
        )
        print(viz.status_indicator("robot", "Reading current robot pose..."))
        robot_pose = read_command_cp(self.p)
        robot_pos = np.array(
            [robot_pose.p[0], robot_pose.p[1], robot_pose.p[2]],
            dtype=float,
        )
        distance = self.robot_client.goal_distance(robot_pos, self.rcm_goal)
        viz.print_position_tracking(robot_pos, self.rcm_goal, distance)

        measured_rotation = robot_pose.M
        rotation_matrix = np.array(
            [
                [measured_rotation[0, 0], measured_rotation[0, 1], measured_rotation[0, 2]],
                [measured_rotation[1, 0], measured_rotation[1, 1], measured_rotation[1, 2]],
                [measured_rotation[2, 0], measured_rotation[2, 1], measured_rotation[2, 2]],
            ]
        )
        tip_psm_pose = np.eye(4)
        tip_psm_pose[:3, :3] = rotation_matrix
        tip_psm_pose[:3, 3] = robot_pos
        tip_psm_pose = self.robot_client.rcm2tip(tip_psm_pose)
        rotation_matrix = tip_psm_pose[:3, :3]
        robot_pos = self.robot_client.convert_pos(
            tip_psm_pose[:3, 3],
            self.cam_T_basePSM,
        )

        robot_rotation = self.player_opts.init_rotate_ecm.copy()
        jaw = np.array([0.0], dtype=np.float64)
        print(viz.status_indicator("loading", "Computing next action with AI policy..."))
        action = np.asarray(
            self._get_action(seg, depth, robot_pos, robot_rotation, jaw, self.goal),
            dtype=float,
        ).reshape(-1)
        print(
            viz.status_indicator(
                "success",
                f"Action computed: [{action[0]:6.3f}, {action[1]:6.3f}, "
                f"{action[2]:6.3f}, {action[3]:6.3f}]",
            )
        )
        if bool(getattr(self.player_opts, "clip_action_toward_goal", True)):
            action = self.robot_client.clip_action_toward_goal(
                action,
                robot_pos,
                self.goal,
            )

        print(
            viz.status_indicator(
                "info",
                f"Step execution time: {time.time() - start_time:.2f}s",
            )
        )
        scaled_delta = action[:3] * 0.01 * float(self.scaling)
        distance_m = float(np.linalg.norm(scaled_delta))
        step_size_m = max(1e-6, float(getattr(self, "action_step_size", 0.005)))
        substep_count = max(1, int(np.ceil(distance_m / step_size_m)))
        action_split = action / float(substep_count)
        print(
            viz.status_indicator(
                "info",
                f"Policy action split: distance={distance_m * 1000:.1f} mm, "
                f"step_size={step_size_m * 1000:.1f} mm, n_steps={substep_count}",
            )
        )

        current_robot_pos = robot_pos
        for step_index in range(substep_count):
            robot_pos, current_robot_pos = self.robot_client.perform_action(
                action_split,
                robot_pos,
                rotation_matrix,
                step_index,
                action_len=substep_count,
            )

        return self.manipulation_service.check_finished(
            current_robot_pos,
            self.depth_img,
            seg,
        )

if __name__=="__main__":
    #lock = threading.Lock()
    from config.runtime_options import player_opts

    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=False, default=None, type=str, help="choose from 'gauze', 'vessel','tissue','voice','calibration'")
    args = parser.parse_args()
    
    ui_service = UIService(viz)
    ui_service.show_startup()
    time.sleep(0.5)
    
    player=VisPlayer(player_opts)
    
    ui_service.show_startup_complete()
    time.sleep(1)

    voice_stop_event = threading.Event()
    image_save_stop_event = threading.Event()
    image_save_pause_event = threading.Event()  # For pausing during tasks/tracking

    voice_thread = threading.Thread(
        target=lambda: moved_voice_assistant_loop(
            player=player,
            viz=viz,
            voice_stop_event=voice_stop_event,
            handle_voice_command_fn=lambda text, **kwargs: moved_handle_voice_command(player, viz, text, **kwargs),
        ),
        name="VoiceAssistant",
        daemon=True,
    )
    voice_thread.start()
    
    # Start continuous image saving thread
    image_save_thread = threading.Thread(
        target=lambda: utils_continuous_image_saving_loop(
            player_opts=player_opts,
            stop_event=image_save_stop_event,
            pause_event=image_save_pause_event,
            viz=viz,
            config_path=os.path.join(os.path.dirname(__file__), 'config', 'config.yaml'),
            player_instance=player,
        ),
        name="ImageSaving",
        daemon=True,
    )
    image_save_thread.start()
    print(f"{viz.status_indicator('success', 'Continuous image saving started')}")

    try:
        while True:
            if args.task is None:
                choice = viz.show_main_menu_and_get_choice()
            else:
                task_map = {
                    "aspiration": "1",
                    "gauze": "2",
                    "tissue": "3",
                    "tissue_demo": "3",
                    "vessel": "4",
                    "calibration": "5",
                    "calibration_center": "7",
                }
                mapped_choice = task_map.get(args.task)
                if mapped_choice is None:
                    info_msg = f'Task "{args.task}" not recognized for auto-selection. Showing menu...'
                    print(viz.status_indicator('info', info_msg))
                    choice = viz.show_main_menu_and_get_choice()
                else:
                    choice = mapped_choice
                args.task = None  # only preselect once, then show menu next iterations

            if choice == "5":
                handle_choice_6_calibration(
                    player,
                    viz,
                    image_save_pause_event,
                    test_calibration_realtime_readapi_n,
                    save_kinematic_offset_to_config,
                )
                continue
            elif choice == "6":
                handle_choice_8_read_pose(player, viz, read_current_tool_pose, node_)
                continue
            elif choice == "7":
                handle_choice_9_calibration_center(
                    player,
                    viz,
                    image_save_pause_event,
                    test_calibration_realtime_readapi_n,
                    save_kinematic_offset_to_config,
                )
                continue
            elif choice == "8":
                print(f"{viz.status_indicator('info', 'Shutting down...')}")
                break
            else:
                handle_task_execution_choice(
                    player=player,
                    viz=viz,
                    ui_service=ui_service,
                    image_save_pause_event=image_save_pause_event,
                    choice=choice,
                )
                continue
    finally:
        voice_stop_event.set()
        image_save_stop_event.set()
        voice_thread.join(timeout=5.0)
        image_save_thread.join(timeout=5.0)
        print(f"{viz.status_indicator('info', 'All threads stopped')}")
        # Optional: single-point camera cleanup if needed
        try:
            if 'player' in locals():
                if getattr(player, "cap_0", None) is not None:
                    player.cap_0.release()
                if getattr(player, "cap_2", None) is not None:
                    player.cap_2.release()
        except Exception:
            pass

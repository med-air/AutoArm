import numpy as np
from easydict import EasyDict as edict 
import os
import datetime
from csrk.arm_proxy import ArmProxy
from csrk.node import Node
# import PyCSR
import importlib.util

from config.camera_sources import (
    CAMERA_CALIBRATION_PROFILE,
    CAMERA_FRAME_SIZE,
    LEFT_CAMERA_SOURCE,
    RIGHT_CAMERA_SOURCE,
)
from config.camera_identity import (
    CAMERA_SERIAL_ENV,
    CameraNotCalibratedError,
    configure_camera_calibration,
    resolve_camera_calibration_dir,
)

# ========================================
# Camera Configuration
# ========================================
# Keep the connected hardware identity; calibration selection is configured
# separately with CAMERA_CALIBRATION_DIR in config/camera_sources.py.
CAMERA_SN = os.environ.get(CAMERA_SERIAL_ENV) or configure_camera_calibration()
CAMERA_ZOOM = '1-0'

# ========================================
# Load Camera Parameters Directly from Camera Folder
# ========================================
CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
VPPV_DIR = os.path.abspath(os.path.join(CONFIG_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(VPPV_DIR, ".."))
# Use the same configured session that startup validates.
CAMERA_DIR = resolve_camera_calibration_dir(CAMERA_SN, CAMERA_ZOOM)
print(f"[CAMERA_CALIBRATION] Loading parameters and YAML from {CAMERA_DIR}", flush=True)

# Load camera parameters from camera folder.
# Exact filenames only (never camera_params* / any-yaml wildcards — those can
# latch onto n4/test variants and look "valid" for the wrong calibration):
# The recording/calibration pipeline writes camera_params.py beside its YAML.
camera_params_path = None
camera_param_candidates = [
    os.path.join(CAMERA_DIR, "camera_params.py"),
]

for cand in camera_param_candidates:
    if os.path.isfile(cand):
        camera_params_path = cand
        break

if camera_params_path is None:
    raise CameraNotCalibratedError(
        f"Calibration directory {CAMERA_DIR} is missing camera_params.py"
    )

# Load the camera parameters module
spec = importlib.util.spec_from_file_location("camera_params", camera_params_path)
camera_params = importlib.util.module_from_spec(spec)
spec.loader.exec_module(camera_params)

# Find calibration YAML file (exact names only; no "any .yaml" fallback).
calibration_yaml = None
for yaml_name in [
    "endoscope_calibration.yaml",
]:
    yaml_path = os.path.join(CAMERA_DIR, yaml_name)
    if os.path.isfile(yaml_path):
        calibration_yaml = yaml_path
        break

if calibration_yaml is None:
    raise CameraNotCalibratedError(
        f"Calibration directory {CAMERA_DIR} is missing endoscope_calibration.yaml"
    )

player_opts=edict()

player_opts.policy_file={"aspiration": 's71_DDPG_demo0_traj_best.pt',
                         "gauze": 's71_DDPG_demo0_traj_best.pt',
                         "gauze_demo": 's71_DDPG_demo0_traj_best.pt',
                         "tissue_demo": 'tissue_policy.pth',
                         # "gauze": 's71_DDPG_demo0_traj_best.pt',
                       "vessel":'vessel_policy_20260815.pth', # newvein_0822_multipositio_episode
                       "tissue_1":'DDPG_BluntDissect_LargeInit_ep4k.pt',
                     #   "tissue_1":  's71_DDPG_demo0_traj_best.pt',    
                       "tissue_2":'DDPG_tissue_p2.pt',
                       "endo":'',
                       "needle":"needle_policy_1206.pt"
                       #"needle":"needle_policy.pt"
                       }

player_opts.vmodel_file={"aspiration": 'csr_ar_rstate_regression_best.pt',
                         "gauze": 'csr_ar_rstate_regression_best.pt',
                         "gauze_demo": 'csr_ar_rstate_regression_best.pt',
                         "tissue_demo": 'csr_ar_rstate_regression_best.pt',
                         # "gauze": 'csr_ar_rstate_regression_best.pt',
                       "vessel":'vmodel_0818.pt',#'vmodel_0818.pt',
                       "tissue_1":'vision_tissue.pt',
                       # "tissue_1":'csr_ar_rstate_regression_best.pt',
                       "tissue_2":'vision_tissue_p2.pt',
                       "endo":'',
                       "needle":"needle_vision_1206.pt"
                       # "needle":"v_needle_model.pt"
                       }

player_opts.max_step={"aspiration": 1,
                      "gauze": 1,
                      "gauze_demo": 1,
                       "vessel":5,
                       # Policy steps toward tissue pre-grasp (same handoff as vessel).
                       "tissue_demo": 5,
                       "tissue_1":2,
                       "tissue_2":10,
                       "endo":'',
                       "needle":2}

today = datetime.datetime.now().strftime("%Y-%m-%d")
player_opts.save_dir = os.path.join(PROJECT_ROOT, 'datasets', today)
player_opts.task_recording_enabled = True
player_opts.task_recording_root = os.path.join(PROJECT_ROOT, 'datasets')
player_opts.task_recording_image_fps = 1.0
player_opts.task_recording_pose_hz = 10.0  # Maximum per source; observes existing reads only.


# config
player_opts.init_rotate_ecm=np.array([9.70763688e-01, 2.61508163e-05, -3.74627977e-05])

# player_opts.rotation = PyCSR.Rotation(0.6639591303122233, -0.7474396402652629, -0.022186875290807165, -0.7475085868864552, -0.6642185834259241, 0.006677272098193439, -0.019727792731334556, 0.012151444020882684, -0.9997315422663008)

# rotation_pose = np.array([  [-0.543132,    0.751574,   -0.374359],
#                             [0.833258,    0.427562,    -0.35053],
#                             [-0.103387,   -0.502322,   -0.858477]])
# gradient_angle =  np.pi / 2
# R_z = np.array([[np.cos(gradient_angle), -np.sin(gradient_angle), 0],
#                                       [np.sin(gradient_angle),  np.cos(gradient_angle), 0],
#                                       [0, 0, 1]])
# rotation_pose_vessel = np.dot(rotation_pose, R_z)

# player_opts.mani_rotation = {
#                             "aspiration": np.array([  [ -0.759466,    0.610033,     0.22599],
#                                         [0.617392,    0.785358,  -0.0451615],
#                                         [-0.205033,    0.105226,   -0.973082]]),
#                             "gauze": np.array([  [-0.344869, -0.934179, -0.091518],
#                                                   [-0.934646, 0.350758, -0.058357],
#                                                   [0.086616, 0.065412, -0.994092]]),
                                        
#                        "gauze_demo": np.array([  [-0.344869, -0.934179, -0.091518],
#                                                   [-0.934646, 0.350758, -0.058357],
#                                                   [0.086616, 0.065412, -0.994092]]),
#                       #  "vessel":rotation_pose_vessel, make this pose2wrt camera frame
#                        "vessel": np.array([[-0.374558, 0.711536, -0.594493],
#                                             [0.330332, -0.496693, -0.802606],
#                                             [-0.866364, -0.497003, -0.049003]]),
#                       #  "tissue_demo": np.array([  [0.538061, 0.785786, -0.305009],
#                       #                             [0.745918, -0.612403, -0.261855],
#                       #                             [-0.392550, -0.086618, -0.915643]]),
#                       "tissue_demo": np.array([[-0.116652, 0.773021, -0.623564],
#                                               [0.496955, -0.498169, -0.710537],
#                                               [-0.859900, -0.392769, -0.326044]]),
                                                                                                  
#                        "tissue_1":np.array([  [ -0.759466,    0.610033,     0.22599],
#                                         [0.617392,    0.785358,  -0.0451615],
#                                         [-0.205033,    0.105226,   -0.973082]]),
#                        "tissue_2":np.array([  [ -0.759466,    0.610033,     0.22599],
#                                         [0.617392,    0.785358,  -0.0451615],
#                                         [-0.205033,    0.105226,   -0.973082]]),
#                        "needle":np.array([  [ -0.759466,    0.610033,     0.22599],
#                                         [0.617392,    0.785358,  -0.0451615],
#                                         [-0.205033,    0.105226,   -0.973082]])}

# ========================================
# Camera Parameters (loaded from the selected calibration directory)
# ========================================
player_opts.fs_path = calibration_yaml
player_opts.Q = camera_params.Q
player_opts.intrinsics_matrix = camera_params.intrinsics_matrix
player_opts.intrinsics_matrix_right = camera_params.intrinsics_matrix_right
player_opts.mani_intrinsics_matrix = camera_params.mani_intrinsics_matrix
player_opts.calibration_data = camera_params.calibration_data
player_opts.video_left = LEFT_CAMERA_SOURCE
player_opts.video_right = RIGHT_CAMERA_SOURCE
player_opts.depth_inference_scale = 1 ### can change this to 0.5 for faster inference

'''
0.0790253,    -0.54449,   -0.835036;
    -0.386392,   -0.788904,    0.477842;
    -0.918943,    0.284889,    -0.27273
'''
'''
player_opts.basePSM_T_cam=np.load("/home/kj/skjsurrol/csr_audio_vppv/vppv_planning/animal_exp_final_demo/exp_calibration/basePSM_T_cam.npy")
player_opts.cam_T_basePSM=np.load("/home/kj/skjsurrol/csr_audio_vppv/vppv_planning/animal_exp_final_demo/exp_calibration/cam_T_basePSM.npy")

#print(player_opts.cam_T_basePSM)
#exit()

'''


player_opts.threshold={"aspiration": 0.01,
                       "gauze": 0.01,
                       "gauze_demo": 0.01,
                       "vessel":0.01,
                       "tissue_demo": 0.01,
                       "tissue_1":0.01,
                       "tissue_2":0.01,
                       "endo":0.01,
                       "needle":0.01}

player_opts.goal_offset_z={"aspiration": 0.01,
                           "gauze": 0.0,
                           "gauze_demo": 0.0,
                       "vessel":0.0,
                       "tissue_demo": 0.0,
                       "tissue_1":0.0,
                       "tissue_2":0.04,
                       "endo":0.01,
                       "needle":0.0}


player_opts.goal_offset_x={"aspiration": 0.0,
                           "gauze": 0.0,
                           "gauze_demo": 0.0,
                       "vessel":0,
                       "tissue_demo": 0.0,
                       "tissue_1":0.0,
                       "tissue_2":0.0,
                       "endo":0.0,
                       "needle":0.0}


player_opts.goal_offset_y={"aspiration": 0.0,
                           "gauze": 0.0,
                           "gauze_demo": 0.0,
                       "vessel":0.0,
                       "tissue_demo": 0.0,
                       "tissue_1":0.0,
                       "tissue_2":0.0,
                       "endo":0.0,
                       "needle":0.0}

player_opts.LND_offset = [0.0, 0.00954, 0.0] # LND 
# tool_offset = [0.0, 0.0, 0.02111] # FBF
# tool_offset = [0.0, 0.0, 0.02032] # MBF
# tool_offset = [0.0, 0.0, 0.01158] # Medium clip applier  


player_opts.tool_offset={"aspiration": [0.00, 0.005, 0.0],
                         "gauze": [0.0,0.010,0.0],
                         "gauze_demo": [0.0,0.018,0.008],
                    #    "vessel":[0.000000, 0.014000, 0.002000], # for medium clip applier
                       "vessel":[0.00, 0.012, -0.00],# for medium large clip applier
                       "Vessel":[0.00, 0.014, -0.00],# for large clip applier
                    #    "vessel":[0.00, 0.014, 0.00],
                    #    "vessel":[0.00, 0.016, 0.00],
                    #    "vessel":[0.00, 0.018, 0.00],  # for large clip applier
                    
                       # 1. larger to go down(in screen view)
                       # 2.tool tip insert more with small value
                       # 3.tool large hook set direction with positive
                       "tissue_demo":[0.00,0.012,0.0],
                       
                       "endo":0.0,
                       "needle":[0,0.001,0.0]}
player_opts.small_vessel_offset_x = 0.00
# Reject tissue targets whose tool Z axis bends farther from the RCM-to-goal shaft direction.
player_opts.tissue_shaft_angle_limit_deg = 75.0
# Reject vessel clipping targets whose tool shaft bends too far from the RCM.
# Vessel uses the same conservative default as tissue unless overridden.
player_opts.vessel_shaft_angle_limit_deg = 63.0
# Rotate the planned clip frame around X (open-close) so tool Z tilts
# toward ±Y (along the vessel). Open-close X stays fixed. Positive tilts
# Z toward +Y; flip the sign if the midline moves the wrong way.
# Typical start: ±10 to ±20.
player_opts.vessel_jaw_midline_tilt_deg = 0
# PSA4 toolType → tool_offset key for vessel clipping.
# 41011 Medium Large Clip Applier uses "vessel"; 41012 Large Clip Applier uses "Vessel".
player_opts.vessel_clip_tool_offset_keys = {
    "41011": "vessel",
    "41012": "Vessel",
}
# Kinematic offsets for each arm
player_opts.kinematics_offset = {
    "psa1": [0.01709999999999979, 0.0006999999999999964, 0.009],
    "psa3": [0.008400000000000003, 0.0032999999999999987, 0.009], 
    "psa4": [0,0,0]
}
# Calibration-only [m] correction from the detected screw surface to the PSA4
# wrist center, expressed in the PSA4 tool frame.
player_opts.tool_thickness_offset = [0.00, 0.0035, 0.00]  # Unknown tool fallback
player_opts.tool_thickness_offset_by_tool_type = {
    "default": player_opts.tool_thickness_offset.copy(),
    "41004": [0.00, 0.003, 0.00],  # Cadiere
    "41041": [0.00, 0.003, 0.00],  # Cadiere
    "41011": [0.00, 0.0035, 0.00],  # Medium clip applier
    "41012": [0.00, 0.0035, 0.00],  # Large clip applier
}
# Local-Y correction degrees per degree from the calibration angle; 0 disables.
player_opts.shaft_correction_gain = 0.0#0.25 # -0.15
# player_opts.kinematics_offset['psa4'][2] -= 0.005
player_opts.psa_num=["psa4", "psa2", 'psa3', 'psa1']

player_opts.action_len=1  # legacy constant split; run_step now uses action_step_size
player_opts.action_step_size = 0.005  # meters per sub-step when executing a policy action
# Clip policy XYZ actions so they only reduce error toward the current goal.
player_opts.clip_action_toward_goal = True
player_opts.manip_step_num = 0
player_opts.step_sleep = 0.1
player_opts.use_blur=False

player_opts.lift_height = 0.03

player_opts.reset_full_resolution = CAMERA_FRAME_SIZE
player_opts.reset_camera_ratio = (0.8, 0.2)  # (x_ratio, y_ratio) on resized camera frame
player_opts.reset_camera_offset_xy = (0.0, 0.0)
player_opts.reset_position_offset = (0.0, 0.0, 0.0)
player_opts.reset_depth_bias = 0.0
player_opts.reset_default_depth = 0.04
player_opts.reset_pixel_scale = 2.5
# player_opts.reset_z_offset = 0  # Z height offset in meters (positive = higher, e.g., 0.02 = 2cm higher)

# Preset pose in camera frame for "move-to-center" calibration (index 9).
# This is the 3D position (in meters) under the camera coordinate frame
# where the tool tip should be placed so the operator can perform calibration.
# Adjust these values to match the center of your scene.
player_opts.calibration_center_pose_cam = np.array([0.015263,0.01000960466,   0.03])# for PWH: np.array([0.000263,-0.01200960466,   0.045]) #MRC np.array([0.015263,0.01000960466,   0.03])

# After calibration, PSA2 Cartesian motion beyond this distance invalidates the camera pose.
player_opts.camera_movement_threshold_m = 0.05  # 50 mm
# Selected goal stereo depth must stay strictly smaller than this working distance.
player_opts.goal_depth_max_m = 0.07#0.078  # 8 mm

# Use the PSA2/PSA4 measured CP/RCM chain for camera-frame pose calculations.
# When enabled, calibrated reads (measured_cp_calibrated /
# measured_rcm_calibrated) and calibrated motion (move_cp_calibrated) are used
# together; when disabled, the raw measured_cp / measured_rcm and move_cp are
# used together.
player_opts.use_calibrated_function = True

# Preset rotation in camera frame for "move-to-center" calibration.
# This is a 3x3 rotation matrix in the camera coordinate frame that
# defines how the tool should be oriented when it is at the center.
# By default it is identity (tool frame aligned with camera frame);
# you can tune it later if you need a different orientation.
player_opts.calibration_center_rot_cam = np.array([[   0.0849346,   0.0456026,   -0.995342],
                                                    [-0.995966,   0.0329082,    -0.08348],
                                                    [0.028948,    0.998417,   0.0482137]])

player_opts.add_seg_noise = False
player_opts.seg_noise_ratio = 0.1 # 0-0.3 ratio of pixels to be flipped

player_opts.add_seg_MarkovNoise = False
player_opts.Markov_T = 60
player_opts.Markov_theta1 = 0.5
player_opts.Markov_theta2 = 0.05
player_opts.Markov_theta3 = 0.1

player_opts.add_depth_noise = False
player_opts.depth_noise_mean = -0.004 # 0-0.003 mm gaussian noise
player_opts.depth_noise_sigma = 0.001 # 0-0.003 mm gaussian noise

player_opts.multiple_prompt = False
# Use "sam2s_remote" for TCP (sam2s_socket_server.py). "sam2s" -> file daemon only; ignores sam2_remote_*.
player_opts.segmentation_backend = "sam2s_remote"
# Client must connect to a real address — use 127.0.0.1 for same machine (NOT 0.0.0.0; that is bind-only).
player_opts.sam2_remote_host = os.environ.get("SAM2S_HOST", "127.0.0.1")
player_opts.sam2_remote_port = int(os.environ.get("SAM2S_PORT", "17345"))
player_opts.sam2_remote_timeout_sec = 120.0
# When segmentation_backend == "sam2s_file", run sam2s_daemon.py in agent/; jobs use these dirs (shared disk or NFS).
player_opts.sam2s_file_inbox_dir = os.path.join(VPPV_DIR, "Visual_Parsing", "SAM2S_inference", "SAM2S_inference", "agent", "io", "inbox")
player_opts.sam2s_file_work_dir = os.path.join(VPPV_DIR, "Visual_Parsing", "SAM2S_inference", "SAM2S_inference", "agent", "io", "work")
# Saved on each task init when using sam2s_file (RGB + prompt JSON for logs / handoff).
player_opts.sam2s_export_dir = os.path.join(VPPV_DIR, "datasets", "sam2s_init_exports")
player_opts.sam2s_file_poll_sec = 0.05
player_opts.sam2s_file_timeout_sec = 120.0

### camera parameters
player_opts.visual_disparity_level = 0
### calibration filter functions
player_opts.clearance_threshold_m = 0.030
player_opts.min_cluster_points = 30
player_opts.central_crop_fraction = 0.60

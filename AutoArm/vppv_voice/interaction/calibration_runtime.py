import numpy as np
import cv2
import yaml 
import sys
import os
import time
import datetime
import math
from typing import Optional, Tuple
from csrk.arm_proxy import ArmProxy
from csrk.node import Node
import PyCSR
from visual_parser.camera_utils import VideoCapture, my_rectify
from config.runtime_options import player_opts 
from visualizer import viz
from safety.motion_limits import move_cp_limited
from utils.projection import project_camera_point
from utils.calibrated_utils import (
    compute_cam_T_rcmtool,
    compute_cam_T_tool,
    move_command_cp,
    read_command_cp,
    read_measured_cp,
    set_shaft_angle_reference,
)


POINT_PICKER_HOOK = None


def _read_camera_tool_pose(proxy_tool, proxy_ecm):
    """Return the camera-frame tool pose using the configured calibration path."""
    if not bool(getattr(player_opts, "use_calibrated_function", False)):
        proxy_tool.read_pose_twist_jaw()
        return proxy_tool.pose

    transform = compute_cam_T_tool(
        proxy_tool=proxy_tool,
        proxy_ecm=proxy_ecm,
    )
    rotation = PyCSR.Rotation(
        transform[0, 0], transform[0, 1], transform[0, 2],
        transform[1, 0], transform[1, 1], transform[1, 2],
        transform[2, 0], transform[2, 1], transform[2, 2],
    )
    position = PyCSR.Vector(transform[0, 3], transform[1, 3], transform[2, 3])
    return PyCSR.Frame(rotation, position)


def set_point_picker_hook(hook_fn):
    """
    If set, this hook will be called instead of using OpenCV windows for SetPoints().
    Expected signature: hook_fn(windowname, img, temp_img, scale, w, h) -> points | None
    """
    global POINT_PICKER_HOOK
    POINT_PICKER_HOOK = hook_fn


# ---------------------------------------------------------------------------
# GUI hook to avoid cv2 HighGUI windows during calibration.
# When set, calibration loops will call this hook instead of cv2.imshow/waitKey.
# ---------------------------------------------------------------------------
CALIBRATION_UI_HOOK = None


def set_calibration_ui_hook(hook_obj):
    """
    Install GUI hook for calibration visualization.

    hook_obj should implement:
      - show(window_name: str, frame_bgr: np.ndarray) -> None
      - get_key(timeout_ms: int) -> int   (return ord('w') etc, or -1 if none)
      - close() -> None  (optional)
    """
    global CALIBRATION_UI_HOOK
    CALIBRATION_UI_HOOK = hook_obj


def _calib_show(window_name: str, frame_bgr) -> None:
    if CALIBRATION_UI_HOOK is not None:
        try:
            CALIBRATION_UI_HOOK.show(window_name, frame_bgr)
            return
        except Exception:
            pass
    try:
        cv2.imshow(window_name, frame_bgr)
    except Exception:
        pass


def _calib_wait_key(timeout_ms: int) -> int:
    if CALIBRATION_UI_HOOK is not None:
        try:
            return int(CALIBRATION_UI_HOOK.get_key(int(timeout_ms)))
        except Exception:
            return -1
    try:
        return int(cv2.waitKey(int(timeout_ms)))
    except Exception:
        return -1


def _calib_close() -> None:
    if CALIBRATION_UI_HOOK is not None:
        try:
            close_fn = getattr(CALIBRATION_UI_HOOK, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception:
            pass


def _set_calib_view(vis, pcd, tip_cam=None):
    """
    Set a stable, centered Open3D camera for calibration visualization.
    """
    try:
        if vis is None or pcd is None or len(pcd.points) == 0:
            return
        pts = np.asarray(pcd.points, dtype=float)
        if pts.size == 0:
            return

        bb_min = pts.min(axis=0)
        bb_max = pts.max(axis=0)
        center = 0.5 * (bb_min + bb_max)
        extent = np.maximum(bb_max - bb_min, 1e-6)
        scene_scale = float(np.max(extent))

        if tip_cam is not None:
            tip = np.asarray(tip_cam, dtype=float).reshape(-1)[:3]
            if tip.shape[0] == 3 and np.all(np.isfinite(tip)):
                center = 0.7 * center + 0.3 * tip

        vc = vis.get_view_control()
        if vc is None:
            return

        # Camera pose tuned for camera-frame point clouds: centered, slightly above/front.
        vc.set_lookat(center.tolist())
        vc.set_front([0.0, 0.0, -1.0])
        vc.set_up([0.0, -1.0, 0.0])

        # Smaller zoom for large scenes, larger zoom for small scenes.
        if scene_scale > 0.20:
            zoom = 0.30
        elif scene_scale > 0.12:
            zoom = 0.38
        elif scene_scale > 0.07:
            zoom = 0.46
        else:
            zoom = 0.55
        vc.set_zoom(float(zoom))
    except Exception:
        pass


intrinsics_matrix = player_opts.intrinsics_matrix 
intrinsics_matrix_right = player_opts.intrinsics_matrix_right
# intrinsics_matrix=np.array([[792.3552334 , 0.0, 405.00907135], [0.0, 792.3552334 , 288.85937119], [0.0, 0.0, 1.0]])
# intrinsics_matrix_right = np.array([[7.92355233e+02 , 0.0, 4.05009071e+02], [0.0, 7.92355233e+02 , 2.88859371e+02], [0.0, 0.0, 1.0]])
fs = cv2.FileStorage(player_opts.fs_path, cv2.FILE_STORAGE_READ)

# class ModuleTest:
#     def __init__(self, yaml_file, node_file, video_path):
#         self.yaml_file = yaml_file
#         self.node_file = node_file
#         self.video_path = video_path

#         self.intrinsics_matrix = None
#         self.cam_T_basePSM = None
#         self.basePSM_T_cam = None

#     def init_arm(self):
#         node_ = Node(self.node_file)
#         self.cap = cv2.VideoCapture(self.video_path)
#         self.psm = ArmProxy(node_, "psa3")
#         self.ecm = ArmProxy(node_, "psa2")
#         while(not self.psm.is_connected):
#             self.psm.measured_cp()
#         while(not self.ecm.is_connected):
#             self.ecm.measured_cp()

#         self.read_camera_parameters()
#     def read_camera_parameters(self):
#         try:
#             with open(self.yaml_file, 'r') as file:
#                 data = yaml.safe_load(file)
#             self.intrinsics_matrix = np.array(data['intrinsics_matrix'])
#             self.cam_T_basePSM = np.array(data['cam_T_basePSM'])
#             self.basePSM_T_cam = np.array(data['basePSM_T_cam'])
#         except Exception as e:
#             print(f"error in found {e}")
# edit for csr
import os
_module_dir = os.path.dirname(os.path.abspath(__file__))
node_ = Node(os.path.join(_module_dir, "..", "config", "NDDS_QOS_PROFILES.CSROS.xml")) # NOTE: path



def convert_pos(pos,matrix):
    '''
    input: ecm pose matrix 4x4
    output rcm pose matrix 4x4
    '''
    return np.matmul(matrix[:3,:3],pos)+matrix[:3,3]


# One source of truth for every calibration right projection and triangulation.
# The calibrated stereo pair is treated as parallel, with a baseline only on x.
# CALIB6_T_MATRIX = np.eye(4, dtype=np.float64)
# position = fs.getNode("T").mat().astype(np.float64).reshape(3) / 1000.0
# rotation = fs.getNode("R").mat().astype(np.float64)
# CALIB6_T_MATRIX[:3, :3] = rotation.T
# CALIB6_T_MATRIX[0, 3] = position[0]
CALIB6_T_MATRIX = np.eye(4, dtype=np.float64)
position = fs.getNode("T").mat().astype(np.float64).reshape(3) / 1000.0
CALIB6_T_MATRIX[0, 3] = position[0]


# def tool_offset_to_j6f_translation(tool_offset):
#     """
#     Convert `player_opts.tool_offset` ([x, y, z]) into the effective
#     translation convention used by manipulation's `tool_rectify()`.
#     """
#     tool_offset = np.asarray(tool_offset, dtype=float)
#     return np.array([tool_offset[2], tool_offset[0], -tool_offset[1]], dtype=float)

def SetPoints(windowname, img):
    
    points = []
    h, w = img.shape[:2]

    def onMouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            cv2.circle(temp_img, (x, y), 10, (102, 217, 239), -1)
            points.append([x, y])
            cv2.imshow(windowname, temp_img)

    temp_img = img.copy()

    # If GUI hook is set, delegate point picking to it.
    if POINT_PICKER_HOOK is not None:
        return POINT_PICKER_HOOK(windowname, img, temp_img, 1.0, w, h)
    cv2.namedWindow(windowname)
    cv2.imshow(windowname, temp_img)
    cv2.setMouseCallback(windowname, onMouse)
    key = cv2.waitKey(0)
    if key == 13:  # Enter
        print('select point: ', points)
        del temp_img
        cv2.destroyAllWindows()
        return points
    elif key == 27:  # ESC
        print('quit!')
        del temp_img
        cv2.destroyAllWindows()
        return
    else:
        
        print('retry')
        return SetPoints(windowname, img)

def _j6_to_j6f_cam(cam_R_j6f, calibrated_pos, tool_offset):
    """
    Compute the j6f (gripper tip) position in camera frame for projection.
    
    Coordinate frame analysis:
      - CSR p.pose.M returns cam_R_j6f (j6f rotation in camera frame)
        Evidence: the Z column (blue axis) visually aligns with the gripper direction,
        and j6f Z = gripper approach axis.
      - CSR p.pose.p + calibration offset = j6f position in camera frame
        (or equivalently, the standard tool-tip position before tool_offset correction)
      - tool_offset = [tx, ty, tz] defined in j6 frame (as in j6_T_j6f)
      - tool_offset[1] = 0.016 = gripper insertion depth (along j6 Y = j6f Z)
    
    To get the corrected gripper tip position:
      1) Convert tool_offset from j6 frame to j6f frame using R_j6_to_j6f
      2) Rotate into camera frame using cam_R_j6f
      3) Add to calibrated_pos
    
    Args:
        cam_R_j6f:        3x3 rotation matrix from p.pose.M (j6f orientation in cam frame)
        calibrated_pos:   3D j6f position in camera frame (p.pose.p + offset)
        tool_offset:      [x, y, z] tool offset in j6 frame
    Returns:
        j6f_corrected:    3D corrected gripper tip position in camera frame
    """
    tool_offset = np.asarray(tool_offset, dtype=float)
    
    # Fixed rotation from j6 to j6f (from j6_T_j6f definition)
    R_j6_to_j6f = np.array([[ 0.0, -1.0,  0.0],
                              [ 0.0,  0.0,  1.0],
                              [-1.0,  0.0,  0.0]])
    
    # Convert tool_offset from j6 frame to j6f frame
    offset_in_j6f = R_j6_to_j6f.T @ tool_offset
    # offset_in_j6f ≈ [-0.004, -0.001, 0.016]
    #   j6f Z component = 0.016 = gripper insertion depth ✓
    
    # Rotate into camera frame
    delta_cam = cam_R_j6f @ offset_in_j6f
    
    # Corrected gripper tip in camera frame
    return calibrated_pos + delta_cam


def _overlay_visual_scale(image):
    """Scale pixel-based annotations from their original 800x600 design."""
    frame_height, frame_width = image.shape[:2]
    return max(
        0.75,
        min(3.0, min(frame_width / 800.0, frame_height / 600.0)),
    )


def _overlay_scaled_px(value, visual_scale, minimum=1):
    return max(int(minimum), int(round(float(value) * float(visual_scale))))


def _draw_overlay_label(image, text, origin, color, visual_scale):
    font_scale = 0.5 * visual_scale
    text_thickness = _overlay_scaled_px(1, visual_scale)
    halo_thickness = text_thickness + _overlay_scaled_px(2, visual_scale)
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (8, 10, 14),
        halo_thickness,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        text_thickness,
        cv2.LINE_AA,
    )


def render_calibration6_overlay(
    frame1, ### raw left frame
    frame2, ### raw right frame
    arm_proxy, ### arm proxy
    kinematic_offset, ### kinematic offset
    tool_offset=None, ### tool offset
    pose_override=None,
    show_axes=True,
    show_j6=True,
    show_tip=True,
    ecm_proxy=None,
):
    """Page 3 overlay: project j6/tip onto the configured stereo frame."""
    """
    Reuse calibration-6 visualization logic for a single stereo frame pair.
    Inputs are raw rgb images.
    Returns:
        display_frame1, display_frame2, meta
    """
    ### we are doing the calibration using the rectified frames
    frame1, frame2 = my_rectify(frame1, frame2, fs)
    display_frame1 = frame1.copy()
    display_frame2 = frame2.copy()

    if pose_override is None:
        if bool(getattr(player_opts, "use_calibrated_function", False)) and ecm_proxy is None:
            raise RuntimeError(
                "PSA2 proxy is required for the calibrated camera-to-tool transform."
            )
        pose_override = _read_camera_tool_pose(arm_proxy, ecm_proxy)
    robot_pos = pose_override.p
    tool_rot = pose_override.M

    ### we are projecting the points onto the rectified frames
    ### we are assuming the point are already under rectified frames with this intrinsics matrix
    def project_left(point):
        return tuple(round(value) for value in project_camera_point(point, intrinsics_matrix))
    def project_right(point):
        ### the calib6_t_matrix is the identity matrix with only the baseline
        ### this is because we have rectified the frames. 
        point_right = convert_pos(point, CALIB6_T_MATRIX)
        return tuple(round(value) for value in project_camera_point(point_right, intrinsics_matrix_right))

    # Overlay dimensions were originally tuned for 800x600 frames. Preserve
    # that apparent size when native camera frames are rendered and later
    # scaled down by the GUI.
    visual_scale = _overlay_visual_scale(display_frame1)

    tool_transform = np.eye(4, dtype=np.float64)
    tool_transform[:3, :3] = np.array(
        [
            [tool_rot[row, column] for column in range(3)]
            for row in range(3)
        ],
        dtype=np.float64,
    )
    tool_transform[:3, 3] = np.array(
        [robot_pos[index] for index in range(3)], dtype=np.float64
    )
    calibrated_pos = tool_transform[:3, 3] + np.asarray(
        kinematic_offset, dtype=float
    ).reshape(3)
    rot_matrix = tool_transform[:3, :3]
    ### we are projecting the points onto the rectified frames
    u, v = project_left(calibrated_pos)
    u_r, v_r = project_right(calibrated_pos)
    ### we are projecting the tool tip point
    tool_offset = np.array(tool_offset, dtype=float)
    j6f_pos = _j6_to_j6f_cam(rot_matrix, calibrated_pos, tool_offset)
    u_j6f, v_j6f = project_left(j6f_pos)
    u_j6f_r, v_j6f_r = project_right(j6f_pos)

    axis_length = 0.01
    axis_info = [
        ("X", rot_matrix[:, 0], (0, 0, 255)),
        ("Y", rot_matrix[:, 1], (0, 255, 0)),
        ("Z", rot_matrix[:, 2], (255, 0, 0)),
    ]
    axis_dirs = {}
    for axis_name, axis_dir, color in axis_info:
        axis_dirs[axis_name] = [float(axis_dir[0]), float(axis_dir[1]), float(axis_dir[2])]
        if not show_axes:
            continue
        axis_end = calibrated_pos + axis_dir * axis_length
        axis_u, axis_v = project_left(axis_end)
        axis_u_r, axis_v_r = project_right(axis_end)

        axis_thickness = _overlay_scaled_px(2, visual_scale)
        axis_radius = _overlay_scaled_px(6, visual_scale)
        label_offset = _overlay_scaled_px(7, visual_scale)
        cv2.line(display_frame1, (u, v), (axis_u, axis_v), color, axis_thickness, cv2.LINE_AA)
        cv2.circle(display_frame1, (axis_u, axis_v), axis_radius, color, -1, cv2.LINE_AA)
        _draw_overlay_label(
            display_frame1,
            axis_name,
            (axis_u + label_offset, axis_v - label_offset),
            color,
            visual_scale,
        )

        cv2.line(display_frame2, (u_r, v_r), (axis_u_r, axis_v_r), color, axis_thickness, cv2.LINE_AA)
        cv2.circle(display_frame2, (axis_u_r, axis_v_r), axis_radius, color, -1, cv2.LINE_AA)
        _draw_overlay_label(
            display_frame2,
            axis_name,
            (axis_u_r + label_offset, axis_v_r - label_offset),
            color,
            visual_scale,
        )

    if show_j6:
        j6_outer = _overlay_scaled_px(10, visual_scale)
        j6_inner = _overlay_scaled_px(6, visual_scale)
        ring_thickness = _overlay_scaled_px(2, visual_scale)
        cv2.circle(display_frame1, (u, v), j6_outer, (255, 255, 255), ring_thickness, cv2.LINE_AA)
        cv2.circle(display_frame1, (u, v), j6_inner, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(display_frame2, (u_r, v_r), j6_outer, (255, 255, 255), ring_thickness, cv2.LINE_AA)
        cv2.circle(display_frame2, (u_r, v_r), j6_inner, (0, 0, 0), -1, cv2.LINE_AA)

    if show_tip:
        tip_color = (60, 255, 70)
        tip_outer = _overlay_scaled_px(10, visual_scale)
        tip_inner = _overlay_scaled_px(5, visual_scale)
        ring_thickness = _overlay_scaled_px(2, visual_scale)
        label_offset = _overlay_scaled_px(14, visual_scale)
        cv2.circle(display_frame1, (u_j6f, v_j6f), tip_outer, (8, 10, 14), -1, cv2.LINE_AA)
        cv2.circle(display_frame1, (u_j6f, v_j6f), tip_outer, tip_color, ring_thickness, cv2.LINE_AA)
        cv2.circle(display_frame1, (u_j6f, v_j6f), tip_inner, tip_color, -1, cv2.LINE_AA)
        _draw_overlay_label(
            display_frame1,
            "TIP",
            (u_j6f + label_offset, v_j6f - label_offset),
            tip_color,
            visual_scale,
        )
        cv2.circle(display_frame2, (u_j6f_r, v_j6f_r), tip_outer, (8, 10, 14), -1, cv2.LINE_AA)
        cv2.circle(display_frame2, (u_j6f_r, v_j6f_r), tip_outer, tip_color, ring_thickness, cv2.LINE_AA)
        cv2.circle(display_frame2, (u_j6f_r, v_j6f_r), tip_inner, tip_color, -1, cv2.LINE_AA)
        _draw_overlay_label(
            display_frame2,
            "TIP",
            (u_j6f_r + label_offset, v_j6f_r - label_offset),
            tip_color,
            visual_scale,
        )

    meta = {
        "j6_left": (u, v),
        "j6_right": (u_r, v_r),
        "tip_left": (u_j6f, v_j6f),
        "tip_right": (u_j6f_r, v_j6f_r),
        "tip_camera": tuple(float(value) for value in j6f_pos),
        "axis_dirs": axis_dirs,
    }
    return display_frame1, display_frame2, meta


def _surface_to_center(u, v, depth_img, intrinsics, tool_axis_cam, tool_radius):
    """
    Compute tool axis center from a surface click using IGEV depth + known radius.
    
    The clicked point is on the tool surface facing the camera. The center of the
    tool axis is 'radius' away from the surface, in the direction from the camera
    toward the axis, projected perpendicular to the tool axis.
    
    Args:
        u, v:           clicked pixel coordinates
        depth_img:      IGEV depth image (HxW, meters)
        intrinsics:     3x3 camera intrinsics
        tool_axis_cam:  tool Z axis direction in camera frame (unit vector)
        tool_radius:    tool radius in meters
    Returns:
        center_3d:      3D axis center position in camera frame
        surface_3d:     3D surface point (for debugging)
    """
    # 1. Get surface 3D from pixel + depth
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]
    
    # Sample depth with small neighborhood for robustness
    h, w = depth_img.shape[:2]
    v_clamp = int(np.clip(v, 2, h - 3))
    u_clamp = int(np.clip(u, 2, w - 3))
    patch = depth_img[v_clamp-2:v_clamp+3, u_clamp-2:u_clamp+3]
    valid = patch[(patch > 0) & np.isfinite(patch)]
    if valid.size == 0:
        print(f"  [WARNING] No valid depth at ({u}, {v})")
        return None, None
    depth = float(np.median(valid))
    
    xc = (u - cx) / fx * depth
    yc = (v - cy) / fy * depth
    surface_3d = np.array([xc, yc, depth])
    
    # 2. Viewing ray direction (camera at origin)
    view_ray = surface_3d / np.linalg.norm(surface_3d)
    
    # 3. Project view_ray perpendicular to tool axis = radial direction
    tool_axis = tool_axis_cam / np.linalg.norm(tool_axis_cam)
    radial = view_ray - np.dot(view_ray, tool_axis) * tool_axis
    radial_norm = np.linalg.norm(radial)
    
    if radial_norm < 1e-6:
        # Tool axis aligned with viewing direction — can't determine radial
        print("  [WARNING] Tool axis aligned with camera — radius correction unreliable")
        return surface_3d, surface_3d
    
    radial_dir = radial / radial_norm
    
    # 4. Center = surface + radial_dir * radius (inward toward axis)
    center_3d = surface_3d + radial_dir * tool_radius
    # print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!', center_3d, surface_3d, tool_radius)
    # exit()
    return center_3d, surface_3d


def _flip_around_gripper_z(p, direction=1):
    """
    Rotate the tool 180 degrees around the current gripper Z axis using move_cp.
    
    Unlike move_jp(q4 += pi) which rotates around the shaft axis in joint space,
    this rotates around the actual gripper Z direction in Cartesian space.
    This ensures the flip is exactly around the visible tool axis regardless
    of wrist joint configurations (q5, q6).
    
    Args:
        p:         ArmProxy instance
        direction: +1 for flip, -1 for flip-back
    """
    cur_pose = read_command_cp(p)
    cur_pos = cur_pose.p
    cur_rot = cur_pose.M
    
    # Get current rotation as 3x3 matrix
    R = np.array([
        [cur_rot[0,0], cur_rot[0,1], cur_rot[0,2]],
        [cur_rot[1,0], cur_rot[1,1], cur_rot[1,2]],
        [cur_rot[2,0], cur_rot[2,1], cur_rot[2,2]]
    ])
    
    # Gripper Z axis (approach direction) = third column of rotation matrix
    z_axis = R[:, 2]
    z_axis = z_axis / np.linalg.norm(z_axis)
    
    # Build 180-degree rotation around z_axis using Rodrigues formula
    # R_flip = I + 2 * (z z^T - I) = 2 * z z^T - I  (for 180 degrees)
    # Or equivalently: cos(pi)=−1, sin(pi)=0
    # R_flip = -I + 2 * z @ z^T
    angle = direction * np.pi
    K = np.array([
        [0, -z_axis[2], z_axis[1]],
        [z_axis[2], 0, -z_axis[0]],
        [-z_axis[1], z_axis[0], 0]
    ])
    R_flip = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    
    # Apply rotation: new orientation = R_flip @ current orientation
    R_new = R_flip @ R
    
    # Build move goal: same position, new rotation
    PSM_rotation = PyCSR.Rotation(
        R_new[0,0], R_new[0,1], R_new[0,2],
        R_new[1,0], R_new[1,1], R_new[1,2],
        R_new[2,0], R_new[2,1], R_new[2,2]
    )
    PSM_position = PyCSR.Vector(cur_pos[0], cur_pos[1], cur_pos[2])
    move_goal = PyCSR.Frame(PSM_rotation, PSM_position)
    
    move_cp_limited(p, move_goal, acc=1, duration=4, jaw=-1)
    time.sleep(4)


def _safe_destroy_calibration_windows():
    """
    Close calibration highgui windows without cv2.destroyAllWindows().

    destroyAllWindows() can segfault on Linux (Qt/GTK backends) after nested
    imshow/waitKey/_pick_point_on_image — stack shows crash inside cv2.abi3.so.
    Draining the event queue and destroying only our named windows is safer.
    """
    if CALIBRATION_UI_HOOK is not None:
        _calib_close()
        return
    for _ in range(8):
        try:
            cv2.waitKey(1)
        except Exception:
            break
    for name in ("left_camera_projection", "right_camera_projection"):
        try:
            cv2.destroyWindow(name)
        except Exception:
            pass
    try:
        cv2.waitKey(1)
    except Exception:
        pass


def _pick_point_on_image(window_name, image, prompt_text):
    """
    Let user click a point on a CLEAN image, then fine-tune with keyboard.
    
    Displays only the clean rectified image (no projection overlays).
    Click sets initial position, then:
      i/k: up/down 1px,   I/K (shift): 5px
      j/l: left/right 1px, J/L (shift): 5px
      Enter: confirm
      Esc: cancel
      Click again to reposition
    
    A zoomed-in inset (8x) is shown at top-right for pixel-level precision.
    """
    # If GUI point picker hook is installed, delegate to it (no cv2 window).
    if POINT_PICKER_HOOK is not None:
        try:
            h, w = image.shape[:2]
            pts = POINT_PICKER_HOOK(window_name, image, image, 1.0, w, h)
            if pts and len(pts) >= 1:
                return pts[0]
            return None
        except Exception:
            return None

    pos = [None, None]
    
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pos[0] = x
            pos[1] = y
    
    cv2.setMouseCallback(window_name, on_mouse)
    h, w = image.shape[:2]
    
    # Wait for initial click
    while pos[0] is None:
        disp = image.copy()
        cv2.putText(disp, prompt_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(disp, "Click to place marker", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow(window_name, disp)
        if cv2.waitKey(50) == 27:
            cv2.setMouseCallback(window_name, lambda *a: None)
            return None
    
    # Fine-tune loop with zoom inset
    zoom_half = 40   # crop half-size in pixels
    zoom_mag = 8     # magnification
    
    while True:
        x, y = pos[0], pos[1]
        disp = image.copy()
        
        # Crosshair on main image
        cv2.line(disp, (x - 20, y), (x + 20, y), (0, 255, 0), 1)
        cv2.line(disp, (x, y - 20), (x, y + 20), (0, 255, 0), 1)
        cv2.circle(disp, (x, y), 3, (0, 255, 0), -1)
        
        # Zoom inset at top-right
        x1, y1 = max(0, x - zoom_half), max(0, y - zoom_half)
        x2, y2 = min(w, x + zoom_half), min(h, y + zoom_half)
        crop = image[y1:y2, x1:x2]
        if crop.size > 0:
            zoomed = cv2.resize(crop, None, fx=zoom_mag, fy=zoom_mag,
                                interpolation=cv2.INTER_NEAREST)
            # Crosshair in zoom
            zx = (x - x1) * zoom_mag + zoom_mag // 2
            zy = (y - y1) * zoom_mag + zoom_mag // 2
            zh, zw = zoomed.shape[:2]
            cv2.line(zoomed, (zx-15, zy), (zx+15, zy), (0, 255, 0), 1)
            cv2.line(zoomed, (zx, zy-15), (zx, zy+15), (0, 255, 0), 1)
            cv2.circle(zoomed, (zx, zy), 4, (0, 0, 255), -1)
            # Paste inset
            ih = min(zh, h - 10)
            iw = min(zw, w - 10)
            disp[5:5+ih, w-5-iw:w-5] = zoomed[:ih, :iw]
            cv2.rectangle(disp, (w-5-iw, 5), (w-5, 5+ih), (0, 255, 0), 1)
        
        cv2.putText(disp, f"({x},{y}) i/k/j/l:1px  SHIFT:5px  Enter:ok  Esc:cancel",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.imshow(window_name, disp)
        
        k = cv2.waitKey(0)
        if k == 13:    # Enter — confirm
            break
        elif k == 27:  # Esc — cancel
            cv2.setMouseCallback(window_name, lambda *a: None)
            return None
        elif k == ord('i'):  pos[1] = max(0, pos[1] - 1)
        elif k == ord('k'):  pos[1] = min(h - 1, pos[1] + 1)
        elif k == ord('j'):  pos[0] = max(0, pos[0] - 1)
        elif k == ord('l'):  pos[0] = min(w - 1, pos[0] + 1)
        elif k == ord('I'):  pos[1] = max(0, pos[1] - 5)
        elif k == ord('K'):  pos[1] = min(h - 1, pos[1] + 5)
        elif k == ord('J'):  pos[0] = max(0, pos[0] - 5)
        elif k == ord('L'):  pos[0] = min(w - 1, pos[0] + 5)
        # Mouse click still repositions (callback active)
    
    cv2.setMouseCallback(window_name, lambda *a: None)
    return (pos[0], pos[1])


def _triangulate_point(u_left, v_left, u_right, v_right,
                       intrinsics_left, intrinsics_right, t_matrix):
    """
    Triangulate a 3D point from left/right pixel correspondences.
    
    Uses DLT (Direct Linear Transform) method.
    
    Args:
        u_left, v_left:     pixel in left camera
        u_right, v_right:   pixel in right camera
        intrinsics_left:    3x3 intrinsics of left camera
        intrinsics_right:   3x3 intrinsics of right camera
        t_matrix:           4x4 left-to-right camera extrinsics
    Returns:
        point_3d: [x, y, z] in left camera frame
    """
    # Projection matrices: P_left = K_left @ [I | 0], P_right = K_right @ [R | t]
    P_left = intrinsics_left @ np.eye(3, 4)
    P_right = intrinsics_right @ t_matrix[:3, :]
    
    # DLT: build 4 equations from 2 correspondences
    A = np.array([
        u_left  * P_left[2, :] - P_left[0, :],
        v_left  * P_left[2, :] - P_left[1, :],
        u_right * P_right[2, :] - P_right[0, :],
        v_right * P_right[2, :] - P_right[1, :],
    ])
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    X = X / X[3]  # dehomogenize
    return X[:3]


def test_calibration_realtime_readapi_n(offset=[0,0,0], arm_id="psa4", cap_0=None, cap_1=None,
                                         tool_offset=None, depth_fn=None, tool_radius=None):
    """
    Called by ``RuntimeManager.run_calibration`` and
    ``RuntimeManager.run_center_calibration`` through ``menu_service``.

    Real-time calibration using API reading.
    
    Controls:
        w/a/s/d/t/g: adjust offset (same as original)
        c:           click Side A surface for flip-based calibration
        f:           auto-flip 180 degrees and click Side B (needs 'c' first)
        n:           single-click depth-based calibration (needs depth_fn + tool_radius)
                     Uses IGEV depth + known tool radius to compute axis center from one click
        r:           apply mean correction to offset
        q:           quit (prompts to apply if corrections pending)
    
    When tool_offset is provided, an orange circle shows the j6f (gripper tip)
    position after tool_offset correction.

    If `cap_0`/`cap_1` are provided (VideoCapture-like objects with `.read()`), they will be reused.
    This avoids reopening /dev/video* when the main player already owns the camera streams.
    
    Args:
        offset:       [x, y, z] hand-eye calibration offset (kinematics_offset)
        arm_id:       which PSA arm to use
        cap_0/cap_1:  optional pre-opened camera captures
        tool_offset:  [x, y, z] tool offset for j6->gripper tip transform.
        depth_fn:     callable(left_img, right_img) -> depth_map (HxW float, meters).
                      Called on demand when 'n' is pressed with current rectified frames.
                      If None, 'n' mode is disabled.
        tool_radius:  tool radius in meters (e.g. 0.0045 for 4.5mm).
                      If None, 'n' mode is disabled.
    """
    owns_caps = False
    use_tool_rectify = tool_offset is not None
    if use_tool_rectify:
        tool_offset = np.array(tool_offset, dtype=float)
    # edit for csr
    if cap_0 is None:
        cap_0 = VideoCapture(player_opts.video_left)
        owns_caps = True
    if cap_1 is None:
        cap_1 = VideoCapture(player_opts.video_right)
        owns_caps = True
    p= ArmProxy(node_, arm_id)
    p_ecm = ArmProxy(node_, "psa2")
    #edit for csr end
    
    # 创建列表存储所有数据点
    calibration_points = []
    
    while(not p.is_connected):
        print("waiting for connection")
        read_measured_cp(p)

    while(not p_ecm.is_connected):
        read_measured_cp(p_ecm)

    # Capture the correction reference from the command/PSM pose only.
    reference_pose = read_command_cp(p)
    set_shaft_angle_reference(
        [reference_pose.p[i] for i in range(3)],
        [[reference_pose.M[row, col] for col in range(3)] for row in range(3)],
    )

    for i in range(10):
        frame1 = cap_0.read()

    # offset = [-0.0032999999999999995, -0.005399999999999999, -0.02010000000000002]
    scale = 0.0003
    z_safe_min = 0.012  # maintain at least 12mm separation
    max_z_step = 0.003
    windows_initialized = False
    correction_samples = []  # 3D correction vectors from click-mode triangulation
    pending_surface = None       # Side A surface point (waiting for flip)
    pending_calibrated = None    # calibrated_pos at time of Side A
    
    t_matrix = CALIB6_T_MATRIX
    
    while True:
        frame1 = cap_0.read()
        frame2 = cap_1.read()

        if frame1 is None or frame2 is None:
            continue

        frame1,frame2=my_rectify(frame1,frame2,fs)
        
        tool_pose_cam = _read_camera_tool_pose(p, p_ecm)
        robot_pos = tool_pose_cam.p
        key = _calib_wait_key(1)
        if key != -1:
            key = key & 0xFF
        if key == ord('w'):
            offset[1] -= scale
        elif key == ord('s'):
            offset[1] += scale
        elif key == ord('a'):
            offset[0] -= scale
        elif key == ord('d'):
            offset[0] += scale
        elif key == ord('t'):
            offset[2] += scale
        elif key == ord('g'):
            offset[2] -= scale
            
        # Step 1: Apply hand-eye calibration offset (same as original)
        calibrated_pos = np.array([robot_pos[0]+offset[0], robot_pos[1]+offset[1], robot_pos[2]+offset[2]])

        # Step 2: Get current tool rotation
        tool_rot = tool_pose_cam.M
        rot_matrix = np.array([
            [tool_rot[0, 0], tool_rot[0, 1], tool_rot[0, 2]],
            [tool_rot[1, 0], tool_rot[1, 1], tool_rot[1, 2]],
            [tool_rot[2, 0], tool_rot[2, 1], tool_rot[2, 2]]
        ])

        # Step 3: Project j6 position (same as original, always calibrated_pos)
        u, v = map(round, project_camera_point(calibrated_pos, intrinsics_matrix))

        calibrated_pos_right = convert_pos(calibrated_pos, t_matrix)
        u_r, v_r = map(round, project_camera_point(calibrated_pos_right, intrinsics_matrix_right))

        # Step 4: If tool_offset provided, also project j6f (gripper tip) position
        if use_tool_rectify:
            j6f_pos = _j6_to_j6f_cam(rot_matrix, calibrated_pos, tool_offset)
            u_j6f, v_j6f = map(round, project_camera_point(j6f_pos, intrinsics_matrix))

            j6f_pos_right = convert_pos(j6f_pos, t_matrix)
            u_j6f_r, v_j6f_r = map(round, project_camera_point(j6f_pos_right, intrinsics_matrix_right))

        # 显示提示信息
        display_frame1 = frame1.copy()
        display_frame2 = frame2.copy()

        frame_height, _ = display_frame1.shape[:2]
        display_frame2_height, _ = display_frame2.shape[:2]

        cv2.putText(display_frame1, "Press ENTER to save point", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame1, f"Points saved: {len(calibration_points)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if use_tool_rectify:
            cv2.putText(display_frame1, f"J6 XYZ (m): {calibrated_pos[0]:.4f}, {calibrated_pos[1]:.4f}, {calibrated_pos[2]:.4f}", (10, frame_height - 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display_frame1, f"J6f/Gripper XYZ (m): {j6f_pos[0]:.4f}, {j6f_pos[1]:.4f}, {j6f_pos[2]:.4f}", (10, frame_height - 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            cv2.putText(display_frame1, f"Tool offset: [{tool_offset[0]:.4f}, {tool_offset[1]:.4f}, {tool_offset[2]:.4f}]", (10, frame_height - 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
        else:
            cv2.putText(display_frame1, f"Tool XYZ (m): {calibrated_pos[0]:.4f}, {calibrated_pos[1]:.4f}, {calibrated_pos[2]:.4f}", (10, frame_height - 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display_frame1, f"Projection (px): ({u}, {v})", (10, frame_height - 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.putText(display_frame2, "Right camera view", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame2, f"Projection (px): ({u_r}, {v_r})", (10, display_frame2_height - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(display_frame2, f"Tool XYZ@right (m): {calibrated_pos_right[0]:.4f}, {calibrated_pos_right[1]:.4f}, {calibrated_pos_right[2]:.4f}", (10, display_frame2_height - 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        axis_length = 0.01  # 1 cm axis visualization
        axis_info = [
            ("X", rot_matrix[:, 0], (0, 0, 255)),
            ("Y", rot_matrix[:, 1], (0, 255, 0)),
            ("Z", rot_matrix[:, 2], (255, 0, 0)),
        ]

        axis_text_y = frame_height - 60
        for axis_name, axis_dir, color in axis_info:
            axis_end = calibrated_pos + axis_dir * axis_length
            axis_u, axis_v = map(round, project_camera_point(axis_end, intrinsics_matrix))

            axis_end_right = convert_pos(axis_end, t_matrix)
            axis_u_r, axis_v_r = map(round, project_camera_point(axis_end_right, intrinsics_matrix_right))

            cv2.line(display_frame1, (u, v), (axis_u, axis_v), color, 2)
            cv2.circle(display_frame1, (axis_u, axis_v), 6, color, -1)
            cv2.putText(display_frame1, axis_name, (axis_u + 5, axis_v - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.line(display_frame2, (u_r, v_r), (axis_u_r, axis_v_r), color, 2)
            cv2.circle(display_frame2, (axis_u_r, axis_v_r), 6, color, -1)
            cv2.putText(display_frame2, axis_name, (axis_u_r + 5, axis_v_r - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.putText(display_frame1,
                        f"{axis_name}-dir: [{axis_dir[0]:.3f}, {axis_dir[1]:.3f}, {axis_dir[2]:.3f}]",
                        (10, axis_text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            axis_text_y -= 25

        # White circle = j6 (same as original)
        cv2.circle(display_frame1, (u, v), 10, (255, 255, 255), 2)
        cv2.circle(display_frame1, (u, v), 6, (0, 0, 0), -1)
        cv2.circle(display_frame2, (u_r, v_r), 10, (255, 255, 255), 2)
        cv2.circle(display_frame2, (u_r, v_r), 6, (0, 0, 0), -1)

        # Orange circle = j6f (gripper tip) + connecting line
        if use_tool_rectify:
            cv2.circle(display_frame1, (u_j6f, v_j6f), 8, (0, 165, 255), 2)
            cv2.circle(display_frame1, (u_j6f, v_j6f), 4, (0, 165, 255), -1)
            cv2.line(display_frame1, (u, v), (u_j6f, v_j6f), (0, 165, 255), 1, cv2.LINE_AA)

            cv2.circle(display_frame2, (u_j6f_r, v_j6f_r), 8, (0, 165, 255), 2)
            cv2.circle(display_frame2, (u_j6f_r, v_j6f_r), 4, (0, 165, 255), -1)
            cv2.line(display_frame2, (u_r, v_r), (u_j6f_r, v_j6f_r), (0, 165, 255), 1, cv2.LINE_AA)

        # HUD: show controls and correction info
        hud_y = 90
        has_depth_mode = depth_fn is not None and tool_radius is not None
        hud_keys = "w/a/s/d/t/g:offset  c/f:flip-cal"
        if has_depth_mode:
            hud_keys += "  n:depth-cal"
        hud_keys += "  r:apply  q:quit"
        cv2.putText(display_frame1, hud_keys, (10, hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        hud_y += 20
        if pending_surface is not None:
            cv2.putText(display_frame1, "Side A recorded - rotate 180 then press 'f' for side B",
                        (10, hud_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
            hud_y += 20
        if correction_samples:
            mean_corr = np.mean(correction_samples, axis=0)
            cv2.putText(display_frame1, f"Corrections: {len(correction_samples)}  mean=[{mean_corr[0]:.4f}, {mean_corr[1]:.4f}, {mean_corr[2]:.4f}]",
                        (10, hud_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        if CALIBRATION_UI_HOOK is None:
            if not windows_initialized:
                cv2.namedWindow("left_camera_projection", cv2.WINDOW_NORMAL)
                cv2.namedWindow("right_camera_projection", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("left_camera_projection", 640, 480)
                cv2.resizeWindow("right_camera_projection", 640, 480)
                windows_initialized = True

        _calib_show("left_camera_projection", display_frame1)
        _calib_show("right_camera_projection", display_frame2)

        if key == ord('c') or key == ord('f'):
            is_side_b = (key == ord('f'))
            side_label = "B (flipped)" if is_side_b else "A"
            
            if is_side_b and pending_surface is None:
                print("[WARNING] No side A recorded yet. Press 'c' first for side A.")
                continue
            
            if is_side_b:
                # === AUTO FLIP: rotate 180 degrees around current gripper Z axis ===
                print("\n[AUTO FLIP] Rotating tool 180 degrees around gripper Z axis...")
                try:
                    _flip_around_gripper_z(p, direction=1)
                    print("  Flip motion sent, waiting for settle...")
                    # Flush stale frames from camera buffer
                    for _ in range(20):
                        cap_0.read()
                        cap_1.read()
                    time.sleep(0.5)
                    frame1 = cap_0.read()
                    frame2 = cap_1.read()
                    if frame1 is not None and frame2 is not None:
                        frame1, frame2 = my_rectify(frame1, frame2, fs)
                except Exception as e:
                    print(f"  [ERROR] Auto flip failed: {e}")
                    print("  Please manually rotate the tool 180 degrees, then press 'f' again.")
                    continue
            
            # === CLICK MODE with clean frames ===
            print(f"\n[CLICK MODE - Side {side_label}] Pick j6 surface in LEFT image...")
            
            pt_left = _pick_point_on_image("left_camera_projection", frame1,
                                            f"Side {side_label}: click j6 surface (LEFT)")
            if pt_left is None:
                print("  Cancelled.")
                if is_side_b:
                    try:
                        _flip_around_gripper_z(p, direction=-1)
                    except Exception:
                        pass
                continue
            print(f"  Left confirmed: {pt_left}")
            
            print(f"[CLICK MODE - Side {side_label}] Pick same j6 surface in RIGHT image...")
            pt_right = _pick_point_on_image("right_camera_projection", frame2,
                                             f"Side {side_label}: click j6 surface (RIGHT)")
            if pt_right is None:
                print("  Cancelled.")
                if is_side_b:
                    try:
                        _flip_around_gripper_z(p, direction=-1)
                    except Exception:
                        pass
                continue
            print(f"  Right confirmed: {pt_right}")
            
            # Read current calibrated position
            current_tool_pose_cam = _read_camera_tool_pose(p, p_ecm)
            cur_robot_pos = current_tool_pose_cam.p
            cur_calibrated = np.array([cur_robot_pos[0]+offset[0],
                                        cur_robot_pos[1]+offset[1],
                                        cur_robot_pos[2]+offset[2]])
            
            # Triangulate
            surface_3d = _triangulate_point(
                float(pt_left[0]), float(pt_left[1]),
                float(pt_right[0]), float(pt_right[1]),
                intrinsics_matrix, intrinsics_matrix_right, t_matrix
            )
            print(f"  Surface 3D (Side {side_label}): [{surface_3d[0]:.5f}, {surface_3d[1]:.5f}, {surface_3d[2]:.5f}]")
            
            if not is_side_b:
                # Side A: store and wait for flip
                pending_surface = surface_3d.copy()
                pending_calibrated = cur_calibrated.copy()
                print("  Side A stored. Press 'f' to auto-flip and pick side B.")
            else:
                # Side B: average with side A to get center
                center_3d = (pending_surface + surface_3d) / 2.0
                calibrated_ref = (pending_calibrated + cur_calibrated) / 2.0
                correction = center_3d - calibrated_ref
                correction_samples.append(correction)
                
                radius_est = np.linalg.norm(surface_3d - pending_surface) / 2.0
                print(f"  Side A surface: [{pending_surface[0]:.5f}, {pending_surface[1]:.5f}, {pending_surface[2]:.5f}]")
                print(f"  Side B surface: [{surface_3d[0]:.5f}, {surface_3d[1]:.5f}, {surface_3d[2]:.5f}]")
                print(f"  === Center 3D:  [{center_3d[0]:.5f}, {center_3d[1]:.5f}, {center_3d[2]:.5f}]")
                print(f"  Calibrated ref: [{calibrated_ref[0]:.5f}, {calibrated_ref[1]:.5f}, {calibrated_ref[2]:.5f}]")
                print(f"  Correction:     [{correction[0]:.5f}, {correction[1]:.5f}, {correction[2]:.5f}]")
                print(f"  Estimated tool radius: {radius_est*1000:.2f} mm")
                print(f"  Sample #{len(correction_samples)} recorded.")
                
                if len(correction_samples) >= 2:
                    mean_corr = np.mean(correction_samples, axis=0)
                    std_corr = np.std(correction_samples, axis=0)
                    print(f"  --- Running mean: [{mean_corr[0]:.5f}, {mean_corr[1]:.5f}, {mean_corr[2]:.5f}]")
                    print(f"  --- Running std:  [{std_corr[0]:.5f}, {std_corr[1]:.5f}, {std_corr[2]:.5f}]")
                
                pending_surface = None
                pending_calibrated = None
                
                # Flip back to original orientation
                print("  Flipping back to original orientation...")
                try:
                    _flip_around_gripper_z(p, direction=-1)
                    print("  Flip-back complete.")
                except Exception as e:
                    print(f"  [WARNING] Flip-back failed: {e}")
                
                # Summary and prompt
                mean_corr = np.mean(correction_samples, axis=0)
                print(f"\n  ========================================")
                print(f"  Samples collected: {len(correction_samples)}")
                print(f"  Mean correction:   [{mean_corr[0]:.5f}, {mean_corr[1]:.5f}, {mean_corr[2]:.5f}]")
                print(f"  Current offset:    {list(offset)}")
                suggested = [offset[0]+mean_corr[0], offset[1]+mean_corr[1], offset[2]+mean_corr[2]]
                print(f"  Suggested offset:  {[f'{x:.6f}' for x in suggested]}")
                print(f"  ========================================")
                print(f"  Press 'c' to collect more samples")
                print(f"  Press 'r' to apply correction and continue")
                print(f"  Press 'q' to quit")

        elif key == ord('n') and depth_fn is not None and tool_radius is not None:
            # === DEPTH-BASED SINGLE-CLICK CALIBRATION ===
            print(f"\n[DEPTH CAL] Computing IGEV depth from current frames...")
            try:
                # IGEV expects RGB input; frame1/frame2 from my_rectify are BGR
                frame1_rgb = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
                frame2_rgb = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
                depth_img = depth_fn(frame1_rgb, frame2_rgb)
                if depth_img is None:
                    print("  [ERROR] depth_fn returned None")
                    continue
                
                # Resize depth to match frame dimensions if needed
                frame_h, frame_w = frame1.shape[:2]
                depth_h, depth_w = depth_img.shape[:2]
                if (depth_h, depth_w) != (frame_h, frame_w):
                    print(f"  Resizing depth {depth_w}x{depth_h} -> {frame_w}x{frame_h}")
                    depth_img = cv2.resize(depth_img, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)
                
                print(f"  Depth (full-res, matches frame): shape={depth_img.shape}, range=[{np.nanmin(depth_img):.4f}, {np.nanmax(depth_img):.4f}] m")
                
                # Match VisPlayer.init_run / run_step / _convert_depth_to_pointcloud: depth is
                # cv2.resize(..., (320, 240)) and point clouds use mani_intrinsics_matrix — NOT
                # full-res depth + intrinsics_matrix. Using the latter here made 3D / point clouds
                # disagree with the main pipeline and depth_to_pc when fed saved depth.npy.
                pc_w, pc_h = 320, 240
                depth_for_pc = cv2.resize(depth_img, (pc_w, pc_h), interpolation=cv2.INTER_NEAREST)
                print(f"  Depth for 3D (matches player point cloud): resized to {pc_w}x{pc_h}, range=[{np.nanmin(depth_for_pc):.4f}, {np.nanmax(depth_for_pc):.4f}] m")
                
                # Save depth image for debugging
                try:
                    save_dir = "/home/claude"  # default
                    if hasattr(player_opts, 'save_dir'):
                        save_dir = player_opts.save_dir
                    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    os.makedirs(os.path.join(save_dir, "calib_depth"), exist_ok=True)
                    depth_save_path = os.path.join(save_dir, f"calib_depth/cali_depth_{timestamp}.npy")
                    depth_vis_path = os.path.join(save_dir, f"calib_depth/cali_depth_vis_{timestamp}.png")
                    cv2.imwrite(os.path.join(save_dir, f"calib_depth/frame1_{timestamp}.png"), frame1)
                    np.save(depth_save_path, depth_for_pc)
                    # # Save colorized visualization
                    # depth_vis = depth_img.copy()
                    # depth_vis[~np.isfinite(depth_vis)] = 0
                    # if depth_vis.max() > depth_vis.min():
                    #     depth_vis = (depth_vis - depth_vis.min()) / (depth_vis.max() - depth_vis.min())
                    # depth_vis = (depth_vis * 255).astype(np.uint8)
                    # depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
                    # cv2.imwrite(depth_vis_path, depth_vis)
                    print(f"  Depth saved: {depth_save_path}")
                except Exception as e:
                    print(f"  [WARNING] Could not save depth: {e}")
                    
            except Exception as e:
                print(f"  [ERROR] depth_fn failed: {e}")
                continue
            
            print(f"  Click j6 surface in LEFT image (radius={tool_radius*1000:.1f}mm)...")
            
            pt = _pick_point_on_image("left_camera_projection", frame1,
                                       f"Depth-cal: click j6 surface (radius={tool_radius*1000:.1f}mm)")
            if pt is None:
                print("  Cancelled.")
            else:
                print(f"  Clicked (full-res px): ({pt[0]}, {pt[1]})")
                
                fh, fw = frame1.shape[:2]
                pc_w, pc_h = 320, 240
                # Same mapping as resizing the image to (pc_w, pc_h) for depth / main pipeline
                u_pc = float(pt[0]) * (pc_w / float(fw))
                v_pc = float(pt[1]) * (pc_h / float(fh))
                
                # Get tool axis in camera frame
                tool_axis_cam = rot_matrix[:, 2]  # gripper Z in cam frame
                
                center_3d, surface_3d = _surface_to_center(
                    u_pc, v_pc, depth_for_pc, player_opts.mani_intrinsics_matrix,
                    tool_axis_cam, tool_radius
                )
                
                if center_3d is not None:
                    # Only trust X/Y from IGEV depth; Z from arm is more reliable
                    # (IGEV depth on metallic tool surface is often inaccurate)
                    correction_xy = center_3d - calibrated_pos
                    correction = np.array([correction_xy[0], correction_xy[1], 0.0])
                    correction_samples.append(correction)
                    
                    depth_val = depth_for_pc[
                        int(np.clip(v_pc, 0, depth_for_pc.shape[0] - 1)),
                        int(np.clip(u_pc, 0, depth_for_pc.shape[1] - 1))]
                    print(f"  IGEV depth at click (320x240 cell): {depth_val*1000:.2f} mm")
                    print(f"  Surface 3D:     [{surface_3d[0]:.5f}, {surface_3d[1]:.5f}, {surface_3d[2]:.5f}]")
                    print(f"  Center 3D:      [{center_3d[0]:.5f}, {center_3d[1]:.5f}, {center_3d[2]:.5f}]")
                    print(f"  Calibrated pos: [{calibrated_pos[0]:.5f}, {calibrated_pos[1]:.5f}, {calibrated_pos[2]:.5f}]")
                    print(f"  Raw diff (XYZ): [{correction_xy[0]:.5f}, {correction_xy[1]:.5f}, {correction_xy[2]:.5f}]")
                    print(f"  Correction (XY only, Z=0): [{correction[0]:.5f}, {correction[1]:.5f}, {correction[2]:.5f}]")
                    print(f"  (Z kept from arm — IGEV depth on tool surface unreliable)")
                    print(f"  Sample #{len(correction_samples)} recorded.")
                    
                    if len(correction_samples) >= 2:
                        mean_corr = np.mean(correction_samples, axis=0)
                        std_corr = np.std(correction_samples, axis=0)
                        print(f"  --- Running mean: [{mean_corr[0]:.5f}, {mean_corr[1]:.5f}, {mean_corr[2]:.5f}]")
                        print(f"  --- Running std:  [{std_corr[0]:.5f}, {std_corr[1]:.5f}, {std_corr[2]:.5f}]")
                else:
                    print("  [ERROR] Could not compute center — invalid depth")

        elif key == ord('n'):
            # n pressed but depth_fn or tool_radius not provided
            print("\n[DEPTH CAL] Not available — depth_fn or tool_radius not provided.")
            print("  Call with: depth_fn=player._get_depth, tool_radius=0.0045")

        elif key == ord('r') and correction_samples:
            # Apply mean correction to offset
            mean_corr = np.mean(correction_samples, axis=0)
            old_offset = offset.copy() if isinstance(offset, np.ndarray) else list(offset)
            offset[0] += mean_corr[0]
            offset[1] += mean_corr[1]
            offset[2] += mean_corr[2]
            print(f"\n[APPLY] Offset updated: {old_offset} -> {list(offset)}")
            print(f"  Applied mean correction from {len(correction_samples)} samples: {mean_corr.tolist()}")
            correction_samples.clear()

        elif key == ord('q'):
            # Auto-apply if there are pending corrections
            if correction_samples:
                mean_corr = np.mean(correction_samples, axis=0)
                suggested = [offset[0]+mean_corr[0], offset[1]+mean_corr[1], offset[2]+mean_corr[2]]
                print(f"\n[QUIT] {len(correction_samples)} pending corrections, mean: [{mean_corr[0]:.5f}, {mean_corr[1]:.5f}, {mean_corr[2]:.5f}]")
                print(f"  Current offset:   {list(offset)}")
                print(f"  Suggested offset: {[f'{x:.6f}' for x in suggested]}")
                print(f"  Press 'y' to apply before quitting, any other key to discard")
                apply_key = _calib_wait_key(0)
                if apply_key == ord('y'):
                    offset[0] += mean_corr[0]
                    offset[1] += mean_corr[1]
                    offset[2] += mean_corr[2]
                    print(f"  Applied! Final offset: {list(offset)}")
                else:
                    print(f"  Discarded. Offset unchanged: {list(offset)}")
            print("Final offset:", offset)
            if use_tool_rectify:
                print("Tool offset used:", tool_offset.tolist())
            break

    _safe_destroy_calibration_windows()
    if owns_caps:
        try:
            cap_0.release()
        except Exception:
            pass
        try:
            cap_1.release()
        except Exception:
            pass
    return offset






def reset_arm_to_initial_pose(player_instance):
    """Return the calibration arm to its recorded initial pose.

    Called by calibration recovery/reset flows after calibration movement. It
    is separate from ``RuntimeManager.reset_arm``, which is the normal
    post-task reset.
    """
    if not hasattr(player_instance, 'initial_pose') or player_instance.initial_pose is None:
        print(f"{viz.status_indicator('error', 'No initial pose stored. Cannot reset arm.')}")
        return False

    if not hasattr(player_instance, 'p') or player_instance.p is None:
        print(f"{viz.status_indicator('error', 'No active arm proxy available for reset.')}")
        return False

    viz.print_banner("ARM RESET", 'yellow')
    print(f"{viz.status_indicator('robot', 'Resetting arm to camera-referenced waypoint...')}")

    def ensure_base_transform() -> Optional[np.ndarray]:
        cached = getattr(player_instance, 'basePSM_T_cam', None)
        if cached is not None:
            return cached
        try:
            if bool(getattr(player_instance.player_opts, "use_calibrated_function", False)):
                proxy_ecm = getattr(player_instance, "p2", None)
                if proxy_ecm is None:
                    voice_player = getattr(player_instance, "voice_player", None)
                    proxy_ecm = getattr(voice_player, "p2", None)
                if proxy_ecm is None:
                    raise RuntimeError("PSA2 proxy is unavailable for arm reset.")
                cam_T_basePSM_raw = compute_cam_T_rcmtool(
                    proxy_tool=player_instance.p,
                    proxy_ecm=proxy_ecm,
                )
                cam_T_basePSM = cam_T_basePSM_raw
                player_instance.cam_T_basePSM = cam_T_basePSM
                player_instance.basePSM_T_cam = np.linalg.inv(cam_T_basePSM)
                return player_instance.basePSM_T_cam

            player_instance.p.read_pose_twist_jaw()
            ecm_pose = player_instance.p.pose
            ecm_pos = ecm_pose.p
            ecm_rot = ecm_pose.M
            tip_pose_psm = np.array([
                [ecm_rot[0, 0], ecm_rot[0, 1], ecm_rot[0, 2], ecm_pos[0]],
                [ecm_rot[1, 0], ecm_rot[1, 1], ecm_rot[1, 2], ecm_pos[1]],
                [ecm_rot[2, 0], ecm_rot[2, 1], ecm_rot[2, 2], ecm_pos[2]],
                [0.0, 0.0, 0.0, 1.0]
            ])

            psm_pose = read_command_cp(player_instance.p)
            psm_pos = psm_pose.p
            psm_rot = psm_pose.M
            rcm_pose_psm = np.array([
                [psm_rot[0, 0], psm_rot[0, 1], psm_rot[0, 2], psm_pos[0]],
                [psm_rot[1, 0], psm_rot[1, 1], psm_rot[1, 2], psm_pos[1]],
                [psm_rot[2, 0], psm_rot[2, 1], psm_rot[2, 2], psm_pos[2]],
                [0.0, 0.0, 0.0, 1.0]
            ])

            cam_T_basePSM_raw = tip_pose_psm @ np.linalg.inv(rcm_pose_psm)
            cam_T_basePSM = cam_T_basePSM_raw
            player_instance.cam_T_basePSM = cam_T_basePSM
            player_instance.basePSM_T_cam = np.linalg.inv(cam_T_basePSM)
            return player_instance.basePSM_T_cam
        except Exception as exc:
            print(f"{viz.status_indicator('error', f'Unable to compute camera transform: {exc}')}")
            return None

    def resolve_target_pixel(full_resolution: Tuple[float, float]) -> np.ndarray:
        pixel = getattr(player_instance.player_opts, 'reset_camera_pixel', None)
        if isinstance(pixel, (list, tuple)) and len(pixel) == 2:
            return np.array(pixel, dtype=float)

        ratio = getattr(player_instance.player_opts, 'reset_camera_ratio', (0.8, 0.2))
        if not isinstance(ratio, (list, tuple)) or len(ratio) != 2:
            ratio = (0.8, 0.2)
        ratio_x = float(np.clip(ratio[0], 0.0, 1.0))
        ratio_y = float(np.clip(ratio[1], 0.0, 1.0))

        return np.array([
            ratio_x * (full_resolution[0] - 1.0),
            ratio_y * (full_resolution[1] - 1.0)
        ], dtype=float)

    def sample_depth(depth_img: Optional[np.ndarray],
                     full_pixel: np.ndarray,
                     full_resolution: Tuple[float, float]) -> Tuple[float, Optional[Tuple[int, int]]]:
        depth_bias = getattr(player_instance.player_opts, 'reset_depth_bias', 0.0)
        default_depth = getattr(player_instance.player_opts, 'reset_default_depth', 0.04)
        if depth_img is None or depth_img.size == 0:
            return max(default_depth + depth_bias, 1e-4), None

        if depth_img.ndim > 2:
            depth_array = depth_img[:, :, 0]
        else:
            depth_array = depth_img

        depth_h, depth_w = depth_array.shape
        full_w, full_h = full_resolution
        ratio_x = full_pixel[0] / max(full_w - 1.0, 1.0)
        ratio_y = full_pixel[1] / max(full_h - 1.0, 1.0)
        depth_x = int(np.clip(round(ratio_x * (depth_w - 1)), 0, depth_w - 1))
        depth_y = int(np.clip(round(ratio_y * (depth_h - 1)), 0, depth_h - 1))

        depth_value = float(depth_array[depth_y, depth_x])
        if not np.isfinite(depth_value) or depth_value <= 0:
            valid = depth_array[np.isfinite(depth_array) & (depth_array > 0)]
            depth_value = float(np.median(valid)) if valid.size > 0 else default_depth

        depth_value = max(depth_value + depth_bias, 1e-4)
        return depth_value, (depth_x, depth_y)

    try:
        current_pose = read_command_cp(player_instance.p)
    except Exception as exc:
        print(f"{viz.status_indicator('error', f'Unable to read current pose before reset: {exc}')}")
        return False
    current_z = float(current_pose.p[2])

    base_transform = ensure_base_transform()
    if base_transform is None:
        print(f"{viz.status_indicator('warning', 'Falling back to stored initial pose due to missing transforms.')}")
        move_cp_limited(player_instance.p, player_instance.initial_pose, acc=0.5, duration=6, jaw=0.65)
        time.sleep(4)
        return True

    full_resolution = getattr(player_instance.player_opts, 'reset_full_resolution', (800, 600))
    if not (isinstance(full_resolution, (list, tuple)) and len(full_resolution) == 2):
        full_resolution = (800, 600)
    full_resolution = (float(full_resolution[0]), float(full_resolution[1]))

    target_pixel_full = resolve_target_pixel(full_resolution)
    depth_value, depth_index = sample_depth(getattr(player_instance, 'depth_img', None),
                                            target_pixel_full,
                                            full_resolution)

    camera_offset_xy = getattr(player_instance.player_opts, 'reset_camera_offset_xy', (0.0, 0.0))
    if not (isinstance(camera_offset_xy, (list, tuple)) and len(camera_offset_xy) == 2):
        camera_offset_xy = (0.0, 0.0)

    camera_point = player_instance.convert_point_to_camera_axis(
        target_pixel_full[0],
        target_pixel_full[1],
        depth_value,
        player_instance.intrinsics_matrix,
        offset_x=float(camera_offset_xy[0]),
        offset_y=float(camera_offset_xy[1])
    )
    camera_point = np.asarray(camera_point, dtype=float)
    position_offset = getattr(player_instance.player_opts, 'reset_position_offset', (0.0, 0.0, 0.0))
    if isinstance(position_offset, (list, tuple)) and len(position_offset) == 3:
        camera_point += np.array(position_offset, dtype=float)

    world_point = player_instance.convert_pos(camera_point, base_transform)
    world_point = np.asarray(world_point, dtype=float)
    
    # Get Z height offset (positive = higher, negative = lower)
    reset_z_offset = getattr(player_instance.player_opts, 'reset_z_offset', 0)  # Default 0cm higher
    if not isinstance(reset_z_offset, (int, float)):
        reset_z_offset = 0
    
    # Apply Z offset relative to current height
    target_z = current_z + float(reset_z_offset)
    world_point[2] = target_z

    reset_pose = PyCSR.Frame(
        current_pose.M,
        PyCSR.Vector(float(world_point[0]), float(world_point[1]), target_z)
    )

    target_ratio = (
        target_pixel_full[0] / max(full_resolution[0] - 1.0, 1.0),
        target_pixel_full[1] / max(full_resolution[1] - 1.0, 1.0)
    )

    info_message = (
        f"Reset pixel ({target_pixel_full[0]:.1f}, {target_pixel_full[1]:.1f}) "
        f"(ratio {target_ratio[0]:.3f}, {target_ratio[1]:.3f}) "
        f"-> camera XYZ {camera_point.tolist()} "
        f"-> base XYZ {world_point.tolist()} "
        f"with depth {depth_value:.4f} m, Z offset {reset_z_offset*1000:.1f} mm"
    )
    print(viz.status_indicator('info', info_message))

    move_cp_limited(player_instance.p, current_pose, acc=0.5, duration=1.0, jaw=0.65)
    time.sleep(1.0)
    move_cp_limited(player_instance.p, reset_pose, acc=1.0, duration=7.0, jaw=0.65)
    time.sleep(3.0)

    final_pose = read_command_cp(player_instance.p)
    final_pos = np.array([final_pose.p[0], final_pose.p[1], final_pose.p[2]])
    delta = np.linalg.norm(final_pos - world_point)

    if delta < 0.008:
        print(f"{viz.status_indicator('success', 'Arm successfully reset to camera waypoint!')}")
        print(f"{viz.status_indicator('info', f'Pose delta: {delta*1000:.2f} mm')}")
    else:
        print(f"{viz.status_indicator('warning', 'Arm reset completed, but deviation is larger than expected.')}")
        print(f"{viz.status_indicator('info', f'Pose delta: {delta*1000:.2f} mm')}")

    player_instance.last_reset_target = {
        "full_pixel": (float(target_pixel_full[0]), float(target_pixel_full[1])),
        "pixel_ratio": (float(target_ratio[0]), float(target_ratio[1])),
        "depth_index": depth_index,
        "depth": float(depth_value),
        "camera_point": camera_point.tolist(),
        "world_point": world_point.tolist()
    }

    return True
    
if __name__=="__main__":
    test_calibration_realtime_readapi_n()

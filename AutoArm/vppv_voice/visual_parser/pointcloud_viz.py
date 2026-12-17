import cv2
import numpy as np
import matplotlib.pyplot as plt

TRAJ_VIZ_HOOK = None


def set_trajectory_visualization_hook(hook_fn):
    """
    Optional hook to customize trajectory visualization (e.g. embed in a GUI).

    Expected signature: ``hook_fn(kind: str, payload: dict) -> Any``,
    where ``kind`` is ``\"2d\"`` or ``\"3d\"`` and ``payload`` matches the
    arguments of ``visualize_waypoints_2d`` / ``visualize_waypoints_3d``.
    """
    global TRAJ_VIZ_HOOK
    TRAJ_VIZ_HOOK = hook_fn


def visualize_waypoints_2d(
    color_img,
    intrinsics_matrix,
    waypoints_cam_frame,
    waypoints_rotations,
    tool_position_cam,
    window_name,
    close_event=None,
    cancel_event=None,
    task_type=None,
    unreachable_indices=None,
    rl_waypoints_cam_frame=None,
    failed_positions=None,
    distortion_coeffs=None,
):
    # Reachability checks use semantic names, while the overlay uses visible
    # waypoint indices. Map the standard servo-stage names at this boundary.
    unreachable = set()
    for value in unreachable_indices or []:
        try:
            unreachable.add(int(value))
        except (TypeError, ValueError):
            continue
    waypoint_count = len(waypoints_cam_frame or [])
    for name in failed_positions or []:
        name = str(name)
        if name == "pre-grasp" and waypoint_count:
            unreachable.add(0)
        elif name in ("final grasp", "post-grasp (lift)") and waypoint_count:
            unreachable.add(waypoint_count - 1)
    unreachable_indices = sorted(unreachable)
    if TRAJ_VIZ_HOOK is not None:
        return TRAJ_VIZ_HOOK(
            "2d",
            {
                "color_img": color_img,
                "intrinsics_matrix": intrinsics_matrix,
                "distortion_coeffs": distortion_coeffs,
                "waypoints_cam_frame": waypoints_cam_frame,
                "waypoints_rotations": waypoints_rotations,
                "tool_position_cam": tool_position_cam,
                "window_name": window_name,
                "close_event": close_event,
                "cancel_event": cancel_event,
                "task_type": task_type,
                "unreachable_indices": unreachable_indices,
                "rl_waypoints_cam_frame": rl_waypoints_cam_frame,
                "failed_positions": failed_positions,
            },
        )
    # Import lazily to avoid module-load path ordering issues.
    from depth_to_pc import visualize_waypoints_2d_on_image

    return visualize_waypoints_2d_on_image(
        color_img=color_img,
        intrinsics_matrix=intrinsics_matrix,
        distortion_coeffs=distortion_coeffs,
        waypoints_cam_frame=waypoints_cam_frame,
        waypoints_rotations=waypoints_rotations,
        tool_position_cam=tool_position_cam,
        window_name=window_name,
        close_event=close_event,
        cancel_event=cancel_event,
        task_type=task_type,
        unreachable_indices=unreachable_indices,
        rl_waypoints_cam_frame=rl_waypoints_cam_frame,
        failed_positions=failed_positions,
    )


def visualize_waypoints_3d(
    depth_img,
    color_img,
    intrinsics_matrix,
    waypoints_cam_frame,
    waypoints_rotations,
    tool_position_cam,
    window_name,
):
    if TRAJ_VIZ_HOOK is not None:
        return TRAJ_VIZ_HOOK(
            "3d",
            {
                "depth_img": depth_img,
                "color_img": color_img,
                "intrinsics_matrix": intrinsics_matrix,
                "waypoints_cam_frame": waypoints_cam_frame,
                "waypoints_rotations": waypoints_rotations,
                "tool_position_cam": tool_position_cam,
                "window_name": window_name,
            },
        )
    # Import lazily to avoid module-load path ordering issues.
    from depth_to_pc import visualize_waypoints_on_pointcloud

    return visualize_waypoints_on_pointcloud(
        depth_img=depth_img,
        color_img=color_img,
        intrinsics_matrix=intrinsics_matrix,
        waypoints_cam_frame=waypoints_cam_frame,
        waypoints_rotations=waypoints_rotations,
        tool_position_cam=tool_position_cam,
        window_name=window_name,
    )


def visualize_rgb_depth_seg_blocking(
    *,
    color_bgr,
    depth,
    seg,
    prompt_point=None,
    prompt_point_2=None,
    window_name="Task Preview (RGB / Depth / Seg)",
    display_scale=1.8,
):
    """
    Dev-style 2D preview panel:
      left: RGB with segmentation bbox and prompt markers
      right: depth colormap
    Blocking window; closes on q/ESC/Enter.
    """
    if color_bgr is None or depth is None or seg is None:
        return

    rgb_bgr = np.asarray(color_bgr)
    dep = np.asarray(depth)
    msk = np.asarray(seg)
    if rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
        return
    if dep.ndim != 2:
        dep = np.squeeze(dep)
    if msk.ndim != 2:
        msk = np.squeeze(msk)
    if dep.ndim != 2 or msk.ndim != 2:
        return

    h, w = rgb_bgr.shape[:2]
    if dep.shape[:2] != (h, w):
        dep = cv2.resize(dep, (w, h), interpolation=cv2.INTER_NEAREST)
    if msk.shape[:2] != (h, w):
        msk = cv2.resize(msk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

    # Depth -> viridis (same style as dev function).
    dep_f = dep.astype(np.float32, copy=False)
    finite = np.isfinite(dep_f)
    if np.any(finite):
        vmin = float(np.min(dep_f[finite]))
        vmax = float(np.max(dep_f[finite]))
        if vmax <= vmin:
            vmax = vmin + 1e-6
        dep_safe = dep_f.copy()
        dep_safe[~finite] = vmin
        dep_n = np.clip((dep_safe - vmin) / (vmax - vmin), 0.0, 1.0)
    else:
        dep_n = np.zeros((h, w), dtype=np.float32)
    rgba = plt.get_cmap("viridis")(dep_n)
    dep_rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
    dep_bgr = cv2.cvtColor(dep_rgb, cv2.COLOR_RGB2BGR)

    # Left panel overlays.
    left = rgb_bgr.copy()
    mask = (msk > 0)
    if np.any(mask):
        ys, xs = np.where(mask)
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        cv2.rectangle(left, (x_min, y_min), (x_max, y_max), (0, 255, 0), 1, lineType=cv2.LINE_AA)

    def _draw_pt(img, pt, color):
        if pt is None:
            return
        try:
            x, y = int(pt[0]), int(pt[1])
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(img, (x, y), 5, color, -1, lineType=cv2.LINE_AA)
        except Exception:
            return

    _draw_pt(left, prompt_point, (0, 255, 255))
    _draw_pt(left, prompt_point_2, (255, 180, 0))

    panel = np.concatenate([left, dep_bgr], axis=1)
    if display_scale and abs(display_scale - 1.0) > 1e-3:
        panel = cv2.resize(
            panel,
            (int(panel.shape[1] * display_scale), int(panel.shape[0] * display_scale)),
            interpolation=cv2.INTER_NEAREST,
        )

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(window_name, int(panel.shape[1]), int(panel.shape[0]))
    except Exception:
        pass
    cv2.imshow(window_name, panel)
    cv2.setWindowTitle(window_name, "Close window (or q/ESC/Enter) to continue")

    while True:
        try:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27, 13):
            break
    try:
        cv2.destroyWindow(window_name)
    except Exception:
        pass


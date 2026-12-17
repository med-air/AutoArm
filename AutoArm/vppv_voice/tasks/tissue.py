import time

from visualizer import viz
import numpy as np
from scipy.spatial.transform import Rotation as R
from utils.calibrated_utils import read_command_cp
from safety.takeover import get_takeover_flags_status


def _task_cancel_requested(player) -> bool:
    """Return whether the owning task worker has been asked to stop."""
    cancel_event = getattr(player, "_task_cancel_event", None)
    is_set = getattr(cancel_event, "is_set", None)
    return bool(is_set()) if callable(is_set) else False


def _lift_voice_handoff_requested(player) -> bool:
    try:
        return bool((get_takeover_flags_status() or {}).get("emergency_stop"))
    except Exception:
        return False


def execute(player, depth, seg, step_num, tool_offset):
    """Page 7 tissue manipulation entry: Manipulator.tissue_grasp_corrected."""
    if player.task != "tissue_demo":
        return None

    print(f"{viz.status_indicator('target', 'Executing tissue retraction...')}")
    surface_points = None
    tangent_point = None
    if hasattr(player, "point") and player.point is not None and len(player.point) >= 2:
        tangent_point = list(player.point[1])
    if hasattr(player, "point") and player.point is not None and len(player.point) >= 3:
        surface_points = list(player.point[:4])
    # Prefer surface-normal corrected grasp. If surface_points are not provided,
    # it will auto-estimate plane/tangent from a local patch around grasp_point.
    return player.manipulator.tissue_grasp_corrected(
        surface_points=surface_points,
        grasp_point=player.object_point,
        tangent_point=tangent_point,
        sample_radius_px=getattr(player, "tissue_sample_radius_px", None),
        depth_img=depth,
        seg_img=seg,
        step_num=step_num,
        tool_offset=tool_offset,
        basePSM_T_cam=player.basePSM_T_cam,
        player=player,
    )


def _instrument_to_pregrasp_m(player, pre_psm):
    """Return measured instrument-to-pre-grasp distance in meters, or None."""
    proxy = getattr(player, "p", None)
    if proxy is None:
        manipulator = getattr(player, "manipulator", None)
        proxy = getattr(manipulator, "p", None) if manipulator is not None else None
    if proxy is None:
        return None
    pose = read_command_cp(proxy)
    current = np.array([pose.p[0], pose.p[1], pose.p[2]], dtype=float)
    return float(np.linalg.norm(current - np.asarray(pre_psm, dtype=float).reshape(3)))


def _run_policy_to_pregrasp(player, psm_goal_pre, rotation_pose=None, plan=None):
    """Drive the RL policy toward the tissue pre-grasp pose (RCM/PSM frame)."""
    pre_psm = np.asarray(psm_goal_pre, dtype=float).reshape(3)
    player.rcm_goal = pre_psm.copy()
    if isinstance(plan, dict) and rotation_pose is not None:
        tool_offset = plan.get("tool_offset", player._get_task_tool_offset())
        base_transform = plan.get("basePSM_T_cam", player.basePSM_T_cam)
        arm_offset = player._get_current_arm_kinematic_offset()
        player.goal = player.manipulator._planned_psm_to_viz_cam(
            pre_psm,
            rotation_pose,
            tool_offset,
            base_transform,
            arm_offset,
        )
    player.count = 0
    player._finished = False
    player._suppress_manipulation_handoff = True
    prev_policy_rotation = getattr(player, "policy_motion_rotation", None)
    if rotation_pose is not None:
        player.policy_motion_rotation = np.asarray(rotation_pose, dtype=float).reshape(3, 3).copy()

    goal_cam = np.asarray(getattr(player, "goal", [0.0, 0.0, 0.0]), dtype=float).reshape(-1)
    print("\n" + "=" * 70)
    print("🎯 TISSUE POLICY GOAL = pre-grasp (from run_tissue_grasp_corrected)")
    print("=" * 70)
    print(f"  Pre-grasp PSM/RCM: [{pre_psm[0]:+.6f}, {pre_psm[1]:+.6f}, {pre_psm[2]:+.6f}]")
    if goal_cam.size >= 3:
        print(
            f"  Pre-grasp camera:  "
            f"[{goal_cam[0]:+.6f}, {goal_cam[1]:+.6f}, {goal_cam[2]:+.6f}]"
        )
    if getattr(player, "policy_motion_rotation", None) is not None:
        print("  Policy motion rotation: live planned tissue geometry pose")
    print("=" * 70 + "\n")

    try:
        # Play the previewed path before considering live-policy shortcuts.
        manipulator = getattr(player, "manipulator", None)
        play_fn = getattr(manipulator, "play_planned_rl_pregrasp", None)
        if callable(play_fn) and play_fn(plan, rotation_pose=rotation_pose):
            player._finished = True
            print(
                f"{viz.status_indicator('success', 'Played planned RL path to pre-grasp (no live policy).')}"
            )
            return True
        try:
            max_step = int(player.player_opts.max_step[player.task])
        except (TypeError, ValueError, KeyError, AttributeError):
            max_step = None
        skip_reason = None
        if max_step is not None and max_step <= 0:
            skip_reason = f"max_step={max_step}"
        else:
            distance_m = _instrument_to_pregrasp_m(player, pre_psm)
            if distance_m is not None:
                print(
                    f"{viz.status_indicator('info', f'Instrument-to-pregrasp: {distance_m * 1000:.1f} mm')}"
                )
            if distance_m is not None and distance_m <= 0.01:
                skip_reason = (
                    f"already within 10.0 mm of pre-grasp ({distance_m * 1000:.1f} mm)"
                )
        if skip_reason is not None:
            player._finished = True
            print(
                f"{viz.status_indicator('info', f'{skip_reason}: skipping RL policy, going to geometric servo.')}"
            )
        else:
            while not player._finished:
                player.run_step()
            print(f"{viz.status_indicator('success', 'Policy navigation to pre-grasp finished.')}")
    finally:
        player._suppress_manipulation_handoff = False
        player.policy_motion_rotation = prev_policy_rotation

    return True


def _clamp_int(v: int, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, int(v))))


def _estimate_surface_points_from_patch(
    grasp_point,
    tangent_point,
    depth_img,
    seg_img=None,
    *,
    half_window: int = 25,
    min_seg_pixels: int = 30,
):
    """
    Estimate 3–4 pixel points that define a local surface plane + in-plane tangent.

    Strategy:
    - Use a local window around grasp_point.
    - If seg_img has enough positive pixels in that window, estimate dominant 2D direction
      via PCA on segmented pixels (gives 'jaw rotation' tangent).
    - Otherwise, default tangent to image +x.
    - Pick 3 points: center, center+dir, center+orth. (4th point optional, opposite corner)
    """
    if grasp_point is None or depth_img is None:
        return None
    gx, gy = int(grasp_point[0]), int(grasp_point[1])
    h, w = depth_img.shape[:2]
    # gx = _clamp_int(gx, 0, w - 1)
    # gy = _clamp_int(gy, 0, h - 1)

    x1 = _clamp_int(gx - half_window, 0, w - 1)
    x2 = _clamp_int(gx + half_window, 0, w - 1)
    y1 = _clamp_int(gy - half_window, 0, h - 1)
    y2 = _clamp_int(gy + half_window, 0, h - 1)

    # Default direction = image x axis.
    dir2 = np.array([1.0, 0.0], dtype=float)

    user_dir_set = False
    # If user provides a second point, use it as the primary tangent direction (do not override with seg PCA).
    if tangent_point is not None:
        try:
            tx, ty = int(tangent_point[0]), int(tangent_point[1])
            v = np.array([float(tx - gx), float(ty - gy)], dtype=float)
            nv = np.linalg.norm(v)
            if nv > 1e-6:
                dir2 = v / nv
                user_dir_set = True
        except Exception:
            pass

    if seg_img is not None and not user_dir_set:
        try:
            patch = np.asarray(seg_img[y1 : y2 + 1, x1 : x2 + 1]).astype(bool)
            ys, xs = np.where(patch)
            if xs.size >= min_seg_pixels:
                pts = np.column_stack([xs.astype(float), ys.astype(float)])
                pts = pts - pts.mean(axis=0, keepdims=True)
                # PCA in 2D
                _, _, vh = np.linalg.svd(pts, full_matrices=False)
                d = vh[0, :]
                if np.linalg.norm(d) > 1e-6:
                    dir2 = d / np.linalg.norm(d)
        except Exception:
            pass

    orth2 = np.array([-dir2[1], dir2[0]], dtype=float)
    step = max(6, int(half_window * 0.5))

    def pick(px: int, py: int):
        return (_clamp_int(px, 0, w - 1), _clamp_int(py, 0, h - 1))

    p0 = pick(gx, gy)
    p1 = pick(gx + int(dir2[0] * step), gy + int(dir2[1] * step))
    p2 = pick(gx + int(orth2[0] * step), gy + int(orth2[1] * step))
    p3 = pick(gx - int(dir2[0] * step), gy - int(dir2[1] * step))

    # Ensure points are distinct.
    pts = [p0, p1, p2, p3]
    uniq = []
    for p in pts:
        if p not in uniq:
            uniq.append(p)
    if len(uniq) < 3:
        return None
    return uniq[:4]


def estimate_surface_points_from_circle_patch(
    grasp_point,  # Pixel selected as the tissue grasp center.
    tangent_point,  # Optional pixel defining the preferred tangent direction.
    depth_img,  # Depth image aligned with the selected pixels.
    seg_img=None,  # Optional segmentation image used only as a fallback.
    *,
    radius_px=25,  # Radius of the circular sampling area in pixels.
    min_valid_samples=10,  # Minimum number of usable samples required.
):
    """Return pixels that agree with a local planar inverse-depth model."""
    if grasp_point is None or depth_img is None:  # Both inputs are required.
        return None  # Signal that no sample set can be constructed.

    try:
        depth = np.asarray(depth_img)  # Normalize the depth image to an array.
        if depth.ndim != 2:  # The image must contain one scalar depth per pixel.
            return None  # Reject malformed or color depth data.
        height, width = depth.shape  # Read image dimensions for coordinate bounds.
        gx = _clamp_int(grasp_point[0], 0, width - 1)  # Clamp center x to the image.
        gy = _clamp_int(grasp_point[1], 0, height - 1)  # Clamp center y to the image.
        radius = float(radius_px)  # Convert the requested radius to a scalar.
        minimum = max(10, int(min_valid_samples))  # Enforce at least 10 samples.
    except (TypeError, ValueError, IndexError, OverflowError):
        return None  # Reject invalid input values.

    if not np.isfinite(radius) or radius <= 0:  # A disk needs a finite positive radius.
        return None  # Report invalid sampling geometry.

    center = np.array([gx, gy], dtype=int)  # Store the clamped grasp center.
    center_depth = depth[gy, gx]  # Read the center depth used by the grasp target.
    if not np.isfinite(center_depth) or center_depth <= 0:  # The center must be measurable.
        return None  # Do not plan around an invalid grasp depth.

    yy, xx = np.ogrid[:height, :width]  # Build pixel-coordinate grids.
    disk = (xx - gx) ** 2 + (yy - gy) ** 2 <= radius * radius  # Select the full circle.
    center_mask = np.zeros((height, width), dtype=bool)  # Create a center-pixel mask.
    center_mask[gy, gx] = True  # Keep the grasp center eligible for the fit.

    def fit_inliers(candidate_mask):
        """Fit 1/depth = a*x + b*y + c and return plane-consistent pixels."""
        mask = candidate_mask | center_mask  # Always include the grasp center.
        valid = mask & np.isfinite(depth) & (depth > 0)  # Remove invalid depth values.
        ys, xs = np.where(valid)  # Convert valid pixels into coordinates.
        if xs.size < 3:  # Three points are needed for a planar model.
            return np.empty((0, 2), dtype=int)  # Report insufficient geometry.

        inverse_depth = 1.0 / depth[ys, xs].astype(float)  # Planes are affine in inverse depth.
        design = np.column_stack((xs.astype(float), ys.astype(float), np.ones(xs.size)))  # Build [x,y,1].
        inliers = np.ones(xs.size, dtype=bool)  # Begin with every valid circle pixel.
        for _ in range(2):  # Refit once after rejecting non-planar pixels.
            try:
                coefficients, _, rank, _ = np.linalg.lstsq(design[inliers], inverse_depth[inliers], rcond=None)  # Fit the inverse-depth plane.
            except (np.linalg.LinAlgError, ValueError):
                return np.empty((0, 2), dtype=int)  # Report an unfit model.
            if rank < 3:  # Collinear pixels cannot define a unique plane.
                return np.empty((0, 2), dtype=int)  # Report degenerate geometry.
            residuals = np.abs(design @ coefficients - inverse_depth)  # Measure disagreement with the plane.
            center_residual = residuals[(xs == gx) & (ys == gy)]  # Keep the grasp residual explicit.
            residual_median = np.median(residuals[inliers])  # Find the central residual level.
            residual_mad = np.median(np.abs(residuals[inliers] - residual_median))  # Find residual spread.
            tolerance = max(np.finfo(float).eps, residual_median + 3.0 * 1.4826 * residual_mad)  # Set an adaptive plane-residual cutoff.
            updated = residuals <= tolerance  # Keep pixels forming the dominant plane.
            if center_residual.size == 0 or not updated[np.flatnonzero((xs == gx) & (ys == gy))[0]]:  # Require the center to agree.
                return np.empty((0, 2), dtype=int)  # Reject a center outside the local surface.
            if np.array_equal(updated, inliers):  # Stop when the inlier set converges.
                break  # Avoid an unnecessary refit.
            inliers = updated  # Use the new plane-consistent set.

        if inliers.sum() < minimum:  # Require at least 10 plane-consistent pixels.
            return np.empty((0, 2), dtype=int)  # Reject a sparse or corrupted circle.
        return np.column_stack((xs[inliers], ys[inliers])).astype(int, copy=False)  # Return plane inliers.

    samples = fit_inliers(disk)  # Prefer the complete unmasked circle first.
    if samples.shape[0] < minimum and seg_img is not None:  # Use segmentation only as fallback.
        try:
            seg = np.asarray(seg_img)  # Normalize the optional segmentation image.
            if seg.shape[:2] == depth.shape:  # Require matching image dimensions.
                seg_mask = seg[..., 0] if seg.ndim > 2 else seg  # Reduce multi-channel masks.
                samples = fit_inliers(disk & seg_mask.astype(bool))  # Refit using segmented circle pixels.
        except (TypeError, ValueError, IndexError):
            pass  # Ignore malformed segmentation and retain the primary result.

    samples = samples[~np.all(samples == center, axis=1)]  # Remove center before ordering it first.
    if samples.shape[0] + 1 < minimum:  # Count the center explicitly in the minimum.
        return None  # Report insufficient plane-consistent samples.

    ordered = [center]  # Always return the grasp center first.
    if tangent_point is not None and samples.shape[0]:  # Prefer a forward tangent sample second.
        try:
            direction = np.asarray(tangent_point, dtype=float).reshape(2) - center  # Form the tangent vector.
            direction_norm = np.linalg.norm(direction)  # Measure tangent length before normalization.
            if direction_norm > 1e-6:  # Require a nonzero tangent direction.
                direction /= direction_norm  # Normalize the tangent vector.
                forward = (samples - center) @ direction  # Project samples onto the tangent direction.
                index = int(np.argmax(np.where(forward > 0, forward, -np.inf)))  # Find the furthest forward sample.
                if forward[index] > 0:  # Confirm a forward sample exists.
                    ordered.append(samples[index])  # Place it immediately after the center.
                    samples = np.delete(samples, index, axis=0)  # Avoid returning it twice.
        except (TypeError, ValueError, FloatingPointError):
            pass  # Keep the remaining sample order if tangent selection fails.

    ordered.extend(samples)  # Append all remaining plane-consistent samples.
    return [  # Convert array coordinates into bounded integer tuples.
        (_clamp_int(point[0], 0, width - 1), _clamp_int(point[1], 0, height - 1))
        for point in ordered
    ]


# def run_grasp_tissue(manipulator, object_point, depth_img, seg_img, step_num, tool_offset, basePSM_T_cam):
#     from robot.manipulator_core import (
#         compute_pre_pose,
#         convert_point_to_camera_axis,
#         kinematics_offset,
#         player_opts,
#         tool_rectify,
#     )

#     rotation_pose = player_opts.mani_rotation["tissue_demo"]
#     goal_x, goal_y = object_point[0], object_point[1]
#     goal_depth = depth_img[goal_y][goal_x]
#     print("Manipulation goal_depth", goal_depth)
#     cam_goal = convert_point_to_camera_axis(goal_x, goal_y, goal_depth, manipulator.intrinsics_matrix)
#     arm_offset = kinematics_offset[manipulator.arm_id]
#     cam_goal = [cam_goal[0] - arm_offset[0], cam_goal[1] - arm_offset[1], cam_goal[2] - arm_offset[2]]
#     psm_goal = tool_rectify(cam_goal, basePSM_T_cam, tool_offset, rotation_pose)
#     psm_goal_pre = compute_pre_pose(psm_goal, rotation_pose)
#     psm_goal_lift = [psm_goal[0], psm_goal[1], psm_goal[2] + player_opts.lift_height]
#     print("\n" + "=" * 70)
#     print("REACHABILITY CHECK: Checking all target positions...")
#     print("=" * 70)
#     positions_to_check = {
#         "pre-grasp": psm_goal_pre,
#         "final grasp": psm_goal,
#         "post-grasp (lift)": psm_goal_lift,
#     }
#     all_reachable, failed_positions = manipulator.check_all_positions_reachable(
#         positions_to_check,
#         enforce_step_distance=False,
#     )
#     if not all_reachable:
#         warning_msg = f"\n⚠️  REACHABILITY CHECK FAILED: Cannot proceed with manipulation!\n"
#         warning_msg += f"Unreachable positions: {', '.join(failed_positions)}\n"
#         warning_msg += "Planning aborted - returning to main menu.\n"
#         print("=" * 70)
#         print(warning_msg)
#         print("=" * 70)
#         raise RuntimeError(
#             "Workspace limit reached during task initialization. "
#             f"Unreachable positions: {', '.join(failed_positions)}"
#         )
#     print("=" * 70)
#     print("✓ All positions are reachable - proceeding with manipulation")
#     print("=" * 70 + "\n")
#     if not manipulator.step_manipulate_pre_manip(
#         rotation_pose,
#         psm_goal_pre,
#         step_num,
#         rotation_align_step=min(4, max(0, step_num // 2)),
#         rotation_align_kwargs={
#             "max_wait_time_s": 1.0,
#             "check_interval_s": 0.2,
#             "angle_threshold_deg": 20.0,
#             "min_improvement_deg": 5.0,
#             "min_steps": 3,
#         },
#         rotation_align_abort=True,
#         rotation_align_task_label="tissue_demo",
#     ):
#         print(
#             "\n⚠️  TISSUE ROTATION ALIGNMENT FAILED: aborting task after pre-align "
#             "(rotation not improving / still misaligned).\n"
#         )
#         raise RuntimeError("The target pose is not reachable")
#     if not manipulator.step_manipulate_grasp(rotation_pose, psm_goal, step_num):
#         print("[TAKEOVER] Grasp stopped by takeover signal")
#         return False
#     print("Manipulation move to goal")
#     if not manipulator.step_manipulate_lift(rotation_pose, psm_goal_lift, step_num):
#         print("[TAKEOVER] Lift stopped by takeover signal")
#         return False
#     return True


def _ensure_planned_tissue_trajectory(
    manipulator,
    object_point,
    depth_img,
    basePSM_T_cam,
    seg_img=None,
    surface_points=None,
    tangent_point=None,
    sample_radius_px=None,
    pre_offset_distance=0.010,
    grasp_penetration=0.00,
):
    """Return the stored tissue plan, planning it now if preview did not."""
    plan = manipulator.get_planned_trajectory("tissue_demo")
    if plan is not None:
        return plan
    print(f"{viz.status_indicator('info', 'No stored tissue plan; planning trajectory now.')}")
    manipulator.calculate_tissue_waypoints(
        object_point,
        depth_img,
        basePSM_T_cam,
        seg_img=seg_img,
        surface_points=surface_points,
        tangent_point=tangent_point,
        sample_radius_px=sample_radius_px,
        pre_offset_distance=pre_offset_distance,
        grasp_penetration=grasp_penetration,
    )
    return manipulator.get_planned_trajectory("tissue_demo")


def run_tissue_grasp_corrected(
    manipulator,
    surface_points,
    depth_img,
    seg_img,
    step_num,
    tool_offset,
    basePSM_T_cam,
    grasp_point=None,
    tangent_point=None,
    sample_radius_px=None,
    pre_offset_distance=None,
    grasp_penetration=0.0,
    lift_height=None,
    visualize=False,
    player=None,
):
    _ = (lift_height, visualize)
    def cancel_requested() -> bool: ### emergency stop would trigger this and cancel the task.
        cancel_event = getattr(player, "_task_cancel_event", None)
        is_set = getattr(cancel_event, "is_set", None)
        return bool(is_set()) if callable(is_set) else False

    def lift_or_handoff(rotation, position):
        if player is not None:
            player._tissue_lift_started = True
        try:
            lifted = manipulator.step_manipulate_lift(rotation, position, 3)
        except RuntimeError:
            if player is None or not _lift_voice_handoff_requested(player):
                raise
            lifted = False
        # A stop during the final segment can arrive before lift returns True.
        if player is not None and _lift_voice_handoff_requested(player):
            player._tissue_lift_voice_handoff = True
            return True
        if not lifted:
            print("[TAKEOVER] Lift stopped by takeover signal")
        return bool(lifted)

    if cancel_requested():
        return False
    if pre_offset_distance is None:
        pre_offset_distance = 0.010
    plan_penetration = float(grasp_penetration) if grasp_penetration else 0.00
    warning_event = getattr(manipulator, "joint_limit_warning_event", None)
    if warning_event is not None:
        warning_event.clear()
        manipulator.joint_limit_warning_reason = None

    plan = _ensure_planned_tissue_trajectory(
        manipulator,
        object_point=grasp_point,
        depth_img=depth_img,
        basePSM_T_cam=basePSM_T_cam,
        seg_img=seg_img,
        surface_points=surface_points,
        tangent_point=tangent_point,
        sample_radius_px=sample_radius_px,
        pre_offset_distance=pre_offset_distance,
        grasp_penetration=plan_penetration,
    )
    if plan is None:
        print(f"{viz.status_indicator('error', 'Tissue trajectory planning failed; nothing to play.')}")
        return False

    if cancel_requested():
        return False

    rotation_pose = np.asarray(plan["rotation_pose"], dtype=float)
    rl_rotation_pose = np.asarray(
        plan.get("rl_rotation_pose", rotation_pose), dtype=float
    )
    psm_goal_pre = np.asarray(plan["psm_goal_pre"], dtype=float).reshape(3).tolist()
    psm_goal = np.asarray(plan["psm_goal"], dtype=float).reshape(3).tolist()
    psm_goal_lift = np.asarray(plan["psm_goal_lift"], dtype=float).reshape(3).tolist()
    tangent_axis_psm = np.asarray(rotation_pose[:, 1], dtype=float).reshape(3)
    cam_goal = np.asarray(plan["cam_goal"], dtype=float).reshape(3)
    plan_tool_offset = plan.get("tool_offset", tool_offset)
    plan_pre_offset = float(plan.get("pre_offset_distance", pre_offset_distance))
    plan_penetration = float(plan.get("grasp_penetration", plan_penetration))
    plan_base = plan.get("basePSM_T_cam", basePSM_T_cam)
    lift_offset = np.asarray(psm_goal_lift, dtype=float) - np.asarray(psm_goal, dtype=float)
    print("=" * 70)
    print("▶ Playing planned tissue trajectory (no geometry recompute)")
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
    # pre-manipulation move.
    pre_manip_ok = manipulator.step_manipulate_pre_manip(
        rotation_pose,
        psm_goal_pre,
        step_num,
        rotation_align_step=min(4, max(0, step_num // 2)),
        rotation_align_kwargs={
            "max_wait_time_s": 1.0,
            "check_interval_s": 0.2,
            "angle_threshold_deg": 20.0,
            "min_improvement_deg": 5.0,
            "min_steps": 3,
        },
        rotation_align_abort=True,
        rotation_align_task_label="tissue_surface_normal",
    )
    if cancel_requested():
        return False
    if not pre_manip_ok:
        should_stop, reason = manipulator.check_takeover()
        if should_stop:
            print(f"[TAKEOVER] Tissue replan suppressed: {reason}")
            return False
        if cancel_requested():
            return False

        print("\nThe robot is performing tissue replanning.")
        max_replan_attempts = 3
        replan_attempts_used = 0
        for replan_attempt in range(1, max_replan_attempts + 1):
            if cancel_requested():
                return False
            replan_attempts_used = replan_attempt
            if warning_event is not None:
                warning_event.clear()
            manipulator.joint_limit_warning_reason = None
            if replan_attempt > 1:
                print(
                    f"The robot is performing tissue replanning, attempt "
                    f"({replan_attempt}/{max_replan_attempts})..."
                )

            replan_ok, reached_rotation, replan_goal = _try_tissue_rotation_replan(
                manipulator,
                rotation_pose_base=rotation_pose,
                tangent_axis_psm=tangent_axis_psm,
                cam_goal=cam_goal,
                basePSM_T_cam=plan_base,
                tool_offset=plan_tool_offset,
                step_num=step_num,
                pre_offset_distance=plan_pre_offset,
                grasp_penetration=0.0,
                replan_adjust_deg=30.0,
                player=player,
            )
            if replan_ok:
                if cancel_requested():
                    return False
                replan_lift_goal = (
                    np.asarray(replan_goal, dtype=float) + lift_offset
                ).tolist()
                return lift_or_handoff(reached_rotation, replan_lift_goal)

            if cancel_requested():
                return False

            should_stop, reason = manipulator.check_takeover()
            if should_stop:
                print(f"[TAKEOVER] Tissue replan stopped: {reason}")
                break

        raise RuntimeError(
            f"Tissue target pose is not reachable after "
            f"{replan_attempts_used} replanning attempts."
        )
    # final grasp move.
    if not manipulator.step_manipulate_grasp(rotation_pose, psm_goal, 1):
        print("[TAKEOVER] Grasp stopped by takeover signal")
        return False
    if cancel_requested():
        return False
    print("Manipulation move to goal (surface-normal grasp)")
    return lift_or_handoff(rotation_pose, psm_goal_lift)


def _pose_components(pose):
    """Convert a robot pose to ordinary NumPy position and rotation values."""
    position = [float(pose.p[index]) for index in range(3)]
    rotation = np.array(
        [[pose.M[row, column] for column in range(3)] for row in range(3)],
        dtype=float,
    )
    return position, rotation


def _axis_rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Return a rotation of ``angle_deg`` around ``axis``."""
    axis = np.asarray(axis, dtype=float).reshape(3)
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("tissue tangent axis cannot be zero")
    return R.from_rotvec(np.radians(angle_deg) * axis / norm).as_matrix()


def _rotate_tissue_tool(manipulator, rotation, position, tangent, angle_deg, player=None):
    """Apply a tissue-tangent rotation in steps no larger than 15 degrees."""
    from robot.manipulator_core import calculate_goal
    from utils.calibrated_utils import move_command_cp

    segment_count = max(1, int(np.ceil(abs(angle_deg) / 15.0)))
    segment_rotation = _axis_rotation(tangent, angle_deg / segment_count)
    segment_duration = 2.0 / segment_count

    for _ in range(segment_count):
        if _task_cancel_requested(player):
            return False
        should_stop, reason = manipulator.check_takeover()
        if should_stop:
            print(f"[TAKEOVER] Tissue rotation command suppressed: {reason}")
            return False

        rotation = segment_rotation @ rotation
        try:
            move_command_cp(
                manipulator.p,
                calculate_goal(rotation, position),
                acc=2.0,
                duration=segment_duration,
                jaw=0.5,
            )
        except Exception as exc:
            print(f"  ✗ 旋转调整命令失败：{exc}")
            return False

        time.sleep(segment_duration)
        if _task_cancel_requested(player):
            return False
        warning_event = getattr(manipulator, "joint_limit_warning_event", None)
        if warning_event is not None and warning_event.is_set():
            print(
                f"[CSR_WARNING] Tissue rotation replan stopped: "
                f"{manipulator.joint_limit_warning_reason}"
            )
            return False

    return True


# def _try_tissue_rotation_replan(
#     manipulator,
#     rotation_pose_base: np.ndarray,
#     tangent_axis_psm: np.ndarray,
#     cam_goal: np.ndarray,
#     basePSM_T_cam: np.ndarray,
#     tool_offset: list,
#     step_num: int,
#     pre_offset_distance: float = 0.01,
#     grasp_penetration: float = 0.01,
#     replan_adjust_deg: float = 20.0,
#     horizontal_adjust_deg: float = 0.0,
#     player=None,
# ):
#     """Select one approach correction axis, then retry the grasp."""
#     from robot.manipulator_core import tool_rectify

#     failure = (False, None, None)

#     if _task_cancel_requested(player):
#         return failure

#     should_stop, reason = manipulator.check_takeover()
#     if should_stop:
#         print(f"[TAKEOVER] Tissue rotation replan cancelled before motion: {reason}")
#         return failure

#     effective_adjust_deg = -abs(float(replan_adjust_deg))
#     print("\n" + "=" * 70)
#     print("TISSUE REPLAN: selecting one approach correction")
#     print("=" * 70)

#     try:
#         cur_pose = read_command_cp(manipulator.p)
#         cur_pos, cur_rotation = _pose_components(cur_pose)
#         rotation_axis = np.asarray(tangent_axis_psm, dtype=float)
#         horizontal_axis = abs(rotation_axis[2]) < max(
#             abs(rotation_axis[0]), abs(rotation_axis[1])
#         )
#         correction_axis = (
#             rotation_axis
#             if horizontal_axis
#             else np.asarray(rotation_pose_base[:, 0], dtype=float)
#         )
#         correction_deg = (
#             effective_adjust_deg
#             if horizontal_axis
#             else float(horizontal_adjust_deg)
#         )
#         correction = _axis_rotation(correction_axis, correction_deg)
#         axis_name = "tissue tangent Y" if horizontal_axis else "tool X"
#         direction_name = "horizontal-axis" if horizontal_axis else "vertical-axis"
#         print(
#             f"  Pointed rotation axis: {direction_name}; "
#             f"{axis_name} correction {correction_deg:.0f}°"
#         )
#     except Exception as exc:
#         print(f"  ✗ 无法准备旋转调整：{exc}")
#         return failure

#     if not _rotate_tissue_tool(
#         manipulator,
#         cur_rotation,
#         cur_pos,
#         correction_axis,
#         correction_deg,
#         player=player,
#     ):
#         return failure
#     if _task_cancel_requested(player):
#         return failure

#     target_rotation = correction @ np.asarray(rotation_pose_base, dtype=float)
#     print("  → 尝试对齐到目标姿态...")
#     aligned_ok, aligned_warning = manipulator.align_rotation_for_vessel_and_tissue(
#         target_rotation,
#         max_wait_time_s=6.0,
#         check_interval_s=1.5,
#         angle_threshold_deg=20.0,
#         hard_abort_threshold_deg=None,
#         min_improvement_deg=1.0,
#         min_steps=2,
#         acc=2.0,
#     )
#     if not aligned_ok:
#         print(f"  ✗ 对齐失败：{aligned_warning}")
#         return failure
#     if _task_cancel_requested(player):
#         return failure

#     try:
#         _, reached_rotation = _pose_components(read_command_cp(manipulator.p))
#     except Exception as exc:
#         print(f"  ✗ 读取对齐后姿态失败：{exc}")
#         return failure

#     approach = reached_rotation[:, 2]
#     grasp_goal = np.asarray(
#         tool_rectify(cam_goal, basePSM_T_cam, tool_offset, reached_rotation),
#         dtype=float,
#     ) + approach * float(grasp_penetration)
#     pre_grasp_goal = grasp_goal - approach * float(pre_offset_distance)

#     print("  ✓ 对齐成功，执行 pre_manip → grasp...")
#     if not manipulator.step_manipulate_pre_manip(
#         reached_rotation, pre_grasp_goal.tolist(), step_num
#     ):
#         print("  ✗ pre-manip 被中断")
#         return failure
#     if _task_cancel_requested(player):
#         return failure

#     if not manipulator.step_manipulate_grasp(
#         reached_rotation, grasp_goal.tolist(), step_num
#     ):
#         print("  ✗ grasp 被中断")
#         return failure
#     if _task_cancel_requested(player):
#         return failure

#     print("\n  ✓ REPLAN 成功")
#     print("=" * 70 + "\n")
#     return True, reached_rotation, grasp_goal.tolist()

def _try_tissue_rotation_replan(
    manipulator,
    rotation_pose_base: np.ndarray,
    tangent_axis_psm: np.ndarray,
    cam_goal: np.ndarray,
    basePSM_T_cam: np.ndarray,
    tool_offset: list,
    step_num: int,
    pre_offset_distance: float = 0.01,
    grasp_penetration: float = 0.01,
    replan_adjust_deg: float = 20.0,
    player=None,
):
    """Tilt around the tissue tangent, then retry the grasp."""
    from robot.manipulator_core import tool_rectify

    failure = (False, None, None)

    if _task_cancel_requested(player):
        return failure

    should_stop, reason = manipulator.check_takeover()
    if should_stop:
        print(f"[TAKEOVER] Tissue rotation replan cancelled before motion: {reason}")
        return failure

    effective_adjust_deg = -abs(float(replan_adjust_deg))
    print("\n" + "=" * 70)
    print(
        f"TISSUE REPLAN: rotating around the tissue tangent by "
        f"{effective_adjust_deg:.0f} degrees"
    )
    print("=" * 70)

    try:
        cur_pose = read_command_cp(manipulator.p)
        cur_pos, cur_rotation = _pose_components(cur_pose)
        adjustment = _axis_rotation(tangent_axis_psm, effective_adjust_deg)
    except Exception as exc:
        print(f"  ✗ 无法准备旋转调整：{exc}")
        return failure

    if not _rotate_tissue_tool(
        manipulator,
        cur_rotation,
        cur_pos,
        tangent_axis_psm,
        effective_adjust_deg,
        player=player,
    ):
        return failure
    if _task_cancel_requested(player):
        return failure

    target_rotation = adjustment @ np.asarray(rotation_pose_base, dtype=float)
    print("  → 尝试对齐到目标姿态...")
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
        print(f" ✗ 对齐失败：{aligned_warning}")
        return failure
    if _task_cancel_requested(player):
        return failure

    try:
        _, reached_rotation = _pose_components(read_command_cp(manipulator.p))
    except Exception as exc:
        print(f" ✗ 读取对齐后姿态失败：{exc}")
        return failure

    approach = reached_rotation[:, 2]
    grasp_goal = np.asarray(
        tool_rectify(cam_goal, basePSM_T_cam, tool_offset, reached_rotation),
        dtype=float,
    ) + approach * float(grasp_penetration)
    pre_grasp_goal = grasp_goal - approach * float(pre_offset_distance)

    print(" ✓ 对齐成功，执行 pre_manip → grasp...")
    if not manipulator.step_manipulate_pre_manip(
        reached_rotation, pre_grasp_goal.tolist(), step_num
    ):
        print(" ✗ pre-manip 被中断")
        return failure
    if _task_cancel_requested(player):
        return failure

    if not manipulator.step_manipulate_grasp(
        reached_rotation, grasp_goal.tolist(), step_num
    ):
        print(" ✗ grasp 被中断")
        return failure
    if _task_cancel_requested(player):
        return failure

    print("\n ✓ REPLAN 成功")
    print("=" * 70 + "\n")
    return True, reached_rotation, grasp_goal.tolist()

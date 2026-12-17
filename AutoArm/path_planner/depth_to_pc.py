#!/usr/bin/env python3
"""
Convert depth map to point cloud with interactive path planning and CAD matching
Based on the example function pattern provided

Features:
- Convert depth map to point cloud
- Interactive point selection (initial and target points)
- Path planning (direct path)
- CAD model matching using ICP registration
"""

import numpy as np
import argparse
import os
import random
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.append(_PROJECT_ROOT)
from vppv_voice.utils.projection import project_camera_point


# ============================================================================
# CAD MODEL MATCHING FUNCTIONS
# ============================================================================

def load_mesh_as_pointcloud(mesh_path, num_samples=10000):
    """
    Load a mesh file (OBJ, STL, PLY) and sample points from its surface.
    
    Args:
        mesh_path: Path to mesh file
        num_samples: Number of points to sample from surface
    
    Returns:
        points: Nx3 numpy array of sampled points
        mesh: Open3D mesh object
    """
    import open3d as o3d
    
    print(f"Loading mesh: {mesh_path}")
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    
    if not mesh.has_triangles():
        raise ValueError(f"Mesh has no triangles: {mesh_path}")
    
    # Compute vertex normals if not present
    mesh.compute_vertex_normals()
    
    print(f"  Vertices: {len(mesh.vertices)}")
    print(f"  Triangles: {len(mesh.triangles)}")
    
    # Sample points from surface
    pcd = mesh.sample_points_uniformly(number_of_points=num_samples)
    points = np.asarray(pcd.points)
    
    print(f"  Sampled {len(points)} points from surface")
    
    # Get bounding box info
    bbox = mesh.get_axis_aligned_bounding_box()
    extent = bbox.get_extent()
    print(f"  Mesh extent: X={extent[0]:.4f}, Y={extent[1]:.4f}, Z={extent[2]:.4f}")
    
    return points, mesh


def preprocess_pointcloud(points, voxel_size=0.001):
    """
    Preprocess point cloud: downsample and compute normals/features.
    
    Args:
        points: Nx3 numpy array
        voxel_size: Voxel size for downsampling
    
    Returns:
        pcd: Open3D PointCloud with normals
        pcd_down: Downsampled point cloud
        fpfh: FPFH features for registration
    """
    import open3d as o3d
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # Downsample
    pcd_down = pcd.voxel_down_sample(voxel_size)
    
    # Estimate normals
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    )
    
    # Compute FPFH features for global registration
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100)
    )
    
    return pcd, pcd_down, fpfh


def global_registration(source_down, target_down, source_fpfh, target_fpfh, voxel_size):
    """
    Perform global registration using RANSAC with FPFH features.
    
    Args:
        source_down: Downsampled source point cloud (CAD model)
        target_down: Downsampled target point cloud (from depth)
        source_fpfh, target_fpfh: FPFH features
        voxel_size: Voxel size used for downsampling
    
    Returns:
        result: Registration result with transformation matrix
    """
    import open3d as o3d
    
    distance_threshold = voxel_size * 1.5
    
    print("Running RANSAC global registration...")
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh,
        mutual_filter=True,
        max_correspondence_distance=distance_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=4,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(4000000, 500)
    )
    
    print(f"  RANSAC fitness: {result.fitness:.4f}")
    print(f"  RANSAC inlier RMSE: {result.inlier_rmse:.6f}")
    
    return result


def icp_registration(source, target, init_transform=None, max_distance=0.01):
    """
    Perform ICP (Iterative Closest Point) registration.
    
    Args:
        source: Source point cloud (CAD model)
        target: Target point cloud (from depth)
        init_transform: Initial transformation (4x4 matrix), identity if None
        max_distance: Maximum correspondence distance
    
    Returns:
        result: Registration result with transformation matrix
    """
    import open3d as o3d
    
    if init_transform is None:
        init_transform = np.eye(4)
    
    print("Running ICP refinement...")
    
    # Point-to-point ICP
    result = o3d.pipelines.registration.registration_icp(
        source, target, max_distance, init_transform,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200)
    )
    
    print(f"  ICP fitness: {result.fitness:.4f}")
    print(f"  ICP inlier RMSE: {result.inlier_rmse:.6f}")
    
    return result


def match_cad_to_pointcloud(cad_points, target_points, voxel_size=0.002, 
                            use_global_registration=True, scale_cad=None):
    """
    Match CAD model to target point cloud using registration.
    
    Args:
        cad_points: Nx3 points sampled from CAD model
        target_points: Mx3 points from depth sensor
        voxel_size: Voxel size for preprocessing
        use_global_registration: Use RANSAC for initial alignment
        scale_cad: Scale factor for CAD model (None for auto-detect)
    
    Returns:
        transformation: 4x4 transformation matrix
        aligned_cad_points: Transformed CAD points
        fitness: Registration fitness score
    """
    import open3d as o3d
    
    # Auto-detect scale if needed
    if scale_cad is None:
        cad_extent = cad_points.max(axis=0) - cad_points.min(axis=0)
        target_extent = target_points.max(axis=0) - target_points.min(axis=0)
        
        # Compare extents to estimate scale
        scale_ratio = target_extent.max() / cad_extent.max()
        
        # CAD models are often in mm, point clouds in m
        if scale_ratio < 0.01:  # CAD is likely in mm, target in m
            scale_cad = 0.001
            print(f"Auto-detected: CAD likely in mm, scaling by {scale_cad}")
        elif scale_ratio > 100:  # CAD is likely in m, target in mm
            scale_cad = 1000
            print(f"Auto-detected: CAD likely in m, target in mm, scaling by {scale_cad}")
        else:
            scale_cad = 1.0
    
    # Scale CAD points
    cad_points_scaled = cad_points * scale_cad
    
    print(f"\nCAD extent after scaling: {cad_points_scaled.max(axis=0) - cad_points_scaled.min(axis=0)}")
    print(f"Target extent: {target_points.max(axis=0) - target_points.min(axis=0)}")
    
    # Preprocess both point clouds
    print("\nPreprocessing point clouds...")
    source_pcd, source_down, source_fpfh = preprocess_pointcloud(cad_points_scaled, voxel_size)
    target_pcd, target_down, target_fpfh = preprocess_pointcloud(target_points, voxel_size)
    
    # Initial transformation
    init_transform = np.eye(4)
    
    # Global registration (RANSAC) for initial alignment
    if use_global_registration:
        global_result = global_registration(
            source_down, target_down, 
            source_fpfh, target_fpfh, 
            voxel_size
        )
        init_transform = global_result.transformation
    
    # Refine with ICP
    icp_result = icp_registration(
        source_pcd, target_pcd, 
        init_transform, 
        max_distance=voxel_size * 2
    )
    
    # Apply transformation to CAD points
    transformation = icp_result.transformation
    
    # Transform CAD points
    cad_homogeneous = np.hstack([cad_points_scaled, np.ones((len(cad_points_scaled), 1))])
    aligned_cad = (transformation @ cad_homogeneous.T).T[:, :3]
    
    print(f"\nFinal transformation matrix:")
    print(transformation)
    
    return transformation, aligned_cad, icp_result.fitness, scale_cad


def visualize_cad_matching(target_points, cad_points, aligned_cad_points, 
                           target_colors=None, show_original=False):
    """
    Visualize CAD matching result.
    
    Args:
        target_points: Target point cloud (from depth)
        cad_points: Original CAD points (scaled but not aligned)
        aligned_cad_points: Aligned CAD points
        target_colors: Colors for target point cloud
        show_original: Also show original CAD position
    """
    import open3d as o3d
    
    geometries = []
    
    # Target point cloud (from depth) - keep original colors or use gray
    target_pcd = o3d.geometry.PointCloud()
    target_pcd.points = o3d.utility.Vector3dVector(target_points)
    if target_colors is not None:
        c = target_colors.astype(np.float64)
        if c.max() > 1.5:
            c = c / 255.0
        target_pcd.colors = o3d.utility.Vector3dVector(c)
    else:
        target_pcd.paint_uniform_color([0.7, 0.7, 0.7])  # Gray
    geometries.append(target_pcd)
    
    # Aligned CAD model - green
    aligned_pcd = o3d.geometry.PointCloud()
    aligned_pcd.points = o3d.utility.Vector3dVector(aligned_cad_points)
    aligned_pcd.paint_uniform_color([0, 1, 0])  # Green
    geometries.append(aligned_pcd)
    
    # Original CAD position (for comparison) - red
    if show_original:
        original_pcd = o3d.geometry.PointCloud()
        original_pcd.points = o3d.utility.Vector3dVector(cad_points)
        original_pcd.paint_uniform_color([1, 0, 0])  # Red
        geometries.append(original_pcd)
    
    print("\n" + "="*60)
    print("VISUALIZATION")
    print("="*60)
    print("Colors:")
    print("  GRAY/COLOR = Target point cloud (from depth)")
    print("  GREEN      = Aligned CAD model")
    print("\nControls: Left-drag=Rotate, Scroll=Zoom, Right-drag=Pan, Q=Quit")
    print("="*60)
    
    o3d.visualization.draw_geometries(
        geometries,
        window_name="CAD Model Matching Result",
        width=1200, height=800
    )


class InteractiveCADAligner:
    """Interactive tool for manually aligning CAD model to point cloud."""
    
    def __init__(self, target_points, cad_points, target_colors=None):
        import open3d as o3d
        
        self.o3d = o3d
        self.target_points = target_points
        self.cad_points_original = cad_points.copy()
        self.cad_points = cad_points.copy()
        self.target_colors = target_colors
        
        # Current transformation
        self.translation = np.zeros(3)
        self.rotation_angles = np.zeros(3)  # Roll, Pitch, Yaw in degrees
        
        # Movement step sizes
        self.trans_step = 0.001  # 1mm translation step
        self.rot_step = 2.0     # 2 degree rotation step
        
        # Center CAD at target centroid initially
        target_centroid = target_points.mean(axis=0)
        cad_centroid = cad_points.mean(axis=0)
        self.translation = target_centroid - cad_centroid
        
        self._update_cad_points()
    
    def _rotation_matrix(self, rx, ry, rz):
        """Create rotation matrix from Euler angles (degrees)."""
        rx, ry, rz = np.radians([rx, ry, rz])
        
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(rx), -np.sin(rx)],
            [0, np.sin(rx), np.cos(rx)]
        ])
        Ry = np.array([
            [np.cos(ry), 0, np.sin(ry)],
            [0, 1, 0],
            [-np.sin(ry), 0, np.cos(ry)]
        ])
        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0],
            [np.sin(rz), np.cos(rz), 0],
            [0, 0, 1]
        ])
        return Rz @ Ry @ Rx
    
    def _update_cad_points(self):
        """Apply current transformation to CAD points."""
        # Center, rotate, then translate
        centroid = self.cad_points_original.mean(axis=0)
        centered = self.cad_points_original - centroid
        
        R = self._rotation_matrix(*self.rotation_angles)
        rotated = (R @ centered.T).T
        
        self.cad_points = rotated + centroid + self.translation
    
    def get_transformation_matrix(self):
        """Get the current 4x4 transformation matrix."""
        centroid = self.cad_points_original.mean(axis=0)
        R = self._rotation_matrix(*self.rotation_angles)
        
        # T = T_translate @ T_rotate_around_centroid
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = self.translation + centroid - R @ centroid
        
        return T
    
    def run(self):
        """Run the interactive alignment tool."""
        o3d = self.o3d
        
        # Create point clouds
        target_pcd = o3d.geometry.PointCloud()
        target_pcd.points = o3d.utility.Vector3dVector(self.target_points)
        if self.target_colors is not None:
            c = self.target_colors.astype(np.float64)
            if c.max() > 1.5:
                c = c / 255.0
            target_pcd.colors = o3d.utility.Vector3dVector(c)
        else:
            target_pcd.paint_uniform_color([0.5, 0.5, 0.5])
        
        cad_pcd = o3d.geometry.PointCloud()
        cad_pcd.points = o3d.utility.Vector3dVector(self.cad_points)
        cad_pcd.paint_uniform_color([0, 1, 0])  # Green
        
        # Create visualizer
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window("Interactive CAD Alignment - Press H for Help", width=1200, height=800)
        
        vis.add_geometry(target_pcd)
        vis.add_geometry(cad_pcd)
        
        def update_view():
            self._update_cad_points()
            cad_pcd.points = o3d.utility.Vector3dVector(self.cad_points)
            vis.update_geometry(cad_pcd)
            vis.poll_events()
            vis.update_renderer()
        
        def print_status():
            print(f"\rTrans: [{self.translation[0]:+.4f}, {self.translation[1]:+.4f}, {self.translation[2]:+.4f}] | "
                  f"Rot: [{self.rotation_angles[0]:+.1f}°, {self.rotation_angles[1]:+.1f}°, {self.rotation_angles[2]:+.1f}°] | "
                  f"Steps: T={self.trans_step*1000:.1f}mm, R={self.rot_step:.1f}°", end="")
        
        # Key callbacks for translation
        def move_x_pos(vis):
            self.translation[0] += self.trans_step
            update_view()
            print_status()
            return False
        
        def move_x_neg(vis):
            self.translation[0] -= self.trans_step
            update_view()
            print_status()
            return False
        
        def move_y_pos(vis):
            self.translation[1] += self.trans_step
            update_view()
            print_status()
            return False
        
        def move_y_neg(vis):
            self.translation[1] -= self.trans_step
            update_view()
            print_status()
            return False
        
        def move_z_pos(vis):
            self.translation[2] += self.trans_step
            update_view()
            print_status()
            return False
        
        def move_z_neg(vis):
            self.translation[2] -= self.trans_step
            update_view()
            print_status()
            return False
        
        # Key callbacks for rotation
        def rot_x_pos(vis):
            self.rotation_angles[0] += self.rot_step
            update_view()
            print_status()
            return False
        
        def rot_x_neg(vis):
            self.rotation_angles[0] -= self.rot_step
            update_view()
            print_status()
            return False
        
        def rot_y_pos(vis):
            self.rotation_angles[1] += self.rot_step
            update_view()
            print_status()
            return False
        
        def rot_y_neg(vis):
            self.rotation_angles[1] -= self.rot_step
            update_view()
            print_status()
            return False
        
        def rot_z_pos(vis):
            self.rotation_angles[2] += self.rot_step
            update_view()
            print_status()
            return False
        
        def rot_z_neg(vis):
            self.rotation_angles[2] -= self.rot_step
            update_view()
            print_status()
            return False
        
        # Step size adjustments
        def increase_trans_step(vis):
            self.trans_step *= 2
            print_status()
            return False
        
        def decrease_trans_step(vis):
            self.trans_step /= 2
            print_status()
            return False
        
        def increase_rot_step(vis):
            self.rot_step *= 2
            print_status()
            return False
        
        def decrease_rot_step(vis):
            self.rot_step /= 2
            print_status()
            return False
        
        def reset_pose(vis):
            target_centroid = self.target_points.mean(axis=0)
            cad_centroid = self.cad_points_original.mean(axis=0)
            self.translation = target_centroid - cad_centroid
            self.rotation_angles = np.zeros(3)
            update_view()
            print_status()
            return False
        
        def show_help(vis):
            print("\n" + "="*60)
            print("INTERACTIVE CAD ALIGNMENT - CONTROLS")
            print("="*60)
            print("TRANSLATION (move CAD model):")
            print("  D/A  = Move X+ / X-")
            print("  W/S  = Move Y+ / Y-")
            print("  E/C  = Move Z+ / Z-")
            print("")
            print("ROTATION (rotate CAD model):")
            print("  U/J  = Rotate around X (Roll)")
            print("  I/K  = Rotate around Y (Pitch)")
            print("  O/L  = Rotate around Z (Yaw)")
            print("")
            print("STEP SIZE:")
            print("  +/-  = Increase/decrease translation step")
            print("  ]/[  = Increase/decrease rotation step")
            print("")
            print("OTHER:")
            print("  R    = Reset to initial pose")
            print("  H    = Show this help")
            print("  Q    = Quit and save transformation")
            print("="*60)
            return False
        
        # Register key callbacks
        # Translation: WASD + EC for Z
        vis.register_key_callback(ord('D'), move_x_pos)
        vis.register_key_callback(ord('A'), move_x_neg)
        vis.register_key_callback(ord('W'), move_y_pos)
        vis.register_key_callback(ord('S'), move_y_neg)
        vis.register_key_callback(ord('E'), move_z_pos)
        vis.register_key_callback(ord('C'), move_z_neg)
        
        # Rotation: UIO / JKL
        vis.register_key_callback(ord('U'), rot_x_pos)
        vis.register_key_callback(ord('J'), rot_x_neg)
        vis.register_key_callback(ord('I'), rot_y_pos)
        vis.register_key_callback(ord('K'), rot_y_neg)
        vis.register_key_callback(ord('O'), rot_z_pos)
        vis.register_key_callback(ord('L'), rot_z_neg)
        
        # Step sizes
        vis.register_key_callback(ord('='), increase_trans_step)  # + key
        vis.register_key_callback(ord('-'), decrease_trans_step)
        vis.register_key_callback(ord(']'), increase_rot_step)
        vis.register_key_callback(ord('['), decrease_rot_step)
        
        # Other
        vis.register_key_callback(ord('R'), reset_pose)
        vis.register_key_callback(ord('H'), show_help)
        
        # Print initial help
        show_help(vis)
        print_status()
        
        vis.run()
        vis.destroy_window()
        
        print("\n\nFinal transformation:")
        T = self.get_transformation_matrix()
        print(T)
        
        return T, self.cad_points.copy()


def interactive_cad_alignment(target_points, cad_points, target_colors=None):
    """
    Interactively align CAD model to point cloud using keyboard controls.
    
    Args:
        target_points: Target point cloud (from depth)
        cad_points: CAD model points (scaled)
        target_colors: Colors for target point cloud
    
    Returns:
        transformation: 4x4 transformation matrix
        aligned_points: Aligned CAD points
    """
    aligner = InteractiveCADAligner(target_points, cad_points, target_colors)
    return aligner.run()


def filter_pointcloud(points, colors=None, stat_nb=20, stat_std=2.0, 
                       z_min=None, z_max=None, 
                       cluster_filter=False, cluster_eps=0.005, cluster_min_points=10):
    """
    Filter point cloud to remove floating/noisy points.
    
    Args:
        points: Nx3 numpy array of 3D points
        colors: Optional Nx3 numpy array of colors
        stat_nb: Number of neighbors for statistical outlier removal
        stat_std: Standard deviation ratio threshold (lower = stricter filtering)
        z_min: Minimum Z value to keep (clips bottom)
        z_max: Maximum Z value to keep
        cluster_filter: If True, keep only the largest connected cluster
        cluster_eps: DBSCAN epsilon parameter for clustering
        cluster_min_points: DBSCAN minimum points per cluster
    
    Returns:
        filtered_points: Filtered Nx3 numpy array
        filtered_colors: Filtered colors (or None)
    """
    import open3d as o3d
    
    original_count = len(points)
    print(f"\n{'='*60}")
    print("POINT CLOUD FILTERING")
    print(f"{'='*60}")
    print(f"Original point count: {original_count}")
    
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    if colors is not None:
        c = colors.astype(np.float32)
        if c.max() > 1.5:
            c = c / 255.0
        pcd.colors = o3d.utility.Vector3dVector(c.astype(np.float64))
    
    # 1. Z-range clipping (remove bottom/top floating points)
    if z_min is not None or z_max is not None:
        pts = np.asarray(pcd.points)
        mask = np.ones(len(pts), dtype=bool)
        if z_min is not None:
            mask &= pts[:, 2] >= z_min
            print(f"  Z-min filter (>= {z_min:.4f}): {mask.sum()} points remain")
        if z_max is not None:
            mask &= pts[:, 2] <= z_max
            print(f"  Z-max filter (<= {z_max:.4f}): {mask.sum()} points remain")
        pcd = pcd.select_by_index(np.where(mask)[0])
        print(f"  After Z-clipping: {len(pcd.points)} points")
    
    # 2. Statistical outlier removal
    if stat_nb > 0 and len(pcd.points) > stat_nb:
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=stat_nb, std_ratio=stat_std)
        print(f"  Statistical outlier removal (nb={stat_nb}, std={stat_std}): {len(pcd.points)} points remain")
    
    # 3. Cluster filtering - keep only the largest cluster
    if cluster_filter and len(pcd.points) > cluster_min_points:
        labels = np.array(pcd.cluster_dbscan(eps=cluster_eps, min_points=cluster_min_points))
        if labels.max() >= 0:
            # Find the largest cluster
            unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
            largest_label = unique_labels[np.argmax(counts)]
            largest_mask = labels == largest_label
            pcd = pcd.select_by_index(np.where(largest_mask)[0])
            print(f"  Cluster filter (eps={cluster_eps}, min={cluster_min_points}): kept largest cluster ({len(pcd.points)} points)")
            print(f"    Found {len(unique_labels)} clusters, largest has {counts.max()} points")
        else:
            print(f"  Cluster filter: no clusters found, keeping all points")
    
    filtered_points = np.asarray(pcd.points)
    filtered_colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    
    removed = original_count - len(filtered_points)
    print(f"\nFiltering complete: {len(filtered_points)} points ({removed} removed, {100*removed/original_count:.1f}%)")
    print(f"{'='*60}\n")
    
    return filtered_points, filtered_colors


def convert_depth_to_pointcloud(depth_map, fx, fy, cx, cy, mask=None):
    """
    将深度图转换为点云
    Convert depth map to point cloud
    
    Args:
        depth_map: 2D numpy array of depth values
        fx, fy, cx, cy: Camera intrinsic parameters
        mask: Optional 2D mask array (same shape as depth_map)
    
    Returns:
        points: Nx3 numpy array of 3D points
    """
    # 提取深度图尺寸
    height, width = depth_map.shape
    
    # 创建像素坐标网格
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    
    # 转换为相机坐标系
    # 公式: X = (u - cx) * Z / fx, Y = (v - cy) * Z / fy, Z = depth
    Z = depth_map
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    
    # 组合成点云
    points = np.stack([X, Y, Z], axis=-1)  # (H, W, 3)
    
    # 如果提供了掩码,只保留掩码区域的点
    if mask is not None:
        # 确保掩码是二值的
        if mask.max() > 1:
            mask = (mask > 0).astype(np.uint8)
        # 应用掩码
        valid_mask = mask.astype(bool)
        points = points[valid_mask]
    else:
        # 如果没有掩码,只保留有效深度点(深度>0)
        # 过滤异常值
        valid_mask = (depth_map > 0) & (depth_map < np.percentile(depth_map[depth_map > 0], 95))
        points = points[valid_mask]
    
    # 过滤无效点(NaN, Inf等)
    valid_points = ~(np.isnan(points).any(axis=1) | np.isinf(points).any(axis=1))
    points = points[valid_points]
    
    # Keep conversion quiet in high-frequency visualization loops.
    return points


def convert_depth_to_pointcloud_with_intrinsics(depth_map, intrinsics_matrix, mask=None):
    """
    Convert depth map to point cloud using intrinsics matrix.
    Wrapper around convert_depth_to_pointcloud that extracts fx, fy, cx, cy from matrix.
    
    Args:
        depth_map: 2D numpy array of depth values
        intrinsics_matrix: 3x3 camera intrinsics matrix
        mask: Optional 2D mask array (same shape as depth_map)
    
    Returns:
        points: Nx3 numpy array of 3D points
    """
    fx = intrinsics_matrix[0, 0]
    fy = intrinsics_matrix[1, 1]
    cx = intrinsics_matrix[0, 2]
    cy = intrinsics_matrix[1, 2]
    return convert_depth_to_pointcloud(depth_map, fx, fy, cx, cy, mask=mask)


def convert_pixel_to_camera_coords(x, y, depth, intrinsics_matrix, offset_x=0, offset_y=0):
    """
    Convert pixel coordinates (x, y) with depth to 3D camera coordinates.
    
    Args:
        x, y: Pixel coordinates
        depth: Depth value at (x, y)
        intrinsics_matrix: 3x3 camera intrinsics matrix
        offset_x, offset_y: Optional offsets to apply to result
    
    Returns:
        np.array: [xc, yc, zc] camera coordinates
    """
    fx = intrinsics_matrix[0, 0]
    fy = intrinsics_matrix[1, 1]
    cx = intrinsics_matrix[0, 2]
    cy = intrinsics_matrix[1, 2]
    
    # Normalize pixel coordinates
    xn = (x - cx) / fx
    yn = (y - cy) / fy
    
    # Convert to camera axis coordinates
    xc = xn * depth
    yc = yn * depth
    zc = depth
    
    return np.array([xc - offset_x, yc - offset_y, zc])


def transform_position_rcm_to_camera(pos_rcm, cam_T_basePSM):
    """
    Transform a position from RCM (robot) frame to camera frame.
    
    Args:
        pos_rcm: 3D position in RCM frame [x, y, z]
        cam_T_basePSM: 4x4 transformation matrix from RCM to camera frame
    
    Returns:
        pos_cam: 3D position in camera frame [x, y, z]
    """
    pos_homogeneous = np.append(pos_rcm, 1.0)
    pos_cam_homogeneous = cam_T_basePSM @ pos_homogeneous
    return pos_cam_homogeneous[:3]


def transform_trajectory_to_camera_frame(trajectory, cam_T_basePSM):
    """
    Transform trajectory waypoints from RCM frame to camera frame.
    
    Args:
        trajectory: List of waypoint dicts with 'position' key (in RCM frame)
        cam_T_basePSM: 4x4 transformation matrix from RCM to camera frame
    
    Returns:
        path_cam_frame: Nx3 numpy array of positions in camera frame, or None if empty
    """
    if trajectory is None or len(trajectory) == 0:
        return None
    
    # Extract positions from trajectory waypoints
    traj_positions_rcm = np.array([wp['position'] for wp in trajectory])
    
    # Transform each position from RCM to camera frame
    traj_positions_cam = []
    for pos_rcm in traj_positions_rcm:
        pos_cam = transform_position_rcm_to_camera(pos_rcm, cam_T_basePSM)
        traj_positions_cam.append(pos_cam)
    
    return np.array(traj_positions_cam)


def create_open3d_pointcloud_with_colors(points, color_image, depth_map):
    """
    Create an Open3D PointCloud with colors from a color image.
    Handles the color-to-point matching for filtered point clouds.
    
    Args:
        points: Nx3 numpy array of 3D points (already filtered)
        color_image: HxWx3 RGB color image (same resolution as depth_map)
        depth_map: HxW depth map used to generate points
    
    Returns:
        pcd: Open3D PointCloud object with colors
    """
    import open3d as o3d
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    
    if color_image is not None:
        # Get colors for all points (matching the point cloud)
        colors_full = color_image.reshape(-1, 3)
        
        # Get valid depth mask to match colors (same filtering as convert_depth_to_pointcloud)
        valid_mask = (depth_map > 0) & (depth_map < np.percentile(depth_map[depth_map > 0], 95))
        valid_mask_flat = valid_mask.reshape(-1)
        colors = colors_full[valid_mask_flat]
        
        # Filter out invalid points (NaN, Inf) to match point cloud
        # Reconstruct the pre-filtered points to get the mask
        height, width = depth_map.shape
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        Z = depth_map
        fx, fy, cx, cy = 1, 1, 0, 0  # Dummy values, we just need valid mask
        pre_filtered_points = np.stack([u, v, Z], axis=-1)[valid_mask]
        valid_points_mask = ~(np.isnan(pre_filtered_points[:, 2]) | np.isinf(pre_filtered_points[:, 2]))
        
        # Apply the same filtering to colors
        if len(colors) > 0:
            colors = colors[valid_points_mask] if len(valid_points_mask) == len(colors) else colors
        
        # Ensure colors match point cloud size
        if len(colors) > len(points):
            colors = colors[:len(points)]
        elif len(colors) < len(points):
            padding = np.tile([0.7, 0.7, 0.7], (len(points) - len(colors), 1))
            colors = np.vstack([colors, padding])
        
        # Normalize colors to [0, 1]
        c = colors.astype(np.float32)
        if c.max() > 1.5:
            c = c / 255.0
        pcd.colors = o3d.utility.Vector3dVector(c.astype(np.float64))
    else:
        pcd.paint_uniform_color([0.7, 0.7, 0.7])  # Gray
    
    return pcd


def load_intrinsics_from_yaml(yaml_path):
    """Load camera intrinsics from YAML file
    Supports both standard YAML and OpenCV-style YAML (with %YAML header and !!opencv-matrix tags)
    """
    import cv2
    import yaml

    # Prefer OpenCV FileStorage if present
    fs = cv2.FileStorage(yaml_path, cv2.FILE_STORAGE_READ)
    if fs is not None and fs.isOpened():
        for key in ["M1", "M2", "K", "camera_matrix"]:
            node = fs.getNode(key)
            if not node.empty():
                mat = node.mat()
                if mat is not None and mat.size >= 9:
                    fx = float(mat[0, 0])
                    fy = float(mat[1, 1])
                    cx = float(mat[0, 2])
                    cy = float(mat[1, 2])
                    fs.release()
                    print(f"相机内参: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
                    return fx, fy, cx, cy
        vals = {}
        for k in ["fx", "fy", "cx", "cy"]:
            node = fs.getNode(k)
            if not node.empty():
                vals[k] = float(node.real())
        fs.release()
        if all(k in vals for k in ["fx", "fy", "cx", "cy"]):
            fx, fy, cx, cy = vals["fx"], vals["fy"], vals["cx"], vals["cy"]
            print(f"相机内参: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
            return fx, fy, cx, cy

    # Fallback: read as YAML (sanitize OpenCV tags)
    with open(yaml_path, "r") as f:
        text = f.read()
    lines = [line for line in text.splitlines() if not line.strip().startswith("%YAML")]
    text = "\n".join(lines).replace("!!opencv-matrix", "")
    data = yaml.safe_load(text)

    fx = fy = cx = cy = None
    for k in ["fx", "fy", "cx", "cy"]:
        if isinstance(data, dict) and k in data:
            if k == "fx":
                fx = float(data[k])
            elif k == "fy":
                fy = float(data[k])
            elif k == "cx":
                cx = float(data[k])
            elif k == "cy":
                cy = float(data[k])

    def _extract_from_opencv_mat(mat):
        if not isinstance(mat, dict):
            return None
        if "data" in mat and isinstance(mat["data"], list) and len(mat["data"]) >= 9:
            m = mat["data"]
            return float(m[0]), float(m[4]), float(m[2]), float(m[5])
        return None

    if None in (fx, fy, cx, cy) and isinstance(data, dict) and "camera_parameters" in data:
        cam_params = data["camera_parameters"]
        for key in ["left_intrinsics", "right_intrinsics"]:
            if key in cam_params:
                K = np.array(cam_params[key])
                fx = float(K[0, 0])
                fy = float(K[1, 1])
                cx = float(K[0, 2])
                cy = float(K[1, 2])
                print(f"相机内参: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
                return fx, fy, cx, cy

    if None in (fx, fy, cx, cy) and isinstance(data, dict):
        for mat_key in ["M1", "M2", "K", "camera_matrix"]:
            if mat_key in data:
                vals = _extract_from_opencv_mat(data[mat_key])
                if vals is not None:
                    fx, fy, cx, cy = vals
                    print(f"相机内参: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
                    return fx, fy, cx, cy

    if None in (fx, fy, cx, cy):
        raise ValueError(f"Could not parse intrinsics fx, fy, cx, cy from {yaml_path}")

    print(f"相机内参: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    return float(fx), float(fy), float(cx), float(cy)


def load_calibration_size(yaml_path):
    """Return (width, height) from calibration file if present; otherwise (None, None)."""
    import yaml

    with open(yaml_path, "r") as f:
        text = f.read()
    lines = [line for line in text.splitlines() if not line.strip().startswith("%YAML")]
    text = "\n".join(lines).replace("!!opencv-matrix", "")
    data = yaml.safe_load(text)

    if isinstance(data, dict):
        w = data.get("width", None)
        h = data.get("height", None)
        if w is not None and h is not None:
            return int(float(w)), int(float(h))
    return None, None


def find_color_image(depth_path, color_dir):
    """Find a color image with the same base name in the given directory."""
    base = os.path.splitext(os.path.basename(depth_path))[0]
    # First, try exact same basename
    for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
        candidate = os.path.join(color_dir, base + ext)
        if os.path.isfile(candidate):
            return candidate
    # If not found, try matching by timestamp suffix (e.g., depth_XXX -> frame1_XXX)
    if "_" in base:
        suffix = base.split("_", 1)[1]
        for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
            candidate = os.path.join(color_dir, "frame1_" + suffix + ext)
            if os.path.isfile(candidate):
                return candidate
        # Fallback: scan directory for any file containing the suffix
        for fname in os.listdir(color_dir):
            name_no_ext, ext = os.path.splitext(fname)
            if ext.lower() in [".png", ".jpg", ".jpeg", ".bmp"] and suffix in name_no_ext:
                return os.path.join(color_dir, fname)
    return None


def load_color_image(path, target_shape):
    """Load color image as RGB with shape matching target_shape."""
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read color image: {path}")
    # BGR -> RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[:2] != target_shape:
        img = cv2.resize(img, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    return img


# ============================================================================
# PATH PLANNING FUNCTIONS (Free-space planning, treating point cloud as obstacles)
# ============================================================================

def interpolate_path(path, max_segment_length=0.005):
    """
    Interpolate path to have evenly spaced waypoints.
    
    Args:
        path: Nx3 numpy array of waypoints
        max_segment_length: Maximum distance between consecutive points
    
    Returns:
        interpolated_path: Path with more evenly spaced points
    """
    if len(path) < 2:
        return path
    
    new_path = [path[0]]
    
    for i in range(len(path) - 1):
        p1, p2 = path[i], path[i + 1]
        segment_length = np.linalg.norm(p2 - p1)
        
        if segment_length > max_segment_length:
            n_segments = int(np.ceil(segment_length / max_segment_length))
            for j in range(1, n_segments):
                t = j / n_segments
                new_path.append(p1 + t * (p2 - p1))
        
        new_path.append(p2)
    
    return np.array(new_path)


def create_direct_path(start, goal, num_waypoints=50):
    """
    Create a simple straight-line path from start to goal.
    No obstacle avoidance - just for visualization.
    
    Args:
        start: Start position [x, y, z]
        goal: Goal position [x, y, z]
        num_waypoints: Number of waypoints along the path
    
    Returns:
        path: Nx3 numpy array of waypoints
    """
    start = np.array(start)
    goal = np.array(goal)
    
    t = np.linspace(0, 1, num_waypoints)
    path = np.outer(1 - t, start) + np.outer(t, goal)
    
    distance = np.linalg.norm(goal - start)
    print(f"Direct path: {start} -> {goal}")
    print(f"Distance: {distance:.4f}m, Waypoints: {num_waypoints}")
    
    return path


def interactive_direct_path(points, colors=None):
    """
    Interactive mode for creating direct path (no obstacle avoidance).
    Just pick start and goal, draw a straight line.
    
    Args:
        points: Nx3 numpy array of points (for picking)
        colors: Optional Nx3 color array
    
    Returns:
        path: Nx3 numpy array of path waypoints
        start: Start point
        goal: Goal point
    """
    import open3d as o3d
    
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    if colors is not None:
        c = colors.astype(np.float32)
        if c.max() > 1.5:
            c = c / 255.0
        pcd.colors = o3d.utility.Vector3dVector(c.astype(np.float64))
    
    # Pick start and goal points
    picked = pick_points_open3d(pcd, num_points=2, point_names=["Start", "Goal"])
    
    if len(picked) < 2:
        print("Error: Need at least 2 points (start and goal)")
        return None, None, None
    
    start = points[picked[0]].copy()
    goal = points[picked[1]].copy()
    
    print(f"\nStart point: {start}")
    print(f"Goal point: {goal}")
    
    # Create direct path
    path = create_direct_path(start, goal)
    
    # Visualize
    visualize_path_open3d_freespace(pcd, path, start, goal)
    
    return path, start, goal


def pick_points_open3d(pcd, num_points=2, point_names=None):
    """
    Interactive point picking using Open3D visualization.
    
    Args:
        pcd: Open3D PointCloud object
        num_points: Number of points to pick
        point_names: List of names for each point (e.g., ["Start", "Goal"])
    
    Returns:
        picked_indices: List of picked point indices
    """
    import open3d as o3d
    
    if point_names is None:
        point_names = [f"Point {i+1}" for i in range(num_points)]
    
    print("\n" + "="*60)
    print("INTERACTIVE POINT PICKING")
    print("="*60)
    print("Instructions:")
    print("  1. Hold Shift + Left-click to select a point")
    print("  2. Press 'Q' or close window when done selecting")
    print(f"  3. Please select {num_points} points: {', '.join(point_names)}")
    print("="*60 + "\n")
    
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name="Pick Points - Shift+Click to select, Q to finish")
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()
    
    picked_indices = vis.get_picked_points()
    
    if len(picked_indices) < num_points:
        print(f"Warning: Only {len(picked_indices)} points picked, expected {num_points}")
    
    return picked_indices


def visualize_path_open3d(pcd, points, path_indices, smoothed_path=None, 
                          start_idx=None, goal_idx=None):
    """
    Visualize the point cloud with path using Open3D.
    
    Args:
        pcd: Open3D PointCloud object
        points: Nx3 numpy array of all points
        path_indices: List of point indices forming the path
        smoothed_path: Optional smoothed path points
        start_idx: Start point index (for coloring)
        goal_idx: Goal point index (for coloring)
    """
    import open3d as o3d
    
    geometries = [pcd]
    
    # Create path line set
    if path_indices is not None and len(path_indices) > 1:
        path_points = points[path_indices] if smoothed_path is None else smoothed_path
        
        # Create lines connecting path points
        lines = [[i, i+1] for i in range(len(path_points)-1)]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(path_points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        # Path color: bright green
        line_set.colors = o3d.utility.Vector3dVector([[0, 1, 0] for _ in lines])
        geometries.append(line_set)
        
        # Create spheres for waypoints
        for i, pt in enumerate(path_points):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
            sphere.translate(pt)
            if i == 0:
                sphere.paint_uniform_color([0, 1, 0])  # Green for start
            elif i == len(path_points) - 1:
                sphere.paint_uniform_color([0, 0, 1])  # Blue for goal
            else:
                sphere.paint_uniform_color([1, 1, 0])  # Yellow for waypoints
            geometries.append(sphere)
    
    # Mark start and goal with larger spheres if provided
    if start_idx is not None:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
        sphere.translate(points[start_idx])
        sphere.paint_uniform_color([0, 1, 0])  # Green
        geometries.append(sphere)
    
    if goal_idx is not None:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
        sphere.translate(points[goal_idx])
        sphere.paint_uniform_color([0, 0, 1])  # Blue
        geometries.append(sphere)
    
    print("\nVisualization Controls:")
    print("  - Left-click + drag: Rotate")
    print("  - Scroll: Zoom")
    print("  - Right-click + drag: Pan")
    print("  - Q: Quit")
    
    o3d.visualization.draw_geometries(geometries, 
                                       window_name="Path Planning Result",
                                       width=1200, height=800)


def visualize_path_plotly(points, colors, path_indices, path, output_path):
    """
    Create interactive Plotly visualization with path.
    
    Args:
        points: Nx3 numpy array of obstacle points
        colors: Nx3 color array or None
        path_indices: Deprecated, kept for compatibility (can be None)
        path: Nx3 numpy array of path waypoints
        output_path: Path to save HTML file
    """
    import plotly.graph_objs as go
    
    traces = []
    
    # Subsample obstacle points for performance
    max_points = 50000
    if len(points) > max_points:
        idx = np.random.choice(len(points), size=max_points, replace=False)
        pts_plot = points[idx]
        cols_plot = colors[idx] if colors is not None else None
    else:
        pts_plot = points
        cols_plot = colors
    
    # Point cloud (obstacles)
    if cols_plot is not None:
        c = cols_plot.astype(np.float32)
        if c.max() <= 1.5:
            c = c * 255.0
        c = np.clip(c, 0, 255).astype(np.uint8)
        color_strings = [f"rgb({r},{g},{b})" for r, g, b in c]
    else:
        color_strings = "rgba(150, 150, 150, 0.5)"
    
    traces.append(go.Scatter3d(
        x=pts_plot[:, 0],
        y=pts_plot[:, 1],
        z=pts_plot[:, 2],
        mode='markers',
        marker=dict(size=1.5, color=color_strings, opacity=0.4),
        name='Obstacles (Point Cloud)'
    ))
    
    # Planned path
    if path is not None and len(path) > 1:
        traces.append(go.Scatter3d(
            x=path[:, 0],
            y=path[:, 1],
            z=path[:, 2],
            mode='lines+markers',
            line=dict(color='lime', width=6),
            marker=dict(size=3, color='yellow'),
            name='Planned Path (Free Space)'
        ))
        
        # Start point
        traces.append(go.Scatter3d(
            x=[path[0, 0]],
            y=[path[0, 1]],
            z=[path[0, 2]],
            mode='markers',
            marker=dict(size=12, color='red', symbol='diamond'),
            name='Start'
        ))
        
        # Goal point
        traces.append(go.Scatter3d(
            x=[path[-1, 0]],
            y=[path[-1, 1]],
            z=[path[-1, 2]],
            mode='markers',
            marker=dict(size=12, color='blue', symbol='diamond'),
            name='Goal'
        ))
    
    fig = go.Figure(data=traces)
    fig.update_layout(
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)',
            aspectmode='data'
        ),
        width=1200,
        height=900,
        title='Free-Space Path Planning (Avoids Point Cloud Obstacles)'
    )
    
    fig.write_html(output_path)
    print(f"Saved interactive path visualization: {output_path}")


def visualize_path_open3d_freespace(pcd, path, start, goal):
    """
    Visualize the point cloud with free-space path using Open3D.
    
    Args:
        pcd: Open3D PointCloud object (obstacles)
        path: Nx3 numpy array of path waypoints
        start: Start position
        goal: Goal position
    """
    import open3d as o3d
    
    geometries = [pcd]
    
    # Create path line set
    if path is not None and len(path) > 1:
        lines = [[i, i+1] for i in range(len(path)-1)]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(path)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        # Path color: bright green
        line_set.colors = o3d.utility.Vector3dVector([[0, 1, 0] for _ in lines])
        geometries.append(line_set)
        
        # Create spheres for waypoints (subsample for performance)
        step = max(1, len(path) // 50)
        for i in range(0, len(path), step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.001)
            sphere.translate(path[i])
            if i == 0:
                sphere.paint_uniform_color([0, 1, 0])  # Green for first point
            else:
                sphere.paint_uniform_color([1, 1, 0])  # Yellow for other waypoints
            geometries.append(sphere)
    
    # Start sphere (red) - only if start is provided
    if start is not None:
        start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.002)
        start_sphere.translate(start)
        start_sphere.paint_uniform_color([1, 0, 0])
        geometries.append(start_sphere)
    
    # Goal sphere (blue) - only if goal is provided
    if goal is not None:
        goal_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.002)
        goal_sphere.translate(goal)
        goal_sphere.paint_uniform_color([0, 0, 1])
        geometries.append(goal_sphere)
    
    print("\nVisualization Controls:")
    print("  - Left-click + drag: Rotate")
    print("  - Scroll: Zoom")
    print("  - Right-click + drag: Pan")
    print("  - Q: Quit")
    print("\nLegend: RED=Start, BLUE=Goal, GREEN=Path/First Point, YELLOW=Waypoints")
    
    o3d.visualization.draw_geometries(geometries, 
                                       window_name="Free-Space Path Planning Result",
                                       width=1200, height=800)


def project_3d_to_2d(point_3d_cam, intrinsics_matrix, distortion_coeffs=None):
    """Return float pixels using the shared projector; invalid inputs raise ValueError."""
    return project_camera_point(point_3d_cam, intrinsics_matrix, distortion_coeffs)


def visualize_waypoints_2d_on_image(color_img, intrinsics_matrix,
                                     waypoints_cam_frame=None, 
                                     waypoints_rotations=None,
                                     tool_position_cam=None,
                                     window_name="2D Waypoint Visualization",
                                     close_event=None,
                                     cancel_event=None,
                                     task_type=None,
                                     show_window: bool = True,
                                     rl_waypoints_cam_frame=None,
                                     unreachable_indices=None,
                                     failed_positions=None,
                                     distortion_coeffs=None,
                                     **_unused):
    """
    Project the planned trajectory onto the 2D camera image.

    Overlay:
      - current calibrated tool tip marker is currently disabled
      - blue polyline/dots: RL policy steps
      - yellow line: last RL step to first servo waypoint
      - gold polyline + arrow: servo path (pre-grasp -> grasp)
      - vessel tasks: magenta clip jaws at the grasp point
      - other tasks: green target at the grasp point

    3D points are projected with the original intrinsics onto the native image.
    """
    import cv2
    import numpy as np

    # orig_img_h, orig_img_w = color_img.shape[:2]
    # print(f"\n2D Visualization Settings:")
    # print(f"  Original image size: {orig_img_w}x{orig_img_h}")

    # Draw directly at native image resolution. The frontend controls presentation size.
    vis_img = cv2.cvtColor(color_img.copy(), cv2.COLOR_RGB2BGR)
    # image_h, image_w = vis_img.shape[:2]
    visual_scale = 1
    # max(
    #     0.75,
    #     min(3.0, min(image_w / 800.0, image_h / 600.0)),
    # )

    def scaled_px(value, minimum=1):
        return max(int(minimum), int(round(float(value) * visual_scale)))

    outline = (8, 10, 14)       # dark halo so lines stay visible on tissue
    normalized_unreachable = set()
    for index in unreachable_indices or []:
        if isinstance(index, bool):
            continue
        try:
            normalized_unreachable.add(int(index))
        except (TypeError, ValueError):
            continue
    unreachable_indices = normalized_unreachable
    failed_position_set = {str(name) for name in (failed_positions or [])}
    path_color = (0, 0, 255) if unreachable_indices else (255, 210, 0)
    rl_blue = (255, 201, 76)    # blue: RL policy samples
    rl_yellow = (0, 255, 255)   # yellow: RL -> servo handoff
    path_thickness = scaled_px(4)
    is_vessel_task = task_type == "vessel"

    def _cam_point(value):
        """Accept xyz camera points; skip malformed or non-finite values."""
        point = np.asarray(value, dtype=float).reshape(-1)[:3]

        return point

    def _project(point_cam):
        """Camera xyz -> native image pixel."""
        uv = project_3d_to_2d(point_cam, intrinsics_matrix, distortion_coeffs)
        if uv is None:
            return None
        return (
            int(round(float(uv[0]))),
            int(round(float(uv[1]))),
        )

    def _draw_polyline(points_uv, color, thickness):
        """Outlined polyline; returns the last drawable segment for an arrowhead."""
        valid = [uv for uv in points_uv if uv is not None]
        if len(valid) < 2:
            return None
        last_segment = None
        for start_uv, end_uv in zip(valid, valid[1:]):
            cv2.line(vis_img, start_uv, end_uv, outline, thickness + 1, cv2.LINE_AA)
            cv2.line(vis_img, start_uv, end_uv, color, thickness, cv2.LINE_AA)
            last_segment = (start_uv, end_uv)
        return last_segment

    def _draw_dot(center_uv, radius, color):
        """Filled marker with a dark outline."""
        cv2.circle(vis_img, center_uv, radius + 1, outline, -1, cv2.LINE_AA)
        cv2.circle(vis_img, center_uv, radius, color, -1, cv2.LINE_AA)

    # Servo keypoints only (typically pre-grasp, then grasp).
    waypoint_points_cam = []
    for waypoint in (waypoints_cam_frame or []):
        point = _cam_point(waypoint)
        if point is not None:
            waypoint_points_cam.append(point)

    # Current calibrated tool tip triangle disabled because the current
    # position is already represented by a circle in the trajectory overlay.
    # tool_uv = _project(_cam_point(tool_position_cam)) if tool_position_cam is not None else None
    # if tool_uv is not None:
    #     marker = np.asarray([
    #         [tool_uv[0], tool_uv[1] - 8],
    #         [tool_uv[0] - 7, tool_uv[1] + 6],
    #         [tool_uv[0] + 7, tool_uv[1] + 6],
    #     ], dtype=np.int32)
    #     cv2.fillConvexPoly(vis_img, marker, (255, 140, 40), cv2.LINE_AA)

    # RL approach: blue polyline and dots. Not connected through the tool tip.
    rl_uvs = []
    for rl_point in (rl_waypoints_cam_frame or []):
        rl_uv = _project(_cam_point(rl_point))
        if rl_uv is not None:
            rl_uvs.append(rl_uv)
    rl_radius = scaled_px(7)
    rl_path_color = (
        (0, 0, 255)
        if any(f"rl[{index}]" in failed_position_set for index in range(len(rl_uvs)))
        else rl_blue
    )
    _draw_polyline(rl_uvs, rl_path_color, scaled_px(3))
    for index, rl_uv in enumerate(rl_uvs):
        color = (0, 0, 255) if f"rl[{index}]" in failed_position_set else rl_blue
        _draw_dot(rl_uv, rl_radius, color)

    # Servo path: interpolate in 3D (2 mm) so the overlay matches Cartesian motion,
    # then project each sample. Arrow marks the final grasp direction.
    servo_uvs = [_project(point) for point in waypoint_points_cam]
    if len(waypoint_points_cam) >= 2:
        planned_path_cam = interpolate_path(
            np.asarray(waypoint_points_cam, dtype=float),
            max_segment_length=0.002,
        )
        last_segment = _draw_polyline(
            [_project(point) for point in planned_path_cam],
            path_color,
            path_thickness,
        )
        if last_segment is not None:
            cv2.arrowedLine(
                vis_img,
                last_segment[0],
                last_segment[1],
                path_color,
                path_thickness,
                cv2.LINE_AA,
                tipLength=0.25,
            )

    # Handoff from the last RL sample to the first servo waypoint (pre-grasp).
    if rl_uvs and servo_uvs and servo_uvs[0] is not None:
        _draw_polyline([rl_uvs[-1], servo_uvs[0]], rl_yellow, path_thickness)

    waypoint_radius = scaled_px(9)
    for index, center in enumerate(servo_uvs):
        if center is not None:
            color = (0, 0, 255) if index in unreachable_indices else path_color
            _draw_dot(center, waypoint_radius, color)

    # Grasp / clip target uses the last servo waypoint.
    target_point_cam = waypoint_points_cam[-1] if waypoint_points_cam else None
    target_uv = _project(target_point_cam) if target_point_cam is not None else None
    if target_uv is not None:
        # u_orig, v_orig = target_uv
        # if is_vessel_task:
        #     # Clip orientation: tool-z in the image, drawn as two parallel jaws.
        #     axis_cam = np.array([0.0, 0.0, 1.0], dtype=float)
        #     if waypoints_rotations:
        #         rotation = np.asarray(waypoints_rotations[-1], dtype=float)
        #         if rotation.shape == (3, 3):
        #             axis_cam = rotation[:, 2].astype(float)
        #     axis_norm = np.linalg.norm(axis_cam)
        #     axis_cam = axis_cam / axis_norm if axis_norm > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=float)
        #     axis_uv = _project(target_point_cam + 0.01 * axis_cam)
        #     if axis_uv is None:
        #         dir_u, dir_v = 1.0, 0.0
        #     else:
        #         dir_u = float(axis_uv[0] - target_uv[0])
        #         dir_v = float(axis_uv[1] - target_uv[1])
        #     length_px = 28
        #     gap_px = 10
        #     thickness = 2
        #     norm = (dir_u * dir_u + dir_v * dir_v) ** 0.5
        #     if norm < 1e-6:
        #         dir_u, dir_v, norm = 1.0, 0.0, 1.0
        #     dir_u, dir_v = dir_u / norm, dir_v / norm
        #     px, py = -dir_v, dir_u  # jaw opening, perpendicular to clip axis
        #     cx, cy = target_uv
        #     half_len = 0.5 * length_px
        #     half_gap = 0.5 * gap_px
        #     for sign in (-1.0, +1.0):
        #         ox = sign * half_gap * px
        #         oy = sign * half_gap * py
        #         cv2.line(
        #             vis_img,
        #             (int(round(cx + ox - half_len * dir_u)), int(round(cy + oy - half_len * dir_v))),
        #             (int(round(cx + ox + half_len * dir_u)), int(round(cy + oy + half_len * dir_v))),
        #             (255, 0, 255),
        #             thickness,
        #             cv2.LINE_AA,
        #         )
        #     cv2.circle(vis_img, target_uv, 2, (255, 255, 255), -1)
        #     # print(f"  CLIP TARGET -> pixel ({u_orig:7.1f}, {v_orig:7.1f}) -> image {target_uv}")
        # else:
        # Tissue / other tasks: ring + filled center at the grasp point.
        cv2.circle(vis_img, target_uv, scaled_px(18), (8, 10, 14), scaled_px(5), cv2.LINE_AA)
        target_color = (0, 0, 255) if (len(waypoint_points_cam) - 1) in unreachable_indices else (0, 255, 0)
        cv2.circle(vis_img, target_uv, scaled_px(18), target_color, scaled_px(3), cv2.LINE_AA)
        cv2.circle(vis_img, target_uv, scaled_px(6), target_color, -1, cv2.LINE_AA)
        # print(f"  MANIPULATION POINT -> pixel ({u_orig:7.1f}, {v_orig:7.1f}) -> image {target_uv}")

    return vis_img


def render_waypoints_3d_to_image(
    *,
    depth_img,
    intrinsics_matrix,
    waypoints_cam_frame=None,
    tool_position_cam=None,
    title: str = "3D Waypoint Visualization",
    max_points: int = 15000,
    dpi: int = 110,
):
    """
    Render a lightweight 3D view to an RGB image array (no Open3D window).
    This is intended for GUI embedding.
    """
    import numpy as np

    # Convert depth to pointcloud (no colors needed for a lightweight preview).
    pc_points = convert_depth_to_pointcloud_with_intrinsics(
        depth_img, intrinsics_matrix, mask=None
    )
    if pc_points is None or len(pc_points) == 0:
        return None

    pts = np.asarray(pc_points, dtype=float).reshape(-1, 3)
    if pts.shape[0] > int(max_points):
        idx = np.random.choice(pts.shape[0], size=int(max_points), replace=False)
        pts = pts[idx]

    # Prepare special points.
    wpt = None
    if waypoints_cam_frame is not None and len(waypoints_cam_frame) > 0:
        wpt = np.asarray(waypoints_cam_frame[0], dtype=float).reshape(-1)[:3]
    tool = None
    if tool_position_cam is not None:
        tool = np.asarray(tool_position_cam, dtype=float).reshape(-1)[:3]

    # Render via matplotlib to an RGB image.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(7.5, 5.5), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.4, c="#4b8bbe", alpha=0.35)
    if wpt is not None:
        ax.scatter([wpt[0]], [wpt[1]], [wpt[2]], s=60, c="#00ff00", marker="o", label="target")
    if tool is not None:
        ax.scatter([tool[0]], [tool[1]], [tool[2]], s=60, c="#ffcc00", marker="^", label="tool")
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend(loc="upper right")
    fig.tight_layout()

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = buf.reshape(h, w, 3)
    plt.close(fig)
    return img


def crop_pointcloud_center_of_proposed_points(
    pcd,
    proposed_points_cam_frame,
    crop_half_extent=(0.05, 0.05, 0.05),
    min_points_after_crop=500,
):
    """
    Crop a point cloud around the center of the proposed/target point(s).
    
    This keeps the original `pcd` creation logic intact (including color mapping),
    and only crops the already-built Open3D point cloud for visualization.
    
    Args:
        pcd: Open3D PointCloud
        proposed_points_cam_frame: list/array of 3D points in camera frame
        crop_half_extent: half-size (dx, dy, dz) of the axis-aligned crop box in meters
        min_points_after_crop: if crop yields fewer points than this, keep original pcd
    
    Returns:
        Cropped Open3D PointCloud (or original if cropping is not applicable)
    """
    import numpy as np
    import open3d as o3d
    
    if pcd is None or not hasattr(pcd, "points") or len(pcd.points) == 0:
        return pcd
    if proposed_points_cam_frame is None:
        return pcd
    
    pts = np.asarray(proposed_points_cam_frame, dtype=float)
    if pts.size == 0:
        return pcd
    pts = pts.reshape(-1, 3)
    
    center = pts.mean(axis=0)
    half = np.asarray(crop_half_extent, dtype=float).reshape(3,)
    half = np.maximum(half, 1e-6)
    
    min_bound = center - half
    max_bound = center + half
    
    aabb = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_bound, max_bound=max_bound)
    cropped = pcd.crop(aabb)
    
    if cropped is None or len(cropped.points) < int(min_points_after_crop):
        return pcd
    return cropped


def visualize_waypoints_on_pointcloud(
    depth_img,
    color_img,
    intrinsics_matrix,
    waypoints_cam_frame=None,
    waypoints_rotations=None,
    tool_position_cam=None,
    window_name="Waypoint Visualization",
    crop_around_target=False,
):
    """
    Create and visualize a pointcloud with waypoints overlaid.
    This function generates the pointcloud from depth/color images and displays waypoints.
    
    Args:
        depth_img: HxW depth image
        color_img: HxWx3 RGB color image (matching depth resolution)
        intrinsics_matrix: 3x3 camera intrinsics matrix
        waypoints_cam_frame: Optional list of 3D points [x,y,z] in camera frame (None = no waypoints)
        waypoints_rotations: Optional list of 3x3 rotation matrices for each waypoint (None = camera-aligned)
        tool_position_cam: Optional current tool position [x,y,z] in camera frame
        window_name: Title for the visualization window
    
    Returns:
        None (displays visualization window)
    """
    import open3d as o3d
    
    # Convert depth to pointcloud
    pc_points = convert_depth_to_pointcloud_with_intrinsics(
        depth_img, intrinsics_matrix, mask=None
    )
    
    if pc_points is None or len(pc_points) == 0:
        print("Warning: Failed to generate pointcloud - no points created")
        print(f"  Depth range: [{depth_img.min():.3f}, {depth_img.max():.3f}]")
        return
    
    print(f"✓ Generated {len(pc_points)} pointcloud points")
    
    # Create Open3D pointcloud with colors
    pcd = create_open3d_pointcloud_with_colors(pc_points, color_img, depth_img)
    
    # Crop point cloud around the proposed target center (if available)
    if crop_around_target and waypoints_cam_frame is not None and len(waypoints_cam_frame) > 0:
        pcd = crop_pointcloud_center_of_proposed_points(
            pcd,
            proposed_points_cam_frame=[np.asarray(waypoints_cam_frame[0], dtype=float).reshape(-1)[:3]],
            crop_half_extent=(0.03, 0.03, 0.03),
            min_points_after_crop=500,
        )
    
    # Start with pointcloud geometry
    geometries = [pcd]
    
    # Visualize full trajectory in 3D when waypoints are provided.
    viz_waypoints = None
    if waypoints_cam_frame is not None and len(waypoints_cam_frame) > 0:
        viz_waypoints = [np.asarray(w, dtype=float).reshape(-1)[:3] for w in waypoints_cam_frame]
    
    if viz_waypoints is not None and len(viz_waypoints) > 0:
        # Classify key points along the path:
        # - current tool position (if provided)
        # - first waypoint: pre-grasp
        # - last waypoint: final grasp
        # - intermediate waypoints: trajectory path
        print(f"\n" + "="*70)
        print("ADDING TRAJECTORY AND WAYPOINTS ON 3D POINTCLOUD:")
        print("="*70)

        # Draw polyline through all waypoints to visualize the trajectory.
        if len(viz_waypoints) > 1:
            lines = [[i, i + 1] for i in range(len(viz_waypoints) - 1)]
            colors = [[0.0, 0.5, 1.0] for _ in lines]  # cyan-ish for trajectory
            line_set = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(viz_waypoints),
                lines=o3d.utility.Vector2iVector(lines),
            )
            line_set.colors = o3d.utility.Vector3dVector(colors)
            geometries.append(line_set)

        # Helper to add a labeled sphere + frame
        def _add_marker(point, rot_idx, color, label, desc, radius):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate(point)
            sphere.paint_uniform_color(color)
            geometries.append(sphere)

            coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=radius * 2.5, origin=[0, 0, 0])
            if waypoints_rotations is not None and rot_idx is not None and rot_idx < len(waypoints_rotations):
                coord_frame.rotate(waypoints_rotations[rot_idx], center=[0, 0, 0])
            coord_frame.translate(point)
            geometries.append(coord_frame)

            print(f"  {label:12s} ({radius*1000:.0f}mm) - {desc}")
            print(f"      Position: [{point[0]:+.6f}, {point[1]:+.6f}, {point[2]:+.6f}]")

        # Current tool position (if available)
        if tool_position_cam is not None:
            cur = np.asarray(tool_position_cam, dtype=float).reshape(-1)[:3]
            # Use the first planned orientation as the current-frame orientation reference.
            current_rot_idx = 0 if (waypoints_rotations is not None and len(waypoints_rotations) > 0) else None
            _add_marker(cur, current_rot_idx, [0.0, 1.0, 1.0], "CURRENT", "Current tool position", 0.0009)

        # Final grasp = last waypoint
        final_grasp = viz_waypoints[-1]
        rot_idx = len(viz_waypoints) - 1 if waypoints_rotations is not None else None
        _add_marker(final_grasp, rot_idx, [1.0, 0.0, 0.0], "GRASP", "Final grasp waypoint (last)", 0.0017)

        # Pre-grasp:
        # - Multi-waypoint plans: first waypoint.
        # - Single-waypoint plans: synthesize a visible pre-grasp slightly before final grasp.
        if len(viz_waypoints) >= 2:
            pre_grasp = viz_waypoints[0]
            pre_desc = "Pre-grasp waypoint (first)"
        else:
            # Single-point tasks (e.g., simple_goal) do not provide explicit pre-grasp.
            # Build one along the approach direction so the marker stays distinct.
            if tool_position_cam is not None:
                cur = np.asarray(tool_position_cam, dtype=float).reshape(-1)[:3]
                approach_vec = final_grasp - cur
                n = np.linalg.norm(approach_vec)
                if n > 1e-6:
                    pre_grasp = final_grasp - (approach_vec / n) * 0.008  # 8 mm before grasp
                else:
                    pre_grasp = final_grasp + np.array([0.0, 0.0, 0.008], dtype=float)
            else:
                pre_grasp = final_grasp + np.array([0.0, 0.0, 0.008], dtype=float)
            pre_desc = "Synthetic pre-grasp (single-waypoint fallback)"

        _add_marker(pre_grasp, 0, [1.0, 0.85, 0.0], "PRE_GRASP", pre_desc, 0.0014)

        # Add explicit key-path line segments between the key points:
        # CURRENT -> PRE_GRASP -> GRASP (or PRE_GRASP -> GRASP if current is unavailable).
        key_points = []
        if tool_position_cam is not None:
            key_points.append(np.asarray(tool_position_cam, dtype=float).reshape(-1)[:3])
        key_points.append(pre_grasp)
        key_points.append(final_grasp)
        if len(key_points) >= 2:
            key_lines = [[i, i + 1] for i in range(len(key_points) - 1)]
            key_colors = [[1.0, 0.2, 1.0] for _ in key_lines]  # magenta key path
            key_line_set = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(key_points),
                lines=o3d.utility.Vector2iVector(key_lines),
            )
            key_line_set.colors = o3d.utility.Vector3dVector(key_colors)
            geometries.append(key_line_set)

        print("="*70)
        print("\n" + "="*70)
        print("LEGEND:")
        print("="*70)
        print("  🔷 CYAN   sphere = Current tool position")
        print("  🟡 YELLOW sphere = Pre-grasp waypoint (first)")
        print("  🔴 RED    sphere = Final grasp waypoint (last)")
        print("  🔵 CYAN   line   = Planned trajectory between waypoints")
        print("  🟣 MAGENTA line  = Key path (current -> pre-grasp -> grasp)")
        print("  🌈 RGB Axes      = Gripper orientation (Red=X, Green=Y, Blue=Z)")
        print("="*70)
    else:
        # No waypoints, but might have tool position
        if tool_position_cam is None:
            print("\n" + "="*70)
            print("ℹ️  No waypoints to display (task may not support pre-visualization)")
            print("ℹ️  No tool position available")
            print("="*70)
        else:
            print("\n" + "="*70)
            print("ℹ️  No waypoints to display (task may not support pre-visualization)")
            print("✓  Showing current tool position only")
            print("="*70)
    
    print("\nVISUALIZATION CONTROLS:")
    print("  • Left-click + drag: Rotate view")
    print("  • Scroll wheel: Zoom in/out")
    print("  • Right-click + drag: Pan view")
    print("  • Q or ESC: Close and continue")
    print("="*70)

    o3d.visualization.draw_geometries(
        geometries, 
        window_name=window_name,
        width=1200, 
        height=800
    )


def main():
    parser = argparse.ArgumentParser(description='Convert depth map to point cloud')
    parser.add_argument('--depth', type=str, default='/home/mrc-pc/Desktop/VPPV_Planning/datasets/2026-03-23/depth/depth_20260323_171107.npy',
                        help='Path to depth .npy file')
    parser.add_argument('--output', type=str, default=None,
                        help='Output point cloud file (.npy or .ply). Default: same name as depth with .ply extension')
    parser.add_argument('--intrinsics', type=str, default='/home/mrc-pc/Desktop/VPPV_Planning_Clean/vppv_voice/Visual_Parsing/endoscope_calibration/camera_intrinsics/SN_24085000150001/1-0/endoscope_calibration.yaml',
                        help='Path to YAML file with camera intrinsics')
    parser.add_argument('--fx', type=float, default=None, help='Focal length fx')
    parser.add_argument('--fy', type=float, default=None, help='Focal length fy')
    parser.add_argument('--cx', type=float, default=None, help='Principal point cx')
    parser.add_argument('--cy', type=float, default=None, help='Principal point cy')
    parser.add_argument('--mask', type=str, default=None,
                        help='Optional mask file (.npy or .png)')
    parser.add_argument('--save-format', type=str, choices=['npy', 'ply'], default='ply',
                        help='Output format: npy (numpy array) or ply (point cloud file)')
    parser.add_argument('--color-dir', type=str, default='/home/mrc-pc/Desktop/VPPV_Planning/datasets/2026-03-23/frame1',
                        help='Directory containing color images with same base filename as depth')
    parser.add_argument('--plot3d', action='store_true', help='Show matplotlib 3D scatter with color')
    parser.add_argument('--plot-max', type=int, default=100000, help='Max points to plot in 3D scatter')
    parser.add_argument('--plotly', action='store_true', help='Save interactive HTML 3D scatter (Plotly)')
    
    # CAD model matching arguments
    parser.add_argument('--cad-model', type=str, default=None,
                        help='Path to CAD model file (OBJ, STL, PLY) to match to point cloud')
    parser.add_argument('--cad-samples', type=int, default=10000,
                        help='Number of points to sample from CAD surface (default: 10000)')
    parser.add_argument('--cad-scale', type=float, default=None,
                        help='Scale factor for CAD model (e.g., 0.001 for mm->m). Auto-detect if not specified.')
    parser.add_argument('--voxel-size', type=float, default=0.002,
                        help='Voxel size for registration preprocessing (default: 0.002m)')
    parser.add_argument('--skip-global', action='store_true',
                        help='Skip global RANSAC registration (use only ICP)')
    parser.add_argument('--manual-align', action='store_true',
                        help='Manually align CAD model using keyboard controls (interactive)')
    parser.add_argument('--save-transform', type=str, default=None,
                        help='Save transformation matrix to numpy file')
    
    # Point cloud filtering arguments
    parser.add_argument('--filter', action='store_true',
                        help='Enable point cloud filtering to remove floating/noisy points')
    parser.add_argument('--stat-nb', type=int, default=20,
                        help='Statistical outlier: number of neighbors to analyze (default: 20)')
    parser.add_argument('--stat-std', type=float, default=2.0,
                        help='Statistical outlier: std ratio threshold (default: 2.0, lower=stricter)')
    parser.add_argument('--z-min', type=float, default=None,
                        help='Minimum Z value to keep (clips bottom floating points)')
    parser.add_argument('--z-max', type=float, default=None,
                        help='Maximum Z value to keep')
    parser.add_argument('--cluster-filter', action='store_true',
                        help='Keep only the largest connected cluster')
    parser.add_argument('--cluster-eps', type=float, default=0.005,
                        help='DBSCAN epsilon for clustering (default: 0.005m)')
    parser.add_argument('--cluster-min-points', type=int, default=10,
                        help='DBSCAN minimum points per cluster (default: 10)')
    
    # Path planning arguments
    parser.add_argument('--path-plan', action='store_true', 
                        help='Enable path planning mode - pick start/goal and draw path')
    parser.add_argument('--start', type=float, nargs=3, default=None,
                        metavar=('X', 'Y', 'Z'),
                        help='Start point coordinates (x y z). If not provided, use interactive picking.')
    parser.add_argument('--goal', type=float, nargs=3, default=None,
                        metavar=('X', 'Y', 'Z'),
                        help='Goal point coordinates (x y z). If not provided, use interactive picking.')
    parser.add_argument('--num-waypoints', type=int, default=50,
                        help='Number of waypoints along the path (default: 50)')
    parser.add_argument('--save-path', type=str, default=None,
                        help='Save planned path to numpy file')
    
    args = parser.parse_args()
    
    # Load depth map
    print(f"Loading depth map: {args.depth}")
    depth_map = np.load(args.depth)
    print(f"Depth map shape: {depth_map.shape}")
    print(f"Depth range: [{depth_map.min():.3f}, {depth_map.max():.3f}]")
    
    # Load or set camera intrinsics
    if args.intrinsics:
        print(f"Loading intrinsics from: {args.intrinsics}")
        fx, fy, cx, cy = load_intrinsics_from_yaml(args.intrinsics)
        calib_w, calib_h = load_calibration_size(args.intrinsics)
        depth_h, depth_w = depth_map.shape
        if calib_w and calib_h:
            sx = float(depth_w) / float(calib_w)
            sy = float(depth_h) / float(calib_h)
            fx *= sx
            fy *= sy
            cx *= sx
            cy *= sy
            print(f"Scaled intrinsics to depth size: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    elif all(x is not None for x in [args.fx, args.fy, args.cx, args.cy]):
        fx, fy, cx, cy = args.fx, args.fy, args.cx, args.cy
    else:
        # Default intrinsics (from robot_projection_data.yaml left_intrinsics)
        # These are reasonable defaults but should be adjusted for your camera
        fx = fy = 815.3698614
        cx = 423.38864136
        cy = 280.72441483
        print(f"Using default intrinsics: fx={fx:.3f}, fy={fy:.3f}, cx={cx:.3f}, cy={cy:.3f}")
        print("Warning: Using default intrinsics. Please provide --intrinsics or --fx/--fy/--cx/--cy for accurate results.")
    
    print(f"Camera intrinsics: fx={fx:.3f}, fy={fy:.3f}, cx={cx:.3f}, cy={cy:.3f}")
    
    # Load mask if provided
    mask = None
    if args.mask:
        print(f"Loading mask: {args.mask}")
        if args.mask.endswith('.npy'):
            mask = np.load(args.mask)
        else:
            import cv2
            mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if mask.shape != depth_map.shape:
            raise ValueError(f"Mask shape {mask.shape} does not match depth shape {depth_map.shape}")
        mask = mask > 0

    # Build a base mask for consistent filtering of points and colors
    if mask is not None:
        base_mask = mask
    else:
        positive = depth_map > 0
        if positive.any():
            thresh = np.percentile(depth_map[positive], 95)
            base_mask = positive & (depth_map < thresh)
        else:
            base_mask = positive
    base_mask = base_mask & np.isfinite(depth_map)

    # Convert to point cloud using the same mask
    points = convert_depth_to_pointcloud(depth_map, fx, fy, cx, cy, base_mask)

    # Load color image if available in color_dir
    colors = None
    color_path = find_color_image(args.depth, args.color_dir)
    if color_path:
        print(f"Loading color image: {color_path}")
        color_img = load_color_image(color_path, depth_map.shape)
        colors_full = color_img.reshape(-1, 3)
        colors = colors_full[base_mask.reshape(-1)]
    
    # Apply point cloud filtering if enabled
    if args.filter:
        points, colors = filter_pointcloud(
            points, colors,
            stat_nb=args.stat_nb,
            stat_std=args.stat_std,
            z_min=args.z_min,
            z_max=args.z_max,
            cluster_filter=args.cluster_filter,
            cluster_eps=args.cluster_eps,
            cluster_min_points=args.cluster_min_points
        )
    
    # Save point cloud
    if args.output is None:
        # Get the directory of the depth file and create pointcloud subfolder
        depth_dir = os.path.dirname(os.path.abspath(args.depth))
        pointcloud_dir = os.path.join(depth_dir, 'pointcloud')
        os.makedirs(pointcloud_dir, exist_ok=True)
        
        # Get base filename without extension
        base_name = os.path.splitext(os.path.basename(args.depth))[0]
        
        if args.save_format == 'ply':
            args.output = os.path.join(pointcloud_dir, base_name + '_pointcloud.ply')
        else:
            args.output = os.path.join(pointcloud_dir, base_name + '_pointcloud.npy')
    else:
        # If user provided output path, ensure the directory exists
        output_dir = os.path.dirname(os.path.abspath(args.output))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
    
    if args.save_format == 'ply':
        # Save as PLY file
        try:
            import open3d as o3d
            pc = o3d.geometry.PointCloud()
            pc.points = o3d.utility.Vector3dVector(points.astype(np.float64))
            if colors is not None:
                c = colors.astype(np.float32)
                if c.max() > 1.5:
                    c = c / 255.0
                pc.colors = o3d.utility.Vector3dVector(c.astype(np.float64))
            o3d.io.write_point_cloud(args.output, pc)
            print(f"Saved point cloud to PLY: {args.output}")
        except ImportError:
            # Fallback: save as ASCII PLY
            print("Open3D not available, saving as ASCII PLY...")
            with open(args.output, 'w') as f:
                f.write("ply\n")
                f.write("format ascii 1.0\n")
                f.write(f"element vertex {len(points)}\n")
                f.write("property float x\n")
                f.write("property float y\n")
                f.write("property float z\n")
                if colors is not None:
                    f.write("property uchar red\n")
                    f.write("property uchar green\n")
                    f.write("property uchar blue\n")
                f.write("end_header\n")
                if colors is not None:
                    cc = colors.astype(np.float32)
                    if cc.max() <= 1.5:
                        cc = cc * 255.0
                    cc = np.clip(cc, 0, 255).astype(np.uint8)
                    for (point, col) in zip(points, cc):
                        f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {int(col[0])} {int(col[1])} {int(col[2])}\n")
                else:
                    for point in points:
                        f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")
            print(f"Saved point cloud to ASCII PLY: {args.output}")
    else:
        # Save as numpy array
        if colors is not None:
            np.save(args.output, {"points": points, "colors": colors})
        else:
            np.save(args.output, points)
        print(f"Saved point cloud to numpy: {args.output}")
    
    print(f"Point cloud statistics:")
    print(f"  Number of points: {len(points)}")
    print(f"  X range: [{points[:, 0].min():.3f}, {points[:, 0].max():.3f}]")
    print(f"  Y range: [{points[:, 1].min():.3f}, {points[:, 1].max():.3f}]")
    print(f"  Z range: [{points[:, 2].min():.3f}, {points[:, 2].max():.3f}]")

    # Optional interactive Plotly scatter (saved as HTML)
    if args.plotly and points.shape[0] > 0:
        import plotly.graph_objs as go
        n = points.shape[0]
        if n > args.plot_max:
            idx = np.random.choice(n, size=args.plot_max, replace=False)
            pts_plot = points[idx]
            cols_plot = colors[idx] if colors is not None else None
        else:
            pts_plot = points
            cols_plot = colors
        if cols_plot is not None:
            c = cols_plot.astype(np.float32)
            if c.max() <= 1.5:
                c = c * 255.0
            c = np.clip(c, 0, 255).astype(np.uint8)
            color_strings = [f"rgb({r},{g},{b})" for r, g, b in c]
        else:
            color_strings = "blue"
        fig = go.Figure(data=[go.Scatter3d(
            x=pts_plot[:, 0],
            y=pts_plot[:, 1],
            z=pts_plot[:, 2],
            mode='markers',
            marker=dict(size=2, color=color_strings)
        )])
        fig.update_layout(scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)',
            aspectmode='data'
        ), width=1000, height=800)
        html_path = args.output + ".html"
        fig.write_html(html_path)
        print(f"Saved interactive 3D HTML: {html_path}")
    
    # Optional 3D scatter plot
    if args.plot3d and points.shape[0] > 0:
        import matplotlib.pyplot as plt
        n = points.shape[0]
        if n > args.plot_max:
            idx = np.random.choice(n, size=args.plot_max, replace=False)
            pts_plot = points[idx]
            cols_plot = colors[idx] if colors is not None else None
        else:
            pts_plot = points
            cols_plot = colors
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        if cols_plot is not None:
            c = cols_plot.astype(np.float32)
            if c.max() > 1.5:
                c = c / 255.0
            ax.scatter(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2], c=c, s=0.5)
        else:
            ax.scatter(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2], c='b', s=0.5)
        ax.view_init(elev=30, azim=-60)
        plt.tight_layout()
        plt.show()

    # ========================================================================
    # PATH PLANNING MODE (Direct path between start and goal)
    # ========================================================================
    if args.path_plan:
        print("\n" + "="*60)
        print("PATH PLANNING MODE")
        print("="*60)
        
        if args.start is not None and args.goal is not None:
            # Use provided coordinates
            planned_path = create_direct_path(
                np.array(args.start), 
                np.array(args.goal),
                num_waypoints=args.num_waypoints
            )
            
            # Visualize with Open3D
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
            if colors is not None:
                c = colors.astype(np.float32)
                if c.max() > 1.5:
                    c = c / 255.0
                pcd.colors = o3d.utility.Vector3dVector(c.astype(np.float64))
            
            visualize_path_open3d_freespace(pcd, planned_path, 
                                            np.array(args.start), 
                                            np.array(args.goal))
        else:
            # Interactive mode - pick points on point cloud
            planned_path, _, _ = interactive_direct_path(points, colors=colors)
        
        # Save path if requested
        if args.save_path and planned_path is not None:
            path_length = np.sum(np.linalg.norm(np.diff(planned_path, axis=0), axis=1))
            np.save(args.save_path, {
                'path': planned_path,
                'num_waypoints': len(planned_path),
                'path_length': path_length
            })
            print(f"Saved path to: {args.save_path}")
        
        # Save Plotly visualization with path
        if planned_path is not None:
            path_html = args.output.replace('.ply', '_path.html').replace('.npy', '_path.html')
            visualize_path_plotly(points, colors, None, planned_path, path_html)

    # ========================================================================
    # CAD MODEL MATCHING MODE
    # ========================================================================
    if args.cad_model:
        print("\n" + "="*60)
        print("CAD MODEL MATCHING")
        print("="*60)
        
        # Load CAD model
        cad_points, cad_mesh = load_mesh_as_pointcloud(
            args.cad_model, 
            num_samples=args.cad_samples
        )
        
        # Auto-detect scale
        if args.cad_scale is None:
            cad_extent = cad_points.max(axis=0) - cad_points.min(axis=0)
            target_extent = points.max(axis=0) - points.min(axis=0)
            scale_ratio = target_extent.max() / cad_extent.max()
            
            if scale_ratio < 0.01:
                scale_used = 0.001
                print(f"Auto-detected: CAD likely in mm, scaling by {scale_used}")
            elif scale_ratio > 100:
                scale_used = 1000
                print(f"Auto-detected: scaling by {scale_used}")
            else:
                scale_used = 1.0
        else:
            scale_used = args.cad_scale
        
        cad_points_scaled = cad_points * scale_used
        
        print(f"CAD extent after scaling: {cad_points_scaled.max(axis=0) - cad_points_scaled.min(axis=0)}")
        print(f"Target extent: {points.max(axis=0) - points.min(axis=0)}")
        
        if args.manual_align:
            # Interactive manual alignment
            print("\n--- INTERACTIVE MANUAL ALIGNMENT ---")
            transformation, aligned_cad = interactive_cad_alignment(
                points, cad_points_scaled, target_colors=colors
            )
            fitness = None  # Manual alignment doesn't have fitness score
        else:
            # Automatic ICP matching
            transformation, aligned_cad, fitness, _ = match_cad_to_pointcloud(
                cad_points, 
                points,
                voxel_size=args.voxel_size,
                use_global_registration=not args.skip_global,
                scale_cad=args.cad_scale
            )
            
            print(f"\nMatching complete!")
            print(f"  Fitness score: {fitness:.4f} (1.0 = perfect)")
        
        print(f"  Scale used: {scale_used}")
        
        # Save transformation if requested
        if args.save_transform:
            save_data = {
                'transformation': transformation,
                'scale': scale_used,
                'cad_model': args.cad_model
            }
            if fitness is not None:
                save_data['fitness'] = fitness
            np.save(args.save_transform, save_data)
            print(f"  Saved transformation to: {args.save_transform}")
        
        # Visualize result (only show aligned CAD, not original)
        if not args.manual_align:
            visualize_cad_matching(
                points, 
                cad_points_scaled, 
                aligned_cad,
                target_colors=colors,
                show_original=False
            )


if __name__ == '__main__':
    main()

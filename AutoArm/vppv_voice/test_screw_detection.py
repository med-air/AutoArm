"""Detect the wrist screw by registering its CAD mechanism to stereo depth.

Stereo mode rectifies one camera pair, creates metric depth and an RGB point
cloud, pairs full-mechanism image poses, and refines them against a surface
cloud generated from the STEP parts. The screw is then projected from its fixed
CAD mechanism coordinate; it is not independently searched as a circle.

Run the live stereo view:

    python test_screw_detection.py

Test a saved stereo pair:

    python test_screw_detection.py --image left.png --right-image right.png \
        --output detected.png
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Allow running this file directly from outside the repository directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config.camera_sources import LEFT_CAMERA_SOURCE, RIGHT_CAMERA_SOURCE
from visual_parser.camera_utils import VideoCapture


NormalizedRoi = Tuple[float, float, float, float]

_DEFAULT_CALIBRATION = os.path.join(
    _HERE,
    "Visual_Parsing",
    "endoscope_calibration",
    "camera_intrinsics",
    "3201324085000150001",
    "1-0",
    "endoscope_calibration.yaml",
)

_DEFAULT_TEMPLATE_MANIFEST = os.path.join(
    _HERE,
    "templates",
    "medium_large_clip_applier_screw_template.json",
)


@dataclass(frozen=True)
class ScrewDetection:
    """One screw detection in full-frame pixel coordinates."""

    center: Tuple[int, int]
    radius: int
    confidence: float
    depth_m: Optional[float] = None
    template_edges: Optional[np.ndarray] = None
    template_origin: Optional[Tuple[int, int]] = None
    cad_fitness: Optional[float] = None


@dataclass(frozen=True)
class _TemplateVariant:
    edges: np.ndarray
    anchor: Tuple[float, float]
    radius: float
    scale: float
    angle_deg: float


@dataclass(frozen=True)
class _TemplateMatch:
    center: Tuple[int, int]
    radius: int
    score: float
    scale: float
    angle_deg: float
    context_edges: np.ndarray
    context_origin: Tuple[int, int]


@dataclass(frozen=True)
class _CadRegistration:
    left_center: Tuple[int, int]
    right_center: Tuple[int, int]
    radius: int
    depth_m: float
    fitness: float
    rmse_m: float
    left_overlay: np.ndarray
    right_overlay: np.ndarray
    scene_points: np.ndarray
    scene_colors: np.ndarray
    cad_inlier_points: np.ndarray


class StereoDepthEstimator:
    """Rectify a stereo pair and compute depth with SGBM or project IGEV."""

    def __init__(
        self,
        calibration_path: str = _DEFAULT_CALIBRATION,
        backend: str = "sgbm",
        min_depth_m: float = 0.02,
        max_depth_m: float = 0.30,
    ) -> None:
        if backend not in ("sgbm", "igev"):
            raise ValueError("depth backend must be 'sgbm' or 'igev'")
        if not os.path.isfile(calibration_path):
            raise FileNotFoundError(
                "Stereo calibration not found: {}".format(calibration_path)
            )
        self.calibration_path = calibration_path
        self.backend = backend
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self._maps = None
        self._map_size = None
        self._igev_service = None
        self.rectified_left_projection: Optional[np.ndarray] = None
        self.rectified_right_projection: Optional[np.ndarray] = None

        storage = cv2.FileStorage(calibration_path, cv2.FILE_STORAGE_READ)
        if not storage.isOpened():
            raise RuntimeError(
                "Could not open stereo calibration: {}".format(calibration_path)
            )
        try:
            self.rotation = storage.getNode("R").mat().astype(np.float64)
            self.translation = storage.getNode("T").mat().astype(np.float64).reshape(3, 1)
            self.left_matrix = storage.getNode("M1").mat().astype(np.float64)
            self.right_matrix = storage.getNode("M2").mat().astype(np.float64)
            self.left_distortion = storage.getNode("D1").mat().astype(np.float64)
            self.right_distortion = storage.getNode("D2").mat().astype(np.float64)
            baseline_node = storage.getNode("baseline")
            focal_node = storage.getNode("fx")
            self.baseline_m = float(baseline_node.real())
            self.focal_length_px = float(focal_node.real())
        finally:
            storage.release()
        if self.baseline_m <= 0.0:
            # T is stored in millimetres in the calibration files.
            self.baseline_m = float(np.linalg.norm(self.translation)) / 1000.0
        if self.focal_length_px <= 0.0:
            self.focal_length_px = float(self.left_matrix[0, 0])

        block_size = 5
        self._sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=16 * 12,
            blockSize=block_size,
            P1=8 * block_size * block_size,
            P2=32 * block_size * block_size,
            disp12MaxDiff=2,
            preFilterCap=31,
            uniquenessRatio=8,
            speckleWindowSize=80,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def _ensure_maps(self, frame_size: Tuple[int, int]) -> None:
        if self._map_size == frame_size:
            return
        rotation_left, rotation_right, projection_left, projection_right, _, _, _ = (
            cv2.stereoRectify(
                self.left_matrix,
                self.left_distortion,
                self.right_matrix,
                self.right_distortion,
                frame_size,
                self.rotation,
                self.translation,
                flags=cv2.CALIB_ZERO_DISPARITY,
                alpha=0,
            )
        )
        left_maps = cv2.initUndistortRectifyMap(
            self.left_matrix,
            self.left_distortion,
            rotation_left,
            projection_left,
            frame_size,
            cv2.CV_32FC1,
        )
        right_maps = cv2.initUndistortRectifyMap(
            self.right_matrix,
            self.right_distortion,
            rotation_right,
            projection_right,
            frame_size,
            cv2.CV_32FC1,
        )
        self._maps = (left_maps, right_maps)
        self._map_size = frame_size
        self.rectified_left_projection = projection_left.astype(np.float64)
        self.rectified_right_projection = projection_right.astype(np.float64)
        # stereoRectify inherits millimetres from T; all runtime clouds use metres.
        self.rectified_left_projection[:, 3] /= 1000.0
        self.rectified_right_projection[:, 3] /= 1000.0
        self.focal_length_px = float(projection_left[0, 0])

    def rectify(self, left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if left.shape[:2] != right.shape[:2]:
            raise ValueError("left and right frames must have the same dimensions")
        frame_size = (left.shape[1], left.shape[0])
        self._ensure_maps(frame_size)
        left_maps, right_maps = self._maps
        left_rectified = cv2.remap(left, left_maps[0], left_maps[1], cv2.INTER_LINEAR)
        right_rectified = cv2.remap(right, right_maps[0], right_maps[1], cv2.INTER_LINEAR)
        return left_rectified, right_rectified

    def _compute_sgbm(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        disparity = self._sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0
        depth = np.full(disparity.shape, np.nan, dtype=np.float32)
        valid = disparity > 1.0
        depth[valid] = self.baseline_m * self.focal_length_px / disparity[valid]
        depth[(depth < self.min_depth_m) | (depth > self.max_depth_m)] = np.nan
        return depth

    def _compute_igev(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if self._igev_service is None:
            igev_root = os.path.join(_HERE, "Visual_Parsing", "IGEV")
            for path in (igev_root, os.path.join(igev_root, "core")):
                if path not in sys.path:
                    sys.path.insert(0, path)
            import torch
            from visual_parser.depth_service import DepthService

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "IGEV depth requires a CUDA device; use --depth-backend sgbm"
                )

            owner = type("DepthOwner", (), {})()
            owner.device = "cuda:0"
            owner.depth_model = None
            owner.calibration_data = {
                "baseline": self.baseline_m,
                "focal_length_left": self.focal_length_px,
            }
            self._igev_service = DepthService(owner)
            self._igev_service.load_depth_model()

        left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)
        depth = self._igev_service.get_depth(left_rgb, right_rgb).astype(np.float32)
        if depth.shape != left.shape[:2]:
            depth = cv2.resize(depth, (left.shape[1], left.shape[0]), cv2.INTER_NEAREST)
        depth[(depth < self.min_depth_m) | (depth > self.max_depth_m)] = np.nan
        return depth

    def prepare_pair(
        self, left: np.ndarray, right: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        left_rectified, right_rectified = self.rectify(left, right)
        depth = self.compute_depth(left_rectified, right_rectified)
        return left_rectified, right_rectified, depth

    def compute_depth(
        self, left_rectified: np.ndarray, right_rectified: np.ndarray
    ) -> np.ndarray:
        """Compute metric depth from an already rectified stereo pair."""
        if left_rectified.shape[:2] != right_rectified.shape[:2]:
            raise ValueError("left and right frames must have the same dimensions")
        if self.backend == "igev":
            return self._compute_igev(left_rectified, right_rectified)
        return self._compute_sgbm(left_rectified, right_rectified)


class CadMechanismScrewDetector:
    """Register the CAD mechanism and project its fixed screw coordinate."""

    def __init__(
        self,
        template_manifest: str = _DEFAULT_TEMPLATE_MANIFEST,
        min_confidence: float = 0.70,
        roi: NormalizedRoi = (0.25, 0.04, 0.99, 0.94),
        smoothing: float = 0.45,
        scale_min: float = 0.70,
        scale_max: float = 1.45,
        scale_step: float = 0.05,
        rotation_range: float = 24.0,
        rotation_step: float = 4.0,
    ) -> None:
        if not os.path.isfile(template_manifest):
            raise FileNotFoundError(
                "Screw template manifest not found: {}".format(template_manifest)
            )
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1)")
        if not (0.0 < scale_min <= scale_max):
            raise ValueError("template scales must be positive and ordered")
        if scale_step <= 0.0 or rotation_step <= 0.0:
            raise ValueError("template scale/rotation steps must be positive")

        with open(template_manifest, "r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported screw template manifest schema")

        self.template_manifest = os.path.abspath(template_manifest)
        self.min_confidence = float(min_confidence)
        self.roi = roi
        self.smoothing = float(smoothing)
        self.nominal_depth_m = float(manifest["nominal_depth_m"])
        self.screw_diameter_mm = float(manifest["screw_diameter_mm"])
        matching = manifest.get("matching", {})
        self.canny_low = int(matching.get("canny_low", 45))
        self.canny_high = int(matching.get("canny_high", 110))
        self.chamfer_sigma_px = float(matching.get("chamfer_sigma_px", 2.0))
        self.target_weight = float(matching.get("target_weight", 0.72))
        self.context_weight = float(matching.get("context_weight", 0.28))
        if not math.isclose(self.target_weight + self.context_weight, 1.0):
            raise ValueError("target_weight and context_weight must sum to 1")
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._templates: Dict[str, Tuple[np.ndarray, Tuple[float, float], float]] = {}
        self._context_templates: Dict[
            str, Tuple[np.ndarray, Tuple[float, float], float]
        ] = {}
        self._banks: Dict[str, List[_TemplateVariant]] = {}
        self._context_banks: Dict[str, List[_TemplateVariant]] = {}
        self._previous: Dict[str, ScrewDetection] = {}
        self.last_scene_points: Optional[np.ndarray] = None
        self.last_scene_colors: Optional[np.ndarray] = None
        self.last_registration: Optional[_CadRegistration] = None

        template_dir = os.path.dirname(self.template_manifest)
        cad_image = manifest.get("cad_template", {}).get("image")
        if not cad_image or not os.path.isfile(os.path.join(template_dir, cad_image)):
            raise FileNotFoundError("CAD jaw template referenced by manifest is missing")

        cloud_config = manifest["cad_point_cloud"]
        cloud_path = os.path.join(template_dir, cloud_config["file"])
        if not os.path.isfile(cloud_path):
            raise FileNotFoundError("CAD mechanism point cloud is missing: {}".format(cloud_path))
        cloud = np.load(cloud_path)
        cloud_view = str(cloud_config.get("view", "neg_x"))
        part_names = [str(value) for value in cloud["part_names"].tolist()]
        registration_ids = [
            part_names.index(name) for name in cloud_config["registration_parts"]
        ]
        overlay_ids = [
            part_names.index(name) for name in cloud_config["overlay_parts"]
        ]
        cloud_points = cloud[cloud_view + "_points_mm"].astype(np.float64)
        cloud_part_ids = cloud[cloud_view + "_part_ids"]
        registration_mask = np.isin(cloud_part_ids, registration_ids)
        overlay_mask = np.isin(cloud_part_ids, overlay_ids)
        self._cad_points_m = cloud_points[registration_mask] / 1000.0
        self._cad_overlay_points_m = cloud_points[overlay_mask] / 1000.0
        self._cad_overlay_parts_m = tuple(
            cloud_points[cloud_part_ids == part_id] / 1000.0
            for part_id in overlay_ids
        )
        self._cad_screw_m = (
            np.asarray(cloud_config["screw_point_mm"], dtype=np.float64) / 1000.0
        )
        registration_config = cloud_config.get("registration", {})
        self._cad_projection_padding_px = int(
            registration_config.get("projection_padding_px", 35)
        )
        self._cad_icp_iterations = int(
            registration_config.get("icp_iterations", 10)
        )
        self._cad_correspondence_start_m = float(
            registration_config.get("correspondence_start_mm", 7.0)
        ) / 1000.0
        self._cad_correspondence_end_m = float(
            registration_config.get("correspondence_end_mm", 3.5)
        ) / 1000.0
        self._cad_rotation_limits_rad = np.radians(
            np.asarray(
                registration_config.get(
                    "rotation_limits_deg", [20.0, 20.0, 6.0]
                ),
                dtype=np.float64,
            )
        )
        self._cad_depth_refine_m = float(
            registration_config.get("depth_refine_mm", 5.0)
        ) / 1000.0
        if self._cad_rotation_limits_rad.shape != (3,):
            raise ValueError("rotation_limits_deg must contain three values")
        if (
            self._cad_projection_padding_px < 1
            or self._cad_icp_iterations < 1
            or self._cad_correspondence_start_m < self._cad_correspondence_end_m
            or self._cad_correspondence_end_m <= 0.0
            or self._cad_depth_refine_m <= 0.0
        ):
            raise ValueError("Invalid CAD registration configuration")
        # Camera x/y/z are right/down/forward. This is the visible -X CAD side.
        self._cad_base_rotation = np.array(
            [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
            dtype=np.float64,
        )

        for side in ("left", "right"):
            config = manifest["camera_templates"][side]
            image_path = os.path.join(template_dir, config["image"])
            edges = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if edges is None:
                raise RuntimeError("Could not read screw template: {}".format(image_path))
            edges = np.where(edges > 0, 255, 0).astype(np.uint8)
            if np.count_nonzero(edges) < 50:
                raise ValueError("Screw template has too few edge pixels: {}".format(image_path))
            anchor = tuple(float(value) for value in config["screw_anchor_px"])
            if not (0.0 <= anchor[0] < edges.shape[1] and 0.0 <= anchor[1] < edges.shape[0]):
                raise ValueError("Screw anchor is outside template: {}".format(image_path))
            radius = float(config["screw_radius_px"])
            self._templates[side] = (edges, anchor, radius)

            context_path = os.path.join(template_dir, config["context_image"])
            context_edges = cv2.imread(context_path, cv2.IMREAD_GRAYSCALE)
            if context_edges is None:
                raise RuntimeError(
                    "Could not read context template: {}".format(context_path)
                )
            context_edges = np.where(context_edges > 0, 255, 0).astype(np.uint8)
            context_anchor = tuple(
                float(value) for value in config["context_anchor_px"]
            )
            if not (
                0.0 <= context_anchor[0] < context_edges.shape[1]
                and 0.0 <= context_anchor[1] < context_edges.shape[0]
            ):
                raise ValueError(
                    "Screw anchor is outside context template: {}".format(context_path)
                )
            self._context_templates[side] = (
                context_edges,
                context_anchor,
                radius,
            )

        scales = self._inclusive_values(scale_min, scale_max, scale_step)
        angles = self._inclusive_values(-rotation_range, rotation_range, rotation_step)
        for side in ("left", "right"):
            edges, anchor, radius = self._templates[side]
            self._banks[side] = [
                self._make_variant(edges, anchor, radius, scale, angle)
                for scale in scales
                for angle in angles
            ]
            context_edges, context_anchor, _ = self._context_templates[side]
            self._context_banks[side] = [
                self._make_variant(
                    context_edges, context_anchor, radius, scale, angle
                )
                for scale in scales
                for angle in angles
            ]

    @staticmethod
    def _inclusive_values(start: float, stop: float, step: float) -> List[float]:
        count = int(math.floor((stop - start) / step + 1.0e-6))
        values = [start + index * step for index in range(count + 1)]
        if values[-1] < stop - step * 0.25:
            values.append(stop)
        return values

    @staticmethod
    def _make_variant(
        edges: np.ndarray,
        anchor: Tuple[float, float],
        radius: float,
        scale: float,
        angle_deg: float,
    ) -> _TemplateVariant:
        scaled_width = max(8, int(round(edges.shape[1] * scale)))
        scaled_height = max(8, int(round(edges.shape[0] * scale)))
        scaled = cv2.resize(
            edges,
            (scaled_width, scaled_height),
            interpolation=cv2.INTER_NEAREST,
        )
        scale_x = scaled_width / float(edges.shape[1])
        scale_y = scaled_height / float(edges.shape[0])
        scaled_anchor = np.array(
            [anchor[0] * scale_x, anchor[1] * scale_y, 1.0], dtype=np.float64
        )

        center = (scaled_width / 2.0, scaled_height / 2.0)
        transform = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        cosine = abs(transform[0, 0])
        sine = abs(transform[0, 1])
        output_width = int(math.ceil(scaled_height * sine + scaled_width * cosine))
        output_height = int(math.ceil(scaled_height * cosine + scaled_width * sine))
        transform[0, 2] += output_width / 2.0 - center[0]
        transform[1, 2] += output_height / 2.0 - center[1]
        rotated = cv2.warpAffine(
            scaled,
            transform,
            (output_width, output_height),
            flags=cv2.INTER_NEAREST,
        )

        ys, xs = np.nonzero(rotated)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        cropped = (rotated[y0:y1, x0:x1] > 0).astype(np.float32)
        transformed_anchor = transform @ scaled_anchor
        transformed_anchor -= np.array([x0, y0], dtype=np.float64)
        return _TemplateVariant(
            edges=cropped,
            anchor=(float(transformed_anchor[0]), float(transformed_anchor[1])),
            radius=radius * (scale_x + scale_y) * 0.5,
            scale=scale,
            angle_deg=angle_deg,
        )

    def reset(self) -> None:
        self._previous.clear()

    def _pixel_roi(self, frame: np.ndarray) -> Tuple[int, int, int, int]:
        height, width = frame.shape[:2]
        x0n, y0n, x1n, y1n = self.roi
        x0 = int(round(np.clip(x0n, 0.0, 1.0) * width))
        y0 = int(round(np.clip(y0n, 0.0, 1.0) * height))
        x1 = int(round(np.clip(x1n, 0.0, 1.0) * width))
        y1 = int(round(np.clip(y1n, 0.0, 1.0) * height))
        if x1 - x0 < 16 or y1 - y0 < 16:
            raise ValueError("ROI is empty or too small")
        return x0, y0, x1, y1

    def _scene_proximity(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced = self._clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0.0)
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
        return np.exp(-distance / self.chamfer_sigma_px).astype(np.float32)

    @staticmethod
    def _score_context_at_center(
        proximity: np.ndarray,
        variant: _TemplateVariant,
        center: Tuple[int, int],
    ) -> float:
        x0 = int(round(center[0] - variant.anchor[0]))
        y0 = int(round(center[1] - variant.anchor[1]))
        height, width = variant.edges.shape
        if (
            x0 < 0
            or y0 < 0
            or x0 + width > proximity.shape[1]
            or y0 + height > proximity.shape[0]
        ):
            return 0.0
        patch = proximity[y0 : y0 + height, x0 : x0 + width]
        return float((patch * variant.edges).sum() / variant.edges.sum())

    def _match(self, frame: np.ndarray, side: str) -> Optional[_TemplateMatch]:
        if side not in self._banks:
            raise ValueError("template side must be 'left' or 'right'")
        proximity = self._scene_proximity(frame)
        frame_height, frame_width = proximity.shape
        roi_x0, roi_y0, roi_x1, roi_y1 = self._pixel_roi(frame)
        best: Optional[_TemplateMatch] = None

        for variant, context_variant in zip(
            self._banks[side], self._context_banks[side]
        ):
            template_height, template_width = variant.edges.shape
            if template_height >= frame_height or template_width >= frame_width:
                continue
            scores = cv2.matchTemplate(
                proximity, variant.edges, cv2.TM_CCORR
            ) / max(1.0, float(variant.edges.sum()))

            search_x0 = max(0, int(math.ceil(roi_x0 - variant.anchor[0])))
            search_y0 = max(0, int(math.ceil(roi_y0 - variant.anchor[1])))
            search_x1 = min(
                scores.shape[1], int(math.floor(roi_x1 - 1 - variant.anchor[0])) + 1
            )
            search_y1 = min(
                scores.shape[0], int(math.floor(roi_y1 - 1 - variant.anchor[1])) + 1
            )
            if search_x1 <= search_x0 or search_y1 <= search_y0:
                continue

            valid_scores = scores[search_y0:search_y1, search_x0:search_x1]
            _, target_score, _, location = cv2.minMaxLoc(valid_scores)
            location = (location[0] + search_x0, location[1] + search_y0)
            center = (
                int(round(location[0] + variant.anchor[0])),
                int(round(location[1] + variant.anchor[1])),
            )
            context_score = self._score_context_at_center(
                proximity, context_variant, center
            )
            score = (
                self.target_weight * float(target_score)
                + self.context_weight * context_score
            )
            match = _TemplateMatch(
                center=center,
                radius=max(3, int(round(variant.radius))),
                score=float(score),
                scale=variant.scale,
                angle_deg=variant.angle_deg,
                context_edges=context_variant.edges,
                context_origin=(
                    int(round(center[0] - context_variant.anchor[0])),
                    int(round(center[1] - context_variant.anchor[1])),
                ),
            )
            if best is None or match.score > best.score:
                best = match

        if best is None or best.score < self.min_confidence:
            return None
        return best

    def _context_candidates(
        self, frame: np.ndarray, side: str, limit: int = 24
    ) -> List[_TemplateMatch]:
        """Find full-mechanism poses without using the tight screw template."""

        proximity = self._scene_proximity(frame)
        frame_height, frame_width = proximity.shape
        roi_x0, roi_y0, roi_x1, roi_y1 = self._pixel_roi(frame)
        raw: List[_TemplateMatch] = []
        for variant in self._context_banks[side]:
            template_height, template_width = variant.edges.shape
            if template_height >= frame_height or template_width >= frame_width:
                continue
            scores = cv2.matchTemplate(
                proximity, variant.edges, cv2.TM_CCORR
            ) / max(1.0, float(variant.edges.sum()))
            search_x0 = max(0, int(math.ceil(roi_x0 - variant.anchor[0])))
            search_y0 = max(0, int(math.ceil(roi_y0 - variant.anchor[1])))
            search_x1 = min(
                scores.shape[1], int(math.floor(roi_x1 - 1 - variant.anchor[0])) + 1
            )
            search_y1 = min(
                scores.shape[0], int(math.floor(roi_y1 - 1 - variant.anchor[1])) + 1
            )
            if search_x1 <= search_x0 or search_y1 <= search_y0:
                continue
            _, score, _, location = cv2.minMaxLoc(
                scores[search_y0:search_y1, search_x0:search_x1]
            )
            if score < 0.42:
                continue
            location = (location[0] + search_x0, location[1] + search_y0)
            center = (
                int(round(location[0] + variant.anchor[0])),
                int(round(location[1] + variant.anchor[1])),
            )
            raw.append(
                _TemplateMatch(
                    center=center,
                    radius=max(3, int(round(variant.radius))),
                    score=float(score),
                    scale=variant.scale,
                    angle_deg=variant.angle_deg,
                    context_edges=variant.edges,
                    context_origin=location,
                )
            )

        selected: List[_TemplateMatch] = []
        for candidate in sorted(raw, key=lambda value: value.score, reverse=True):
            if any(
                math.hypot(
                    candidate.center[0] - existing.center[0],
                    candidate.center[1] - existing.center[1],
                )
                < max(24.0, candidate.radius * 1.5)
                for existing in selected
            ):
                continue
            selected.append(candidate)
            if len(selected) >= limit:
                break
        return selected

    def _select_stereo_context_pair(
        self,
        left: np.ndarray,
        right: np.ndarray,
        depth: np.ndarray,
        baseline_m: float,
        focal_length_px: float,
    ) -> Optional[Tuple[_TemplateMatch, _TemplateMatch, float]]:
        left_candidates = self._context_candidates(left, "left")
        right_candidates = self._context_candidates(right, "right")
        best = None
        for left_match in left_candidates:
            for right_match in right_candidates:
                if min(left_match.score, right_match.score) < max(
                    0.45, self.min_confidence - 0.12
                ):
                    continue
                vertical_error = abs(left_match.center[1] - right_match.center[1])
                if vertical_error > max(7.0, left_match.radius * 0.55):
                    continue
                scale_error = abs(math.log(left_match.scale / right_match.scale))
                if scale_error > 0.20:
                    continue
                disparity = float(left_match.center[0] - right_match.center[0])
                if not 5.0 <= disparity <= 180.0:
                    continue
                disparity_depth = baseline_m * focal_length_px / disparity
                if not 0.02 <= disparity_depth <= 0.15:
                    continue
                scale_depth = self.nominal_depth_m / (
                    0.5 * (left_match.scale + right_match.scale)
                )
                if abs(disparity_depth - scale_depth) > max(
                    0.018, scale_depth * 0.38
                ):
                    continue
                map_depth = self._depth_near(
                    depth, left_match.center, left_match.radius
                )
                if map_depth is not None and abs(map_depth - disparity_depth) > max(
                    0.015, disparity_depth * 0.38
                ):
                    continue
                depths = [disparity_depth, scale_depth]
                if map_depth is not None:
                    depths.append(map_depth)
                initial_depth = float(np.median(depths))
                quality = (
                    0.5 * (left_match.score + right_match.score)
                    - 0.006 * vertical_error
                    - 0.20 * scale_error
                    - 2.0 * abs(disparity_depth - scale_depth)
                )
                item = (quality, left_match, right_match, initial_depth)
                if best is None or item[0] > best[0]:
                    best = item
        if best is None:
            return None
        return best[1], best[2], best[3]

    @staticmethod
    def _project_points(
        points: np.ndarray, projection: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        homogeneous = np.column_stack((points, np.ones(len(points))))
        projected = (projection @ homogeneous.T).T
        valid = projected[:, 2] > 1.0e-8
        pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
        pixels[valid] = projected[valid, :2] / projected[valid, 2:3]
        return pixels, valid

    @classmethod
    def _cad_overlay_mask(
        cls,
        points: np.ndarray,
        projection: np.ndarray,
        shape: Tuple[int, int],
        measured_depth: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        overlay = np.zeros(shape, dtype=np.uint8)
        pixels, valid = cls._project_points(points, projection)
        valid_indices = np.flatnonzero(valid)
        rounded = np.rint(pixels[valid]).astype(np.int32)
        inside = (
            (rounded[:, 0] >= 0)
            & (rounded[:, 0] < shape[1])
            & (rounded[:, 1] >= 0)
            & (rounded[:, 1] < shape[0])
        )
        rounded = rounded[inside]
        valid_indices = valid_indices[inside]
        if len(valid_indices) == 0:
            return overlay

        if measured_depth is not None:
            observed = measured_depth[rounded[:, 1], rounded[:, 0]]
            # Keep pixels with missing stereo depth, but suppress CAD surfaces
            # that are clearly behind an observed foreground surface.
            visible = ~np.isfinite(observed) | (
                points[valid_indices, 2] <= observed + 0.0030
            )
            rounded = rounded[visible]
            valid_indices = valid_indices[visible]
        if len(valid_indices) == 0:
            return overlay

        # Keep only the closest CAD sample at each projected RGB pixel.
        linear = rounded[:, 1] * shape[1] + rounded[:, 0]
        depth_order = np.argsort(points[valid_indices, 2])
        linear = linear[depth_order]
        rounded = rounded[depth_order]
        _, first = np.unique(linear, return_index=True)
        rounded = rounded[first]

        # Connect the projected surface samples, then draw every meaningful
        # boundary. Unlike one convex hull, this preserves the opening between
        # the two jaw fingers and other concave mechanism features.
        surface = np.zeros(shape, dtype=np.uint8)
        surface[rounded[:, 1], rounded[:, 0]] = 255
        connected = cv2.dilate(
            surface,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        connected = cv2.morphologyEx(
            connected,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        contours, _ = cv2.findContours(
            connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = [
            contour for contour in contours if cv2.contourArea(contour) >= 20.0
        ]
        if contours:
            cv2.drawContours(overlay, contours, -1, 255, 2, cv2.LINE_AA)
        return overlay

    @staticmethod
    def _fit_rigid(source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        source_center = source.mean(axis=0)
        target_center = target.mean(axis=0)
        u, _, vt = np.linalg.svd(
            (source - source_center).T @ (target - target_center)
        )
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0.0:
            vt[-1] *= -1.0
            rotation = vt.T @ u.T
        translation = target_center - rotation @ source_center
        return rotation, translation

    @staticmethod
    def _cloud_from_depth(
        depth: np.ndarray,
        color: np.ndarray,
        projection: np.ndarray,
        mask: Optional[np.ndarray] = None,
        stride: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        fx, fy = float(projection[0, 0]), float(projection[1, 1])
        cx, cy = float(projection[0, 2]), float(projection[1, 2])
        valid = np.isfinite(depth) & (depth > 0.0)
        if mask is not None:
            valid &= mask
        if stride > 1:
            sampling = np.zeros(depth.shape, dtype=bool)
            sampling[::stride, ::stride] = True
            valid &= sampling
        y, x = np.nonzero(valid)
        z = depth[y, x].astype(np.float64)
        points = np.column_stack(
            ((x - cx) * z / fx, (y - cy) * z / fy, z)
        )
        colors = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)[y, x]
        return points, colors

    @staticmethod
    def _voxel_reduce(points: np.ndarray, voxel_m: float) -> np.ndarray:
        if len(points) == 0:
            return points
        keys = np.floor(points / voxel_m).astype(np.int32)
        _, indices = np.unique(keys, axis=0, return_index=True)
        return points[np.sort(indices)]

    def _register_cad_mechanism(
        self,
        left: np.ndarray,
        depth: np.ndarray,
        left_match: _TemplateMatch,
        right_match: _TemplateMatch,
        initial_depth_m: float,
        projection_left: np.ndarray,
        projection_right: np.ndarray,
    ) -> Optional[_CadRegistration]:
        debug = os.environ.get("SCREW_DEBUG") == "1"
        angle = math.radians(left_match.angle_deg)
        image_rotation = np.array(
            [
                [math.cos(angle), math.sin(angle), 0.0],
                [-math.sin(angle), math.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        initial_rotation = image_rotation @ self._cad_base_rotation
        fx, fy = float(projection_left[0, 0]), float(projection_left[1, 1])
        cx, cy = float(projection_left[0, 2]), float(projection_left[1, 2])
        anchor_camera = np.array(
            [
                (left_match.center[0] - cx) * initial_depth_m / fx,
                (left_match.center[1] - cy) * initial_depth_m / fy,
                initial_depth_m,
            ],
            dtype=np.float64,
        )
        initial_translation = anchor_camera - initial_rotation @ self._cad_screw_m
        initial_model = (
            initial_rotation @ self._cad_points_m.T
        ).T + initial_translation
        initial_pixels, initial_valid = self._project_points(
            initial_model, projection_left
        )

        projection_mask = np.zeros(depth.shape, dtype=np.uint8)
        rounded = np.rint(initial_pixels[initial_valid]).astype(np.int32)
        inside = (
            (rounded[:, 0] >= 0)
            & (rounded[:, 0] < depth.shape[1])
            & (rounded[:, 1] >= 0)
            & (rounded[:, 1] < depth.shape[0])
        )
        rounded = rounded[inside]
        projection_mask[rounded[:, 1], rounded[:, 0]] = 255
        padding_size = self._cad_projection_padding_px * 2 + 1
        projection_mask = cv2.dilate(
            projection_mask,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (padding_size, padding_size)
            ),
        )
        hsv = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
        tool_color = (hsv[:, :, 1] < 120) & (hsv[:, :, 2] > 25)
        registration_mask = (
            (projection_mask > 0)
            & tool_color
            & np.isfinite(depth)
            & (np.abs(depth - initial_depth_m) < 0.020)
        )
        scene_points, _ = self._cloud_from_depth(
            depth, left, projection_left, registration_mask
        )
        scene_points = self._voxel_reduce(scene_points, 0.0004)
        if len(scene_points) < 250:
            if debug:
                print("[CAD] rejected: only {} scene points".format(len(scene_points)))
            return None

        tree = cKDTree(scene_points)
        rotation = initial_rotation.copy()
        translation = initial_translation.copy()
        for iteration in range(self._cad_icp_iterations):
            transformed = (rotation @ self._cad_points_m.T).T + translation
            distances, indices = tree.query(transformed, workers=-1)
            progress = iteration / max(1, self._cad_icp_iterations - 1)
            correspondence_limit = (
                self._cad_correspondence_start_m * (1.0 - progress)
                + self._cad_correspondence_end_m * progress
            )
            keep = distances < correspondence_limit
            if np.count_nonzero(keep) < 250:
                if debug:
                    print("[CAD] rejected: only {} ICP correspondences".format(np.count_nonzero(keep)))
                return None
            kept_distances = distances[keep]
            robust_limit = float(np.percentile(kept_distances, 85.0))
            keep &= distances <= robust_limit
            delta_rotation, delta_translation = self._fit_rigid(
                transformed[keep], scene_points[indices[keep]]
            )
            candidate_rotation = delta_rotation @ rotation
            candidate_translation = delta_rotation @ translation + delta_translation
            relative_vector = Rotation.from_matrix(
                candidate_rotation @ initial_rotation.T
            ).as_rotvec()
            relative_vector = np.clip(
                relative_vector,
                -self._cad_rotation_limits_rad,
                self._cad_rotation_limits_rad,
            )
            rotation = Rotation.from_rotvec(relative_vector).as_matrix() @ initial_rotation

            candidate_screw = (
                candidate_rotation @ self._cad_screw_m + candidate_translation
            )
            refined_depth = float(
                np.clip(
                    candidate_screw[2],
                    initial_depth_m - self._cad_depth_refine_m,
                    initial_depth_m + self._cad_depth_refine_m,
                )
            )
            fixed_anchor = np.array(
                [
                    (left_match.center[0] - cx) * refined_depth / fx,
                    (left_match.center[1] - cy) * refined_depth / fy,
                    refined_depth,
                ]
            )
            translation = fixed_anchor - rotation @ self._cad_screw_m

        transformed = (rotation @ self._cad_points_m.T).T + translation
        distances, _ = tree.query(transformed, workers=-1)
        inliers = distances < 0.0030
        if np.count_nonzero(inliers) < 250:
            if debug:
                print("[CAD] rejected: only {} final inliers".format(np.count_nonzero(inliers)))
            return None
        fitness = float(np.mean(inliers))
        rmse_m = float(np.sqrt(np.mean(distances[inliers] ** 2)))
        if fitness < 0.18 or rmse_m > 0.0028:
            if debug:
                print("[CAD] rejected: fitness={:.3f} rmse_mm={:.3f}".format(fitness, rmse_m * 1000.0))
            return None

        screw_camera = rotation @ self._cad_screw_m + translation
        left_pixel, left_valid = self._project_points(
            screw_camera.reshape(1, 3), projection_left
        )
        right_pixel, right_valid = self._project_points(
            screw_camera.reshape(1, 3), projection_right
        )
        if not left_valid[0] or not right_valid[0]:
            if debug:
                print("[CAD] rejected: screw projected behind a camera")
            return None
        left_center = tuple(np.rint(left_pixel[0]).astype(int))
        right_center = tuple(np.rint(right_pixel[0]).astype(int))
        if math.hypot(
            right_center[0] - right_match.center[0],
            right_center[1] - right_match.center[1],
        ) > 14.0:
            if debug:
                print(
                    "[CAD] rejected: right projection {} vs template {}".format(
                        right_center, right_match.center
                    )
                )
            return None

        visual_parts = tuple(
            (rotation @ part.T).T + translation
            for part in self._cad_overlay_parts_m
        )
        visual_model = np.vstack(visual_parts)
        visual_distances, _ = tree.query(visual_model, workers=-1)
        overlay_model = visual_model[visual_distances < 0.0030]
        left_overlay = np.zeros(depth.shape, dtype=np.uint8)
        right_overlay = np.zeros(depth.shape, dtype=np.uint8)
        for visual_part in visual_parts:
            left_overlay = cv2.bitwise_or(
                left_overlay,
                self._cad_overlay_mask(
                    visual_part, projection_left, depth.shape
                ),
            )
            right_overlay = cv2.bitwise_or(
                right_overlay,
                self._cad_overlay_mask(
                    visual_part, projection_right, depth.shape
                ),
            )

        full_scene_points, full_scene_colors = self._cloud_from_depth(
            depth,
            left,
            projection_left,
            mask=(np.isfinite(depth) & (depth < 0.15)),
            stride=2,
        )
        radius = max(
            4,
            int(
                round(
                    fx
                    * (self.screw_diameter_mm / 2000.0)
                    / float(screw_camera[2])
                )
            ),
        )
        return _CadRegistration(
            left_center=(int(left_center[0]), int(left_center[1])),
            right_center=(int(right_center[0]), int(right_center[1])),
            radius=radius,
            depth_m=float(screw_camera[2]),
            fitness=fitness,
            rmse_m=rmse_m,
            left_overlay=left_overlay,
            right_overlay=right_overlay,
            scene_points=full_scene_points,
            scene_colors=full_scene_colors,
            cad_inlier_points=overlay_model,
        )

    @staticmethod
    def _depth_near(
        depth: np.ndarray, center: Tuple[int, int], radius: int
    ) -> Optional[float]:
        x, y = center
        radius = max(3, radius)
        x0, x1 = max(0, x - radius), min(depth.shape[1], x + radius + 1)
        y0, y1 = max(0, y - radius), min(depth.shape[0], y + radius + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
        values = depth[y0:y1, x0:x1][disk]
        values = values[np.isfinite(values)]
        if values.size < 8:
            return None
        return float(np.median(values))

    def _stabilize(self, detection: ScrewDetection, side: str) -> ScrewDetection:
        previous = self._previous.get(side)
        if previous is None:
            self._previous[side] = detection
            return detection
        distance = math.hypot(
            detection.center[0] - previous.center[0],
            detection.center[1] - previous.center[1],
        )
        if distance > max(40.0, detection.radius * 4.0):
            self._previous[side] = detection
            return detection

        weight = self.smoothing
        center = (
            int(round(weight * previous.center[0] + (1.0 - weight) * detection.center[0])),
            int(round(weight * previous.center[1] + (1.0 - weight) * detection.center[1])),
        )
        radius = int(
            round(weight * previous.radius + (1.0 - weight) * detection.radius)
        )
        if detection.depth_m is not None and previous.depth_m is not None:
            depth_m = weight * previous.depth_m + (1.0 - weight) * detection.depth_m
        else:
            depth_m = detection.depth_m
        template_origin = detection.template_origin
        if template_origin is not None:
            template_origin = (
                template_origin[0] + center[0] - detection.center[0],
                template_origin[1] + center[1] - detection.center[1],
            )
        stabilized = ScrewDetection(
            center,
            radius,
            detection.confidence,
            depth_m,
            detection.template_edges,
            template_origin,
            detection.cad_fitness,
        )
        self._previous[side] = stabilized
        return stabilized

    def detect(self, frame: np.ndarray, side: str = "left") -> List[ScrewDetection]:
        match = self._match(frame, side)
        if match is None:
            self._previous.pop(side, None)
            return []
        detection = ScrewDetection(
            match.center,
            match.radius,
            match.score,
            template_edges=match.context_edges,
            template_origin=match.context_origin,
        )
        return [self._stabilize(detection, side)]

    def detect_stereo(
        self,
        left: np.ndarray,
        right: np.ndarray,
        depth: np.ndarray,
        baseline_m: float,
        focal_length_px: float,
        projection_left: Optional[np.ndarray] = None,
        projection_right: Optional[np.ndarray] = None,
    ) -> Tuple[List[ScrewDetection], List[ScrewDetection]]:
        if projection_left is None or projection_right is None:
            cx = left.shape[1] * 0.5
            cy = left.shape[0] * 0.5
            projection_left = np.array(
                [
                    [focal_length_px, 0.0, cx, 0.0],
                    [0.0, focal_length_px, cy, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                dtype=np.float64,
            )
            projection_right = projection_left.copy()
            projection_right[0, 3] = -focal_length_px * baseline_m

        pair = self._select_stereo_context_pair(
            left, right, depth, baseline_m, focal_length_px
        )
        if pair is None:
            self.reset()
            self.last_registration = None
            return [], []
        left_match, right_match, initial_depth = pair
        registration = self._register_cad_mechanism(
            left,
            depth,
            left_match,
            right_match,
            initial_depth,
            projection_left,
            projection_right,
        )
        if registration is None:
            self.reset()
            self.last_registration = None
            return [], []

        self.last_registration = registration
        self.last_scene_points = registration.scene_points
        self.last_scene_colors = registration.scene_colors
        confidence = min(left_match.score, right_match.score)
        left_detection = ScrewDetection(
            registration.left_center,
            registration.radius,
            confidence,
            registration.depth_m,
            registration.left_overlay,
            (0, 0),
            registration.fitness,
        )
        right_detection = ScrewDetection(
            registration.right_center,
            registration.radius,
            confidence,
            registration.depth_m,
            registration.right_overlay,
            (0, 0),
            registration.fitness,
        )
        return (
            [self._stabilize(left_detection, "left")],
            [self._stabilize(right_detection, "right")],
        )


def _overlay_template_edges(
    frame: np.ndarray, detection: ScrewDetection
) -> None:
    if detection.template_edges is None or detection.template_origin is None:
        return
    edges = (detection.template_edges > 0).astype(np.uint8)
    origin_x, origin_y = detection.template_origin
    template_height, template_width = edges.shape
    frame_x0 = max(0, origin_x)
    frame_y0 = max(0, origin_y)
    frame_x1 = min(frame.shape[1], origin_x + template_width)
    frame_y1 = min(frame.shape[0], origin_y + template_height)
    if frame_x0 >= frame_x1 or frame_y0 >= frame_y1:
        return

    template_x0 = frame_x0 - origin_x
    template_y0 = frame_y0 - origin_y
    template_x1 = template_x0 + frame_x1 - frame_x0
    template_y1 = template_y0 + frame_y1 - frame_y0
    mask = edges[template_y0:template_y1, template_x0:template_x1] > 0
    region = frame[frame_y0:frame_y1, frame_x0:frame_x1]
    overlay_color = np.array([40.0, 255.0, 40.0], dtype=np.float32)
    region_pixels = region[mask].astype(np.float32)
    region[mask] = np.clip(
        region_pixels * 0.25 + overlay_color * 0.75, 0.0, 255.0
    ).astype(np.uint8)


def draw_detections(
    frame: np.ndarray,
    detections: List[ScrewDetection],
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Overlay the accepted template and highlight its screw anchor."""

    annotated = frame.copy()
    for detection in detections:
        _overlay_template_edges(annotated, detection)
        x, y = detection.center
        highlight_radius = max(9, int(round(detection.radius * 1.35)))
        cv2.circle(annotated, (x, y), highlight_radius + 2, (0, 0, 0), 5)
        cv2.circle(annotated, (x, y), highlight_radius, (0, 255, 255), 3)
        cv2.drawMarker(
            annotated,
            (x, y),
            (0, 255, 255),
            cv2.MARKER_CROSS,
            max(10, highlight_radius),
            2,
        )
        if detection.cad_fitness is not None:
            label = "SCREW CAD {:.0f}%".format(detection.cad_fitness * 100.0)
        else:
            label = "SCREW RGB {:.0f}%".format(detection.confidence * 100.0)
        if detection.depth_m is not None:
            label += " {:.1f} mm".format(detection.depth_m * 1000.0)
        label_y = max(18, y - highlight_radius - 8)
        label_width = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
        )[0][0]
        label_x = int(
            np.clip(x - highlight_radius, 2, max(2, annotated.shape[1] - label_width - 2))
        )
        cv2.putText(
            annotated,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if roi is not None:
        x0, y0, x1, y1 = roi
        cv2.rectangle(annotated, (x0, y0), (x1 - 1, y1 - 1), (255, 180, 0), 1)
    return annotated


def _parse_roi(value: str) -> NormalizedRoi:
    try:
        values = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI must contain four numbers") from exc
    if len(values) != 4:
        raise argparse.ArgumentTypeError("ROI must be x0,y0,x1,y1")
    x0, y0, x1, y1 = values
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise argparse.ArgumentTypeError(
            "ROI coordinates must be ordered values in [0, 1]"
        )
    return values  # type: ignore[return-value]


def _build_detector(args: argparse.Namespace) -> CadMechanismScrewDetector:
    return CadMechanismScrewDetector(
        template_manifest=args.template_manifest,
        min_confidence=args.min_confidence,
        roi=args.roi,
        smoothing=args.smoothing,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        scale_step=args.scale_step,
        rotation_range=args.rotation_range,
        rotation_step=args.rotation_step,
    )


def _colorize_depth(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth)
    normalized = np.zeros(depth.shape, dtype=np.uint8)
    if np.any(valid):
        low, high = np.percentile(depth[valid], (3.0, 97.0))
        if high > low:
            values = np.clip((depth - low) / (high - low), 0.0, 1.0)
            normalized[valid] = np.round((1.0 - values[valid]) * 255.0).astype(
                np.uint8
            )
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def _write_point_cloud_ply(
    path: str, points: np.ndarray, colors: np.ndarray
) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    count = min(len(points), len(colors))
    vertices = np.empty(
        count,
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertices["x"] = points[:count, 0]
    vertices["y"] = points[:count, 1]
    vertices["z"] = points[:count, 2]
    vertices["red"] = colors[:count, 0]
    vertices["green"] = colors[:count, 1]
    vertices["blue"] = colors[:count, 2]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "element vertex {}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).format(count)
    with open(path, "wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


def _print_registration(detector: CadMechanismScrewDetector) -> None:
    registration = detector.last_registration
    if registration is None:
        return
    support = len(registration.cad_inlier_points) / max(
        1, len(detector._cad_overlay_points_m)
    )
    print(
        "CAD registration fitness={:.3f} rmse_mm={:.3f} "
        "exterior_depth_support={:.1%} scene_points={}".format(
            registration.fitness,
            registration.rmse_m * 1000.0,
            support,
            len(registration.scene_points),
        )
    )


def _run_image(args: argparse.Namespace) -> int:
    left = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if left is None:
        raise RuntimeError("Could not read image: {}".format(args.image))
    detector = _build_detector(args)
    right = None
    depth = None
    right_detections: List[ScrewDetection] = []
    if args.right_image and not args.no_depth:
        right = cv2.imread(args.right_image, cv2.IMREAD_COLOR)
        if right is None:
            raise RuntimeError("Could not read right image: {}".format(args.right_image))
        estimator = StereoDepthEstimator(args.calibration_yaml, args.depth_backend)
        left, right, depth = estimator.prepare_pair(left, right)
        detections, right_detections = detector.detect_stereo(
            left,
            right,
            depth,
            estimator.baseline_m,
            estimator.focal_length_px,
            estimator.rectified_left_projection,
            estimator.rectified_right_projection,
        )
    else:
        if args.right_image and args.no_depth:
            print("[INFO] --no-depth ignores --right-image")
        detections = detector.detect(left, "left")

    _print_registration(detector)
    if depth is not None and args.depth_npy_output:
        np.save(args.depth_npy_output, depth)
        print("wrote {}".format(args.depth_npy_output))
    if args.point_cloud_output and detector.last_scene_points is not None:
        assert detector.last_scene_colors is not None
        _write_point_cloud_ply(
            args.point_cloud_output,
            detector.last_scene_points,
            detector.last_scene_colors,
        )
        print("wrote {}".format(args.point_cloud_output))
    if args.registered_cloud_output and detector.last_registration is not None:
        registration = detector.last_registration
        cad_colors = np.tile(
            np.array([[0, 255, 0]], dtype=np.uint8),
            (len(registration.cad_inlier_points), 1),
        )
        _write_point_cloud_ply(
            args.registered_cloud_output,
            np.vstack((registration.scene_points, registration.cad_inlier_points)),
            np.vstack((registration.scene_colors, cad_colors)),
        )
        print("wrote {}".format(args.registered_cloud_output))

    annotated = draw_detections(
        left, detections, detector._pixel_roi(left) if args.show_roi else None
    )
    for detection in detections:
        print(
            "left screw center={} radius={} confidence={:.3f} depth_m={}".format(
                detection.center,
                detection.radius,
                detection.confidence,
                "{:.5f}".format(detection.depth_m)
                if detection.depth_m is not None
                else "n/a",
            )
        )
    if not detections:
        print("screw not detected")

    if args.output:
        if not cv2.imwrite(args.output, annotated):
            raise RuntimeError("Could not write output image: {}".format(args.output))
        print("wrote {}".format(args.output))
        if right is not None and args.right_output:
            right_annotated = draw_detections(right, right_detections)
            if not cv2.imwrite(args.right_output, right_annotated):
                raise RuntimeError(
                    "Could not write right output image: {}".format(args.right_output)
                )
            print("wrote {}".format(args.right_output))
        if depth is not None and args.depth_output:
            if not cv2.imwrite(args.depth_output, _colorize_depth(depth)):
                raise RuntimeError(
                    "Could not write depth output image: {}".format(args.depth_output)
                )
            print("wrote {}".format(args.depth_output))
        return 0

    cv2.imshow("screw detection", annotated)
    if right is not None:
        cv2.imshow("right screw detection", draw_detections(right, right_detections))
    if depth is not None and args.show_depth:
        cv2.imshow("stereo depth", _colorize_depth(depth))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0


def _valid_camera_frame(frame: Optional[np.ndarray]) -> bool:
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    channel_range = np.ptp(frame.reshape(-1, 3), axis=0)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return bool(np.max(channel_range) > 30 and np.std(gray) > 8.0)


def _run_live(args: argparse.Namespace) -> int:
    sources = []
    if args.camera in ("left", "both"):
        sources.append(("left", LEFT_CAMERA_SOURCE))
    if args.camera in ("right", "both"):
        sources.append(("right", RIGHT_CAMERA_SOURCE))

    captures = []
    detectors: Dict[str, CadMechanismScrewDetector] = {}
    stereo_detector: Optional[CadMechanismScrewDetector] = None
    depth_estimator = None
    if args.camera == "both" and not args.no_depth:
        depth_estimator = StereoDepthEstimator(args.calibration_yaml, args.depth_backend)
        stereo_detector = _build_detector(args)
    elif not args.no_depth:
        print("[INFO] Stereo depth requires --camera both; using template-only detection.")
    pending_frames = None
    try:
        for name, source in sources:
            captures.append((name, VideoCapture(source)))
            if depth_estimator is None:
                detectors[name] = _build_detector(args)

        if args.once:
            for _ in range(50):
                candidate_frames = {
                    name: capture.read() for name, capture in captures
                }
                if all(_valid_camera_frame(frame) for frame in candidate_frames.values()):
                    pending_frames = candidate_frames
                    break
                time.sleep(0.05)
            if pending_frames is None:
                raise RuntimeError("cameras did not produce valid frames after warm-up")
            print("Capturing one stereo pair; press any key after inspecting it.")
        else:
            print("Press q or Esc to quit; s saves the current annotated view.")
        while True:
            displayed = []
            if pending_frames is not None:
                frames = pending_frames
                pending_frames = None
            else:
                frames = {}
                for name, capture in captures:
                    frame = capture.read()
                    if frame is None:
                        raise RuntimeError("{} camera read failed".format(name))
                    frames[name] = frame

            if depth_estimator is not None:
                assert stereo_detector is not None
                left, right, depth = depth_estimator.prepare_pair(
                    frames["left"], frames["right"]
                )
                left_detections, right_detections = stereo_detector.detect_stereo(
                    left,
                    right,
                    depth,
                    depth_estimator.baseline_m,
                    depth_estimator.focal_length_px,
                    depth_estimator.rectified_left_projection,
                    depth_estimator.rectified_right_projection,
                )
                for name, frame, detections in (
                    ("left", left, left_detections),
                    ("right", right, right_detections),
                ):
                    roi = (
                        stereo_detector._pixel_roi(frame) if args.show_roi else None
                    )
                    annotated = draw_detections(frame, detections, roi)
                    displayed.append((name, annotated))
                    cv2.imshow("{} screw detection".format(name), annotated)
                if args.show_depth or args.once:
                    cv2.imshow("stereo depth", _colorize_depth(depth))
            else:
                for name, frame in frames.items():
                    detector = detectors[name]
                    detections = detector.detect(frame, name)
                    roi = detector._pixel_roi(frame) if args.show_roi else None
                    annotated = draw_detections(frame, detections, roi)
                    displayed.append((name, annotated))
                    cv2.imshow("{} screw detection".format(name), annotated)

            if args.once:
                assert depth_estimator is not None
                assert stereo_detector is not None
                prefix = os.path.abspath(args.once_prefix)
                for name, annotated in displayed:
                    path = "{}_{}.png".format(prefix, name)
                    cv2.imwrite(path, annotated)
                    print("wrote {}".format(path))
                for name, raw_frame in (("left", left), ("right", right)):
                    raw_path = "{}_{}_raw.png".format(prefix, name)
                    cv2.imwrite(raw_path, raw_frame)
                    print("wrote {}".format(raw_path))
                depth_image_path = prefix + "_depth.png"
                depth_npy_path = args.depth_npy_output or prefix + "_depth.npy"
                cv2.imwrite(depth_image_path, _colorize_depth(depth))
                np.save(depth_npy_path, depth)
                print("wrote {}".format(depth_image_path))
                print("wrote {}".format(depth_npy_path))

                points = stereo_detector.last_scene_points
                colors = stereo_detector.last_scene_colors
                if points is None or colors is None:
                    points, colors = CadMechanismScrewDetector._cloud_from_depth(
                        depth,
                        left,
                        depth_estimator.rectified_left_projection,
                        mask=(np.isfinite(depth) & (depth < 0.15)),
                        stride=2,
                    )
                cloud_path = args.point_cloud_output or prefix + "_cloud.ply"
                _write_point_cloud_ply(cloud_path, points, colors)
                print("wrote {}".format(cloud_path))
                _print_registration(stereo_detector)
                cv2.waitKey(0)
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                for name, annotated in displayed:
                    path = "screw_detection_{}_{}.png".format(name, stamp)
                    cv2.imwrite(path, annotated)
                    print("saved {}".format(os.path.abspath(path)))
    finally:
        for _, capture in captures:
            capture.release()
        cv2.destroyAllWindows()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help="process one left image instead of live cameras")
    parser.add_argument(
        "--right-image", help="matching right image for stereo depth and validation"
    )
    parser.add_argument("--output", help="write annotated --image result here")
    parser.add_argument("--right-output", help="write the annotated right image here")
    parser.add_argument("--depth-output", help="write a colorized depth image here")
    parser.add_argument("--depth-npy-output", help="write metric depth as a NumPy array")
    parser.add_argument("--point-cloud-output", help="write the RGB scene cloud as PLY")
    parser.add_argument(
        "--registered-cloud-output",
        help="write the RGB scene plus depth-supported exterior CAD samples as PLY",
    )
    parser.add_argument("--camera", choices=("left", "right", "both"), default="both")
    parser.add_argument(
        "--once",
        action="store_true",
        help="capture/register one stereo pair and hold the result windows",
    )
    parser.add_argument(
        "--once-prefix",
        default="/tmp/screw_cad_once",
        help="output prefix used by --once (default: /tmp/screw_cad_once)",
    )
    parser.add_argument(
        "--template-manifest",
        default=_DEFAULT_TEMPLATE_MANIFEST,
        help="JSON manifest containing CAD mechanism and camera pose assets",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.70,
        help="minimum accepted image-template score (default: 0.70)",
    )
    parser.add_argument(
        "--roi",
        type=_parse_roi,
        default=(0.25, 0.04, 0.99, 0.94),
        metavar="X0,Y0,X1,Y1",
        help="normalized region allowed for the screw anchor",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.45,
        help="temporal position smoothing in [0,1) (default: 0.45)",
    )
    parser.add_argument("--scale-min", type=float, default=0.70)
    parser.add_argument("--scale-max", type=float, default=1.45)
    parser.add_argument("--scale-step", type=float, default=0.05)
    parser.add_argument("--rotation-range", type=float, default=24.0)
    parser.add_argument("--rotation-step", type=float, default=4.0)
    parser.add_argument(
        "--calibration-yaml",
        default=_DEFAULT_CALIBRATION,
        help="OpenCV stereo calibration YAML",
    )
    parser.add_argument(
        "--depth-backend",
        choices=("sgbm", "igev"),
        default="sgbm",
        help="stereo depth implementation (default: sgbm)",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="disable stereo/depth validation and use one camera template",
    )
    parser.add_argument(
        "--show-depth", action="store_true", help="show the live colorized depth map"
    )
    parser.add_argument("--show-roi", action="store_true", help="draw the search ROI")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.output and not args.image:
        raise SystemExit("--output requires --image")
    if not 0.0 <= args.min_confidence <= 1.0:
        raise SystemExit("--min-confidence must be in [0, 1]")
    if args.right_image and not args.image:
        raise SystemExit("--right-image requires --image")
    if (args.right_output or args.depth_output) and not args.output:
        raise SystemExit("--right-output and --depth-output require --output")
    if args.once and (args.image or args.camera != "both" or args.no_depth):
        raise SystemExit("--once requires live --camera both with stereo depth enabled")
    return _run_image(args) if args.image else _run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())

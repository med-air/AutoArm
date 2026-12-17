"""Predict and highlight the clip-applier screw with the trained YOLO11 model.

Use exactly one mode:

* ``--image`` predicts one saved RGB image.
* ``--session-dir`` predicts all RGB pairs from a recorded session.
* ``--live`` predicts rectified left/right camera frames in real time.

Only RGB is used. The live path rectifies the cameras but does not compute
depth or run the previous CAD/circular detector.
"""

import argparse
import json
import queue
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from config.camera_sources import LEFT_CAMERA_SOURCE, RIGHT_CAMERA_SOURCE
from test_screw_detection import (
    StereoDepthEstimator,
    _DEFAULT_CALIBRATION,
    _valid_camera_frame,
)
from visual_parser.camera_utils import VideoCapture


DEFAULT_MODEL = (
    Path.home()
    / "screw_yolo11_workspace"
    / "final"
    / "screw_detector_cadier_yolo11n.pt"
)
LIVE_WINDOWS = {
    "left": "YOLO11 screw - left",
    "right": "YOLO11 screw - right",
}
_RADIAL_ANGLES = np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False)
_RADIAL_COS = np.cos(_RADIAL_ANGLES)
_RADIAL_SIN = np.sin(_RADIAL_ANGLES)


@dataclass(frozen=True)
class ScrewPrediction:
    center: Tuple[float, float]
    box: Tuple[float, float, float, float]
    confidence: float

    def as_json(self) -> Dict[str, object]:
        return {
            "xy": [float(self.center[0]), float(self.center[1])],
            "box_xyxy": [float(value) for value in self.box],
            "confidence": float(self.confidence),
        }


@dataclass(frozen=True)
class ScrewBoundary:
    center: Tuple[int, int]
    radius: int
    edge_score: float
    method: str

    def as_json(self) -> Dict[str, object]:
        return {
            "center_xy": [int(self.center[0]), int(self.center[1])],
            "radius_px": int(self.radius),
            "edge_score": float(self.edge_score),
            "method": self.method,
        }

    def mask(self, image_shape: Sequence[int]) -> np.ndarray:
        mask = np.zeros((int(image_shape[0]), int(image_shape[1])), dtype=np.uint8)
        cv2.circle(mask, self.center, self.radius, 255, -1, cv2.LINE_8)
        return mask


class YoloScrewDetector:
    def __init__(
        self,
        model_path: Path,
        confidence: float = 0.25,
        imgsz: int = 960,
        device: str = "0",
    ) -> None:
        path = model_path.resolve()
        if not path.is_file():
            raise RuntimeError("Model does not exist: {}".format(path))
        self.model_path = path
        self.confidence = float(confidence)
        self.imgsz = int(imgsz)
        self.device = device
        self.model = YOLO(str(path))

    def predict(self, images: Sequence[np.ndarray]) -> List[Optional[ScrewPrediction]]:
        results = self.model.predict(
            source=list(images),
            imgsz=self.imgsz,
            conf=min(self.confidence, 0.001),
            iou=0.6,
            max_det=10,
            device=self.device,
            batch=len(images),
            verbose=False,
        )
        predictions: List[Optional[ScrewPrediction]] = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                predictions.append(None)
                continue
            scores = boxes.conf.detach().cpu().numpy()
            index = int(np.argmax(scores))
            confidence = float(scores[index])
            if confidence < self.confidence:
                predictions.append(None)
                continue
            xyxy = boxes.xyxy[index].detach().cpu().numpy()
            center = boxes.xywh[index, :2].detach().cpu().numpy()
            predictions.append(
                ScrewPrediction(
                    center=(float(center[0]), float(center[1])),
                    box=tuple(float(value) for value in xyxy),
                    confidence=confidence,
                )
            )
        return predictions


def _segment_screw_boundary(
    image: np.ndarray,
    prediction: Optional[ScrewPrediction],
) -> Optional[ScrewBoundary]:
    """Refine the screw rim with radial edge evidence near the YOLO center."""
    if prediction is None:
        return None

    x0, y0, x1, y1 = prediction.box
    box_size = max(12.0, min(x1 - x0, y1 - y0))
    predicted_x, predicted_y = prediction.center
    crop_half = max(16, int(round(box_size * 0.72)))
    crop_x0 = max(0, int(round(predicted_x)) - crop_half)
    crop_y0 = max(0, int(round(predicted_y)) - crop_half)
    crop_x1 = min(image.shape[1], int(round(predicted_x)) + crop_half + 1)
    crop_y1 = min(image.shape[0], int(round(predicted_y)) + crop_half + 1)
    crop = image[crop_y0:crop_y1, crop_x0:crop_x1]

    expected_radius = box_size * 0.33
    fallback = ScrewBoundary(
        center=(int(round(predicted_x)), int(round(predicted_y))),
        radius=max(4, int(round(expected_radius))),
        edge_score=0.0,
        method="detector_prior",
    )
    if crop.shape[0] < 12 or crop.shape[1] < 12:
        return fallback

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.1)
    gradient = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    gradient_scale = max(20.0, float(np.percentile(gradient, 95.0)))

    local_x = predicted_x - crop_x0
    local_y = predicted_y - crop_y0
    center_span = max(1, int(round(box_size * 0.08)))
    offsets = np.unique(
        np.rint(np.linspace(-center_span, center_span, 5)).astype(np.int32)
    )
    min_radius = max(4, int(round(box_size * 0.24)))
    max_radius = max(min_radius + 2, int(round(box_size * 0.44)))
    radius_span = max(1.0, float(max_radius - min_radius))

    best = None
    best_score = -float("inf")
    best_edge_score = 0.0
    for offset_y in offsets:
        for offset_x in offsets:
            candidate_x = local_x + int(offset_x)
            candidate_y = local_y + int(offset_y)
            center_distance = float(np.hypot(offset_x, offset_y))
            for radius in range(min_radius, max_radius + 1):
                sample_x = np.rint(
                    candidate_x + float(radius) * _RADIAL_COS
                ).astype(np.int32)
                sample_y = np.rint(
                    candidate_y + float(radius) * _RADIAL_SIN
                ).astype(np.int32)
                if (
                    sample_x.min() < 0
                    or sample_y.min() < 0
                    or sample_x.max() >= gradient.shape[1]
                    or sample_y.max() >= gradient.shape[0]
                ):
                    continue
                values = gradient[sample_y, sample_x]
                normalised = np.minimum(values / gradient_scale, 1.0)
                edge_score = float(np.mean(normalised))
                continuity = float(np.mean(normalised >= 0.28))
                center_penalty = 0.12 * center_distance / max(1.0, center_span)
                radius_penalty = (
                    0.06 * abs(float(radius) - expected_radius) / radius_span
                )
                score = 0.75 * edge_score + 0.25 * continuity
                score -= center_penalty + radius_penalty
                if score > best_score:
                    best_score = score
                    best_edge_score = edge_score
                    best = (candidate_x, candidate_y, radius)

    if best is None or best_score < 0.16:
        return fallback
    return ScrewBoundary(
        center=(
            int(round(best[0] + crop_x0)),
            int(round(best[1] + crop_y0)),
        ),
        radius=int(best[2]),
        edge_score=best_edge_score,
        method="radial_edges",
    )


def _draw_prediction(
    image: np.ndarray,
    prediction: Optional[ScrewPrediction],
    boundary: Optional[ScrewBoundary] = None,
) -> np.ndarray:
    output = image.copy()
    if prediction is None:
        text = "SCREW NOT DETECTED"
        cv2.putText(
            output, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4
        )
        cv2.putText(
            output,
            text,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (40, 40, 255),
            2,
        )
        return output

    boundary = boundary or _segment_screw_boundary(image, prediction)
    if boundary is None:
        return output
    center = boundary.center
    radius = boundary.radius
    mask = boundary.mask(image.shape)
    tint = output.copy()
    tint[mask > 0] = (0, 170, 255)
    cv2.addWeighted(tint, 0.28, output, 0.72, 0.0, output)
    boundary_color = (80, 255, 80)
    marker_color = (0, 255, 255)
    cv2.circle(output, center, radius, boundary_color, 2, cv2.LINE_AA)
    cv2.drawMarker(
        output, center, marker_color, cv2.MARKER_CROSS, radius + 9, 2, cv2.LINE_AA
    )
    text = "SCREW {:.0%}".format(prediction.confidence)
    origin = (max(8, center[0] - radius), max(24, center[1] - radius - 10))
    cv2.putText(
        output, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4
    )
    cv2.putText(
        output, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.58, marker_color, 2
    )
    return output


def _load_records(path: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(
                    "Expected an object at {}:{}".format(path, line_number)
                )
            records.append(value)
    return records


def _session_image_path(
    root: Path, record: Mapping[str, object], side: str
) -> Path:
    files = record.get("files")
    key = side + "_rgb"
    if not isinstance(files, dict) or not isinstance(files.get(key), str):
        raise RuntimeError("Sample {} has no {}".format(record.get("sample_id"), key))
    path = (root / files[key]).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise RuntimeError("Image path escapes the session: {}".format(path)) from exc
    return path


def _prediction_record(
    sample_id: str,
    predictions: Mapping[str, Optional[ScrewPrediction]],
    boundaries: Mapping[str, Optional[ScrewBoundary]],
) -> Dict[str, object]:
    record: Dict[str, object] = {
        "sample_id": sample_id,
        "left": predictions["left"].as_json() if predictions["left"] else None,
        "right": predictions["right"].as_json() if predictions["right"] else None,
        "left_segmentation": (
            boundaries["left"].as_json() if boundaries["left"] else None
        ),
        "right_segmentation": (
            boundaries["right"].as_json() if boundaries["right"] else None
        ),
    }
    left = predictions["left"]
    right = predictions["right"]
    if left is not None and right is not None:
        record["stereo"] = {
            "disparity_px": float(left.center[0] - right.center[0]),
            "epipolar_error_px": abs(float(left.center[1] - right.center[1])),
        }
    return record


def _run_image(args: argparse.Namespace, detector: YoloScrewDetector) -> int:
    path = args.image.resolve()
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Could not read image: {}".format(path))
    prediction = detector.predict([image])[0]
    boundary = _segment_screw_boundary(image, prediction)
    output = args.output or (
        Path.home()
        / "screw_yolo11_workspace"
        / "predictions"
        / (path.stem + "_screw.jpg")
    )
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), _draw_prediction(image, prediction, boundary)):
        raise RuntimeError("Could not write image: {}".format(output))
    mask_output = None
    if args.mask_output is not None:
        mask_output = args.mask_output.resolve()
        mask_output.parent.mkdir(parents=True, exist_ok=True)
        mask = (
            boundary.mask(image.shape)
            if boundary is not None
            else np.zeros(image.shape[:2], dtype=np.uint8)
        )
        if not cv2.imwrite(str(mask_output), mask):
            raise RuntimeError("Could not write mask: {}".format(mask_output))
    print(
        json.dumps(
            {
                "image": str(path),
                "output": str(output),
                "mask_output": str(mask_output) if mask_output else None,
                "prediction": prediction.as_json() if prediction else None,
                "segmentation": boundary.as_json() if boundary else None,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _run_session(args: argparse.Namespace, detector: YoloScrewDetector) -> int:
    root = args.session_dir.resolve()
    records = _load_records(root / "frames.jsonl")
    if args.max_frames:
        records = records[: args.max_frames]
    output_root = args.output or (
        Path.home() / "screw_yolo11_workspace" / "predictions" / root.name
    )
    output_root = output_root.resolve()
    for side in ("left", "right"):
        (output_root / side).mkdir(parents=True, exist_ok=True)
    report_path = output_root / "predictions.jsonl"
    detected = 0
    complete_pairs = 0
    with report_path.open("w", encoding="utf-8") as stream:
        for index, record in enumerate(records):
            sample_id = str(record.get("sample_id"))
            images: Dict[str, np.ndarray] = {}
            for side in ("left", "right"):
                path = _session_image_path(root, record, side)
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError("Could not read image: {}".format(path))
                images[side] = image
            values = detector.predict([images["left"], images["right"]])
            predictions = {"left": values[0], "right": values[1]}
            boundaries = {
                side: _segment_screw_boundary(images[side], predictions[side])
                for side in ("left", "right")
            }
            detected += sum(value is not None for value in values)
            complete_pairs += all(value is not None for value in values)
            for side in ("left", "right"):
                output_path = output_root / side / (sample_id + ".jpg")
                if not cv2.imwrite(
                    str(output_path),
                    _draw_prediction(
                        images[side], predictions[side], boundaries[side]
                    ),
                ):
                    raise RuntimeError("Could not write image: {}".format(output_path))
            stream.write(
                json.dumps(_prediction_record(sample_id, predictions, boundaries))
                + "\n"
            )
            if (index + 1) % 25 == 0:
                print("predicted {}/{} pairs".format(index + 1, len(records)))
    print(
        json.dumps(
            {
                "session": str(root),
                "output": str(output_root),
                "pairs": len(records),
                "detected_images": detected,
                "complete_pairs": complete_pairs,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _read_valid_stereo_pair(
    left_capture: VideoCapture,
    right_capture: VideoCapture,
    max_attempts: int,
    require_visual_content: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Wait through transient startup/dropout frames without hanging forever."""
    last_state = "no frames received"
    for _ in range(max_attempts):
        frames: List[Optional[np.ndarray]] = []
        timed_out: List[str] = []
        for side, capture in (("left", left_capture), ("right", right_capture)):
            try:
                frame = capture.read(timeout=1.0)
            except queue.Empty:
                frame = None
                timed_out.append(side)
            frames.append(frame)

        if require_visual_content:
            valid = [_valid_camera_frame(frame) for frame in frames]
        else:
            valid = [
                isinstance(frame, np.ndarray)
                and frame.ndim == 3
                and frame.shape[2] == 3
                and frame.size > 0
                for frame in frames
            ]
        if all(valid):
            return frames[0], frames[1]  # type: ignore[return-value]

        invalid = [side for side, ok in zip(("left", "right"), valid) if not ok]
        details = []
        if invalid:
            details.append("invalid: {}".format(", ".join(invalid)))
        if timed_out:
            details.append("timed out: {}".format(", ".join(timed_out)))
        last_state = "; ".join(details)

        captures = (left_capture, right_capture)
        if any(not capture.is_healthy(max_age=2.0) for capture in captures):
            break
        time.sleep(0.05)

    raise RuntimeError(
        "Cameras opened but did not produce a usable stereo pair after "
        "{} attempts ({}). Check USB bandwidth and camera exposure.".format(
            max_attempts, last_state
        )
    )


def _run_live(args: argparse.Namespace, detector: YoloScrewDetector) -> int:
    estimator = StereoDepthEstimator(args.calibration_yaml, "sgbm")
    left_capture = None
    right_capture = None
    try:
        left_capture = VideoCapture(args.left_source)
        right_capture = VideoCapture(args.right_source)
        for side in ("left", "right"):
            cv2.namedWindow(LIVE_WINDOWS[side], cv2.WINDOW_AUTOSIZE)
        print("Warming up stereo cameras...")
        left_raw, right_raw = _read_valid_stereo_pair(
            left_capture,
            right_capture,
            max_attempts=50,
            require_visual_content=True,
        )
        print("Stereo cameras ready. Press q or Esc to quit.")
        last_time = time.monotonic()
        smoothed_fps = 0.0
        while True:
            left, right = estimator.rectify(left_raw, right_raw)
            predictions = detector.predict([left, right])
            now = time.monotonic()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            smoothed_fps = (
                instant_fps if smoothed_fps == 0.0 else 0.9 * smoothed_fps + 0.1 * instant_fps
            )
            last_time = now
            for side, image, prediction in zip(
                ("left", "right"), (left, right), predictions
            ):
                preview = _draw_prediction(image, prediction)
                cv2.putText(
                    preview,
                    "{:.1f} FPS".format(smoothed_fps),
                    (12, preview.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow(LIVE_WINDOWS[side], preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            left_raw, right_raw = _read_valid_stereo_pair(
                left_capture, right_capture, max_attempts=10
            )
    finally:
        if left_capture is not None:
            left_capture.release()
        if right_capture is not None:
            right_capture.release()
        cv2.destroyAllWindows()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path)
    mode.add_argument("--session-dir", type=Path)
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--mask-output",
        type=Path,
        help="write the single-image screw mask as an 8-bit PNG",
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--left-source", default=LEFT_CAMERA_SOURCE)
    parser.add_argument("--right-source", default=RIGHT_CAMERA_SOURCE)
    parser.add_argument("--calibration-yaml", default=_DEFAULT_CALIBRATION)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        raise SystemExit("--confidence must be in [0, 1]")
    if args.imgsz <= 0:
        raise SystemExit("--imgsz must be positive")
    if args.max_frames < 0:
        raise SystemExit("--max-frames must be non-negative")
    if args.mask_output is not None and args.image is None:
        raise SystemExit("--mask-output requires --image")
    detector = YoloScrewDetector(
        args.model, args.confidence, args.imgsz, args.device
    )
    if args.image is not None:
        return _run_image(args, detector)
    if args.session_dir is not None:
        return _run_session(args, detector)
    return _run_live(args, detector)


if __name__ == "__main__":
    raise SystemExit(main())

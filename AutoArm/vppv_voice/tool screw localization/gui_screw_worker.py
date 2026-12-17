"""Isolated screw detector worker for GUI_QT.

The GUI runtime also loads an older FastSAM Ultralytics package.  This worker
is launched with the detector environment so YOLO checkpoints are deserialized
against the matching Ultralytics modules.
"""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
VPPV_VOICE = ROOT.parent
if str(VPPV_VOICE) not in sys.path:
    sys.path.insert(0, str(VPPV_VOICE))
from config.model_runtime import model_assets_dir

PREDICT_PATH = ROOT / "predict_screw_yolo11.py"
MODEL_DIR = model_assets_dir() / "screw"
MODEL_PATHS = {
    "mlca": MODEL_DIR / "screw_detector_mlca_yolo11n_new.pt",
    "lca": MODEL_DIR / "screw_detector_lca_yolo11n.pt",
    "cadier": MODEL_DIR / "screw_detector_cadier_yolo11n_new.pt",
}


def load_predict_module():
    spec = importlib.util.spec_from_file_location("gui_worker_predict_screw", PREDICT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load detector module: {PREDICT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def decode_image(value: str):
    raw = base64.b64decode(value.encode("ascii"), validate=True)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Could not decode an input camera frame.")
    return image


def main() -> int:
    with contextlib.redirect_stdout(sys.stderr):
        module = load_predict_module()
    confidence = float(os.environ.get("GUI_QT_SCREW_DETECTION_CONFIDENCE", "0.25"))
    imgsz = int(os.environ.get("GUI_QT_SCREW_DETECTION_IMGSZ", "960"))
    device = os.environ.get("GUI_QT_SCREW_DETECTION_DEVICE", "cpu")
    detectors = {}
    for line in sys.stdin:
        try:
            request = json.loads(line)
            model_name = str(request.get("model") or "").strip().lower()
            if model_name not in MODEL_PATHS:
                raise RuntimeError(f"Unknown screw detector model: {model_name}")
            detector = detectors.get(model_name)
            if detector is None:
                model_path = MODEL_PATHS[model_name]
                if not model_path.is_file():
                    raise RuntimeError(f"Screw-localization model is missing: {model_path}")
                with contextlib.redirect_stdout(sys.stderr):
                    detector = module.YoloScrewDetector(model_path, confidence, imgsz, device)
                detectors[model_name] = detector
            if request.get("action") == "warmup":
                print(json.dumps({"ok": True, "model": model_name, "warmed_up": True}), flush=True)
                continue
            images = [decode_image(value) for value in request.get("images", [])]
            if len(images) != 2:
                raise RuntimeError("Screw detection requires exactly two stereo images.")
            with contextlib.redirect_stdout(sys.stderr):
                predictions = detector.predict(images)
                boundaries = [
                    module._segment_screw_boundary(image, prediction)
                    for image, prediction in zip(images, predictions)
                ]
            output = []
            for prediction, boundary in zip(predictions, boundaries):
                point = None
                if boundary is not None:
                    point = [float(boundary.center[0]), float(boundary.center[1])]
                elif prediction is not None:
                    point = [float(prediction.center[0]), float(prediction.center[1])]
                output.append({
                    "point": point,
                    "confidence": float(prediction.confidence) if prediction is not None else None,
                    "box_xyxy": [float(value) for value in prediction.box] if prediction is not None else None,
                    "boundary": boundary.as_json() if boundary is not None else None,
                })
            print(json.dumps({"ok": True, "predictions": output}), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

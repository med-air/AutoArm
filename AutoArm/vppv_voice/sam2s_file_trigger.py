"""
File-based SAM2S trigger for the daemon (no ``sam2`` / Hydra / torch model in this process).

Writes job JSON into the inbox; the separate ``sam2s_daemon.py`` loads the model.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _write_json_atomic(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=0)
    os.replace(tmp, path)


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _ensure_parent_dir(path: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)


def export_sam2s_init_snapshot(
    image_rgb_uint8: np.ndarray,
    *,
    export_dir: str,
    points: List[List[float]],
    labels: List[int],
    obj_id: int = 1,
    stamp: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    Save RGB + prompt JSON under ``export_dir`` for logs / hand-off to the daemon.

    Returns ``(rgb_path, prompt_path, stamp)``.
    """
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(export_dir, exist_ok=True)
    rgb_path = os.path.join(export_dir, f"{stamp}_rgb.png")
    prompt_path = os.path.join(export_dir, f"{stamp}_prompt.json")
    cv2.imwrite(rgb_path, cv2.cvtColor(np.ascontiguousarray(image_rgb_uint8, dtype=np.uint8), cv2.COLOR_RGB2BGR))
    _write_json_atomic(
        prompt_path,
        {"points": points, "labels": [int(x) for x in labels], "obj_id": int(obj_id)},
    )
    return rgb_path, prompt_path, stamp


class Sam2sFileAgentClient:
    """Talk to :mod:`sam2s_daemon` by dropping ``*.json`` jobs in ``inbox_dir``."""

    def __init__(
        self,
        inbox_dir: str,
        *,
        poll_sec: float = 0.05,
        timeout_sec: float = 120.0,
    ) -> None:
        self.inbox_dir = os.path.abspath(inbox_dir)
        self.poll_sec = float(poll_sec)
        self.timeout_sec = float(timeout_sec)

    def wait_for_status(self, status_path: str, request_id: str) -> dict:
        t0 = time.time()
        status_path = os.path.abspath(status_path)
        while time.time() - t0 < self.timeout_sec:
            if os.path.isfile(status_path):
                try:
                    st = _read_json(status_path)
                except json.JSONDecodeError:
                    time.sleep(self.poll_sec)
                    continue
                if st.get("request_id") == request_id:
                    if st.get("ok") is True:
                        return st
                    if st.get("ok") is False:
                        raise RuntimeError(st.get("error", "sam2s agent error"))
            time.sleep(self.poll_sec)
        raise TimeoutError(f"sam2s file agent: timeout waiting for {status_path!r}")

    def submit_paths(
        self,
        image_path: str,
        prompt_path: str,
        output_mask_path: str,
        output_status_path: str,
        *,
        request_id: Optional[str] = None,
    ) -> np.ndarray:
        rid = request_id or uuid.uuid4().hex
        image_path = os.path.abspath(image_path)
        prompt_path = os.path.abspath(prompt_path)
        output_mask_path = os.path.abspath(output_mask_path)
        output_status_path = os.path.abspath(output_status_path)

        _ensure_parent_dir(output_mask_path)
        _ensure_parent_dir(output_status_path)
        os.makedirs(self.inbox_dir, exist_ok=True)

        for p in (output_mask_path, output_status_path):
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

        job = {
            "request_id": rid,
            "image_path": image_path,
            "prompt_path": prompt_path,
            "output_mask_path": output_mask_path,
            "output_status_path": output_status_path,
        }
        job_path = os.path.join(self.inbox_dir, f"{rid}.json")
        _write_json_atomic(job_path, job)

        self.wait_for_status(output_status_path, rid)
        return np.load(output_mask_path).astype(np.uint8)

    def segment_from_arrays(
        self,
        image_rgb_uint8: np.ndarray,
        points: List[List[float]],
        labels: List[int],
        work_dir: str,
        *,
        obj_id: int = 1,
    ) -> np.ndarray:
        os.makedirs(work_dir, exist_ok=True)
        rid = uuid.uuid4().hex
        img_path = os.path.join(work_dir, f"{rid}_image.png")
        prompt_path = os.path.join(work_dir, f"{rid}_prompt.json")
        mask_path = os.path.join(work_dir, f"{rid}_mask.npy")
        status_path = os.path.join(work_dir, f"{rid}_status.json")

        cv2.imwrite(img_path, cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2BGR))
        _write_json_atomic(
            prompt_path,
            {
                "points": points,
                "labels": [int(x) for x in labels],
                "obj_id": int(obj_id),
            },
        )
        return self.submit_paths(img_path, prompt_path, mask_path, status_path, request_id=rid)

import ast
import os
import sys
from pathlib import Path

import numpy as np

from config.model_runtime import model_assets_dir
from sam2s_file_trigger import Sam2sFileAgentClient
from sam2s_remote_socket import Sam2sRemoteClient


class SegmentationService:
    """Segmentation backend router for FastSAM and external SAM2S backends."""

    def __init__(self, player, default_sam2s_inbox, default_sam2s_work):
        self.player = player
        self.default_sam2s_inbox = default_sam2s_inbox
        self.default_sam2s_work = default_sam2s_work

    def load_fastsam(self, model_path=None):
        fastsam_dir = str(Path(__file__).resolve().parents[1] / "Visual_Parsing/FastSAM")
        if fastsam_dir not in sys.path:
            sys.path.append(fastsam_dir)
        from fastsam import FastSAM

        if model_path is None:
            model_path = str(model_assets_dir() / "segmentation" / "FastSAM-x.pt")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"FastSAM checkpoint is missing: {model_path}")
        self.player.seg_model = FastSAM(model_path)

    def seg_backend_norm(self):
        backend = getattr(self.player.player_opts, "segmentation_backend", "fastsam").lower()
        if backend == "sam2s":
            return "sam2s_file"
        return backend

    def uses_sam2s_segmentation(self):
        return self.seg_backend_norm() in ("sam2s_file", "sam2s_remote")

    def ensure_sam2_remote_client(self):
        if getattr(self.player, "_sam2_remote_client", None) is not None:
            return
        host = getattr(self.player.player_opts, "sam2_remote_host", "127.0.0.1")
        port = int(getattr(self.player.player_opts, "sam2_remote_port", 17345))
        timeout = float(getattr(self.player.player_opts, "sam2_remote_timeout_sec", 120.0))
        self.player._sam2_remote_client = Sam2sRemoteClient(host, port, timeout_sec=timeout)

    def seg_with_sam2s_points_remote(self, input_img, points, labels, obj_id=1):
        self.ensure_sam2_remote_client()
        assert self.player._sam2_remote_client is not None
        return self.player._sam2_remote_client.segment(
            np.ascontiguousarray(input_img, dtype=np.uint8),
            points=points,
            labels=[int(x) for x in labels],
            obj_id=obj_id,
        )

    def ensure_sam2_file_client(self):
        if getattr(self.player, "_sam2_file_client", None) is not None:
            return
        inbox = getattr(self.player.player_opts, "sam2s_file_inbox_dir", None) or self.default_sam2s_inbox
        poll = float(getattr(self.player.player_opts, "sam2s_file_poll_sec", 0.05))
        timeout = float(getattr(self.player.player_opts, "sam2s_file_timeout_sec", 120.0))
        self.player._sam2_file_client = Sam2sFileAgentClient(inbox, poll_sec=poll, timeout_sec=timeout)

    def seg_with_sam2s_points_file(self, input_img, points, labels, obj_id=1):
        self.ensure_sam2_file_client()
        work = getattr(self.player.player_opts, "sam2s_file_work_dir", None) or self.default_sam2s_work
        assert self.player._sam2_file_client is not None
        return self.player._sam2_file_client.segment_from_arrays(
            np.ascontiguousarray(input_img, dtype=np.uint8),
            points=points,
            labels=[int(x) for x in labels],
            work_dir=work,
            obj_id=obj_id,
        )

    def load_sam2s(self, sam2_cfg=None, sam2_checkpoint=None):
        seg_backend = self.seg_backend_norm()
        if seg_backend == "sam2s_remote":
            self.ensure_sam2_remote_client()
            return
        if seg_backend == "sam2s_file":
            self.ensure_sam2_file_client()
            return

    def seg_with_sam2s_points(self, input_img, points, labels, obj_id=1):
        seg_backend = self.seg_backend_norm()
        if seg_backend == "sam2s_file":
            return self.seg_with_sam2s_points_file(input_img, points, labels, obj_id=obj_id)
        if seg_backend == "sam2s_remote":
            return self.seg_with_sam2s_points_remote(input_img, points, labels, obj_id=obj_id)
        raise RuntimeError(
            "segmentation_backend must be 'sam2s_file' or 'sam2s_remote' (or 'sam2s' as alias for file daemon)."
        )

    def seg_with_sam2s(self, input_img, object_point, background_point=(50, 50)):
        points = [
            [float(object_point[0]), float(object_point[1])],
            [float(background_point[0]), float(background_point[1])],
        ]
        labels = [1, 0]
        return self.seg_with_sam2s_points(input_img, points, labels)

    def seg_with_sam2s_multiP(self, input_img, points):
        point_prompt = ast.literal_eval(str(points))
        labels = [1] + [0] * (len(point_prompt) - 1)
        point_prompt = [[float(p[0]), float(p[1])] for p in point_prompt]
        return self.seg_with_sam2s_points(input_img, point_prompt, labels)

    def seg_with_fastsam(self, input_img, object_point, background_point=(50, 50)):
        from fastsam import FastSAMPrompt

        point_prompt = str([object_point, list(background_point)])
        point_prompt = ast.literal_eval(point_prompt)
        point_label = ast.literal_eval("[1,0]")
        everything_results = self.player.seg_model(
            input_img,
            device=self.player.device,
            retina_masks=True,
            imgsz=608,
            conf=0.25,
            iou=0.7,
        )

        prompt_process = FastSAMPrompt(input_img, everything_results, device=self.player.device)
        ann = prompt_process.point_prompt(points=point_prompt, pointlabel=point_label)
        return ann[0]

    def seg_with_fastsam_multiP(self, input_img, points):
        from fastsam import FastSAMPrompt

        point_prompt = str(points)
        point_prompt = ast.literal_eval(point_prompt)
        point_label = ast.literal_eval("[1,0,0]")
        everything_results = self.player.seg_model(
            input_img,
            device=self.player.device,
            retina_masks=True,
            imgsz=608,
            conf=0.25,
            iou=0.7,
        )
        prompt_process = FastSAMPrompt(input_img, everything_results, device=self.player.device)
        ann = prompt_process.point_prompt(points=point_prompt, pointlabel=point_label)
        return ann[0]


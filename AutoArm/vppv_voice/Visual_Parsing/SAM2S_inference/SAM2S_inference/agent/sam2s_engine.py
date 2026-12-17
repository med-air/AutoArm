"""
Shared SAM2S inference (single-frame video predictor path).

Used by the file daemon and the optional TCP server.
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import List, Optional

import cv2
import numpy as np
import torch


def default_sam2_repo_root() -> str:
    """Directory that contains the ``sam2`` package (this repo's inner SAM2S_inference)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def normalize_hydra_config_name(config_file: Optional[str], sam2_repo_root: str) -> str:
    """
    ``build_sam2_video_predictor`` passes ``config_file`` to Hydra ``compose(config_name=...)``,
    which must be a path relative to the ``sam2`` config package (e.g.
    ``configs/sam2.1/sam2.1_hiera_b+_512.yaml``), not an absolute filesystem path.
    """
    default_name = "configs/sam2.1/sam2.1_hiera_b+_512.yaml"
    if not config_file:
        return default_name

    cf = os.path.expanduser(config_file.strip())
    norm = cf.replace("\\", "/")

    # Already a Hydra config key (as in tools/vos_inference.py).
    if not os.path.isabs(cf) and norm.startswith("configs/"):
        return norm

    root = os.path.abspath(sam2_repo_root)
    configs_root = os.path.join(root, "sam2", "configs")
    abs_cfg = os.path.abspath(cf)
    if os.path.isfile(abs_cfg):
        try:
            rel = os.path.relpath(abs_cfg, configs_root)
        except ValueError:
            rel = ""
        if rel and not rel.startswith("..") and not os.path.isabs(rel):
            return "configs/" + rel.replace("\\", "/")

    # Path contained .../sam2/configs/... but relpath failed (e.g. different drive)
    marker = "/sam2/configs/"
    if marker in norm:
        tail = norm.split(marker, 1)[1]
        return "configs/" + tail

    if not os.path.isabs(cf):
        return norm

    raise ValueError(
        f"Cannot resolve SAM2 Hydra config name from {config_file!r}. "
        f"Use a key like {default_name!r} or a path under .../sam2/configs/."
    )


def yaml_path_for_hydra_name(sam2_repo_root: str, hydra_name: str) -> str:
    """Filesystem path to the YAML for existence checks (``sam2`` package layout)."""
    parts = [p for p in hydra_name.replace("\\", "/").split("/") if p]
    return os.path.join(os.path.abspath(sam2_repo_root), "sam2", *parts)


def load_sam2_video_predictor(
    sam2_repo_root: Optional[str] = None,
    *,
    config_file: Optional[str] = None,
    ckpt_path: Optional[str] = None,
    device: str = "cuda:0",
):
    root = os.path.abspath(sam2_repo_root or default_sam2_repo_root())
    # Prepend so Hydra instantiates classes from this repo, not another ``sam2`` on sys.path.
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)

    hydra_cfg = normalize_hydra_config_name(config_file, root)
    ckpt = ckpt_path or os.path.join(root, "checkpoints", "checkpoint_sam2s.pt")

    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(
        config_file=hydra_cfg,
        ckpt_path=ckpt,
        device=torch.device(device),
    )


def segment_once(
    predictor,
    device: torch.device,
    image_rgb_uint8: np.ndarray,
    points: List[List[float]],
    labels: List[int],
    obj_id: int = 1,
) -> np.ndarray:
    """Run one SAM2S segmentation (same logic as the main VisPlayer path)."""
    with tempfile.TemporaryDirectory(prefix="sam2s_single_frame_") as tmp_dir:
        frame_path = os.path.join(tmp_dir, "000000.png")
        cv2.imwrite(frame_path, cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2BGR))

        inference_state = predictor.init_state(
            video_path=tmp_dir,
            async_loading_frames=False,
            frame_interval=1,
            offload_video_to_cpu=True,
        )
        points_t = torch.tensor(points, dtype=torch.float32, device=device)
        labels_t = torch.tensor(labels, dtype=torch.int32, device=device)
        predictor.add_new_points(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=obj_id,
            points=points_t,
            labels=labels_t,
            clear_old_points=True,
        )

        mask_logits = None
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
            inference_state
        ):
            if out_frame_idx != 0:
                continue
            for i, out_obj_id in enumerate(out_obj_ids):
                if int(out_obj_id) == int(obj_id):
                    mask_logits = out_mask_logits[i]
                    break
            if mask_logits is not None:
                break

        if mask_logits is None:
            height, width = image_rgb_uint8.shape[:2]
            return np.zeros((height, width), dtype=np.uint8)

        if mask_logits.ndim == 3:
            mask_logits = mask_logits.squeeze(0)
        binary_mask = (mask_logits > 0.0).detach().cpu().numpy()
        return binary_mask.astype(np.uint8)


def load_image_rgb(path: str) -> np.ndarray:
    """Load BGR or path image file as HxWx3 uint8 RGB."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

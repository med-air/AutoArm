import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from easydict import EasyDict as edict

from config.model_runtime import model_assets_dir


class DepthService:
    """Wrapper for IGEV depth-model lifecycle and inference."""

    def __init__(self, player):
        self.player = player

    @staticmethod
    def convert_disparity_to_depth(disparity, baseline, focal_length):
        return baseline * focal_length / disparity

    def load_depth_model(
        self,
        checkpoint_path=None,
    ):
        visual_parsing = Path(__file__).resolve().parents[1] / "Visual_Parsing"
        igev_dir = visual_parsing / "IGEV"
        for path in (str(visual_parsing), str(igev_dir)):
            if path not in sys.path:
                sys.path.append(path)
        from IGEV.core.igev_stereo import IGEVStereo

        if checkpoint_path is None:
            checkpoint_path = model_assets_dir() / "stereo" / "sceneflow.pth"
        args = edict()
        args.restore_ckpt = checkpoint_path
        args.save_numpy = False
        args.mixed_precision = False
        args.valid_iters = 32
        args.hidden_dims = [128] * 3
        args.corr_implementation = "reg"
        args.shared_backbone = False
        args.corr_levels = 2
        args.corr_radius = 4
        args.n_downsample = 2
        args.slow_fast_gru = False
        args.n_gru_layers = 3
        args.max_disp = 192

        self.player.depth_model = torch.nn.DataParallel(IGEVStereo(args), device_ids=[0])
        self.player.depth_model.load_state_dict(torch.load(args.restore_ckpt))
        self.player.depth_model = self.player.depth_model.module
        self.player.depth_model.to("cuda")
        self.player.depth_model.eval()

    def get_depth(self, limg, rimg):
        from IGEV.core.utils.utils import InputPadder

        native_height, native_width = limg.shape[:2]
        scale = float(
            getattr(getattr(self.player, "player_opts", None), "depth_inference_scale", 1.0)
        )
        if not 0.0 < scale <= 1.0:
            raise ValueError("depth_inference_scale must be greater than 0 and at most 1")
        work_width = max(1, int(round(native_width * scale)))
        work_height = max(1, int(round(native_height * scale)))
        if (work_width, work_height) != (native_width, native_height):
            limg = cv2.resize(limg, (work_width, work_height), interpolation=cv2.INTER_AREA)
            rimg = cv2.resize(rimg, (work_width, work_height), interpolation=cv2.INTER_AREA)

        limg = torch.from_numpy(limg).permute(2, 0, 1).float().to(self.player.device).unsqueeze(0)
        rimg = torch.from_numpy(rimg).permute(2, 0, 1).float().to(self.player.device).unsqueeze(0)

        with torch.no_grad():
            padder = InputPadder(limg.shape, divis_by=32)
            image1, image2 = padder.pad(limg, rimg)
            disp = self.player.depth_model(image1, image2, iters=32, test_mode=True)
            disp = disp.cpu().numpy()
            disp = padder.unpad(disp).squeeze()
            depth_map = self.convert_disparity_to_depth(
                disp,
                self.player.calibration_data["baseline"],
                self.player.calibration_data["focal_length_left"] * work_width / native_width,
            )
            if depth_map.shape != (native_height, native_width):
                depth_map = cv2.resize(
                    depth_map,
                    (native_width, native_height),
                    interpolation=cv2.INTER_NEAREST,
                )
        return depth_map

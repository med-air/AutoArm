import os
import time
from typing import Optional

import cv2
import yaml


def continuous_image_saving_loop(
    *,
    player_opts,
    stop_event,
    pause_event,
    viz=None,
    config_path: Optional[str] = None,
    player_instance=None,
) -> None:
    """
    Continuously save left camera image to a fixed location.
    Creates its own video capture, or reuses the player's captures when available
    (e.g. after a task has been run and the player keeps its streams open).
    Can be paused during tasks/tracking to release video streams.
    """

    from visual_parser.camera_utils import VideoCapture

    def status(level: str, msg: str) -> str:
        if viz is None:
            return f"[{level.upper()}] {msg}"
        try:
            return viz.status_indicator(level, msg)
        except Exception:
            return f"[{level.upper()}] {msg}"

    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml")
        config_path = os.path.abspath(config_path)

    vlm_config = {
        "enabled": False,
        "save_path": "/home/mrc-pc/Desktop/surgical_vppv_vlm/LLaMA-Factory/data/surgical_vlm_buffer/left.jpg",
        "save_interval": 0.5,
        "crop_top": 40,
        "crop_bottom": 550,
    }

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
            if "vlm_image_saving" in config:
                vlm_cfg = config["vlm_image_saving"] or {}
                vlm_config["enabled"] = vlm_cfg.get("enabled", False)
                vlm_config["save_path"] = vlm_cfg.get("save_path", vlm_config["save_path"])
                vlm_config["save_interval"] = vlm_cfg.get("save_interval", 0.5)
                vlm_config["crop_top"] = vlm_cfg.get("crop_top", 40)
                vlm_config["crop_bottom"] = vlm_cfg.get("crop_bottom", 550)
    except Exception as e:
        print(status("warning", f"Could not load VLM config, using defaults: {e}"))

    if not vlm_config["enabled"]:
        print(status("info", "VLM continuous image saving is DISABLED in config"))
        return

    save_path = vlm_config["save_path"]
    save_interval = float(vlm_config["save_interval"])
    crop_top = int(vlm_config["crop_top"])
    crop_bottom = int(vlm_config["crop_bottom"])

    print(status("info", f"VLM image saving: path={save_path}, interval={save_interval}s"))

    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok=True)

    save_cap_0 = None
    save_cap_2 = None
    save_fs = None
    using_player_caps = False

    def initialize_captures() -> bool:
        nonlocal save_cap_0, save_cap_2, save_fs, using_player_caps

        if player_instance is not None:
            pcap0 = getattr(player_instance, "cap_0", None)
            pcap2 = getattr(player_instance, "cap_2", None)
            if pcap0 is not None:
                save_cap_0 = pcap0
                save_cap_2 = pcap2
                save_fs = cv2.FileStorage(player_opts.fs_path, cv2.FILE_STORAGE_READ)
                using_player_caps = True
                print(status("info", "VLM saver: reusing player camera streams"))
                return True

        using_player_caps = False
        try:
            save_cap_0 = VideoCapture(player_opts.video_left)
            save_cap_2 = VideoCapture(player_opts.video_right)
            save_fs = cv2.FileStorage(player_opts.fs_path, cv2.FILE_STORAGE_READ)
            return True
        except Exception as e:
            print(status("warning", f"Could not initialize captures for saving: {e}"))
            return False

    def release_captures() -> None:
        nonlocal save_cap_0, save_cap_2, save_fs, using_player_caps
        try:
            if not using_player_caps:
                if save_cap_0 is not None:
                    save_cap_0.release()
                if save_cap_2 is not None:
                    save_cap_2.release()
            save_cap_0 = None
            save_cap_2 = None
            if save_fs is not None:
                save_fs.release()
                save_fs = None
            using_player_caps = False
        except Exception:
            pass

    if not initialize_captures():
        print(status("info", "Continuous saving will be disabled"))
        return

    consecutive_errors = 0

    while not stop_event.is_set():
        if pause_event.is_set():
            if save_cap_0 is not None or save_cap_2 is not None:
                print(status("info", "Pausing continuous image saving and releasing video streams..."))
                release_captures()

            while pause_event.is_set() and not stop_event.is_set():
                time.sleep(0.1)

            if not stop_event.is_set():
                print(status("info", "Resuming continuous image saving..."))
                if not initialize_captures():
                    time.sleep(1.0)
                    continue

        if save_cap_0 is None:
            time.sleep(0.1)
            continue

        try:
            frame1 = save_cap_0.read()
            if frame1 is not None:
                consecutive_errors = 0
                try:
                    frame1 = frame1[crop_top:crop_bottom]
                    cv2.imwrite(save_path, frame1)
                except Exception:
                    pass
            time.sleep(save_interval)
        except Exception as e:
            consecutive_errors += 1
            if consecutive_errors % 10 == 0:
                print(status("warning", f"Image saving error (suppressing further errors): {e}"))
            time.sleep(save_interval)

    release_captures()

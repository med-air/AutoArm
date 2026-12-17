import os
import re
import sys
import threading
import time
import ctypes
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np
import yaml

from config.camera_sources import LEFT_CAMERA_SOURCE, RIGHT_CAMERA_SOURCE
from sam2s_remote_socket import Sam2sRemoteClient
from task_status_flags import (
    mark_manipulation_sequence,
    mark_task_cancelled,
    mark_task_completed,
    mark_task_failed,
    mark_task_started,
)
from safety.motion_limits import move_cp_limited
from safety.arm_reset_guard import arm_reset_in_progress, arm_reset_operation, task_transition
from safety.task_watchdog import TaskStopWatchdog
from safety.motion_watchdog import csr_stop_reason
from utils.calibrated_utils import read_command_cp
from utils.tool_offsets import resolve_task_tool_offset
from interaction import task_session_recorder as session_records


def connect_arm_with_fresh_rtrk(
    proxy: Any,
    arm_id: str,
    *,
    max_attempts: int,
    arm_engaged_reader: Callable[[str], bool],
) -> tuple[bool, int]:
    """Connect one CSR arm using fresh RTrk samples and current engagement."""
    proxy.time_rtrk_sec = 0.0
    connection_attempts = 0
    fresh_rtrk_samples = 0
    try:
        drained = bool(proxy.read_rtrk_arm_state())
        drained_time = getattr(proxy, "time_rtrk_sec", None)
        last_rtrk_time = (
            float(drained_time)
            if drained and drained_time is not None and float(drained_time) > 0.0
            else None
        )
    except Exception:
        last_rtrk_time = None

    while fresh_rtrk_samples < 2 and connection_attempts < max(1, max_attempts):
        connection_attempts += 1
        read_command_cp(proxy)
        rtrk_updated = bool(proxy.read_rtrk_arm_state())
        rtrk_time = getattr(proxy, "time_rtrk_sec", None)
        if (
            rtrk_updated
            and rtrk_time is not None
            and float(rtrk_time) > 0.0
            ### this is to check if the arm is connected by seeing if the timestamp keep increasing.
            and (last_rtrk_time is None or float(rtrk_time) > float(last_rtrk_time))
        ):
            fresh_rtrk_samples += 1
            last_rtrk_time = float(rtrk_time)
        time.sleep(0.1)

    connected = bool(arm_engaged_reader(arm_id))
    if connected and arm_id in {"psa1", "psa2", "psa4"}:
        proxy.read_rtrk_arm_state()
    return connected, connection_attempts


@dataclass
class AppRuntime:
    player: Optional[Any] = None
    ui_service: Optional[Any] = None
    initialized: bool = False
    state: str = "idle"
    message: str = "Not initialized"
    current_task: Optional[str] = None
    last_completed_task: Optional[str] = None
    last_completed_task_at: float = 0.0
    last_error: Optional[str] = None
    task_thread: Optional[threading.Thread] = None
    voice_thread: Optional[threading.Thread] = None
    image_save_thread: Optional[threading.Thread] = None
    voice_stop_event: threading.Event = field(default_factory=threading.Event)
    image_save_stop_event: threading.Event = field(default_factory=threading.Event)
    image_save_pause_event: threading.Event = field(default_factory=threading.Event)
    voice_session_suppressed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class RuntimeManager:
    """GUI bridge to VisPlayer: init, cameras, task thread, e-stop, arm reset.

    Called from GUI_QT_English/backend/app.py. Does not own page UI.

    Main function trace: ``initialize`` prepares ``VisPlayer`` and cameras;
    ``start_task`` starts ``_run_task``; ``_run_task`` calls
    ``VisPlayer.init_run`` and ``run_step``; ``emergency_stop`` holds the
    robot and cancels autonomous work; ``recover_from_emergency`` releases the
    hold after cleanup; ``run_*calibration`` delegates to
    ``interaction.calibration_runtime``; ``reset_arm`` performs the normal
    post-task reset; voice methods start/stop the voice assistant loop.
    """
    def __init__(self) -> None:
        self.rt = AppRuntime()
        self._player_opts = None
        self._viz = None
        self._ui_service_cls = None
        self._entry_symbols: Dict[str, Any] = {}
        self._segmentation_backend = "sam2s_remote"
        self._sam2_remote_host = os.environ.get("SAM2S_HOST", "127.0.0.1")
        self._sam2_remote_port = int(os.environ.get("SAM2S_PORT", "17345"))
        self._sam2_remote_timeout_sec = 5.0
        self._video_left_override = None
        self._video_right_override = None
        self._selected_init_arms = ["psa1", "psa2", "psa3", "psa4"]
        self._camera_stream_lock = threading.RLock()
        self._camera_shutdown_event = threading.Event()
        self._preview_lock = threading.Lock()
        self._preview_running = False
        self._robot_warning_lock = threading.Lock()
        self._robot_warning_proxies: Dict[str, Any] = {}
        self._motion_robot_warnings: Dict[str, Any] = {}
        self._active_motion_proxy_lock = threading.Lock()
        self._active_motion_proxy: Optional[Any] = None
        self._held_manipulator_proxy: Optional[Any] = None
        self._task_watchdog = None
        self._arm_reset_idle = threading.Event()
        self._arm_reset_idle.set()
        self._latest_robot_warning: Dict[str, Any] = {
            "active": False,
            "arm_id": None,
            "code": None,
            "reason": None,
            "received_at": 0.0,
        }
        self._load_persisted_defaults()

    def _set_state(self, state: str, message: str, *, err: Optional[str] = None) -> None:
        """Update RuntimeState under lock for /api/status consumers."""
        with self.rt.lock:
            self.rt.state = state
            self.rt.message = message
            self.rt.last_error = err

    @staticmethod
    def _set_ai_control_active(
        active: bool,
        source: str,
        *,
        monitor_takeover: bool = True,
    ) -> None:
        """Latch AI-control so takeover monitoring treats this as an autonomous motion."""
        try:
            from safety.takeover import set_ai_control_active

            set_ai_control_active(
                active,
                source=source,
                monitor_takeover=monitor_takeover,
            )
        except Exception as exc:
            print(f"[GUI_TASK] Failed to update AI control state: {exc}", flush=True)

    @staticmethod
    def _set_takeover_monitoring_active(active: bool, source: str) -> None:
        try:
            from safety.takeover import set_takeover_monitoring_active

            set_takeover_monitoring_active(active, source=source)
        except Exception as exc:
            print(f"[GUI_TASK] Failed to update takeover monitoring state: {exc}", flush=True)

    def clear_task_completion_marker(self) -> None:
        with self.rt.lock:
            self.rt.last_completed_task = None
            self.rt.last_completed_task_at = 0.0

    def register_active_motion_proxy(self, proxy) -> None:
        with self._active_motion_proxy_lock:
            self._active_motion_proxy = proxy

    def clear_active_motion_proxy(self, proxy=None) -> None:
        with self._active_motion_proxy_lock:
            if proxy is None or self._active_motion_proxy is proxy:
                self._active_motion_proxy = None

    def _collect_arm_connection_status(self) -> Dict[str, bool]:
        # ``ArmProxy.is_connected`` is a sticky historical flag in CSR.  Use
        # the supervisor's current controller readiness state instead.
        out = {"psa1": False, "psa2": False, "psa3": False, "psa4": False}
        try:
            from robot.manipulator_core import supervisor

            refresh = getattr(supervisor, "read_system_state", None)
            if not callable(refresh):
                return out
            refresh()
            states = list(getattr(supervisor, "psa_states", None) or [])
            for arm_id in out:
                index = int(arm_id[-1]) - 1
                if index < 0 or index >= len(states):
                    continue
                value = getattr(states[index], "isReady", False)
                if callable(value):
                    value = value()
                out[arm_id] = bool(value)
        except Exception:
            pass
        return out

    def _start_robot_warning_monitoring(self) -> None:
        """Forward CSR controller warnings to the GUI safety path."""
        if self._robot_warning_proxies:
            return
        # try:
        from csrk.warning_proxy import WarningProxy
        # except Exception as exc:
        #     fallback_path = os.environ.get(
        #         "GUI_QT_CSRK_WARNING_PROXY_PATH",
        #         "/home/mrc-pc/Downloads/csrk-master(2)/csrk-master/csrk/warning_proxy.py",
        #     )
        #     try:
        #         import importlib.util

        #         spec = importlib.util.spec_from_file_location("csrk.warning_proxy", fallback_path)
        #         if spec is None or spec.loader is None:
        #             raise ImportError(f"Cannot load {fallback_path}")
        #         module = importlib.util.module_from_spec(spec)
        #         sys.modules["csrk.warning_proxy"] = module
        #         spec.loader.exec_module(module)
        #         WarningProxy = module.WarningProxy
        #         print(f"[GUI_ROBOT_WARNING] using fallback WarningProxy: {fallback_path}", flush=True)
        #     except Exception as fallback_exc:
        #         print(
        #             f"[GUI_ROBOT_WARNING] WarningProxy unavailable: {exc}; "
        #             f"fallback failed: {fallback_exc}",
        #             flush=True,
        #         )
        #         return

        node = self._entry_symbols.get("node_")
        if node is None:
            return

        def on_warning(arm_id: str, raw_warning: Any) -> None:
            arm_id = str(arm_id).strip().lower()
            if arm_id not in {"psa2", "psa4"}:
                return
            try:
                code = int(raw_warning)
            except (TypeError, ValueError):
                code = str(raw_warning or "").strip()
            if not code or (isinstance(code, int) and code <= 0):
                return
            reason = (
                f"{arm_id.upper()} Triggered Joint Limit (CSR code {code})"
            )
            now = time.time()
            motion_warning = {
                "active": True, "arm_id": arm_id, "code": code, "reason": reason,
                "received_at": now, "received_monotonic": time.monotonic(),
            }
            with self._robot_warning_lock:
                # Motion protection must survive GUI acknowledgement and UI deduplication.
                self._motion_robot_warnings[str(arm_id).lower()] = motion_warning
                previous = dict(self._latest_robot_warning)
                if (
                    previous.get("arm_id") == arm_id
                    and previous.get("code") == code
                    and now - float(previous.get("received_at") or 0.0) < 0.5
                ):
                    return
                # Announce only when entering an active warning; acknowledgement resets it.
                should_play_audio = not previous.get("active", False)
                self._latest_robot_warning = {
                    "active": True,
                    "arm_id": arm_id,
                    "code": code,
                    "reason": reason,
                    "received_at": now,
                }

            player = self.rt.player
            active_task = str(getattr(player, "task", "") or "").lower()
            manipulator = getattr(player, "manipulator", None) if player is not None else None
            warning_event = getattr(manipulator, "joint_limit_warning_event", None)
            if (
                str(arm_id).lower() == "psa4"
                and active_task in {"vessel", "tissue_demo"}
                and warning_event is not None
            ):
                manipulator.joint_limit_warning_reason = reason
                warning_event.set()

            from safety.csrk_logger import hardware_identity_context, log_warning

            log_warning(
                reason,
                warning_code=code,
                source="csr_warning_proxy",
                arm_id=arm_id,
                csr_warning_code=code,
                **hardware_identity_context(),
            )
            # if should_play_audio:
            #     try:
            #         from audio_playback import play_prerecorded_audio

            #         play_prerecorded_audio(
            #             os.path.join(
            #                 os.path.dirname(__file__),
            #                 "..",
            #                 "interactable_voice",
            #                 "reached_joint_limit.mp3",
            #             ),
            #             block=False,
            #         )
            #     except Exception as exc:
            #         print(f"[JOINT_LIMIT_AUDIO] Playback failed: {exc}", flush=True)
            # except Exception as exc:
            #     print(f"[GUI_ROBOT_WARNING] warning log skipped: {exc}", flush=True)
            # print(f"[GUI_ROBOT_WARNING] {reason}", flush=True)
            # A controller limit may be raised during either an autonomous task or
            # a voice-triggered movement.  In both cases the controller has already
            # stopped the motion, and the GUI must immediately enter the common
            # emergency page with the controller-provided reason.

            # from safety.takeover import trigger_emergency_stop
            # trigger_emergency_stop(reason)
            # except Exception as exc:
            #     print(f"[GUI_ROBOT_WARNING] failed to trigger emergency path: {exc}", flush=True)


        proxy = WarningProxy(node)
        proxy.set_warning_callback(
            lambda warning: on_warning(warning.arm_name, warning.error_code))
            # f"{warning.arm_name} warning ({warning.error_code})")
        proxy._start_timer()  # The SDK singleton may have been stopped by the previous runtime.

        self._robot_warning_proxies['psa4'] = proxy
        # except Exception as exc:
        #     print(f"[GUI_ROBOT_WARNING] {'psa4'} monitor unavailable: {exc}", flush=True)

    def _stop_robot_warning_monitoring(self) -> None:
        with self._robot_warning_lock:
            proxies = list(self._robot_warning_proxies.values())
            self._robot_warning_proxies.clear()
            self._motion_robot_warnings.clear()
            self._latest_robot_warning = {
                "active": False,
                "arm_id": None,
                "code": None,
                "reason": None,
                "received_at": 0.0,
            }
        for proxy in proxies:
            try:
                proxy.stop_timer()
            except Exception:
                pass

    @staticmethod
    def _is_command_parsable_no_motion(text: str, awaiting_task_confirmation: bool) -> bool:
        t = str(text or "").strip().lower()
        if not t:
            return False
        if awaiting_task_confirmation:
            words = re.findall(r"[a-z0-9]+", t)
            if words == ["confirm"]:
                return True
            reset_arm_words = {"please", "reset", "the", "arm", "psm", "psa", "psm4", "psa4", "4", "four"}
            return bool(
                "reset" in words
                and any(word in words for word in ("arm", "psm", "psa", "psm4", "psa4"))
                and all(word in reset_arm_words for word in words)
            )
        if any(k in t for k in ("track", "follow", "check")) and any(k in t for k in ("arm", "psm", "psa", "i'm")):
            return True
        if any(k in t for k in ("arm", "psm", "psa", "i'm", "jaw", "camera", "cam", "镜头", "内镜")):
            return True
        return False

    def _config_yaml_path(self) -> str:
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml"))

    def _read_config_yaml(self) -> Dict[str, Any]:
        try:
            with open(self._config_yaml_path(), "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            return {}

    def _write_config_yaml(self, cfg: Dict[str, Any]) -> None:
        with open(self._config_yaml_path(), "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    @staticmethod
    def _voice_assistant_wanted(cfg: Dict[str, Any]) -> bool:
        g = cfg.get("gui_defaults") or {}
        return bool(g.get("voice_assistant_enabled", True))

    @staticmethod
    def _continuous_image_saving_wanted(cfg: Dict[str, Any]) -> bool:
        v = cfg.get("vlm_image_saving") or {}
        return bool(v.get("enabled", False))

    def get_dashboard_settings(self) -> Dict[str, Any]:
        """
        Read GUI dashboard settings from `config/config.yaml`.

        Returned keys:
          - trajectory_visualization_mode: "2d" | "3d" | "None"
          - vlm_enable: bool
          - keyboard_control: bool
          - save_audio_data: bool
          - segmentation_model: "fastsam" | "sam2s"
          - voice_assistant_enabled: bool (wake-word thread; gui_defaults)
          - task_confirmation_enabled: bool
          - task_confirmation_timeout_seconds: float
          - task_confirmation_on_timeout: "proceed" | "cancel"
          - voice_responses_enabled: bool
        """
        cfg_path = self._config_yaml_path()
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            cfg = {}

        # Trajectory visualization
        traj = cfg.get("trajectory_visualization") or {}
        show_2d = bool(traj.get("show_2d", False))
        show_3d = bool(traj.get("show_3d", False))
        if show_2d and not show_3d:
            traj_mode = "2d"
        elif show_3d and not show_2d:
            traj_mode = "3d"
        else:
            # Either both false or both true => treat as None for UI simplicity.
            traj_mode = "None"

        vlm_cfg = cfg.get("vlm_image_saving") or {}
        vlm_enable = bool(vlm_cfg.get("enabled", False))

        kb_cfg = cfg.get("keyboard_backdoor") or {}
        keyboard_control = bool(kb_cfg.get("enabled", True))

        save_audio_data = bool(cfg.get("save_audio_data", False))

        tc = cfg.get("task_confirmation") or {}
        task_confirmation_enabled = bool(tc.get("enabled", True))
        try:
            task_confirmation_timeout_seconds = float(tc.get("timeout_seconds", 0) or 0)
        except (TypeError, ValueError):
            task_confirmation_timeout_seconds = 0.0
        task_confirmation_on_timeout = str(tc.get("on_timeout", "proceed")).strip().lower()
        if task_confirmation_on_timeout not in ("proceed", "cancel"):
            task_confirmation_on_timeout = "proceed"

        vr = cfg.get("voice_responses") or {}
        voice_responses_enabled = bool(vr.get("enabled", True))

        gui_defaults = cfg.get("gui_defaults") or {}
        voice_assistant_enabled = bool(gui_defaults.get("voice_assistant_enabled", True))
        seg_backend = str(gui_defaults.get("segmentation_backend", self._segmentation_backend) or "").strip().lower()
        segmentation_model = "fastsam" if seg_backend == "fastsam" else "sam2s"

        return {
            "trajectory_visualization_mode": traj_mode,
            "vlm_enable": vlm_enable,
            "voice_assistant_enabled": voice_assistant_enabled,
            "keyboard_control": keyboard_control,
            "save_audio_data": save_audio_data,
            "segmentation_model": segmentation_model,
            "task_confirmation_enabled": task_confirmation_enabled,
            "task_confirmation_timeout_seconds": task_confirmation_timeout_seconds,
            "task_confirmation_on_timeout": task_confirmation_on_timeout,
            "voice_responses_enabled": voice_responses_enabled,
        }

    def apply_dashboard_settings(
        self,
        *,
        trajectory_visualization_mode: str,
        vlm_enable: bool,
        keyboard_control: bool,
        save_audio_data: bool,
        segmentation_model: str,
        task_confirmation_enabled: bool = True,
        task_confirmation_timeout_seconds: float = 0.0,
        task_confirmation_on_timeout: str = "proceed",
        voice_responses_enabled: bool = True,
        voice_assistant_enabled: bool = True,
        restart_background_services: bool = True,
    ) -> Dict[str, Any]:
        """
        Apply dashboard flags by updating `config/config.yaml` and (for some fields)
        updating live runtime objects.
        """
        cfg_path = self._config_yaml_path()
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            cfg = {}

        # Normalize trajectory mode.
        mode_norm = str(trajectory_visualization_mode or "").strip().lower()
        if mode_norm == "2d":
            show_2d, show_3d = True, False
        elif mode_norm == "3d":
            show_2d, show_3d = False, True
        else:
            show_2d, show_3d = False, False

        # Update config keys.
        cfg["save_audio_data"] = bool(save_audio_data)
        cfg["trajectory_visualization"] = cfg.get("trajectory_visualization") or {}
        cfg["trajectory_visualization"]["show_2d"] = show_2d
        cfg["trajectory_visualization"]["show_3d"] = show_3d

        cfg["vlm_image_saving"] = cfg.get("vlm_image_saving") or {}
        cfg["vlm_image_saving"]["enabled"] = bool(vlm_enable)

        cfg["keyboard_backdoor"] = cfg.get("keyboard_backdoor") or {}
        cfg["keyboard_backdoor"]["enabled"] = bool(keyboard_control)

        ot = str(task_confirmation_on_timeout or "proceed").strip().lower()
        if ot not in ("proceed", "cancel"):
            ot = "proceed"
        try:
            tsec = float(task_confirmation_timeout_seconds)
        except (TypeError, ValueError):
            tsec = 0.0
        tsec = max(0.0, min(3600.0, tsec))
        cfg["task_confirmation"] = cfg.get("task_confirmation") or {}
        cfg["task_confirmation"]["enabled"] = bool(task_confirmation_enabled)
        cfg["task_confirmation"]["timeout_seconds"] = tsec
        cfg["task_confirmation"]["on_timeout"] = ot

        cfg["voice_responses"] = cfg.get("voice_responses") or {}
        cfg["voice_responses"]["enabled"] = bool(voice_responses_enabled)

        # Segmentation model mapping.
        seg_model_norm = str(segmentation_model or "").strip().lower()
        gui_defaults = cfg.get("gui_defaults") or {}
        current_backend = str(gui_defaults.get("segmentation_backend", self._segmentation_backend) or "").strip().lower()

        if seg_model_norm == "fastsam":
            backend = "fastsam"
        else:
            # For SAM2S, preserve remote/file preference if it already exists.
            if current_backend == "sam2s_file":
                backend = "sam2s_file"
            else:
                backend = "sam2s_remote"

        cfg["gui_defaults"] = gui_defaults
        cfg["gui_defaults"]["segmentation_backend"] = backend
        cfg["gui_defaults"]["voice_assistant_enabled"] = bool(voice_assistant_enabled)

        # Persist config.
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        # Update live runtime objects (best-effort).
        try:
            if self.rt.player is not None and getattr(self.rt.player, "voice_player", None) is not None:
                self.rt.player.voice_player.save_audio_data = bool(save_audio_data)
        except Exception:
            pass
        try:
            if self.rt.player is not None and hasattr(self.rt.player, "_load_voice_responses_config"):
                self.rt.player._voice_responses_cfg = self.rt.player._load_voice_responses_config()
        except Exception:
            pass

        # Update runtime segmentation backend.
        try:
            self.set_segmentation_backend(backend)
        except Exception:
            pass

        # Sync voice / image threads to match config (no longer restart both blindly).
        if restart_background_services:
            try:
                if self.rt.initialized and self.rt.player is not None:
                    self.sync_background_services()
            except Exception:
                pass

        if self.get_status().get("state") != "error":
            self._set_state("ready", "Dashboard settings applied")
        return self.get_status()

    def _load_persisted_defaults(self) -> None:
        cfg_path = self._config_yaml_path()
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            return

        gui_cfg = cfg.get("gui_defaults", {}) or {}
        backend = str(gui_cfg.get("segmentation_backend", "")).strip().lower()
        if backend in {"sam2s_remote", "sam2s_file", "sam2s", "fastsam"}:
            self._segmentation_backend = backend

    def _lazy_import_runtime_symbols(self) -> None:
        if self._entry_symbols:
            return
        self._ensure_pycsr_importable()
        from config.camera_identity import configure_camera_calibration

        configure_camera_calibration()
        from config.runtime_options import player_opts
        from visualizer import viz
        from interaction.ui_service import UIService
        import main as main_module
        from main import (
            VisPlayer,
            moved_handle_voice_command,
            moved_voice_assistant_loop,
            node_,
        )

        self._player_opts = player_opts
        self._viz = viz
        self._ui_service_cls = UIService
        # main.py methods reference module-global `player_opts` in several places.
        # Ensure it exists when main is imported as a library (not run as __main__).
        setattr(main_module, "player_opts", player_opts)
        # Apply persisted GUI default into runtime opts before using them.
        setattr(player_opts, "segmentation_backend", self._segmentation_backend)
        self._segmentation_backend = getattr(player_opts, "segmentation_backend", self._segmentation_backend)
        self._sam2_remote_host = getattr(player_opts, "sam2_remote_host", self._sam2_remote_host)
        self._sam2_remote_port = int(getattr(player_opts, "sam2_remote_port", self._sam2_remote_port))
        self._sam2_remote_timeout_sec = float(
            getattr(player_opts, "sam2_remote_timeout_sec", self._sam2_remote_timeout_sec)
        )
        self._entry_symbols = {
            "VisPlayer": VisPlayer,
            "moved_handle_voice_command": moved_handle_voice_command,
            "moved_voice_assistant_loop": moved_voice_assistant_loop,
            "node_": node_,
        }

    def _ensure_pycsr_importable(self) -> None:
        """
        Make top-level `import PyCSR` work even when the binary is installed as
        `csrk/PyCSR*.so` under site-packages.

        The native extension must only be loaded once.  Loading the same
        binary first as ``csrk.PyCSR`` and then again as top-level ``PyCSR``
        registers pybind11 types twice and raises ``Vector is already
        registered``.  Reuse the package-loaded module when available.
        """
        try:
            import PyCSR  # noqa: F401
            return
        except Exception:
            pass

        try:
            import csrk

            package_pycsr = getattr(csrk, "PyCSR", None) or sys.modules.get("csrk.PyCSR")
            if package_pycsr is not None:
                sys.modules["PyCSR"] = package_pycsr
                return
        except Exception:
            pass

        # Prefer conda env site-packages/csrk if available.
        candidates = []
        conda_prefix = os.environ.get("CONDA_PREFIX")
        if conda_prefix:
            candidates.append(
                os.path.join(
                    conda_prefix,
                    "lib",
                    f"python{sys.version_info.major}.{sys.version_info.minor}",
                    "site-packages",
                    "csrk",
                )
            )
        # Fallback for known local setup.
        candidates.append("/home/mrc-pc/miniconda3/envs/csros_2/lib/python3.9/site-packages/csrk")
        for p in candidates:
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)

        try:
            import PyCSR  # noqa: F401
            return
        except Exception:
            pass

        # Last resort: import the package-qualified extension once, then alias
        # that exact module object for legacy top-level imports.
        try:
            import csrk.PyCSR as _pycsr  # type: ignore
            sys.modules["PyCSR"] = _pycsr
        except Exception as exc:
            raise ModuleNotFoundError("PyCSR") from exc

    def initialize(
        self,
        arm_initializer: Optional[Callable[[Any], None]] = None,
    ) -> Dict[str, Any]:
        """Initialize the hardware-facing runtime.

        Used by ``GUI_QT_English/backend/app.py:system_init`` after the Qt
        frontend requests system initialization. Creates ``VisPlayer``,
        connects selected arms, opens shared stereo streams, and starts robot
        warning monitoring. It prepares the runtime but does not start a task.
        """
        self._require_task_watchdog_idle()
        self._set_ai_control_active(False, "RuntimeManager.initialize")
        try:
            self._lazy_import_runtime_symbols()
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", "") or str(exc)
            hint = (
                "Runtime dependencies missing. "
                f"Module not found: {missing}. "
                "For this project, PyCSR/csrk must be available in this Python environment."
            )
            self._set_state("deps_missing", hint, err=str(exc))
            return self.get_status()

        # A new runtime owns a completely new camera lifecycle. Until this
        # point, stale HTTP stream requests remain blocked after kill_runtime().
        self._camera_shutdown_event.clear()

        with self.rt.lock:
            if self.rt.initialized:
                ensure_streams = True
            else:
                ensure_streams = False
            # Apply GUI-selected init arm scope before player construction.
            if not ensure_streams:
                try:
                    self._player_opts.psa_num = list(self._selected_init_arms)
                except Exception:
                    pass
                self.rt.ui_service = self._ui_service_cls(self._viz)
                vis_player_cls = self._entry_symbols["VisPlayer"]
                if arm_initializer is None:
                    self.rt.player = vis_player_cls(self._player_opts)
                else:
                    self.rt.player = vis_player_cls(
                        self._player_opts,
                        arm_initializer=arm_initializer,
                    )
                self.rt.initialized = True
                self.rt.state = "ready"
                self.rt.message = "Runtime initialized"
        if not ensure_streams:
            try:
                from config.runtime_snapshot import create_runtime_snapshot

                create_runtime_snapshot(self._player_opts)
            except Exception as exc:
                print(f"[RUNTIME_SNAPSHOT] skipped error={exc}", flush=True)
        # Keep shared camera streams owned by player so all consumers reuse them.
        self._ensure_player_camera_streams(force_reopen=False)
        self._start_robot_warning_monitoring()
        from safety.stop_observer import start as start_stop_observer
        start_stop_observer(getattr(self.rt.player, "p4", None))
        return self.get_status()

    def _ensure_player_camera_streams(
        self,
        force_reopen: bool = False,
        reopen_side: Optional[str] = None,
    ) -> None:
        if self._camera_shutdown_event.is_set():
            raise RuntimeError("Camera runtime is shutting down for cold initialization.")
        with self._camera_stream_lock:
            if self._camera_shutdown_event.is_set():
                raise RuntimeError("Camera runtime is shutting down for cold initialization.")
            self._ensure_player_camera_streams_locked(
                force_reopen=force_reopen,
                reopen_side=reopen_side,
            )

    def _ensure_player_camera_streams_locked(
        self,
        force_reopen: bool = False,
        reopen_side: Optional[str] = None,
    ) -> None:
        if self._camera_shutdown_event.is_set():
            raise RuntimeError("Camera runtime is shutting down for cold initialization.")
        if not self.rt.initialized or self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        from visual_parser.camera_utils import VideoCapture

        p = self.rt.player
        left = self.get_video_left_source()
        right = self.get_video_right_source()
        if not left or not right:
            raise RuntimeError("Camera sources are not configured")

        prev_left = getattr(p, "_shared_video_left_source", None)
        prev_right = getattr(p, "_shared_video_right_source", None)
        source_changed = str(prev_left) != str(left) or str(prev_right) != str(right)

        def capture_unhealthy(cap) -> bool:
            if cap is None:
                return True
            if bool(getattr(cap, "_released", False)):
                return True
            reader_thread = getattr(cap, "_reader_thread", None)
            if reader_thread is not None:
                try:
                    return not reader_thread.is_alive()
                except Exception:
                    return True
            raw_cap = getattr(cap, "cap", None)
            is_opened = getattr(raw_cap, "isOpened", None)
            if callable(is_opened):
                try:
                    return not bool(is_opened())
                except Exception:
                    return True
            return False

        force_reopen_attrs = {
            "left": {"cap_0"},
            "right": {"cap_2"},
        }.get(str(reopen_side or "").strip().lower(), {"cap_0", "cap_2"})
        stale_attrs = [
            attr
            for attr in ("cap_0", "cap_2")
            if (
                (force_reopen and attr in force_reopen_attrs)
                or source_changed
                or capture_unhealthy(getattr(p, attr, None))
            )
        ]
        if stale_attrs:
            for attr in stale_attrs:
                cap = getattr(p, attr, None)
                if cap is None:
                    continue
                try:
                    cap.release()
                except Exception:
                    pass
                setattr(p, attr, None)

        if getattr(p, "cap_0", None) is None:
            p.cap_0 = VideoCapture(str(left))
        if getattr(p, "cap_2", None) is None:
            p.cap_2 = VideoCapture(str(right))

        p._shared_video_left_source = str(left)
        p._shared_video_right_source = str(right)

    def set_initialization_arms(self, arms) -> Dict[str, Any]:
        valid = {"psa1", "psa2", "psa3", "psa4"}
        normalized = []
        for arm in (arms or []):
            a = str(arm).strip().lower()
            if a in valid and a not in normalized:
                normalized.append(a)
        if not normalized:
            raise ValueError("At least one valid arm must be selected from: psa1, psa2, psa3, psa4.")
        self._selected_init_arms = normalized
        if self._player_opts is not None:
            try:
                self._player_opts.psa_num = list(self._selected_init_arms)
            except Exception:
                pass
        if self.rt.initialized:
            self._set_state(
                self.rt.state,
                "Initialization arm selection updated (takes full effect after Kill Runtime + Initialize).",
            )
        else:
            self._set_state("idle", f"Initialization arm selection set: {', '.join(self._selected_init_arms)}")
        return self.get_status()

    def start_background_services(self) -> Dict[str, Any]:
        """Synchronize voice/image threads with ``config.yaml``.

        Used by the GUI background-sync endpoint and immediately after runtime
        initialization. The actual worker entry points are
        ``interaction.voice_service.voice_assistant_loop`` and
        ``interaction.image_saving_service.continuous_image_saving_loop``.
        """
        if not self.rt.initialized or self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        return self.sync_background_services()

    def _start_voice_thread_if_needed(self) -> None:
        if self.rt.voice_session_suppressed:
            return
        moved_voice_assistant_loop = self._entry_symbols["moved_voice_assistant_loop"]
        if self.rt.voice_thread is not None and self.rt.voice_thread.is_alive():
            return
        self.rt.voice_stop_event.clear()
        voice_player = getattr(self.rt.player, "voice_player", None)
        begin_audio_monitoring = getattr(voice_player, "begin_audio_input_monitoring", None)
        if callable(begin_audio_monitoring):
            begin_audio_monitoring()
        self.rt.voice_thread = threading.Thread(
            target=lambda: moved_voice_assistant_loop(
                player=self.rt.player,
                viz=self._viz,
                voice_stop_event=self.rt.voice_stop_event,
                handle_voice_command_fn=self._handle_voice_command_if_session_enabled,
            ),
            name="VoiceAssistant",
            daemon=True,
        )
        self.rt.voice_thread.start()

    def _handle_voice_command_if_session_enabled(self, text: str, *, expected_context=None):
        from safety.csrk_logger import log_action

        log_action("voice_command_received", str(text or ""), source="voice")
        if self.rt.voice_session_suppressed:
            log_action("voice_command_blocked", "voice input disabled", source="voice")
            return "unhandled", "Voice input is disabled for this session."
        moved_handle_voice_command = self._entry_symbols["moved_handle_voice_command"]
        result = moved_handle_voice_command(self.rt.player, self._viz, text, expected_context=expected_context)
        log_action("voice_command_result", str(result), source="voice")
        return result

    def _start_image_save_thread_if_needed(self) -> None:
        from interaction.image_saving_service import (
            continuous_image_saving_loop as utils_continuous_image_saving_loop,
        )

        if self.rt.image_save_thread is not None and self.rt.image_save_thread.is_alive():
            return
        self.rt.image_save_stop_event.clear()
        self.rt.image_save_pause_event.clear()
        self.rt.image_save_thread = threading.Thread(
            target=lambda: utils_continuous_image_saving_loop(
                player_opts=self._player_opts,
                stop_event=self.rt.image_save_stop_event,
                pause_event=self.rt.image_save_pause_event,
                viz=self._viz,
                config_path=os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml"),
                player_instance=self.rt.player,
            ),
            name="ImageSaving",
            daemon=True,
        )
        self.rt.image_save_thread.start()

    def stop_voice_assistant(self) -> Dict[str, Any]:
        """Stop the voice worker used by ``/api/system/stop`` and voice settings."""
        self.rt.voice_stop_event.set()
        if self.rt.voice_thread is not None:
            self.rt.voice_thread.join(timeout=5.0)
        return self.get_status()

    def stop_continuous_image_saving(self) -> Dict[str, Any]:
        self.rt.image_save_stop_event.set()
        if self.rt.image_save_thread is not None:
            self.rt.image_save_thread.join(timeout=5.0)
        return self.get_status()

    def apply_voice_assistant_enabled(self, enabled: bool) -> Dict[str, Any]:
        """Persist the voice setting and start/stop the wake-word worker.

        Called by ``GUI_QT_English/backend/app.py:system_voice_assistant``.
        This controls the configured service; session-only suppression is
        handled by ``apply_voice_assistant_session_enabled``.
        """
        with self.rt.lock:
            self.rt.voice_session_suppressed = False
        cfg = self._read_config_yaml()
        cfg["gui_defaults"] = cfg.get("gui_defaults") or {}
        cfg["gui_defaults"]["voice_assistant_enabled"] = bool(enabled)
        self._write_config_yaml(cfg)
        if not self.rt.initialized or self.rt.player is None:
            self._set_state(self.rt.state, "Voice assistant preference saved (initialize runtime to run the thread).")
            return self.get_status()
        if enabled:
            self._start_voice_thread_if_needed()
        else:
            self.stop_voice_assistant()
        return self._reconcile_background_status()

    def apply_voice_assistant_session_enabled(self, enabled: bool) -> Dict[str, Any]:
        """Start or suppress voice for this runtime without editing config.

        Called by the connectivity/degrade-recovery endpoint. It changes the
        current voice session, not the persisted dashboard preference.
        """
        with self.rt.lock:
            self.rt.voice_session_suppressed = not bool(enabled)
            if self.rt.player is not None:
                self.rt.player._voice_context_token = object()
        if not self.rt.initialized or self.rt.player is None:
            return self.get_status()
        if enabled:
            if self._voice_assistant_wanted(self._read_config_yaml()):
                self._start_voice_thread_if_needed()
        else:
            self.stop_voice_assistant()
        return self._reconcile_background_status()

    def apply_continuous_image_saving_enabled(self, enabled: bool) -> Dict[str, Any]:
        """Persist ``vlm_image_saving.enabled`` and start/stop the disk saver thread."""
        cfg = self._read_config_yaml()
        cfg["vlm_image_saving"] = cfg.get("vlm_image_saving") or {}
        cfg["vlm_image_saving"]["enabled"] = bool(enabled)
        self._write_config_yaml(cfg)
        if not self.rt.initialized or self.rt.player is None:
            self._set_state(self.rt.state, "Image saving preference saved (initialize runtime to run the thread).")
            return self.get_status()
        if enabled:
            self._start_image_save_thread_if_needed()
        else:
            self.stop_continuous_image_saving()
        return self._reconcile_background_status()

    def sync_background_services(self) -> Dict[str, Any]:
        """
        Align voice and continuous image-saving threads with ``config.yaml``.
        Each service is independent: only starts if its flag is true.
        """
        if not self.rt.initialized or self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        cfg = self._read_config_yaml()
        want_voice = self._voice_assistant_wanted(cfg) and not self.rt.voice_session_suppressed
        want_img = self._continuous_image_saving_wanted(cfg)

        if want_voice:
            self._start_voice_thread_if_needed()
        else:
            self.rt.voice_stop_event.set()
            if self.rt.voice_thread is not None:
                self.rt.voice_thread.join(timeout=5.0)

        if want_img:
            self._start_image_save_thread_if_needed()
        else:
            self.rt.image_save_stop_event.set()
            if self.rt.image_save_thread is not None:
                self.rt.image_save_thread.join(timeout=5.0)

        return self._reconcile_background_status()

    def _reconcile_background_status(self) -> Dict[str, Any]:
        time.sleep(0.2)
        cfg = self._read_config_yaml()
        want_voice = self._voice_assistant_wanted(cfg) and not self.rt.voice_session_suppressed
        want_img = self._continuous_image_saving_wanted(cfg)
        v_alive = self.rt.voice_thread is not None and self.rt.voice_thread.is_alive()
        i_alive = self.rt.image_save_thread is not None and self.rt.image_save_thread.is_alive()

        if want_voice and not v_alive:
            self._set_state("error", "Voice assistant is enabled in config but the thread is not running")
        elif want_img and not i_alive:
            self._set_state("error", "Continuous image saving is enabled in config but the thread is not running")
        else:
            bits = []
            bits.append("voice " + ("on" if v_alive else "off"))
            bits.append("image save " + ("on" if i_alive else "off"))
            self._set_state("ready", "Background: " + ", ".join(bits))
        return self.get_status()

    def stop_background_services(self) -> Dict[str, Any]:
        """Stop both voice and image-saving threads (full shutdown of background I/O)."""
        self.rt.voice_stop_event.set()
        self.rt.image_save_stop_event.set()
        if self.rt.voice_thread is not None:
            self.rt.voice_thread.join(timeout=5.0)
        if self.rt.image_save_thread is not None:
            self.rt.image_save_thread.join(timeout=5.0)
        self._set_state("ready", "Background services stopped")
        return self.get_status()

    def kill_runtime(self) -> Dict[str, Any]:
        """
        Tear down the runtime for a cold reconnect.

        Called by ``POST /api/system/kill``. Stops background services, closes
        voice/camera resources, interrupts lingering worker threads, releases
        the player, and resets the runtime state.
        """
        print("[GUI] Kill Runtime requested")
        from safety.stop_observer import stop as stop_stop_observer
        stop_stop_observer()
        session_records.close_session(self.rt.player)
        self._set_ai_control_active(False, "RuntimeManager.kill_runtime")
        # Block unhealthy-camera recovery from stale MJPEG requests throughout
        # teardown. initialize() is the only path that clears this barrier.
        self._camera_shutdown_event.set()
        # Ensure manual emergency-stop state is cleared for next init/task.
        try:
            from safety.takeover import reset_takeover_flags

            reset_takeover_flags()
        except Exception:
            pass
        # Stop background services first.
        self.stop_background_services()
        self._stop_robot_warning_monitoring()

        # Best-effort signal for task confirmation loops.
        try:
            if self.rt.player is not None:
                self.rt.player._task_cancel_event.set()
                self.rt.player._task_confirm_event.clear()
                self.rt.player._awaiting_task_confirmation = False
        except Exception:
            pass

        # Best-effort close of voice capture resources to unblock loops.
        try:
            if self.rt.player is not None and getattr(self.rt.player, "voice_player", None) is not None:
                vp = self.rt.player.voice_player
                if getattr(vp, "stream", None) is not None:
                    try:
                        vp.stream.stop_stream()
                    except Exception:
                        pass
                    try:
                        vp.stream.close()
                    except Exception:
                        pass
                    vp.stream = None
                if getattr(vp, "audio", None) is not None:
                    try:
                        vp.audio.terminate()
                    except Exception:
                        pass
        except Exception:
            pass

        # Wait briefly, then force-interrupt lingering Python threads.
        lingering = []
        for th in (self.rt.task_thread, self.rt.voice_thread, self.rt.image_save_thread):
            if th is not None and th.is_alive():
                th.join(timeout=2.0)
                if th.is_alive():
                    lingering.append(th)

        for th in lingering:
            self._force_interrupt_thread(th)

        # Atomically remove the old player from camera ownership before release.
        # A stale request can no longer recover a capture on an abandoned player.
        camera_release_errors = []
        with self._camera_stream_lock:
            with self.rt.lock:
                player_to_release = self.rt.player
                self.rt.player = None
                self.rt.initialized = False
            if player_to_release is not None:
                for attr in ("cap_0", "cap_1", "cap_2", "cap_left", "cap_right"):
                    cap = getattr(player_to_release, attr, None)
                    try:
                        setattr(player_to_release, attr, None)
                    except Exception:
                        pass
                    if cap is None:
                        continue
                    try:
                        cap.release()
                        reader_thread = getattr(cap, "_reader_thread", None)
                        if reader_thread is not None and reader_thread.is_alive():
                            raise RuntimeError(f"{attr} reader is still running")
                    except Exception as exc:
                        camera_release_errors.append(f"{attr}: {exc}")
                        print(f"[GUI_CAMERA_RELEASE] {attr} release failed: {exc}", flush=True)
        self.stop_live_preview()

        with self.rt.lock:
            self.rt.player = None
            self.rt.ui_service = None
            self.rt.initialized = False
            self.rt.current_task = None
            self.rt.task_thread = None
            self.rt.voice_thread = None
            self.rt.image_save_thread = None
            self.rt.voice_session_suppressed = False
            self.rt.state = "idle"
            self.rt.message = "Runtime killed and reset"
            self.rt.last_error = None

            # Fresh events for next initialization cycle.
            self.rt.voice_stop_event = threading.Event()
            self.rt.image_save_stop_event = threading.Event()
            self.rt.image_save_pause_event = threading.Event()

        if camera_release_errors:
            detail = "; ".join(camera_release_errors)
            self._set_state("error", f"Camera shutdown incomplete: {detail}", err=detail)
            raise RuntimeError(f"Camera shutdown incomplete; refusing reinitialization: {detail}")

        if lingering:
            print(f"[GUI] Kill Runtime completed with forced interrupt on {len(lingering)} thread(s)")
        else:
            print("[GUI] Kill Runtime completed cleanly")
        return self.get_status()

    def emergency_stop(self, source: str = "Emergency Stop button", *, include_status: bool = True) -> Dict[str, Any]:
        """Stop autonomous motion and enter the shared emergency state.

        Direct callers are ``backend/app.py:system_emergency_stop``, status
        validation when hardware takeover is detected, calibration's motion
        watchdogs, and the emergency-return cleanup path. This function sets the
        safety latch, sends ``PyCSR.E_evHold``, marks ``VisPlayer`` finished,
        cancels task confirmation, disables AI-control monitoring, and updates
        runtime state to ``emergency_stop``. It does not itself wait for the
        Python task thread; Page 9 cleanup performs that wait.
        """
        print(f"[GUI] Emergency Stop requested (source={source})")
        
        hold_sent = self._hold_active_manipulator()
        try:
            from safety.takeover import trigger_emergency_stop

            trigger_emergency_stop(source)
        except Exception as exc:
            # Even if this fails, best-effort task cancellation below may still stop motion.
            print(f"[GUI] Failed to trigger takeover emergency flag: {exc}")

        from safety.takeover import log_emergency_hold
        log_emergency_hold(source="RuntimeManager.emergency_stop" if include_status else "watchdog:task", sent=hold_sent,
                           proxy=getattr(self.rt.player, "p4", None))

        # Best-effort cancel current task loop
        try:
            if self.rt.player is not None:
                self.rt.player._finished = True
                self.rt.player._task_cancel_event.set()
                self.rt.player._task_confirm_event.clear()
                self.rt.player._awaiting_task_confirmation = False
        except Exception:
            pass

        self._set_ai_control_active(False, "RuntimeManager.emergency_stop")
        self._set_state(
            "emergency_stop",
            "Emergency stop triggered" if hold_sent else "Emergency Hold could not be sent; stopping is unconfirmed.",
            err=None if hold_sent else "Emergency Hold submission failed.",
        )
        # The task watchdog must not wait for GUI status/hardware reads after Hold.
        if not include_status:
            return {"hold_sent": hold_sent}
        return self.get_status()

    def halt_for_connectivity_failure(self, reason: str) -> Dict[str, Any]:
        """Hold the controller and cancel autonomous motion for a connection failure."""
        self._hold_active_manipulator()
        try:
            if self.rt.player is not None:
                self.rt.player._finished = True
                self.rt.player._task_cancel_event.set()
                self.rt.player._task_confirm_event.clear()
                self.rt.player._awaiting_task_confirmation = False
        except Exception:
            pass
        self._set_ai_control_active(False, "RuntimeManager.halt_for_connectivity_failure")
        self._set_state("error", str(reason), err=str(reason))
        return self.get_status()

    def _hold_active_manipulator(self) -> bool:
        """Send ``E_evHold`` directly to the PSA4 robot proxy.

        Called by ``emergency_stop`` and connectivity-failure handling so the
        controller is held immediately, without waiting for the task loop.
        """
        player = self.rt.player
        proxy = getattr(player, "p4", None) if player is not None else None
        if proxy is None:
            return False
        try:
            import PyCSR

            proxy.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evHold)
            self._held_manipulator_proxy = proxy
            print("[GUI] Emergency hold command sent to PSA4", flush=True)
            return True
        except Exception as exc:
            print(f"[GUI] Failed to send emergency hold command: {exc}", flush=True)
            return False

    def release_emergency_hold(self, fallback_proxy=None, recovery_proxies=None) -> bool:
        """Re-enable retained and explicitly scoped recovery proxies."""
        held_proxy = self._held_manipulator_proxy
        proxies = []
        candidates = [held_proxy, fallback_proxy]
        candidates.extend(recovery_proxies or [])
        for candidate in candidates:
            if candidate is not None and not any(candidate is proxy for proxy in proxies):
                proxies.append(candidate)
        if not proxies:
            return False
        try:
            import PyCSR

            for proxy in proxies:
                proxy.send_command(PyCSR.ENUM_BT_EVENT_REQ.E_evActive)
        except Exception as exc:
            raise RuntimeError(f"Failed to release controller emergency hold: {exc}") from exc
        if held_proxy is not None and any(held_proxy is proxy for proxy in proxies):
            self._held_manipulator_proxy = None
        print(
            f"[GUI] Emergency hold released; activated {len(proxies)} manipulator(s)",
            flush=True,
        )
        return True

    def recover_from_emergency(self, recovery_proxies=None) -> bool:
        """Release robot holds and clear safety/task latches after an e-stop.

        Called by ``backend/app.py:_prepare_emergency_stop_return`` after the
        task thread has stopped. It reactivates explicitly scoped proxies,
        resets takeover flags, and clears task cancellation state for a later
        operation. It does not resume the interrupted task or an interrupted
        arm reset; reset abort stays latched until the next intentional reset.
        """
        self._require_task_watchdog_idle()
        hold_released = self.release_emergency_hold(recovery_proxies=recovery_proxies)
        self._set_ai_control_active(False, "RuntimeManager.recover_from_emergency")
        try:
            from safety.takeover import reset_takeover_flags

            reset_takeover_flags(
                preserve_camera_angle_baseline=True,
                preserve_calibrated_rcm_positions=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to reset takeover state during emergency recovery: {exc}") from exc

        player = self.rt.player
        if player is not None:
            for event_name in ("_task_cancel_event", "_task_confirm_event"):
                event = getattr(player, event_name, None)
                clear_event = getattr(event, "clear", None)
                if callable(clear_event):
                    clear_event()
            player._finished = False
            player._awaiting_task_confirmation = False
            player._tissue_directional_voice_control_active = False
        self.clear_robot_warning()
        return hold_released

    def clear_robot_warning(self) -> None:
        """Acknowledge the latest CSR warning so GUI polls do not replay it."""
        with self._robot_warning_lock:
            self._latest_robot_warning = {
                "active": False,
                "arm_id": None,
                "code": None,
                "reason": None,
                "received_at": 0.0,
            }
        player = self.rt.player
        manipulator = getattr(player, "manipulator", None) if player is not None else None
        warning_event = getattr(manipulator, "joint_limit_warning_event", None)
        if warning_event is not None:
            warning_event.clear()
            manipulator.joint_limit_warning_reason = None

    def get_robot_warning(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of the latest CSR warning."""
        with self._robot_warning_lock:
            return dict(self._latest_robot_warning)

    def get_motion_robot_warning(self, arm_id: str) -> Dict[str, Any]:
        """Last CSR event per arm, independent of whether its dialog was closed."""
        with self._robot_warning_lock:
            return dict(self._motion_robot_warnings.get(str(arm_id).lower(), {}))

    def has_emergency_hold(self) -> bool:
        """Return whether a safety Hold remains to be released during recovery."""
        return self._held_manipulator_proxy is not None

    def start_live_preview(self) -> Dict[str, Any]:
        """
        Mark preview state as running and ensure shared player streams exist.
        """
        self._ensure_player_camera_streams(force_reopen=False)
        with self._preview_lock:
            self._preview_running = True
        self._set_state("ready", "Live preview started")
        return self.get_status()

    def stop_live_preview(self) -> Dict[str, Any]:
        """Stop the GUI live-preview flag without tearing down CSR."""
        with self._preview_lock:
            self._preview_running = False
        if self.rt.state != "error":
            self._set_state("idle" if not self.rt.initialized else "ready", "Live preview stopped")
        return self.get_status()

    def release_camera_streams(self) -> Dict[str, Any]:
        """
        Best-effort manual release of any camera streams/captures.
        Useful if a visualization dialog was closed and /dev/video* stays occupied.
        """
        # Release runtime-managed preview capture.
        try:
            self.stop_live_preview()
        except Exception:
            pass

        # Release player-owned captures (names vary across versions).
        try:
            p = self.rt.player
            if p is not None:
                for attr in ("cap_0", "cap_1", "cap_2", "cap_left", "cap_right"):
                    cap = getattr(p, attr, None)
                    if cap is None:
                        continue
                    try:
                        cap.release()
                    except Exception:
                        pass
                    try:
                        setattr(p, attr, None)
                    except Exception:
                        pass
        except Exception:
            pass

        # Calibration module may have windows/hooks; close hook dialog if present.
        try:
            from interaction import calibration_runtime as _calib_rt

            close_obj = getattr(_calib_rt, "CALIBRATION_UI_HOOK", None)
            if close_obj is not None:
                try:
                    close_fn = getattr(close_obj, "close", None)
                    if callable(close_fn):
                        close_fn()
                except Exception:
                    pass
        except Exception:
            pass

        self._set_state("ready" if self.rt.initialized else "idle", "Camera streams released (manual)")
        return self.get_status()

    def get_video_left_source(self):
        """Return the configured left camera source."""
        return LEFT_CAMERA_SOURCE

    def get_video_right_source(self):
        return RIGHT_CAMERA_SOURCE

    def list_video_devices(self):
        dev_dir = "/dev"
        items = []
        try:
            for name in sorted(os.listdir(dev_dir)):
                if name.startswith("video"):
                    full = os.path.join(dev_dir, name)
                    if os.path.exists(full):
                        items.append(full)
        except Exception:
            pass
        return items

    def set_camera_sources(self, left_source: str, right_source: str) -> Dict[str, Any]:
        left = str(left_source).strip()
        right = str(right_source).strip()
        self._video_left_override = left or None
        self._video_right_override = right or None

        if self._player_opts is not None:
            try:
                if self._video_left_override is not None:
                    self._player_opts.video_left = self._video_left_override
                if self._video_right_override is not None:
                    self._player_opts.video_right = self._video_right_override
            except Exception:
                pass
        if self.rt.player is not None:
            try:
                if self._video_left_override is not None:
                    self.rt.player.player_opts.video_left = self._video_left_override
                if self._video_right_override is not None:
                    self.rt.player.player_opts.video_right = self._video_right_override
            except Exception:
                pass
            self._ensure_player_camera_streams(force_reopen=True)

        self._set_state("ready", f"Camera sources set: left={left}, right={right}")
        return self.get_status()

    def list_tool_offset_tasks(self):
        self._lazy_import_runtime_symbols()
        tool_offset = getattr(self._player_opts, "tool_offset", {}) if self._player_opts is not None else {}
        tasks = []
        for k, v in tool_offset.items():
            if isinstance(v, (list, tuple)) and len(v) == 3:
                tasks.append(str(k))
        return sorted(tasks)

    def get_tool_offset(self, task_name: str) -> Dict[str, Any]:
        self._lazy_import_runtime_symbols()
        if self._player_opts is None:
            raise RuntimeError("Runtime options are not loaded")
        tool_offset = getattr(self._player_opts, "tool_offset", {})
        if task_name not in tool_offset:
            raise KeyError(f"Task '{task_name}' not found in tool_offset")
        v = tool_offset[task_name]
        if not (isinstance(v, (list, tuple)) and len(v) == 3):
            raise ValueError(f"Task '{task_name}' tool_offset is not 3D vector")
        return {"task": task_name, "x": float(v[0]), "y": float(v[1]), "z": float(v[2])}

    def set_tool_offset(self, task_name: str, x: float, y: float, z: float, *, persist: bool = False) -> Dict[str, Any]:
        self._lazy_import_runtime_symbols()
        if self._player_opts is None:
            raise RuntimeError("Runtime options are not loaded")

        vec = [float(x), float(y), float(z)]
        tool_offset = getattr(self._player_opts, "tool_offset", {})
        if task_name not in tool_offset:
            raise KeyError(f"Task '{task_name}' not found in tool_offset")
        tool_offset[task_name] = vec

        if self.rt.player is not None:
            try:
                self.rt.player.player_opts.tool_offset[task_name] = vec
            except Exception:
                pass

        if persist:
            self._save_tool_offset_to_runtime_options(task_name, vec)
            self._set_state("ready", f"Saved tool_offset[{task_name}] to runtime_options.py")
        else:
            self._set_state("ready", f"Updated tool_offset[{task_name}] for current session")
        return self.get_status()

    def _save_tool_offset_to_runtime_options(self, task_name: str, vec) -> None:
        cfg_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config", "runtime_options.py"))
        with open(cfg_path, "r", encoding="utf-8") as f:
            text = f.read()

        pattern = rf'("{re.escape(task_name)}"\s*:\s*)\[[^\]]*\]'
        repl = rf'\1[{vec[0]:.6f}, {vec[1]:.6f}, {vec[2]:.6f}]'
        new_text, n = re.subn(pattern, repl, text, count=1)
        if n == 0:
            raise RuntimeError(f"Could not locate tool_offset entry for task '{task_name}' in runtime_options.py")

        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(new_text)

    def _force_interrupt_thread(self, th: threading.Thread) -> None:
        """
        Last-resort interruption for Python threads that ignore stop signals.
        Raises SystemExit in target thread via CPython C-API.
        """
        if th is None or not th.is_alive():
            return
        ident = th.ident
        if ident is None:
            return
        try:
            res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(ident), ctypes.py_object(SystemExit)
            )
            if res > 1:
                # Roll back if multiple threads were affected unexpectedly.
                ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(ident), None)
        except Exception:
            pass

    def _apply_task_mapping(self, task_name: str) -> str:
        """
        Desktop Phase A and this API surface intentionally match the classic CLI task menu (1–4):
        aspiration, gauze, tissue_demo, vessel.

        Not started via GUI/API here: needle, gauze_demo, tissue_1, tissue_2 (still in runtime_options
        for other entry points). Tooltip / tool tracking (CLI choice 6) is not wired to Phase A.
        """
        task_name = task_name.strip().lower()
        aliases = {"tissue": "tissue_demo"}
        mapped = aliases.get(task_name, task_name)
        valid = {"aspiration", "gauze", "tissue_demo", "vessel"}
        if mapped not in valid:
            raise ValueError(f"Unsupported task: {task_name}")
        return mapped

    def _select_active_task_arm(self) -> str:
        """Use PSA4 as the only AI-controlled task arm."""
        arm_connection = self._collect_arm_connection_status()
        selected = [str(a).strip().lower() for a in (self._selected_init_arms or [])]
        if "psa4" in selected and bool(arm_connection.get("psa4", False)):
            return "psa4"
        raise RuntimeError(
            "PSA4 is the only AI-controlled task arm and is not connected."
        )

    def _ensure_task_segmentation_backend_available(self) -> Optional[str]:
        """
        Avoid failing task initialization with socket ECONNREFUSED when the GUI
        is set to SAM2S remote but the SAM2S server is not running.
        """
        backend = str(self._segmentation_backend or "").strip().lower()
        if backend != "sam2s_remote":
            return None
        if self.ping_sam2s_remote().get("ok"):
            return None
        self.set_segmentation_backend("fastsam")
        return (
            f"SAM2S remote socket is not reachable at {self._sam2_remote_host}:{self._sam2_remote_port}; "
            "using FastSAM for this task."
        )

    @task_transition()
    def start_task(self, task_name: str) -> Dict[str, Any]:
        """Start a validated task worker.

        Called by ``backend/app.py:task_start`` after task selection and target
        submission. It maps the task name, clears stale takeover flags, and
        starts ``_run_task`` on the runtime task thread.
        """
        if not self.rt.initialized or self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        self._require_task_watchdog_idle()
        self._set_ai_control_active(False, "RuntimeManager.start_task")
        # Clear any previous takeover/emergency flags for a new operation.
        try:
            from safety.takeover import reset_takeover_flags

            reset_takeover_flags(
                preserve_camera_angle_baseline=True,
                preserve_calibrated_rcm_positions=True,
            )
        except Exception:
            pass
        with self.rt.lock:
            if self.rt.task_thread is not None and self.rt.task_thread.is_alive():
                raise RuntimeError("A task is already running")
            cancel_event = getattr(self.rt.player, "_task_cancel_event", None)
            if cancel_event is not None:
                cancel_event.clear()
            mapped_task = self._apply_task_mapping(task_name)
            self.rt.current_task = mapped_task
            self.rt.task_thread = threading.Thread(
                target=self._run_task,
                args=(mapped_task,),
                daemon=True,
                name=f"Task-{mapped_task}",
            )
            self.rt.task_thread.start()
        return self.get_status()

    def run_task_blocking(self, task_name: str) -> Dict[str, Any]:
        """
        Run task in caller thread (useful when caller provides its own thread model,
        e.g., Qt QThread in desktop app).
        """
        with task_transition():
            if not self.rt.initialized or self.rt.player is None:
                raise RuntimeError("Runtime is not initialized")
            self._require_task_watchdog_idle()
            self._set_ai_control_active(False, "RuntimeManager.run_task_blocking")
            # Clear any previous takeover/emergency flags for a new operation.
            try:
                from safety.takeover import reset_takeover_flags

                reset_takeover_flags(
                    preserve_camera_angle_baseline=True,
                    preserve_calibrated_rcm_positions=True,
                )
            except Exception:
                pass
            with self.rt.lock:
                if self.rt.current_task is not None:
                    raise RuntimeError("A task is already running")
                cancel_event = getattr(self.rt.player, "_task_cancel_event", None)
                if cancel_event is not None:
                    cancel_event.clear()
                mapped_task = self._apply_task_mapping(task_name)
                self.rt.current_task = mapped_task
        self._run_task(mapped_task)
        return self.get_status()

    def _require_task_watchdog_idle(self) -> None:
        watchdog = getattr(self, "_task_watchdog", None)
        if watchdog is not None and watchdog.is_alive():
            raise RuntimeError("Task stop watchdog is still active; wait for task cleanup, then retry.")

    def _run_task(self, task_name: str) -> None:
        """Execute one task from initialization through manipulation.

        Started only by ``start_task`` (or called directly by
        ``run_task_blocking``). It calls ``VisPlayer.init_run``, enables
        AI-control monitoring, runs task policy/manipulation, records
        ``task_status_flags``, and disables AI control in ``finally``.
        """
        assert self.rt.player is not None
        session_records.close_session(self.rt.player, "superseded_by_new_task")
        print(f"[GUI_TASK] Starting task function: {task_name}", flush=True)
        mark_task_started(task_name, source="RuntimeManager._run_task")
        task_watchdog = None
        init_in_progress = True
        try:
            self._set_state("running_task", f"Running task: {task_name}")
            self.rt.image_save_pause_event.set()
            time.sleep(0.2)
            ### check if the fastsam backend is available
            segmentation_note = self._ensure_task_segmentation_backend_available()
            if segmentation_note:
                self._set_state("running_task", f"{segmentation_note} Running task: {task_name}")

            p = self.rt.player
            p._tissue_lift_voice_handoff = False
            p._tissue_lift_started = False
            p.player_opts.task = task_name
            p.task = task_name
            p.threshold = p.player_opts.threshold.get(task_name, p.player_opts.threshold.get("vessel", 0.01))
            # Use a local active arm for this task without mutating global psa_num,
            # so multi-arm startup (init_all_arms) still sees the full list.
            active_arm_id = self._select_active_task_arm()
            session_records.start_session(p, task_name, active_arm_id)

            print(f"[GUI_TASK] init_run starting: task={task_name}, arm={active_arm_id}", flush=True)
            # Point selection blocks inside init_run(). It is not autonomous motion,
            # but takeover signals must still stop the active task and route to Page 9.
            try:
                from robot.manipulator_core import supervisor

                supervisor.read_system_state()
            except Exception as exc:
                print(f"[GUI_TASK] Point-selection safety state refresh failed: {exc}", flush=True)
            self._set_takeover_monitoring_active(
                True,
                "RuntimeManager._run_task.point_selection",
            )
            ### we navigate to the task initialization here.
            init_result = p.init_run(active_arm_id)
            init_in_progress = False
            if init_result is None:
                print(f"[GUI_TASK] init_run cancelled: task={task_name}", flush=True)
                with self.rt.lock:
                    # Preview cancellation also wakes on emergency/takeover.
                    # Preserve that stop and let the handler below record it.
                    if self._takeover_interruption_reason() is not None:
                        raise RuntimeError("Task interrupted by emergency stop during initialization.")
                    if self.rt.state == "running_task":
                        self.rt.state = "ready"
                        self.rt.message = "Task initialization cancelled"
                        self.rt.last_error = None
                return

            self._set_ai_control_active(True, "RuntimeManager._run_task.run_step")
            if task_name in {"vessel", "tissue_demo"}:
                from safety.takeover import get_takeover_flags_status

                motion_started_at = time.monotonic()
                task_watchdog = TaskStopWatchdog(
                    get_takeover_flags_status,
                    lambda reason: self.emergency_stop(
                        source=f"Task watchdog: {reason}", include_status=False,
                    )["hold_sent"],
                    stop_reason_check=lambda: csr_stop_reason(
                        self.get_motion_robot_warning(active_arm_id), active_arm_id, motion_started_at,
                    ),
                )
                self._task_watchdog = task_watchdog
                task_watchdog.start()
            if task_name == "vessel":
                # Vessel: plan clip/pre-grasp first, then run_step inside
                # run_vessel_clip_corrected toward the pre-grasp goal.
                print(f"[GUI_TASK] vessel plan→policy→servo starting: task={task_name}", flush=True)
                from tasks.vessel import execute as execute_vessel
                from utils.tool_offsets import read_installed_psa4_tool_type

                tool_offset, offset_key, tool_type = resolve_task_tool_offset(
                    p.player_opts,
                    task_name=task_name,
                    tool_type=read_installed_psa4_tool_type(),
                )
                print(
                    f"[GUI_TASK] vessel toolType={tool_type} offset_key={offset_key} "
                    f"offset={list(tool_offset)}",
                    flush=True,
                )
                session_records.record(p, "trajectory/execution_tool", tool_type=tool_type,
                                       offset_key=offset_key, tool_offset=tool_offset)
                depth = getattr(p, "depth_img", None)
                if depth is None:
                    raise RuntimeError("Vessel task requires depth_img from init_run.")
                seg = np.zeros(depth.shape[:2], dtype=int)
                mark_manipulation_sequence(
                    task_name,
                    "started",
                    source="RuntimeManager._run_task.vessel",
                )
                p.manipulator.start_trajectory_recording()
                manipulation_success = False
                try:
                    manipulation_success = bool(
                        execute_vessel(p, seg, step_num=10, tool_offset=tool_offset)
                    )
                finally:
                    try:
                        p.manipulator.stop_trajectory_recording()
                    finally:
                        mark_manipulation_sequence(
                            task_name,
                            "completed" if manipulation_success else "aborted",
                            source="RuntimeManager._run_task.vessel",
                        )
                if not manipulation_success:
                    raise RuntimeError("Vessel clip sequence aborted.")
            elif task_name == "tissue_demo":
                # Tissue: plan grasp/pre-grasp first, then run_step inside
                # run_tissue_grasp_corrected toward the pre-grasp goal.
                print(f"[GUI_TASK] tissue plan→policy→servo starting: task={task_name}", flush=True)
                from tasks.tissue import execute as execute_tissue

                tool_offset = p.player_opts.tool_offset[task_name]
                session_records.record(p, "trajectory/execution_tool", tool_type=None,
                                       offset_key=task_name, tool_offset=tool_offset)
                depth = getattr(p, "depth_img", None)
                if depth is None:
                    raise RuntimeError("Tissue task requires depth_img from init_run.")
                seg = np.zeros(depth.shape[:2], dtype=int)
                mark_manipulation_sequence(
                    task_name,
                    "started",
                    source="RuntimeManager._run_task.tissue",
                )
                p.manipulator.start_trajectory_recording()
                manipulation_success = False
                try:
                    manipulation_success = bool(
                        execute_tissue(p, depth, seg, step_num=10, tool_offset=tool_offset)
                    )
                finally:
                    try:
                        p.manipulator.stop_trajectory_recording()
                    finally:
                        mark_manipulation_sequence(
                            task_name,
                            "completed" if manipulation_success else "aborted",
                            source="RuntimeManager._run_task.tissue",
                        )
                if not manipulation_success:
                    raise RuntimeError("Tissue retraction sequence aborted.")
            else:
                print(f"[GUI_TASK] run_step loop starting: task={task_name}", flush=True)
                finished = False
                while not finished:
                    finished = p.run_step()
            if task_watchdog is not None:
                task_watchdog.check()
            takeover_reason = self._takeover_interruption_reason()
            if task_name == "tissue_demo" and getattr(p, "_tissue_lift_started", False) and takeover_reason:
                p._tissue_lift_voice_handoff = True
                if str(getattr(self.rt, "state", "")) != "emergency_stop":
                    self.emergency_stop(source=takeover_reason, include_status=False)
            lift_voice_handoff = bool(getattr(p, "_tissue_lift_voice_handoff", False))
            if not lift_voice_handoff and takeover_reason:
                raise RuntimeError("Task interrupted by emergency stop.")
            print(f"[GUI_TASK] Task execution completed: task={task_name}", flush=True)
            with self.rt.lock:
                self.rt.last_completed_task = task_name
                self.rt.last_completed_task_at = time.time()
            mark_task_completed(task_name, source="RuntimeManager._run_task")
            if not lift_voice_handoff:
                self._set_state("ready", f"Task completed: {task_name}")
        except Exception as exc:
            if task_watchdog is not None:
                task_watchdog.check()
            takeover_reason = self._takeover_interruption_reason()
            if takeover_reason is not None:
                if str(getattr(self.rt, "state", "")) != "emergency_stop":
                    self.emergency_stop(source=takeover_reason, include_status=False)
                print(
                    f"[GUI_TASK] Task cancelled by emergency/takeover: "
                    f"task={task_name}, reason={takeover_reason}",
                    flush=True,
                )
                mark_task_cancelled(
                    task_name,
                    source="RuntimeManager._run_task.takeover",
                )
                return
            if init_in_progress and self.rt.player._task_cancel_event.is_set():
                mark_task_cancelled(task_name, source="RuntimeManager._run_task.initialization_cancel")
                with self.rt.lock:
                    if self.rt.state == "running_task":
                        self.rt.state = "ready"
                        self.rt.message = "Task initialization cancelled"
                        self.rt.last_error = None
                return
            print(f"[GUI_TASK] Task failed: task={task_name}, error={exc}", flush=True)
            mark_task_failed(task_name, exc, source="RuntimeManager._run_task")
            self._set_state("error", "Task failed", err=str(exc))
        finally:
            if task_watchdog is not None and not task_watchdog.close():
                print("[TASK_WATCHDOG] Stop handler still running; emergency recovery remains blocked.", flush=True)
            print(f"[GUI_TASK] Task cleanup entering: task={task_name}", flush=True)
            session_records.task_finished(self.rt.player)
            self._set_ai_control_active(False, "RuntimeManager._run_task.finally")
            self.rt.image_save_pause_event.clear()
            print(f"[GUI_TASK] Task cleanup finished: task={task_name}", flush=True)
            with self.rt.lock:
                if self.rt.task_thread is threading.current_thread():
                    self.rt.current_task = None
                    self.rt.task_thread = None

    def _takeover_interruption_reason(self) -> Optional[str]:
        """Classify latched surgeon control as cancellation at the task boundary."""
        from safety.motion_watchdog import takeover_stop_reason

        if str(getattr(self.rt, "state", "")) == "emergency_stop":
            return "Emergency stop is active."
        try:
            from safety.takeover import get_takeover_flags_status

            flags = get_takeover_flags_status() or {}
        except Exception:
            return None
        return takeover_stop_reason(flags)

    def set_segmentation_backend(self, backend: str) -> Dict[str, Any]:
        backend_norm = backend.strip().lower()
        valid = {"sam2s_remote", "sam2s_file", "sam2s", "fastsam"}
        if backend_norm not in valid:
            raise ValueError(f"Invalid segmentation backend: {backend}")
        self._segmentation_backend = backend_norm
        if self._player_opts is not None:
            self._player_opts.segmentation_backend = backend_norm
        if self.rt.player is not None:
            try:
                self.rt.player.player_opts.segmentation_backend = backend_norm
            except Exception:
                pass
        return self.get_status()

    def save_segmentation_backend_default(self) -> Dict[str, Any]:
        cfg_path = self._config_yaml_path()
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            cfg = {}

        gui_cfg = cfg.get("gui_defaults", {}) or {}
        gui_cfg["segmentation_backend"] = self._segmentation_backend
        cfg["gui_defaults"] = gui_cfg

        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        self._set_state("ready", f"Saved default segmentation backend: {self._segmentation_backend}")
        return self.get_status()

    def ping_sam2s_remote(self) -> Dict[str, Any]:
        host = self._sam2_remote_host
        port = self._sam2_remote_port
        timeout_sec = self._sam2_remote_timeout_sec
        client = Sam2sRemoteClient(host, port, timeout_sec=timeout_sec)
        ok = client.ping()
        return {"ok": ok, "host": host, "port": port}

    def confirm_task(self) -> Dict[str, Any]:
        """Page 7 GUI confirm: set player._task_confirm_event for confirm_execution."""
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        from interaction.voice_service import confirm_task_once

        confirm_task_once(self.rt.player)
        return self.get_status()

    def cancel_task(self) -> Dict[str, Any]:
        """Signal VisPlayer._task_cancel_event so init_run / confirm wait abort."""
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        self.rt.player._task_cancel_event.set()
        return self.get_status()

    def check_wake_word_once(self) -> Dict[str, Any]:
        """Page 1: one wake-word listen for 'Hey SurRoL'."""
        if self.rt.voice_session_suppressed:
            return {
                "ok": False,
                "session_suppressed": True,
                "message": "Voice input is disabled for this session.",
            }
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        vp = getattr(self.rt.player, "voice_player", None)
        if vp is None:
            raise RuntimeError("Voice player is not available")
        # If background voice loop is active, it may consume the same mic stream.
        # Pause it for an isolated wake-word check, then restore it afterwards.
        resume_voice_thread = bool(self.rt.voice_thread and self.rt.voice_thread.is_alive())
        if resume_voice_thread:
            try:
                self.stop_voice_assistant()
            except Exception:
                pass
        try:
            vp.load_oow_model()
        except Exception:
            pass
        # Reset/reopen wake stream to avoid stale/contended mic handles.
        try:
            if hasattr(vp, "_release_wake_stream"):
                vp._release_wake_stream()
        except Exception:
            pass

        import time

        deadline_s = 3.5
        attempts = 0
        detected = False
        start_t = time.monotonic()
        while time.monotonic() - start_t < deadline_s:
            attempts += 1
            if bool(vp._detect_wake_word()):
                detected = True
                break
            time.sleep(0.01)

        # Clean release so subsequent checks/threads can acquire mic cleanly.
        try:
            if hasattr(vp, "_release_wake_stream"):
                vp._release_wake_stream()
        except Exception:
            pass

        if resume_voice_thread:
            try:
                self._start_voice_thread_if_needed()
            except Exception:
                pass

        return {
            "ok": detected,
            "attempts": attempts,
            "window_seconds": deadline_s,
            "message": "Wake word detected." if detected else "Wake word not detected within check window.",
        }

    def check_command_parse_once(self) -> Dict[str, Any]:
        if self.rt.voice_session_suppressed:
            return {
                "ok": False,
                "recognized_text": "",
                "session_suppressed": True,
                "message": "Voice input is disabled for this session.",
            }
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        vp = getattr(self.rt.player, "voice_player", None)
        if vp is None:
            raise RuntimeError("Voice player is not available")
        # If background voice loop is active, pause it for an isolated command check.
        resume_voice_thread = bool(self.rt.voice_thread and self.rt.voice_thread.is_alive())
        if resume_voice_thread:
            try:
                self.stop_voice_assistant()
            except Exception:
                pass
        # Reset/reopen command stream to avoid stale/contended mic handles
        # across repeated checks.
        try:
            if getattr(vp, "stream", None) is not None:
                try:
                    vp.stream.stop_stream()
                except Exception:
                    pass
                try:
                    vp.stream.close()
                except Exception:
                    pass
                vp.stream = None
        except Exception:
            pass
        result = vp._listen_for_command()
        # Clean release so next checks start from a fresh stream.
        try:
            if getattr(vp, "stream", None) is not None:
                try:
                    vp.stream.stop_stream()
                except Exception:
                    pass
                try:
                    vp.stream.close()
                except Exception:
                    pass
                vp.stream = None
        except Exception:
            pass
        if resume_voice_thread:
            try:
                self._start_voice_thread_if_needed()
            except Exception:
                pass
        if not result:
            return {"ok": False, "recognized_text": ""}
        command_text, _audio = result
        parsed = self._is_command_parsable_no_motion(
            command_text,
            bool(getattr(self.rt.player, "_awaiting_task_confirmation", False)),
        )
        return {"ok": bool(parsed), "recognized_text": str(command_text or "")}

    def run_calibration(self) -> Dict[str, Any]:
        """Start the legacy menu-based calibration worker.

        Used by the older GUI/backend calibration route. The current Qt
        prompt-auto route uses backend calibration helpers directly, while
        this method delegates to ``menu_service`` and
        ``calibration_runtime.test_calibration_realtime_readapi_n``.
        """
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        from interaction.menu_service import handle_choice_6_calibration
        from interaction.calibration_runtime import test_calibration_realtime_readapi_n
        from interaction.config_persistence import save_kinematic_offset_to_config

        threading.Thread(
            target=lambda: handle_choice_6_calibration(
                self.rt.player,
                self._viz,
                self.rt.image_save_pause_event,
                test_calibration_realtime_readapi_n,
                save_kinematic_offset_to_config,
            ),
            daemon=True,
            name="CalibrationMode",
        ).start()
        self._set_state("busy", "Calibration started")
        return self.get_status()

    def run_calibration_blocking(self) -> Dict[str, Any]:
        """
        Blocking variant of menu option 6 calibration.
        Intended to be run under a GUI-controlled QThread with input bridging.
        """
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        from interaction.menu_service import handle_choice_6_calibration
        from interaction.calibration_runtime import test_calibration_realtime_readapi_n
        from interaction.config_persistence import save_kinematic_offset_to_config

        self._set_state("busy", "Calibration running (blocking)")
        handle_choice_6_calibration(
            self.rt.player,
            self._viz,
            self.rt.image_save_pause_event,
            test_calibration_realtime_readapi_n,
            save_kinematic_offset_to_config,
        )
        self._set_state("ready", "Calibration finished")
        return self.get_status()

    def read_pose(self) -> Dict[str, Any]:
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        from interaction.menu_service import handle_choice_8_read_pose
        from interaction.config_persistence import read_current_tool_pose

        threading.Thread(
            target=lambda: handle_choice_8_read_pose(
                self.rt.player, self._viz, read_current_tool_pose, self._entry_symbols["node_"]
            ),
            daemon=True,
            name="ReadPose",
        ).start()
        self._set_state("busy", "Read pose requested")
        return self.get_status()

    def run_center_calibration(self) -> Dict[str, Any]:
        """Start the menu option 9 center-calibration worker.

        Called by legacy/desktop calibration controls and delegates the actual
        pose and offset work to ``interaction.calibration_runtime``.
        """
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        from interaction.menu_service import handle_choice_9_calibration_center
        from interaction.calibration_runtime import test_calibration_realtime_readapi_n
        from interaction.config_persistence import save_kinematic_offset_to_config

        threading.Thread(
            target=lambda: handle_choice_9_calibration_center(
                self.rt.player,
                self._viz,
                self.rt.image_save_pause_event,
                test_calibration_realtime_readapi_n,
                save_kinematic_offset_to_config,
            ),
            daemon=True,
            name="CenterCalibration",
        ).start()
        self._set_state("busy", "Center calibration started")
        return self.get_status()

    def run_center_calibration_blocking(self) -> Dict[str, Any]:
        """
        Blocking variant of menu option 9 calibration (includes auto-centering).
        Intended to be run under a GUI-controlled QThread with input bridging.
        """
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        from interaction.menu_service import handle_choice_9_calibration_center
        from interaction.calibration_runtime import test_calibration_realtime_readapi_n
        from interaction.config_persistence import save_kinematic_offset_to_config

        self._set_state("busy", "Center calibration running (blocking)")
        handle_choice_9_calibration_center(
            self.rt.player,
            self._viz,
            self.rt.image_save_pause_event,
            test_calibration_realtime_readapi_n,
            save_kinematic_offset_to_config,
        )
        self._set_state("ready", "Center calibration finished")
        return self.get_status()

    def wait_for_arm_reset_idle(self, timeout_sec: float = 2.0) -> bool:
        """Wait until an in-flight GUI/voice arm reset has exited after abort."""
        from safety.arm_reset_guard import wait_for_arm_reset_idle

        return wait_for_arm_reset_idle(timeout_sec)

    @arm_reset_operation()
    def reset_arm(self) -> Dict[str, Any]:
        """Perform the normal post-task arm reset.

        Called by the completed-task reset endpoint, generic reset endpoint,
        and GUI-mediated voice command ``reset arm``. Tissue opens the jaw in
        place; vessel-style tasks replay the recorded raw command trajectory
        backward. Emergency stop aborts remaining waypoints; recovery must not
        resume this motion.
        """
        if self.rt.player is None:
            raise RuntimeError("Runtime is not initialized")
        from safety.takeover import clear_reset_motion_abort, is_reset_motion_aborted

        clear_reset_motion_abort()
        self._arm_reset_idle.clear()
        p = self.rt.player
        reset_record_error = None
        session_records.record(p, "event", event="reset_started", stage="reset")
        try:
            # Tissue retraction behavior: only open jaw in place (do not move back).
            if getattr(p, "task", None) in ("tissue_demo", "tissue_1"):
                proxy = None
                try:
                    proxy = p.voice_player.get_proxy_by_id("psa4")
                except Exception:
                    proxy = None
                if proxy is None:
                    raise RuntimeError("Unable to locate arm proxy for tissue reset.")
                current_pose = read_command_cp(proxy)
                # read_command_cp and the move dispatcher follow the same flag.
                move_cp_limited(
                    proxy,
                    current_pose,
                    acc=1.0,
                    duration=1.0,
                    jaw=0.65,
                    cancel_check=is_reset_motion_aborted,
                )
                if is_reset_motion_aborted():
                    raise RuntimeError("Arm reset aborted by emergency stop.")
                self._set_state("ready", "Tissue reset complete (jaw opened in place)")
                return self.get_status()

            if hasattr(p, "manipulator") and p.manipulator is not None:
                reset_success = p.manipulator.replay_trajectory_backward(
                    acc=1.0,
                    duration_per_step=1.5,
                    open_jaw_first=True,
                )
                if not reset_success:
                    if is_reset_motion_aborted():
                        raise RuntimeError("Arm reset aborted by emergency stop.")
                    raise RuntimeError("Recorded Cartesian reset failed; no alternate reset motion was started.")
                self._set_state("ready", "Arm reset complete")
                return self.get_status()

            # Fallback: if no manipulator yet, move proxy to stored initial pose if present.
            proxy = None
            try:
                proxy = p.voice_player.get_proxy_by_id("psa4")
            except Exception:
                proxy = None

            if proxy is not None and hasattr(p, "initial_pose") and p.initial_pose is not None:
                move_cp_limited(
                    proxy,
                    p.initial_pose,
                    acc=1.0,
                    duration=2.0,
                    jaw=0.5,
                    cancel_check=is_reset_motion_aborted,
                )
                if is_reset_motion_aborted():
                    raise RuntimeError("Arm reset aborted by emergency stop.")
                self._set_state("ready", "Arm reset to initial pose")
                return self.get_status()

            raise RuntimeError("No available reset path yet (run a task first).")
        except Exception as exc:
            reset_record_error = str(exc)
            if is_reset_motion_aborted():
                raise RuntimeError("Arm reset aborted by emergency stop.") from exc
            self._set_state("error", "Arm reset failed", err=str(exc))
            raise
        finally:
            self._arm_reset_idle.set()
            session_records.record(p, "event", event="reset_finished", error=reset_record_error)
            session_records.close_session(p, "reset_failed" if reset_record_error else "reset_completed")

    def latest_frame_jpeg(self) -> Optional[bytes]:
        """JPEG of VisPlayer.latest_frame1 for the GUI live-preview endpoint."""
        if self.rt.player is None:
            return None
        frame = getattr(self.rt.player, "latest_frame1", None)
        if frame is None:
            return None
        import cv2

        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr)
        if not ok:
            return None
        return encoded.tobytes()

    def get_status(self) -> Dict[str, Any]:
        """Arm connection, voice phase, and task-thread state for /api/status."""
        arm_connection = self._collect_arm_connection_status()
        selected = list(self._selected_init_arms)
        selected_ready = all(bool(arm_connection.get(a, False)) for a in selected) if selected else False
        voice_phase = None
        try:
            voice_phase = getattr(getattr(self.rt, "player", None), "_voice_assistant_phase", None)
        except Exception:
            voice_phase = None
        voice_gui_warning = None
        voice_gui_warning_at = 0.0
        voice_gui_warning_seq = 0
        try:
            runtime_player = getattr(self.rt, "player", None)
            voice_gui_warning = getattr(runtime_player, "_voice_gui_warning", None)
            voice_gui_warning_at = float(getattr(runtime_player, "_voice_gui_warning_at", 0.0) or 0.0)
            voice_gui_warning_seq = int(getattr(runtime_player, "_voice_gui_warning_seq", 0) or 0)
        except Exception:
            pass
        voice_thread_running = bool(self.rt.voice_thread and self.rt.voice_thread.is_alive())
        voice_input_health = {
            "connected": False,
            "initializing": False,
            "stream_active": False,
            "command_listening": False,
            "last_frame_age_sec": None,
            "error": None,
        }
        try:
            voice_player = getattr(getattr(self.rt, "player", None), "voice_player", None)
            health_reader = getattr(voice_player, "get_audio_input_health", None)
            if callable(health_reader):
                voice_input_health.update(health_reader())
            elif voice_thread_running:
                voice_input_health["error"] = "Audio input health is unavailable."
        except Exception as exc:
            voice_input_health["error"] = str(exc)
        voice_input_connected = bool(
            voice_thread_running
            and not self.rt.voice_session_suppressed
            and voice_input_health.get("connected")
        )
        awaiting_task_confirmation = False
        tissue_directional_voice_control_active = False
        try:
            awaiting_task_confirmation = bool(
                getattr(getattr(self.rt, "player", None), "_awaiting_task_confirmation", False)
            )
            tissue_directional_voice_control_active = bool(
                getattr(getattr(self.rt, "player", None), "_tissue_directional_voice_control_active", False)
            )
        except Exception:
            awaiting_task_confirmation = False
        try:
            from task_status_flags import get_task_flags_snapshot

            task_flags = get_task_flags_snapshot()
        except Exception:
            task_flags = {}
        with self._robot_warning_lock:
            robot_warning = dict(self._latest_robot_warning)
        with self.rt.lock:
            return {
                "initialized": self.rt.initialized,
                "state": self.rt.state,
                "message": self.rt.message,
                "current_task": self.rt.current_task,
                "last_completed_task": self.rt.last_completed_task,
                "last_completed_task_at": self.rt.last_completed_task_at,
                "last_error": self.rt.last_error,
                "task_flags": task_flags,
                "arm_reset_in_progress": arm_reset_in_progress(),
                "robot_warning": robot_warning,
                "awaiting_task_confirmation": awaiting_task_confirmation,
                "tissue_directional_voice_control_active": tissue_directional_voice_control_active,
                "voice_running": voice_thread_running,
                "voice_input_connected": voice_input_connected,
                "voice_input_initializing": bool(voice_input_health.get("initializing")),
                "voice_input_stream_active": bool(voice_input_health.get("stream_active")),
                "voice_input_command_listening": bool(voice_input_health.get("command_listening")),
                "voice_input_last_frame_age_sec": voice_input_health.get("last_frame_age_sec"),
                "voice_input_error": voice_input_health.get("error"),
                "voice_session_suppressed": bool(self.rt.voice_session_suppressed),
                "voice_phase": voice_phase,
                "voice_gui_warning": voice_gui_warning,
                "voice_gui_warning_at": voice_gui_warning_at,
                "voice_gui_warning_seq": voice_gui_warning_seq,
                "image_saving_running": bool(self.rt.image_save_thread and self.rt.image_save_thread.is_alive()),
                "segmentation_backend": self._segmentation_backend,
                "sam2_remote_host": self._sam2_remote_host,
                "sam2_remote_port": self._sam2_remote_port,
                "preview_running": self._preview_running,
                "video_left_source": self.get_video_left_source(),
                "video_right_source": self.get_video_right_source(),
                "selected_init_arms": selected,
                "arm_connection": arm_connection,
                "selected_arms_ready": bool(selected_ready),
            }

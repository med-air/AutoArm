"""Read-only continuous connectivity checks for GUI_QT.

This module deliberately does not reconnect devices, command arms, or stop
tasks. DDS reads update only the existing proxies' telemetry caches. The
frontend decides how to present a failed snapshot.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Iterable, Optional


class ConnectivityMonitor:
    """Build live arm, camera, and audio connectivity snapshots."""

    def __init__(
        self,
        manager: Any,
        selected_arms: Callable[[], Iterable[str]],
        *,
        arm_max_age_sec: float = 0.5,
        arm_min_fresh_samples: int = 2,
        camera_max_age_sec: float = 1.0,
        camera_max_frozen_sec: float = 1.5,
        camera_min_contrast: float = 2.0,
        clock: Callable[[], float] = time.time,
        monotonic_clock: Callable[[], float] = time.monotonic,
        arm_state_reader: Optional[Callable[[], Iterable[Any]]] = None,
        psa_fault_reader: Optional[Callable[[], Dict[str, bool]]] = None,
        arm_read_lock: Optional[Any] = None,
        debug: bool = True,
    ) -> None:
        self._manager = manager
        self._selected_arms = selected_arms
        self._arm_max_age_sec = max(0.05, float(arm_max_age_sec))
        self._arm_min_fresh_samples = max(1, int(arm_min_fresh_samples))
        self._camera_max_age_sec = max(0.05, float(camera_max_age_sec))
        self._camera_max_frozen_sec = max(0.1, float(camera_max_frozen_sec))
        self._camera_min_contrast = max(0.0, float(camera_min_contrast))
        self._clock = clock
        self._monotonic_clock = monotonic_clock
        self._arm_state_reader = arm_state_reader
        self._psa_fault_reader = psa_fault_reader
        self._arm_read_lock = arm_read_lock or threading.Lock()
        self._arm_freshness_state: Dict[str, Dict[str, Any]] = {}
        self._camera_quality_lock = threading.Lock()
        self._camera_quality_state: Dict[str, Dict[str, Any]] = {}
        self._audio_config_lock = threading.Lock()
        self._audio_config_checked_at = 0.0
        self._audio_required = True
        self._dji_mic_lock = threading.Lock()
        self._dji_mic_checked_at = 0.0
        self._dji_mic_state: Dict[str, Any] = {"available": None}
        self._dji_mic_source = os.environ.get("SURGICALCOPILOT_DJI_MIC_SOURCE", "").strip()
        self._dji_mic_lookup_failed = False
        self._dji_mic_candidate_state: Optional[str] = None
        self._dji_mic_candidate_count = 0
        self._dji_mic_confirmed_signal: Optional[str] = None
        self._debug = bool(debug)
        self._debug_lock = threading.Lock()
        self._debug_last_signature = None
        self._debug_last_at = 0.0

    def reset(self) -> None:
        """Forget state that belongs to the previous runtime session."""
        self.reset_arm_freshness()
        with self._camera_quality_lock:
            self._camera_quality_state.clear()
        with self._audio_config_lock:
            self._audio_config_checked_at = 0.0
            self._audio_required = True
        with self._dji_mic_lock:
            self._dji_mic_checked_at = 0.0
            self._dji_mic_state = {"available": None}
            self._dji_mic_lookup_failed = False
            self._dji_mic_candidate_state = None
            self._dji_mic_candidate_count = 0
            self._dji_mic_confirmed_signal = None
        with self._debug_lock:
            self._debug_last_signature = None
            self._debug_last_at = 0.0

    def reset_arm_freshness(self) -> None:
        """Require new DDS samples before accepting the current arm runtime."""
        with self._arm_read_lock:
            self._arm_freshness_state.clear()

    @property
    def video_validation_observation_sec(self) -> float:
        return self._camera_max_frozen_sec + 0.1

    def video_snapshot(self) -> Dict[str, Any]:
        """Return video-only health for startup validation."""
        return self._camera_snapshot()

    def arm_snapshot(self, arm_ids: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Poll current arm DDS freshness without checking video or audio."""
        selected = self._normalise_arm_ids(
            self._selected_arms() if arm_ids is None else arm_ids
        )
        arms, _error = self._arm_snapshot(selected)
        return arms

    def wait_for_arm_freshness(
        self,
        arm_ids: Iterable[str],
        *,
        timeout_sec: float,
        interval_sec: float = 0.05,
        reset_first: bool = True,
    ) -> Dict[str, Any]:
        """Wait for enough current DDS samples from every requested arm."""
        selected = self._normalise_arm_ids(arm_ids)
        if reset_first:
            self.reset_arm_freshness()
        deadline = self._monotonic_clock() + max(0.05, float(timeout_sec))
        latest: Dict[str, Any] = {}
        while True:
            latest = self.arm_snapshot(selected)
            if selected and all(
                bool((latest.get(arm_id) or {}).get("link_alive"))
                for arm_id in selected
            ):
                return latest
            if self._monotonic_clock() >= deadline:
                return latest
            time.sleep(max(0.01, float(interval_sec)))

    @staticmethod
    def _normalise_arm_ids(values: Iterable[str]) -> list[str]:
        result: list[str] = []
        for value in values or ():
            arm_id = str(value or "").strip().lower()
            if arm_id in {"psa1", "psa2", "psa3", "psa4"} and arm_id not in result:
                result.append(arm_id)
        return result

    def _read_supervisor_states(self) -> list[Any]:
        if self._arm_state_reader is not None:
            return list(self._arm_state_reader())

        from robot.manipulator_core import supervisor

        with self._arm_read_lock:
            refresh = getattr(supervisor, "read_system_state", None)
            if not callable(refresh):
                raise RuntimeError("Supervisor does not provide read_system_state().")
            refresh()
            states = getattr(supervisor, "psa_states", None)
            if states is None:
                raise RuntimeError("Supervisor PSA states are unavailable.")
            return list(states)

    @staticmethod
    def _read_is_ready(state: Any) -> bool:
        value = getattr(state, "isReady", False)
        if callable(value):
            value = value()
        return bool(value)

    @staticmethod
    def _read_is_engaged(state: Any) -> bool:
        value = getattr(state, "isEngaged", False)
        if callable(value):
            value = value()
        return bool(value)

    def _rtrk_health(self, arm_id: str, proxy: Any, now: float) -> Dict[str, Any]:
        """Read the arm heartbeat without replacing supervisor readiness metadata."""
        if proxy is None:
            self._arm_freshness_state.pop(arm_id, None)
            return {
                "connected": False,
                "healthy": False,
                "link_alive": False,
                "link_state": "dead",
                "fresh_sample_count": 0,
                "required_fresh_samples": self._arm_min_fresh_samples,
                "fresh_sample_this_tick": False,
                "seconds_since_fresh": None,
                "timeout_sec": self._arm_max_age_sec,
                "is_connected_sticky": False,
                "pose_sample_this_tick": False,
                "rtrk_sample_this_tick": False,
                "rtrk_robot_time_sec": None,
                "rtrk_clock_advanced": False,
                "error": f"Runtime proxy for {arm_id.upper()} is unavailable.",
            }

        freshness = self._arm_freshness_state.setdefault(
            arm_id,
            {
                "first_polled_at": now,
                "last_fresh_at": None,
                "last_rtrk_time": None,
                "fresh_sample_count": 0,
            },
        )
        previous_rtrk_time = freshness.get("last_rtrk_time")
        poll_error = None
        rtrk_updated = False
        try:
            read_rtrk = getattr(proxy, "read_rtrk_arm_state", None)
            if callable(read_rtrk):
                rtrk_updated = bool(read_rtrk())
            rtrk_robot_time = getattr(proxy, "time_rtrk_sec", None)
            rtrk_clock_advanced = bool(
                rtrk_updated
                and previous_rtrk_time is not None
                and rtrk_robot_time is not None
                and float(rtrk_robot_time) > float(previous_rtrk_time)
            )
            if rtrk_updated and rtrk_robot_time is not None:
                freshness["last_rtrk_time"] = float(rtrk_robot_time)
            got_fresh = bool(
                rtrk_updated
                and (previous_rtrk_time is None or rtrk_clock_advanced)
            )
        except Exception as exc:
            rtrk_robot_time = getattr(proxy, "time_rtrk_sec", None)
            rtrk_clock_advanced = False
            got_fresh = False
            poll_error = str(exc)

        if got_fresh:
            freshness["last_fresh_at"] = now
            freshness["fresh_sample_count"] = int(freshness.get("fresh_sample_count", 0)) + 1
        last_fresh_at = freshness.get("last_fresh_at")
        age = None if last_fresh_at is None else max(0.0, now - float(last_fresh_at))
        sample_count = int(freshness.get("fresh_sample_count", 0))
        verified = sample_count >= self._arm_min_fresh_samples
        link_alive = bool(verified and age is not None and age <= self._arm_max_age_sec)
        warming = bool(
            not verified
            and now - float(freshness.get("first_polled_at", now)) <= self._arm_max_age_sec
        )
        link_state = "alive" if link_alive else "warming" if warming else "dead"
        error = poll_error
        if link_state == "dead" and error is None:
            age_text = "no fresh sample received" if age is None else f"last fresh sample was {age:.2f}s ago"
            error = (
                f"{arm_id.upper()} DDS link is stale: {age_text} "
                f"(timeout {self._arm_max_age_sec:.2f}s)."
            )
        return {
            "connected": bool(link_alive or warming),
            "healthy": bool(link_alive or warming),
            "link_alive": link_alive,
            "link_state": link_state,
            "fresh_sample_count": sample_count,
            "required_fresh_samples": self._arm_min_fresh_samples,
            "fresh_sample_this_tick": got_fresh,
            "seconds_since_fresh": age,
            "timeout_sec": self._arm_max_age_sec,
            "is_connected_sticky": bool(getattr(proxy, "is_connected", False)),
            "pose_sample_this_tick": False,
            "rtrk_sample_this_tick": rtrk_updated,
            "rtrk_robot_time_sec": rtrk_robot_time,
            "rtrk_clock_advanced": rtrk_clock_advanced,
            "error": error,
        }

    def _arm_snapshot(self, arm_ids: list[str]) -> tuple[Dict[str, Any], Optional[str]]:
        if self._arm_state_reader is None:
            player = getattr(getattr(self._manager, "rt", None), "player", None)
            now = self._monotonic_clock()
            result: Dict[str, Any] = {}
            with self._arm_read_lock:
                for arm_id in arm_ids:
                    proxy = getattr(player, f"p{arm_id[-1]}", None) if player is not None else None
                    if proxy is None:
                        self._arm_freshness_state.pop(arm_id, None)
                        result[arm_id] = {
                            "arm_id": arm_id,
                            "is_ready": None,
                            "connected": False,
                            "healthy": False,
                            "link_alive": False,
                            "link_state": "dead",
                            "fresh_sample_count": 0,
                            "seconds_since_fresh": None,
                            "timeout_sec": self._arm_max_age_sec,
                            "is_connected_sticky": False,
                            "pose_sample_this_tick": False,
                            "rtrk_sample_this_tick": False,
                            "rtrk_robot_time_sec": None,
                            "rtrk_clock_advanced": False,
                            "error": f"Runtime proxy for {arm_id.upper()} is unavailable.",
                        }
                        continue

                    state = self._arm_freshness_state.setdefault(
                        arm_id,
                        {
                            "first_polled_at": now,
                            "last_fresh_at": None,
                            "last_rtrk_time": None,
                            "fresh_sample_count": 0,
                        },
                    )
                    poll_error = None
                    rtrk_updated = False
                    pose_updated = False
                    previous_rtrk_time = state.get("last_rtrk_time")
                    try:
                        read_rtrk = getattr(proxy, "read_rtrk_arm_state", None)
                        if callable(read_rtrk):
                            rtrk_updated = bool(read_rtrk())
                        rtrk_robot_time = getattr(proxy, "time_rtrk_sec", None)
                        rtrk_clock_advanced = bool(
                            rtrk_updated
                            and previous_rtrk_time is not None
                            and rtrk_robot_time is not None
                            and float(rtrk_robot_time) > float(previous_rtrk_time)
                        )
                        if rtrk_updated and rtrk_robot_time is not None:
                            state["last_rtrk_time"] = float(rtrk_robot_time)

                        # Connectivity monitoring must not consume Cartesian pose
                        # samples used by the motion thread. RTrk is the sole arm
                        # heartbeat for this monitor.
                        rtrk_fresh = bool(
                            rtrk_updated
                            and (previous_rtrk_time is None or rtrk_clock_advanced)
                        )
                        got_fresh = rtrk_fresh
                    except Exception as exc:
                        rtrk_robot_time = getattr(proxy, "time_rtrk_sec", None)
                        rtrk_clock_advanced = False
                        got_fresh = False
                        poll_error = str(exc)

                    if got_fresh:
                        state["last_fresh_at"] = now
                        state["fresh_sample_count"] = int(state.get("fresh_sample_count", 0)) + 1

                    last_fresh_at = state.get("last_fresh_at")
                    age = (
                        None
                        if last_fresh_at is None
                        else max(0.0, now - float(last_fresh_at))
                    )
                    sample_count = int(state.get("fresh_sample_count", 0))
                    verified = sample_count >= self._arm_min_fresh_samples
                    link_alive = bool(
                        verified and age is not None and age <= self._arm_max_age_sec
                    )
                    warming = bool(
                        not verified
                        and now - float(state.get("first_polled_at", now)) <= self._arm_max_age_sec
                    )
                    link_state = "alive" if link_alive else "warming" if warming else "dead"
                    error = poll_error
                    if link_state == "dead" and error is None:
                        age_text = "no fresh sample received" if age is None else f"last fresh sample was {age:.2f}s ago"
                        error = (
                            f"{arm_id.upper()} DDS link is stale: {age_text} "
                            f"(timeout {self._arm_max_age_sec:.2f}s)."
                        )

                    result[arm_id] = {
                        "arm_id": arm_id,
                        "is_ready": None,
                        "connected": link_alive,
                        "healthy": bool(link_alive or warming),
                        "link_alive": link_alive,
                        "link_state": link_state,
                        "fresh_sample_count": sample_count,
                        "required_fresh_samples": self._arm_min_fresh_samples,
                        "fresh_sample_this_tick": got_fresh,
                        "seconds_since_fresh": age,
                        "timeout_sec": self._arm_max_age_sec,
                        "is_connected_sticky": bool(getattr(proxy, "is_connected", False)),
                        "pose_sample_this_tick": pose_updated,
                        "rtrk_sample_this_tick": rtrk_updated,
                        "rtrk_robot_time_sec": rtrk_robot_time,
                        "rtrk_clock_advanced": rtrk_clock_advanced,
                        "error": error,
                    }
            return result, None

        try:
            states = self._read_supervisor_states()
        except Exception as exc:
            return (
                {
                    arm_id: {
                        "arm_id": arm_id,
                        "is_ready": False,
                        "is_engaged": False,
                        "tool_disconnected": False,
                        "arm_not_ready": False,
                        "connected": False,
                        "error": str(exc),
                    }
                    for arm_id in arm_ids
                },
                str(exc),
            )

        result: Dict[str, Any] = {}
        for arm_id in arm_ids:
            index = int(arm_id[-1]) - 1
            state = states[index] if 0 <= index < len(states) else None
            proxy = getattr(
                getattr(getattr(self._manager, "rt", None), "player", None),
                f"p{arm_id[-1]}",
                None,
            )
            rtrk = self._rtrk_health(arm_id, proxy, self._monotonic_clock())
            if state is None:
                result[arm_id] = {
                    "arm_id": arm_id,
                    "is_ready": False,
                    "is_engaged": False,
                    "tool_disconnected": False,
                    "arm_not_ready": False,
                    **rtrk,
                    "error": rtrk.get("error") or f"Supervisor state for {arm_id.upper()} is unavailable.",
                }
                continue
            is_ready = self._read_is_ready(state)
            is_engaged = self._read_is_engaged(state)
            tool_disconnected = not is_engaged
            result[arm_id] = {
                "arm_id": arm_id,
                "is_ready": is_ready,
                "is_engaged": is_engaged,
                "tool_disconnected": tool_disconnected,
                "arm_not_ready": not is_ready,
                **rtrk,
            }
        return result, None

    def _camera_content_snapshot(self, side: str, cap: Any) -> Dict[str, Any]:
        latest = getattr(cap, "latest", None)
        if not callable(latest):
            return {
                "meaningful": False,
                "error": f"{side} camera does not expose a latest frame.",
            }
        frame = latest()
        if frame is None:
            return {
                "meaningful": False,
                "error": f"{side} camera has no image frame.",
            }

        try:
            shape = tuple(int(value) for value in getattr(frame, "shape", ()))
            if len(shape) not in (2, 3) or shape[0] <= 0 or shape[1] <= 0:
                raise ValueError(f"invalid frame shape {shape or None}")
            y_step = max(1, shape[0] // 60)
            x_step = max(1, shape[1] // 80)
            gray_values: list[float] = []
            fingerprint_values = bytearray()
            for y in range(0, shape[0], y_step):
                for x in range(0, shape[1], x_step):
                    try:
                        pixel = frame[y, x]
                    except (TypeError, IndexError):
                        pixel = frame[y][x]
                    to_list = getattr(pixel, "tolist", None)
                    if callable(to_list):
                        pixel = to_list()
                    if isinstance(pixel, (list, tuple)):
                        channels = [float(value) for value in pixel[:3]]
                        if not channels:
                            raise ValueError("frame contains an empty pixel")
                        gray_value = math.fsum(channels) / len(channels)
                    else:
                        gray_value = float(pixel)
                    if not math.isfinite(gray_value):
                        raise ValueError("frame contains non-finite pixels")
                    gray_values.append(gray_value)
                    fingerprint_values.append(max(0, min(255, int(round(gray_value)))))
            if not gray_values:
                raise ValueError("frame contains no sampled pixels")

            count = len(gray_values)
            mean = math.fsum(gray_values) / count
            contrast = math.sqrt(
                math.fsum((value - mean) ** 2 for value in gray_values) / count
            )
            dark_fraction = sum(value <= 3.0 for value in gray_values) / count
            bright_fraction = sum(value >= 252.0 for value in gray_values) / count
            fingerprint = hashlib.blake2b(fingerprint_values, digest_size=8).hexdigest()
        except Exception as exc:
            return {
                "meaningful": False,
                "error": f"{side} camera image validation failed: {exc}",
            }

        now = self._monotonic_clock()
        with self._camera_quality_lock:
            previous = self._camera_quality_state.get(side)
            if previous is None or previous.get("fingerprint") != fingerprint:
                last_change_at = now
            else:
                last_change_at = float(previous.get("last_change_at", now))
            self._camera_quality_state[side] = {
                "fingerprint": fingerprint,
                "last_change_at": last_change_at,
            }
        unchanged_sec = max(0.0, now - last_change_at)

        error = None
        if contrast < self._camera_min_contrast:
            error = (
                f"{side} camera image has insufficient visual content "
                f"(contrast={contrast:.2f})."
            )
        elif dark_fraction >= 0.98:
            error = f"{side} camera image is effectively black."
        elif bright_fraction >= 0.98:
            error = f"{side} camera image is effectively white."
        elif unchanged_sec > self._camera_max_frozen_sec:
            error = (
                f"{side} camera image is frozen "
                f"(unchanged for {unchanged_sec:.2f}s)."
            )

        return {
            "meaningful": error is None,
            "fingerprint": fingerprint,
            "frame_shape": list(shape),
            "mean": mean,
            "contrast": contrast,
            "dark_fraction": dark_fraction,
            "bright_fraction": bright_fraction,
            "unchanged_sec": unchanged_sec,
            "max_frozen_sec": self._camera_max_frozen_sec,
            "error": error,
        }

    def _camera_snapshot(self) -> Dict[str, Any]:
        player = getattr(getattr(self._manager, "rt", None), "player", None)
        result: Dict[str, Any] = {}
        for side, attr in (("left", "cap_0"), ("right", "cap_2")):
            cap = getattr(player, attr, None) if player is not None else None
            age = None
            transport_healthy = False
            error = None
            content: Dict[str, Any] = {"meaningful": False, "error": None}
            if cap is None:
                error = f"{side} camera capture is unavailable."
            else:
                try:
                    age_reader = getattr(cap, "_latest_age", None)
                    if callable(age_reader):
                        age = age_reader()
                    health_reader = getattr(cap, "is_healthy", None)
                    if callable(health_reader):
                        transport_healthy = bool(health_reader(max_age=self._camera_max_age_sec))
                    else:
                        transport_healthy = not bool(getattr(cap, "_released", False))
                    if not transport_healthy:
                        error = f"{side} camera is not producing fresh frames."
                    else:
                        content = self._camera_content_snapshot(side, cap)
                        if not content.get("meaningful"):
                            error = content.get("error") or f"{side} camera image is not meaningful."
                except Exception as exc:
                    error = str(exc)
                    transport_healthy = False
            healthy = bool(transport_healthy and content.get("meaningful"))
            result[side] = {
                "side": side,
                "connected": healthy,
                "healthy": healthy,
                "transport_healthy": transport_healthy,
                "meaningful_image": bool(content.get("meaningful")),
                "latest_frame_age_sec": age,
                "max_frame_age_sec": self._camera_max_age_sec,
                "error": error,
                **{key: value for key, value in content.items() if key not in {"meaningful", "error"}},
            }
        return result

    def _voice_input_required(self) -> bool:
        now = self._monotonic_clock()
        with self._audio_config_lock:
            if now - self._audio_config_checked_at < 1.0:
                return self._audio_required
            settings: Dict[str, Any] = {}
            try:
                settings = self._manager.get_dashboard_settings()
            except Exception:
                pass
            self._audio_required = bool(settings.get("voice_assistant_enabled", True))
            self._audio_config_checked_at = now
            return self._audio_required

    def _audio_snapshot(self) -> Dict[str, Any]:
        required = self._voice_input_required()

        runtime = getattr(self._manager, "rt", None)
        player = getattr(runtime, "player", None)
        voice_player = getattr(player, "voice_player", None) if player is not None else None
        thread = getattr(runtime, "voice_thread", None)
        thread_alive = bool(thread is not None and thread.is_alive())
        device_available = False
        device_name = None
        input_health = None
        error = None

        if voice_player is None:
            error = "Audio input service is unavailable."
        else:
            try:
                audio = getattr(voice_player, "audio", None)
                if audio is None:
                    raise RuntimeError("PyAudio is unavailable.")
                device_index = getattr(voice_player, "input_device_index", None)
                if device_index is None:
                    info = audio.get_default_input_device_info()
                else:
                    info = audio.get_device_info_by_index(device_index)
                device_name = str(info.get("name") or "") or None
                device_available = int(info.get("maxInputChannels", 0) or 0) > 0
                if not device_available:
                    error = "No audio input channels are available."
                health_reader = getattr(voice_player, "get_audio_input_health", None)
                if callable(health_reader):
                    input_health = health_reader()
            except Exception as exc:
                error = str(exc)

        if input_health is None:
            connected = bool(thread_alive and device_available)
        else:
            connected = bool(thread_alive and device_available and (
                input_health.get("connected") or input_health.get("initializing")
            ))
            if not connected and error is None:
                error = input_health.get("error") or "Audio input is not producing frames."

        # The active PyAudio/SpeechRecognition stream is authoritative. The
        # auxiliary parec probe can briefly return an empty or unavailable
        # window while the voice command stream is consuming the device.
        voice_stream_authoritative = bool(
            thread_alive
            and device_available
            and input_health
            and (
                input_health.get("command_listening")
                or input_health.get("command_handoff")
            )
        )
        if voice_stream_authoritative:
            connected = True
            error = None

        runtime_initialized = bool(getattr(runtime, "initialized", False))
        dji_mic = (
            self._dji_mic_snapshot()
            if runtime_initialized and thread_alive
            else {"available": None, "state": "NOT_MONITORED", "source": self._dji_mic_source}
        )
        if required and not voice_stream_authoritative and dji_mic.get("available") is False:
            connected = False
            error = dji_mic.get("error") or (
                "No voice device detected. Reconnect the DJI microphone receiver, click Retry self-check, "
                "then say the wake word again."
            )
        if required and dji_mic.get("signal_missing_confirmed"):
            connected = False
            error = dji_mic.get("error") or (
                "No valid DJI microphone signal detected. Confirm the microphone is powered on and out of the charging case, "
                "click Retry self-check, then say the wake word again."
            )
        healthy = bool(connected or not required)
        if required and not thread_alive and error is None:
            error = "Voice assistant thread is not running."
        return {
            "required": required,
            "connected": connected,
            "healthy": healthy,
            "thread_alive": thread_alive,
            "device_available": device_available,
            "device_name": device_name,
            "initializing": bool((input_health or {}).get("initializing")),
            "stream_active": bool((input_health or {}).get("stream_active")),
            "command_listening": bool((input_health or {}).get("command_listening")),
            "last_frame_age_sec": (input_health or {}).get("last_frame_age_sec"),
            "dji_mic": dji_mic,
            "error": error,
        }

    def _dji_mic_snapshot(self) -> Dict[str, Any]:
        """Probe the configured DJI PulseAudio source without holding a stream open."""
        now = self._monotonic_clock()
        with self._dji_mic_lock:
            if now - self._dji_mic_checked_at < 0.25:
                return dict(self._dji_mic_state)
            self._dji_mic_checked_at = now

        source = self._resolve_dji_mic_source()
        if not source:
            if self._dji_mic_lookup_failed:
                result = {
                    "available": None,
                    "state": "UNKNOWN",
                    "source": None,
                    "error": "DJI microphone source could not be queried.",
                }
            else:
                result = {
                    "available": False,
                    "state": "RECEIVER_DISCONNECTED",
                    "source": None,
                    "error": (
                        "No voice device detected. Reconnect the DJI microphone receiver, click Retry self-check, "
                        "then say the wake word again."
                    ),
                }
        elif shutil.which("parec") is None:
            result = {"available": True, "state": "MIC_PRESENT", "source": source}
        else:
            command = [
                "parec", "--device", source,
                "--format", "s24le", "--rate", "48000", "--channels", "2", "--raw",
            ]
            process = None
            data = b""
            stderr = b""
            return_code = None
            try:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
                try:
                    data, stderr = process.communicate(timeout=0.25)
                except subprocess.TimeoutExpired as exc:
                    data = exc.output or b""
                    process.terminate()
                    try:
                        tail, stderr = process.communicate(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        tail, stderr = process.communicate()
                    data += tail or b""
                return_code = process.returncode
            except Exception as exc:
                result = {
                    "available": False,
                    "state": "RECEIVER_DISCONNECTED",
                    "source": source,
                    "error": f"DJI microphone probe failed: {exc}",
                }
            else:
                if data:
                    level = self._s24le_dbfs(data)
                    transmitter_present = level >= -60.0
                    result = {
                        "available": True,
                        "state": "MIC_PRESENT" if transmitter_present else "MIC_SILENT",
                        "transmitter_present": transmitter_present,
                        "rms_dbfs": level,
                        "source": source,
                        "error": None if transmitter_present else (
                            "No DJI microphone transmitter signal detected. Take the microphone out of the charging case, "
                            "confirm the receiver is connected, click Retry self-check, then say the wake word again."
                        ),
                    }
                else:
                    error_text = (stderr or b"").decode("utf-8", errors="replace").strip()
                    unavailable = any(
                        marker in error_text.lower()
                        for marker in ("connection refused", "failed to connect", "operation not permitted")
                    )
                    result = {
                        "available": None if unavailable else False,
                        "transmitter_present": False,
                        "state": "UNKNOWN" if unavailable else "RECEIVER_DISCONNECTED",
                        "source": source,
                        "return_code": return_code,
                        "error": (
                            "No voice device detected. Reconnect the DJI microphone receiver, click Retry self-check, "
                            "then say the wake word again."
                            + (f" ({error_text})" if error_text else "")
                        ),
                    }

        with self._dji_mic_lock:
            signal_state = result.get("state")
            if signal_state in {"MIC_PRESENT", "MIC_SILENT"}:
                if signal_state == self._dji_mic_candidate_state:
                    self._dji_mic_candidate_count += 1
                else:
                    self._dji_mic_candidate_state = signal_state
                    self._dji_mic_candidate_count = 1
                if self._dji_mic_candidate_count >= 3:
                    self._dji_mic_confirmed_signal = signal_state
            else:
                self._dji_mic_candidate_state = None
                self._dji_mic_candidate_count = 0
                self._dji_mic_confirmed_signal = None
            if self._dji_mic_confirmed_signal == "MIC_SILENT":
                result["signal_missing_confirmed"] = True
                result["transmitter_present"] = False
            elif self._dji_mic_confirmed_signal == "MIC_PRESENT":
                result["signal_missing_confirmed"] = False
                result["transmitter_present"] = True
            result["state_frames"] = self._dji_mic_candidate_count
            self._dji_mic_state = dict(result)
        return result

    @staticmethod
    def _s24le_dbfs(data: bytes) -> float:
        """Calculate RMS dBFS for packed signed 24-bit PCM, like dji_mic_monitor."""
        usable = len(data) - (len(data) % 3)
        if usable < 3:
            return -120.0
        total = 0.0
        count = 0
        for offset in range(0, usable, 3):
            value = data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16)
            if value & (1 << 23):
                value -= 1 << 24
            total += float(value * value)
            count += 1
        if count == 0:
            return -120.0
        rms = math.sqrt(total / count)
        return 20.0 * math.log10(max(rms, 1.0) / (2 ** 23))

    def _resolve_dji_mic_source(self) -> Optional[str]:
        """Find the currently published DJI source instead of relying on a stale serial."""
        configured = self._dji_mic_source
        self._dji_mic_lookup_failed = False
        pactl = shutil.which("pactl")
        if pactl is not None:
            try:
                completed = subprocess.run(
                    [pactl, "list", "short", "sources"],
                    capture_output=True,
                    text=True,
                    timeout=0.5,
                    check=False,
                )
                if completed.returncode != 0:
                    self._dji_mic_lookup_failed = True
                    return configured or None
                source_names = []
                for line in completed.stdout.splitlines():
                    columns = line.split()
                    if len(columns) >= 2:
                        source_names.append(columns[1])
                dji_sources = [
                    name for name in source_names
                    if "dji" in name.lower() and ("mic" in name.lower() or "microphone" in name.lower())
                ]
                if configured:
                    configured_match = next((name for name in source_names if name == configured), None)
                    if configured_match:
                        return configured_match
                if dji_sources:
                    return dji_sources[0]
                # A configured source that is no longer in PulseAudio must be
                # treated as disconnected, not as a healthy fallback.
                if configured and source_names:
                    return None
            except Exception:
                self._dji_mic_lookup_failed = True
                return configured or None
        return configured or None

    @staticmethod
    def _format_arm_debug(arm_id: str, item: Dict[str, Any]) -> str:
        if item.get("is_ready") is not None:
            return f"{arm_id.upper()}:isReady={bool(item.get('is_ready'))}"
        age = item.get("seconds_since_fresh")
        age_text = "none" if age is None else f"{float(age):.2f}s"
        link_state = item.get("link_state") or (
            "alive" if item.get("connected") else "dead"
        )
        return (
            f"{arm_id.upper()}:link={link_state}"
            f"(age={age_text},samples={int(item.get('fresh_sample_count') or 0)},"
            f"sticky={bool(item.get('is_connected_sticky'))})"
        )

    @staticmethod
    def _format_camera_debug(item: Dict[str, Any]) -> str:
        age = item.get("latest_frame_age_sec")
        age_text = "none" if age is None else f"{float(age):.3f}s"
        contrast = item.get("contrast")
        contrast_text = "none" if contrast is None else f"{float(contrast):.2f}"
        unchanged = item.get("unchanged_sec")
        unchanged_text = "none" if unchanged is None else f"{float(unchanged):.2f}s"
        state = "ok" if item.get("connected") else "failed"
        return (
            f"{state}(age={age_text},content={bool(item.get('meaningful_image'))},"
            f"contrast={contrast_text},unchanged={unchanged_text})"
        )

    def _print_debug_snapshot(self, snapshot: Dict[str, Any]) -> None:
        if not self._debug:
            return
        arms = snapshot.get("arms") or {}
        video = snapshot.get("video") or {}
        audio = snapshot.get("audio") or {}
        failures = snapshot.get("failures") or []
        signature = (
            bool(snapshot.get("initialized")),
            tuple((arm_id, bool(item.get("connected"))) for arm_id, item in arms.items()),
            tuple((side, bool(item.get("connected"))) for side, item in video.items()),
            bool(audio.get("required")),
            bool(audio.get("connected")),
            tuple((item.get("component"), item.get("id")) for item in failures),
        )
        now = self._monotonic_clock()
        with self._debug_lock:
            if signature == self._debug_last_signature and now - self._debug_last_at < 1.0:
                return
            self._debug_last_signature = signature
            self._debug_last_at = now

        arm_text = ", ".join(
            self._format_arm_debug(arm_id, item)
            for arm_id, item in arms.items()
        ) or "none"
        video_text = ", ".join(
            f"{side}={self._format_camera_debug(item)}"
            for side, item in video.items()
        ) or "none"
        audio_age = audio.get("last_frame_age_sec")
        audio_age_text = "none" if audio_age is None else f"{float(audio_age):.3f}s"
        audio_text = (
            f"connected={bool(audio.get('connected'))},"
            f"required={bool(audio.get('required'))},"
            f"thread={bool(audio.get('thread_alive'))},"
            f"initializing={bool(audio.get('initializing'))},"
            f"stream={bool(audio.get('stream_active'))},"
            f"frame_age={audio_age_text},"
            f"device={audio.get('device_name') or 'none'},"
            f"dji={((audio.get('dji_mic') or {}).get('state') or 'unknown')}"
        )
        failure_text = "none" if not failures else " | ".join(
            f"{item.get('component')}:{item.get('id')}:{item.get('detail')}"
            for item in failures
        )
        # print(
        #     "[GUI_CONNECTIVITY_MONITOR] "
        #     f"healthy={bool(snapshot.get('healthy'))} "
        #     f"initialized={bool(snapshot.get('initialized'))} "
        #     f"arms=[{arm_text}] "
        #     f"video=[{video_text}] "
        #     f"audio=[{audio_text}] "
        #     f"failures=[{failure_text}]",
        #     flush=True,
        # )

    def snapshot(self) -> Dict[str, Any]:
        runtime = getattr(self._manager, "rt", None)
        initialized = bool(getattr(runtime, "initialized", False))
        arm_ids = self._normalise_arm_ids(self._selected_arms())
        arms, arm_read_error = self._arm_snapshot(arm_ids)
        cameras = self._camera_snapshot()
        audio = self._audio_snapshot()

        psa_faults: Dict[str, bool] = {}
        psa_fault_read_error = None
        if self._psa_fault_reader is not None:
            try:
                raw_faults = dict(self._psa_fault_reader() or {})
                psa_faults = {
                    arm_id: bool(raw_faults[arm_id])
                    for arm_id in ("psa1", "psa2", "psa3", "psa4")
                    if arm_id in raw_faults
                }
            except Exception as exc:
                psa_fault_read_error = str(exc)
        faulted_psas = [arm_id for arm_id, is_fault in psa_faults.items() if is_fault]
        all_psas_faulted = len(psa_faults) == 4 and len(faulted_psas) == 4

        failures: list[Dict[str, Any]] = []
        warnings: list[Dict[str, Any]] = []
        if all_psas_faulted:
            failures.append(
                {
                    "component": "runtime",
                    "id": "ecu",
                    "label": "Robot ECU",
                    "detail": "Robot ECU connection lost: all PSA fault states are active.",
                    "failure_kind": "psa_fault",
                }
            )
        else:
            for arm_id in (arm_id for arm_id in faulted_psas if arm_id in {"psa2", "psa4"}):
                failures.append(
                    {
                        "component": "arm",
                        "id": arm_id,
                        "label": arm_id.upper(),
                        "detail": f"{arm_id.upper()} reported an active fault state.",
                        "failure_kind": "psa_fault",
                    }
                )
        if not initialized:
            failures.append(
                {
                    "component": "runtime",
                    "id": "runtime",
                    "label": "System runtime",
                    "detail": "System runtime is not initialized.",
                }
            )
        for arm_id in arm_ids:
            item = arms[arm_id]
            if item.get("tool_disconnected") and item.get("connected", True):
                warnings.append(
                    {
                        "component": "arm",
                        "id": arm_id,
                        "label": arm_id.upper(),
                        "detail": (
                            f"{arm_id.upper()} tool is disconnected. "
                            "Re-engage the instrument before continuing."
                        ),
                        "failure_kind": "tool_disconnected",
                        "severity": "warning",
                    }
                )
                
                continue
            if not item.get("healthy", item["connected"]):
                detail = item.get("error") or (
                    f"{arm_id.upper()} is not receiving fresh DDS samples."
                    if item.get("is_ready") is None
                    else f"{arm_id.upper()} is not Ready."
                )
                failures.append(
                    {
                        "component": "arm",
                        "id": arm_id,
                        "label": arm_id.upper(),
                        "detail": detail,
                    }
                )
            elif item.get("arm_not_ready"):
                warnings.append(
                    {
                        "component": "arm",
                        "id": arm_id,
                        "label": arm_id.upper(),
                        "detail": f"{arm_id.upper()} is not Ready.",
                        "failure_kind": "arm_not_ready",
                        "severity": "warning",
                    }
                )
        for side in ("left", "right"):
            item = cameras[side]
            if not item["connected"]:
                failures.append(
                    {
                        "component": "video",
                        "id": side,
                        "label": f"{side.capitalize()} camera",
                        "detail": item.get("error") or f"{side} camera is disconnected.",
                    }
                )
        if not audio["healthy"]:
            dji_mic = audio.get("dji_mic") or {}
            missing_dji_mic = (
                dji_mic.get("available") is False
                or dji_mic.get("signal_missing_confirmed") is True
            )
            failures.append(
                {
                    "component": "audio",
                    "id": "voice_device" if missing_dji_mic else "input",
                    "label": "Voice device" if missing_dji_mic else "Audio input",
                    "detail": audio.get("error") or "Audio input is disconnected.",
                    "failure_kind": "voice_device_missing" if missing_dji_mic else "audio_input",
                    "recovery_action": "reconnect_and_rewake" if missing_dji_mic else None,
                }
            )

        snapshot = {
            "checked_at": self._clock(),
            "initialized": initialized,
            "selected_arms": arm_ids,
            "arms": arms,
            "arm_read_error": arm_read_error,
            "psa_faults": psa_faults,
            "psa_fault_read_error": psa_fault_read_error,
            "all_psas_faulted": all_psas_faulted,
            "video": cameras,
            "audio": audio,
            "healthy": not failures,
            "failures": failures,
            "warnings": warnings,
        }
        self._print_debug_snapshot(snapshot)
        return snapshot

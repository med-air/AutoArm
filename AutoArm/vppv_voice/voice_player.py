"""
Voice Player Module
Handles voice commands for surgical robot control.
"""
import os
import re
import sys
import time
import threading
from datetime import datetime
from typing import Optional, Tuple

# Set audio environment variables before importing pyaudio
os.environ.setdefault("PA_ALSA_PLUGHW", "1")
os.environ.setdefault("PA_ALSA_CARD", "Audio_2")
os.environ.setdefault("PA_ALSA_DEVICE", "0")

import cv2
import numpy as np
import pyaudio
import PyCSR
import speech_recognition as sr
import torch
import torch.nn as nn
import yaml
from scipy.io import wavfile
from interaction import voice_recording
from scipy.signal import resample_poly
from scipy.spatial.transform import Rotation as R

import openwakeword
from openwakeword.model import Model
try:
    openwakeword.utils.download_models()
except Exception as _oow_dl_err:
    # Non-fatal: model files may already exist or network may be unavailable.
    print(f"Warning: openwakeword model download skipped: {_oow_dl_err}")

from csrk.arm_proxy import ArmProxy
from csrk.node import Node
from visual_parser.camera_utils import VideoCapture
from safety.reachability import check_position_reachability
from config.model_runtime import model_assets_dir
from config.runtime_options import player_opts
from utils.calibrated_utils import compute_cam_T_rcmtool, move_command_cp, read_command_cp, read_measured_cp

_vppv_dir = os.path.abspath(os.path.dirname(__file__))
_project_root = os.path.abspath(os.path.join(_vppv_dir, ".."))
node_ = Node(os.path.join(_vppv_dir, "config", "NDDS_QOS_PROFILES.CSROS.xml"))

class VoicePlayer(nn.Module):
    def __init__(self, save_audio_data: bool = True):
        """
        Initialize VoicePlayer.
        
        Args:
            save_audio_data: If True, save wakeword and command audio files. Default is True.
        """
        super().__init__()

        self.device='cuda:0'

        self.img_size=(320,240)
        self.scaling=1. # for peg transfer

        # Initialize PyAudio for wake word detection
        os.environ.setdefault("PA_ALSA_PLUGHW", "1")
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.input_rate = None
        self.input_device_index = None  # None = use system default (set DELI as default in system settings)
        self.target_rate = 16000
        self.target_frames = 1280
        self.stream_frames = self.target_frames
        try:
            if self.input_device_index is None:
                device_info = self.audio.get_default_input_device_info()
                print(f"Using system default input device: {device_info.get('name')}")
            else:
                device_info = self.audio.get_device_info_by_index(self.input_device_index)
                print(f"Using audio device {self.input_device_index}: {device_info.get('name')}")
            self.native_input_rate = int(device_info.get("defaultSampleRate", self.target_rate))
        except Exception as device_info_err:
            print(f"Warning: failed to read native sample rate for device {self.input_device_index}: {device_info_err}")
            self.native_input_rate = self.target_rate
        self.command_input_rate = None
        self.microphone = None
        self.recognizer = sr.Recognizer()
        self._init_command_microphone()
        self.config = self._load_config(os.path.join(_vppv_dir, "config", "config.yaml"))
        self.current_language = "en"
        # Load workspace limits from config (with defaults)
        self.workspace_limits = self.config.get('workspace_limits', {
            'x_min': -0.15, 'x_max': 0.15,
            'y_min': -0.15, 'y_max': 0.15,
            'z_min': -0.20, 'z_max': 0.05,
            'max_arm_length': 0.25,
            'max_step_distance': 0.05
        })
        self.full_mode = False
        # self._preload_whisper_model()
        # Configuration for wake word model
        # Audio buffer for saving wake word detection
        # Reference duration: 0.940 seconds (15047 samples at 16kHz) - matches training data format
        self.target_wake_word_duration = 0.940  # seconds
        self.target_wake_word_samples = 15047  # Matches training data format at 16kHz
        self.wake_word_audio_buffer = []  # Store recent audio frames
        # Calculate buffer size: need enough frames to capture target duration
        # Add a few extra frames for safety
        self.buffer_max_frames = int(np.ceil(self.target_wake_word_samples / self.target_frames)) + 2
        # Flag to control whether to save audio data (wakeword and commands)
        # Can be set via constructor parameter (default: True)
        # Can also be overridden via config file: add 'save_audio_data: false' to config.yaml
        self.save_audio_data = self.config.get('save_audio_data', save_audio_data)
        # Guard wake-word audio/model access across background and one-shot checks.
        self._wakeword_io_lock = threading.Lock()
        self._audio_health_lock = threading.Lock()
        self._audio_monitor_started_at = 0.0
        self._audio_last_frame_at = 0.0
        self._audio_stream_active = False
        self._audio_command_listening = False
        self._audio_command_handoff = False
        self._audio_last_error = None
        # Optional speaker verification after openWakeWord (loaded lazily).
        self.speaker_verification_enabled = False
        self.speaker_filter_commands = False
        self.speaker_encoder = None
        self.speaker_profile = None
        self.speaker_threshold = None
        self.command_speaker_threshold = None
        self.wakeword_score_threshold = 0.5
        self._speaker_verification_load_attempted = False
        self._speaker_verification_error = None
        self._load_whisper_model()

    def begin_audio_input_monitoring(self):
        with self._audio_health_lock:
            self._audio_monitor_started_at = time.monotonic()
            self._audio_last_frame_at = 0.0
            self._audio_stream_active = False
            self._audio_command_listening = False
            self._audio_command_handoff = False
            self._audio_last_error = None

    def _begin_audio_command_handoff(self):
        with self._audio_health_lock:
            self._audio_command_handoff = True

    def _end_audio_command_handoff(self):
        with self._audio_health_lock:
            self._audio_command_handoff = False

    def _mark_audio_input_active(self, *, frame_received: bool = False, command_listening: bool = False):
        with self._audio_health_lock:
            self._audio_stream_active = True
            self._audio_command_listening = bool(command_listening)
            if frame_received:
                self._audio_last_frame_at = time.monotonic()
            self._audio_last_error = None

    def _mark_audio_input_inactive(self):
        with self._audio_health_lock:
            self._audio_stream_active = False
            self._audio_command_listening = False

    def _mark_audio_input_error(self, error):
        with self._audio_health_lock:
            self._audio_stream_active = False
            self._audio_command_listening = False
            self._audio_command_handoff = False
            self._audio_last_error = str(error or "Audio input failed.")

    def get_audio_input_health(self, max_frame_age_sec: float = 1.5) -> dict:
        with self._audio_health_lock:
            monitor_started_at = float(self._audio_monitor_started_at or 0.0)
            last_frame_at = float(self._audio_last_frame_at or 0.0)
            stream_active = bool(self._audio_stream_active)
            command_listening = bool(self._audio_command_listening)
            command_handoff = bool(self._audio_command_handoff)
            error = self._audio_last_error

        frame_age = None
        if last_frame_at > 0.0:
            frame_age = max(0.0, time.monotonic() - last_frame_at)
        startup_age = None
        if monitor_started_at > 0.0:
            startup_age = max(0.0, time.monotonic() - monitor_started_at)
        recent_frame = frame_age is not None and frame_age <= max(0.1, float(max_frame_age_sec))
        initializing = bool(last_frame_at <= 0.0 and error is None and startup_age is not None and startup_age <= 5.0)
        return {
            "connected": bool(error is None and (command_listening or command_handoff or recent_frame)),
            "initializing": initializing,
            "stream_active": stream_active,
            "command_listening": command_listening,
            "command_handoff": command_handoff,
            "last_frame_age_sec": frame_age,
            "error": error,
        }

    def load_oow_model(self):
        if not hasattr(self, 'oow_model') or self.oow_model is None:
            model_dir = model_assets_dir()
            model_candidates = []
            # 1) config-defined model list
            cfg_models = self.config.get("oow_model_path", []) if isinstance(self.config, dict) else []
            if isinstance(cfg_models, str):
                cfg_models = [cfg_models]
            for p in cfg_models:
                s = str(p).strip()
                if not s:
                    continue
                if not os.path.isabs(s):
                    s = os.path.join(model_dir, s)
                model_candidates.append(s)

            # 2) legacy local models
            model_candidates.extend(
                [
                    os.path.join(model_dir, "voice", "hey_sierrol.tflite"),
                    os.path.join(model_dir, "voice", "hey_serroll.tflite"),
                ]
            )
            model_candidates = [p for p in model_candidates if os.path.exists(p)]

            last_err = None
            if model_candidates:
                try:
                    self.oow_model = Model(
                        wakeword_models=model_candidates,
                        inference_framework="tflite",
                    )
                except Exception as e:
                    last_err = e
                    self.oow_model = None

            # 3) fallback to openwakeword defaults if custom model list is unavailable/broken
            if self.oow_model is None:
                try:
                    self.oow_model = Model(inference_framework="tflite")
                except Exception as e:
                    if last_err is not None:
                        raise RuntimeError(
                            f"Failed to load custom wakeword models ({last_err}) and default openwakeword model ({e})"
                        ) from e
                    raise
        self.oow_model.reset()
        self._ensure_speaker_verification_loaded()

    def _resolve_speaker_path(self, path_value, repo_root: Optional[str] = None) -> Optional[str]:
        raw = str(path_value or "").strip()
        if not raw:
            return None
        if os.path.isabs(raw):
            return raw
        if repo_root:
            candidate = os.path.join(repo_root, raw)
            if os.path.exists(candidate):
                return candidate
        local = os.path.join(model_assets_dir(), raw)
        if os.path.exists(local):
            return local
        if repo_root:
            return os.path.join(repo_root, raw)
        return local

    def _ensure_speaker_verification_loaded(self) -> None:
        """Load enrolled speaker profile once; soft-disable if unavailable."""
        if self._speaker_verification_load_attempted:
            return
        self._speaker_verification_load_attempted = True

        cfg = {}
        if isinstance(self.config, dict):
            cfg = self.config.get("speaker_verification", {}) or {}
        if not isinstance(cfg, dict):
            cfg = {}

        enabled = bool(cfg.get("enabled", False))
        self.speaker_filter_commands = bool(cfg.get("filter_commands", False))
        self.wakeword_score_threshold = float(cfg.get("wakeword_threshold", 0.5))
        if not enabled:
            self.speaker_verification_enabled = False
            self.speaker_filter_commands = False
            print("Speaker verification disabled in config.")
            return

        repo_root = str(
            cfg.get("openwakeword_repo")
            or os.path.join(os.path.dirname(_project_root), "openWakeWord")
        ).strip()
        model_path = self._resolve_speaker_path(cfg.get("model_path"), repo_root)
        profile_path = self._resolve_speaker_path(cfg.get("profile_path"), repo_root)
        threshold_path = self._resolve_speaker_path(cfg.get("threshold_path"), repo_root)

        try:
            if repo_root and repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from speaker_verification.core import SherpaSpeakerEncoder, VoiceProfile
            import json

            missing = [
                name
                for name, path in (
                    ("model", model_path),
                    ("profile", profile_path),
                    ("threshold", threshold_path),
                )
                if not path or not os.path.isfile(path)
            ]
            if missing:
                raise FileNotFoundError(
                    "Missing speaker verification files: "
                    + ", ".join(missing)
                    + f" (repo={repo_root})"
                )

            encoder = SherpaSpeakerEncoder(model_path)
            profile = VoiceProfile.load(profile_path)
            with open(threshold_path, "r", encoding="utf-8") as handle:
                threshold_cfg = json.load(handle)
            threshold = float(threshold_cfg["threshold"])
            if "command_threshold" in cfg and cfg.get("command_threshold") is not None:
                command_threshold = float(cfg.get("command_threshold"))
            else:
                command_threshold = threshold
            if encoder.model_sha256 != profile.model_sha256:
                raise ValueError(
                    "Speaker model SHA does not match the enrolled voice profile"
                )

            self.speaker_encoder = encoder
            self.speaker_profile = profile
            self.speaker_threshold = threshold
            self.command_speaker_threshold = command_threshold
            self.speaker_verification_enabled = True
            self._speaker_verification_error = None
            print(
                f"Speaker verification enabled "
                f"(wake_thr={threshold:.4f}, command_thr={command_threshold:.4f}, "
                f"filter_commands={self.speaker_filter_commands}, profile={profile_path})"
            )
        except Exception as exc:
            self.speaker_verification_enabled = False
            self.speaker_filter_commands = False
            self.speaker_encoder = None
            self.speaker_profile = None
            self.speaker_threshold = None
            self.command_speaker_threshold = None
            self._speaker_verification_error = str(exc)
            print(
                f"Warning: speaker verification unavailable; "
                f"wakeword-only mode active: {exc}"
            )

    def _buffered_wake_word_pcm(self) -> Optional[np.ndarray]:
        """Return the same trimmed PCM used for wakeword saves (int16 mono)."""
        if not self.wake_word_audio_buffer:
            return None
        audio_data = np.concatenate(self.wake_word_audio_buffer)
        target_samples = int(self.target_wake_word_samples)
        current_samples = len(audio_data)
        if current_samples > target_samples:
            audio_data = audio_data[-target_samples:]
        elif current_samples < target_samples:
            pad_length = target_samples - current_samples
            audio_data = np.pad(audio_data, (pad_length, 0), mode="constant", constant_values=0)
        return np.ascontiguousarray(audio_data[:target_samples].astype(np.int16))

    def _score_speaker_pcm(
        self,
        pcm: np.ndarray,
        sample_rate: int,
        *,
        threshold: float,
        label: str,
    ) -> bool:
        """Score mono PCM against the enrolled profile; True if above threshold."""
        if pcm is None or np.asarray(pcm).size == 0:
            print(f"Speaker verification rejected ({label}): empty audio")
            return False
        try:
            speaker_score = float(
                self.speaker_profile.score_waveform(
                    pcm, int(sample_rate), self.speaker_encoder
                )
            )
        except Exception as exc:
            print(f"Speaker verification rejected ({label}): {exc}")
            return False

        accepted = speaker_score >= float(threshold)
        self._last_speaker_score = speaker_score
        print(
            f"Speaker gate ({label}): "
            f"speaker={speaker_score:.3f} "
            f"thr={float(threshold):.3f} "
            f"accepted={accepted}"
        )
        return accepted

    def _speaker_gate_accepts(self, wakeword_score: float) -> bool:
        """Return True if wakeword (+ optional speaker) gates pass."""
        self._last_speaker_score = None
        if wakeword_score < self.wakeword_score_threshold:
            return False
        if not self.speaker_verification_enabled:
            return True
        if self.speaker_encoder is None or self.speaker_profile is None or self.speaker_threshold is None:
            return True

        return self._score_speaker_pcm(
            self._buffered_wake_word_pcm(),
            self.target_rate,
            threshold=float(self.speaker_threshold),
            label=f"wakeword score={wakeword_score:.3f}",
        )

    def _command_speaker_accepts(self, audio) -> bool:
        """Return True if command audio passes the speaker gate (or gating is off)."""
        if not self.speaker_verification_enabled or not self.speaker_filter_commands:
            return True
        if (
            self.speaker_encoder is None
            or self.speaker_profile is None
            or self.command_speaker_threshold is None
        ):
            return True

        sample_rate = int(getattr(audio, "sample_rate", None) or self.target_rate)
        pcm = np.frombuffer(audio.get_raw_data(), dtype=np.int16)
        return self._score_speaker_pcm(
            pcm,
            sample_rate,
            threshold=float(self.command_speaker_threshold),
            label="command",
        )

    def _detect_wake_word(self) -> bool:
        """Listen for wake word activation."""
        with self._wakeword_io_lock:
            try:
                if not self.stream:
                    print("Opening audio stream")
                    try:
                        self.stream = self.audio.open(
                            rate=self.target_rate,
                            channels=1,
                            format=pyaudio.paInt16,
                            input=True,
                            input_device_index=self.input_device_index,
                            frames_per_buffer=self.target_frames
                        )
                        self.input_rate = self.target_rate
                        self.stream_frames = self.target_frames
                    except Exception as open_target_err:
                        print(f"Failed to open stream at {self.target_rate} Hz on device {self.input_device_index}: {open_target_err}")
                        # Try default device at target rate
                        try:
                            self.stream = self.audio.open(
                                rate=self.target_rate,
                                channels=1,
                                format=pyaudio.paInt16,
                                input=True,
                                input_device_index=None,
                                frames_per_buffer=self.target_frames
                            )
                            self.input_rate = self.target_rate
                            self.stream_frames = self.target_frames
                        except Exception:
                            pass
                        try:
                            if self.input_device_index is None:
                                device_info = self.audio.get_default_input_device_info()
                            else:
                                device_info = self.audio.get_device_info_by_index(self.input_device_index)
                            native_rate = int(device_info.get("defaultSampleRate", self.target_rate))
                        except Exception as device_err:
                            print(f"Failed to query audio device {self.input_device_index}: {device_err}")
                            native_rate = self.target_rate

                        buffer_size = max(int(round(self.target_frames * native_rate / self.target_rate)), 1)

                        # Try native rate on preferred device; if it fails, try default device
                        try:
                            self.stream = self.audio.open(
                                rate=native_rate,
                                channels=1,
                                format=pyaudio.paInt16,
                                input=True,
                                input_device_index=self.input_device_index,
                                frames_per_buffer=buffer_size
                            )
                        except Exception as e_native_pref:
                            print(f"Preferred device at native rate failed: {e_native_pref}")
                            self.stream = self.audio.open(
                                rate=native_rate,
                                channels=1,
                                format=pyaudio.paInt16,
                                input=True,
                                input_device_index=None,
                                frames_per_buffer=buffer_size
                            )
                        self.input_rate = native_rate
                        self.stream_frames = buffer_size
                audio_frame = self.stream.read(self.stream_frames, exception_on_overflow=False)
                if not audio_frame:
                    raise RuntimeError("Audio input returned an empty frame.")
                self._mark_audio_input_active(frame_received=True)
                self._end_audio_command_handoff()
                pcm = np.frombuffer(audio_frame, dtype=np.int16)
                if self.input_rate and self.input_rate != self.target_rate:
                    pcm = resample_poly(pcm, self.target_rate, self.input_rate)
                    pcm = np.clip(np.round(pcm), -32768, 32767).astype(np.int16)
                    if pcm.shape[0] > self.target_frames:
                        pcm = pcm[:self.target_frames]
                    elif pcm.shape[0] < self.target_frames:
                        pad_width = self.target_frames - pcm.shape[0]
                        pcm = np.pad(pcm, (0, pad_width), mode="edge")

                # Ensure no interpreter-owned view leaks into TFLite path.
                pcm = np.ascontiguousarray(pcm.copy())

                # Add to audio buffer (keep recent frames)
                self.wake_word_audio_buffer.append(pcm)
                if len(self.wake_word_audio_buffer) > self.buffer_max_frames:
                    self.wake_word_audio_buffer.pop(0)  # Remove oldest frame

                recording_started = time.perf_counter()
                prediction = self.oow_model.predict(pcm)
                score = max(float(v) for v in prediction.values())
                if score < self.wakeword_score_threshold:
                    return False

                accepted = self._speaker_gate_accepts(score)
                voice_recording.wakeword(self, prediction, score, accepted, recording_started)
                # Always reset after a wakeword hit so a rejected speaker
                # does not leave the detector stuck in a high-score state.
                self.oow_model.reset()
                return accepted

            except Exception as e:
                print(f"Error in wake word detection: {e}")
                self._mark_audio_input_error(e)
                if self.stream:
                    try:
                        if self.stream.is_active():
                            self.stream.stop_stream()
                    except Exception:
                        pass
                    try:
                        self.stream.close()
                    except Exception:
                        pass
                self.stream = None
                self.input_rate = None
                self.stream_frames = self.target_frames
                return False

    def _release_wake_stream(self):
        with self._wakeword_io_lock:
            if self.stream:
                try:
                    if self.stream.is_active():
                        self.stream.stop_stream()
                except Exception:
                    pass
                try:
                    self.stream.close()
                except Exception:
                    pass
                self.stream = None
                self.input_rate = None
                self.stream_frames = self.target_frames
            self._mark_audio_input_inactive()

    def _save_wake_word_audio(self):
        """Save the buffered wake word audio to a WAV file with timestamp filename.
        Duration matches training data format: 0.940 seconds (15047 samples at 16kHz).
        """
        if not self.save_audio_data:
            return  # Skip saving if flag is disabled
        
        try:
            if not self.wake_word_audio_buffer:
                print("No audio buffer to save")
                return
            
            # Concatenate all buffered audio frames
            audio_data = np.concatenate(self.wake_word_audio_buffer)
            
            # Trim or pad to exactly match target duration (0.940 seconds, 15047 samples)
            current_samples = len(audio_data)
            target_samples = self.target_wake_word_samples
            
            if current_samples > target_samples:
                # Trim from the end (keep the most recent audio)
                audio_data = audio_data[-target_samples:]
            elif current_samples < target_samples:
                # Pad with zeros at the beginning
                pad_length = target_samples - current_samples
                audio_data = np.pad(audio_data, (pad_length, 0), mode='constant', constant_values=0)
            
            # Ensure it's exactly the right length
            audio_data = audio_data[:target_samples]
            
            # Generate timestamp-based filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # Include milliseconds
            filename = f"wakeword_{timestamp}.wav"
            
            # Ensure we're in the vppv_voice directory or save to current directory
            save_dir = os.path.join(_project_root, "datasets", "audio_data", "wakeword")
            os.makedirs(save_dir, exist_ok=True)
            filepath = os.path.join(save_dir, filename)
            
            # Save to WAV file (16-bit PCM, mono, at target_rate)
            wavfile.write(filepath, self.target_rate, audio_data)
            actual_duration = len(audio_data) / self.target_rate
            print(f"Wake word audio saved to: {filepath} (duration: {actual_duration:.3f}s, samples: {len(audio_data)})")
            
        except Exception as e:
            print(f"Error saving wake word audio: {e}")

    def _sanitize_command_text(self, text: str) -> str:
        """Sanitize command text for use in filename.
        Converts to lowercase, replaces spaces with underscores, removes special characters.
        """
        # Convert to lowercase and replace spaces with underscores
        sanitized = re.sub(r'\s+', '_', text.strip().lower())
        # Remove any characters that aren't alphanumeric, underscore, or hyphen
        sanitized = re.sub(r'[^a-z0-9_-]', '', sanitized)
        # Limit length to avoid overly long filenames
        if len(sanitized) > 50:
            sanitized = sanitized[:50]
        return sanitized

    def save_command_audio(self, text: str, audio) -> Optional[str]:
        """Save command audio to a WAV file with command name and timestamp.
        
        Args:
            text: The recognized command text (e.g., "move the arm up")
            audio: The AudioData object from speech_recognition
            
        Returns:
            The filepath if successful, None otherwise.
        """
        if not self.save_audio_data:
            return None  # Skip saving if flag is disabled
        
        try:
            if audio is None:
                print("No audio data to save")
                return None
            
            # Get raw audio data
            raw_audio = audio.get_raw_data()
            audio_data = np.frombuffer(raw_audio, dtype=np.int16)
            
            # Get sample rate from audio object, fallback to target_rate
            sample_rate = getattr(audio, "sample_rate", None) or self.target_rate
            
            # Sanitize command text for filename
            sanitized_command = self._sanitize_command_text(text)
            if not sanitized_command:
                sanitized_command = "command"  # Fallback if sanitization results in empty string
            
            # Generate timestamp-based filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # Include milliseconds
            filename = f"{sanitized_command}_{timestamp}.wav"
            
            # Save directory for command audio
            save_dir = os.path.join(_project_root, "datasets", "audio_data", "commands")
            os.makedirs(save_dir, exist_ok=True)  # Ensure directory exists
            
            filepath = os.path.join(save_dir, filename)
            
            # Save to WAV file (16-bit PCM, mono, at sample_rate)
            wavfile.write(filepath, sample_rate, audio_data)
            actual_duration = len(audio_data) / sample_rate
            print(f"Command audio saved to: {filepath} (duration: {actual_duration:.3f}s, samples: {len(audio_data)})")
            
            # Append to ground truth file
            gt_filepath = os.path.join(save_dir, 'gt_voice.txt')
            try:
                with open(gt_filepath, 'a', encoding='utf-8') as gt_file:
                    # Format: 'filepath', 'ground truth text'
                    gt_file.write(f"'{filepath}', '{text}'\n")
                print(f"Ground truth entry added to: {gt_filepath}")
            except Exception as gt_err:
                print(f"Warning: Failed to write to ground truth file: {gt_err}")
            
            return filepath
            
        except Exception as e:
            print(f"Error saving command audio: {e}")
            return None

    def _init_command_microphone(self, force_native: bool = False):
        candidate_rates = []
        if force_native:
            if self.native_input_rate:
                candidate_rates.append(self.native_input_rate)
        else:
            if self.target_rate:
                candidate_rates.append(self.target_rate)
        if self.native_input_rate and self.native_input_rate not in candidate_rates:
            candidate_rates.append(self.native_input_rate)
        if None not in candidate_rates:
            candidate_rates.append(None)

        last_error = None
        for rate in candidate_rates:
            kwargs = {
                "device_index": self.input_device_index,
                "chunk_size": self.target_frames,
            }
            if rate is not None:
                kwargs["sample_rate"] = rate
            else:
                # Let SpeechRecognition choose its default
                kwargs["sample_rate"] = self.native_input_rate
            try:
                mic = sr.Microphone(**kwargs)
                self.microphone = mic
                self.command_input_rate = mic.SAMPLE_RATE
                print(f"Command microphone initialized at {self.command_input_rate} Hz (requested {rate or self.native_input_rate})")
                return
            except Exception as err:
                print(f"Failed to initialize command microphone at {rate or self.native_input_rate} Hz: {err}")
                last_error = err
                continue

        raise RuntimeError(
            f"Unable to initialize command microphone for device {self.input_device_index}"
        ) from last_error

    def _auto_select_input_device(self) -> Optional[int]:
        """
        Prefer a device whose name contains 'DELI' or ALSA card alias 'Audio_2',
        with at least 1 input channel. Fall back to None (default device).
        """
        try:
            pa = self.audio
            num = pa.get_device_count()
            candidate_idx = None
            for i in range(num):
                info = pa.get_device_info_by_index(i)
                name = str(info.get("name", "")).lower()
                in_ch = int(info.get("maxInputChannels", 0))
                if in_ch > 0 and ("deli" in name or "audio_2" in name):
                    candidate_idx = i
                    break
            if candidate_idx is not None:
                print(f"Selected input device index {candidate_idx} for DELI/Audio_2")
                return candidate_idx
            for i in range(num):
                info = pa.get_device_info_by_index(i)
                if int(info.get("maxInputChannels", 0)) > 0:
                    candidate_idx = i
                    break
            if candidate_idx is not None:
                print(f"No DELI device found, using first input-capable device index {candidate_idx}")
                return candidate_idx
        except Exception as e:
            print(f"Auto device selection failed: {e}")
        print("Falling back to default input device")
        return None

    @voice_recording.record_command
    def _listen_for_command(self) -> Optional[str]:
        """Listen and transcribe voice command."""
        self._ensure_speaker_verification_loaded()
        attempts = 2
        for attempt in range(attempts):
            self._begin_audio_command_handoff()
            force_native = attempt > 0
            if force_native:
                self.microphone = None
            if self.microphone is None:
                try:
                    self._init_command_microphone(force_native=force_native)
                except Exception as mic_init_err:
                    print(f"Command microphone initialization failed: {mic_init_err}")
                    self._mark_audio_input_error(mic_init_err)
                    return None

            self._release_wake_stream()
            audio = None

            try:
                with self.microphone as source:
                    self._mark_audio_input_active(command_listening=True)
                    print("Listening for command...")

                    # Calibrate for ambient noise first (reduced duration for speed)
                    self.recognizer.adjust_for_ambient_noise(source, duration=0.3)

                    # Make microphone less sensitive to noise (higher threshold = less sensitive)
                    self.recognizer.energy_threshold = max(self.recognizer.energy_threshold * 1.5, 300)

                    # Optimize for faster recognition
                    self.recognizer.dynamic_energy_threshold = True
                    self.recognizer.dynamic_energy_adjustment_damping = 0.15
                    self.recognizer.dynamic_energy_ratio = 1.5

                    # Get language-specific pause threshold
                    pause_threshold = self.config["commands"][
                        "pause_threshold_seconds"
                    ].get(
                        "en", 0.8
                    )
                    self.recognizer.pause_threshold = pause_threshold

                    print('start listening')
                    audio = self.recognizer.listen(
                        source,
                        timeout=self.config["commands"]["command_timeout_seconds"],
                        phrase_time_limit=self.config["commands"][
                            "phrase_time_limit_seconds"
                        ],
                    )
                    self._mark_audio_input_active(frame_received=True)
                    print('end listening')

            except sr.WaitTimeoutError:
                print("Command listening timed out")
                self._mark_audio_input_active(frame_received=True)
                return None
            except (AssertionError, OSError, IOError, ValueError) as capture_err:
                print(f"Command capture failed (attempt {attempt + 1}/{attempts}): {capture_err}")
                self._mark_audio_input_error(capture_err)
                self.microphone = None
                if attempt + 1 == attempts:
                    return None
                continue

            if audio is None:
                continue
            voice_recording.command_audio(self, audio)

            # source_rate = getattr(audio, "sample_rate", None) or self.command_input_rate or self.target_rate
            # if source_rate != self.target_rate:
                # raw_audio = audio.get_raw_data()

                # pcm_audio = np.frombuffer(raw_audio, dtype=np.int16)
                # pcm_audio = resample_poly(pcm_audio, self.target_rate, source_rate)
                # pcm_audio = np.clip(np.round(pcm_audio), -32768, 32767).astype(np.int16)
                # audio = sr.AudioData(pcm_audio.tobytes(), self.target_rate, audio.sample_width)
                # self.command_input_rate = self.target_rate
            raw_audio = audio.get_raw_data(
                                                convert_rate=16000,  # Whisper expects 16 kHz
                                                convert_width=2,     # Two bytes per sample: int16
                                            )
            # Reject impostor speakers before spending time on Whisper.
            if not self._command_speaker_accepts(audio):
                print("Command rejected by speaker verification")
                return None

            try:
                print('start recognition')
                regonition_start_time = time.time()
                # model_name = "turbo" if self.full_mode else "base"

                # if self.current_language == "zh":
                #     text = self.recognizer.recognize_whisper(
                #         audio,
                #         model=model_name,
                #         language="chinese",
                #     )
                # else:
                # text = self.recognizer.recognize_whisper(
                #     audio,
                #     model=model_name,
                #     language="english",
                # )
                # raw_audio = audio.get_raw_data(
                # convert_rate=16000,
                # convert_width=2,
                # )

                audio_array = np.frombuffer(raw_audio, dtype=np.int16)
                audio_array = audio_array.astype(np.float32) / 32768.0

                with torch.inference_mode():
                    result = self.whisper_model.transcribe(
                        audio_array,
                        language=self.whisper_language,
                        task="transcribe",
                        temperature=0,
                        fp16=self.whisper_device == "cuda",
                    )

                text = result["text"].strip().lower()
                recognition_end_time = time.time()
                recognition_time = recognition_end_time - regonition_start_time
                print(f'end recognition, duration: {recognition_time}')

                text = text.lower()
                print(f"Recognized command: {text}")
                return text, audio

            except sr.UnknownValueError:
                print("Whisper could not understand the command")
                return None

    def _load_whisper_model(self):
        import whisper
        whisper_cfg = self.config.get("whisper", {})

        checkpoint_path = os.environ.get("SURGICALCOPILOT_WHISPER_CHECKPOINT") or whisper_cfg.get(
            "checkpoint_path",
            "voice/tiny-finetuned_400_data.pt",
        )
        if not os.path.isabs(checkpoint_path):
            checkpoint_path = os.path.join(model_assets_dir(), checkpoint_path)

        requested_device = whisper_cfg.get("device", "auto")
        if requested_device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = requested_device

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Whisper is configured for CUDA, but CUDA is unavailable.")

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"Fine-tuned Whisper checkpoint not found:{checkpoint_path}")

        started_at = time.perf_counter()
        self.whisper_device = device
        self.whisper_language = whisper_cfg.get("language", "en")
        self.whisper_model = whisper.load_model(
            checkpoint_path,
            device=device,
        )
        self.whisper_model.eval()

        print(
            f"Fine-tuned Whisper loaded once on {device} in "
            f"{time.perf_counter() - started_at:.3f}s")

    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"Failed to load config: {e}")
            raise

    def _preload_whisper_model(self):
        # Resolve preload sample robustly regardless of launch working directory.
        script_dir = os.path.abspath(os.path.dirname(__file__))
        sample_candidates = [
            os.path.join(script_dir, "dummy.wav"),
            os.path.join(script_dir, "assets", "dummy.wav"),
            os.path.abspath("dummy.wav"),
        ]
        sample_wav_path = next((p for p in sample_candidates if os.path.exists(p)), None)
        print("loading")

        if sample_wav_path is None:
            # Non-fatal: preload only warms up Whisper for lower first-use latency.
            print("Whisper preload skipped: sample audio 'dummy.wav' not found.")
            print("loading success")
            return

        # Load and recognize the sample audio to preload the model
        try:
            with sr.AudioFile(sample_wav_path) as source:
                audio = self.recognizer.record(source)
            
                model_name = "turbo" if self.full_mode else "base"
                if self.current_language == "zh":
                    text = self.recognizer.recognize_whisper(
                        audio,
                        model=model_name,
                        language="chinese",
                    )
                    text = self.cc.convert(text)
                else:
                    text = self.recognizer.recognize_whisper(
                        audio,
                        model=model_name,
                        language="english",
                    )
        except sr.UnknownValueError:
            # This is expected if the audio doesn't contain speech
            pass
        except Exception as e:
            print(f"Error preloading whisper model: {e}")

        print("loading success")

    def calculate_camTbase_matrices(self, arm):
        """
        Calculate camera-to-base transformation matrices for a single arm.
        Both read_pose_twist_jaw() and measured_cp() must be from the SAME arm.
        
        Returns:
            cam_T_basePSM: transforms FROM RCM TO camera (RCM → camera)
            basePSM_T_cam: transforms FROM camera TO RCM (camera → RCM)
        
        Usage (matching manipulation_csr_with_pre_grasp.py):
            To transform a point from camera to RCM:
                psm_goal = basePSM_T_cam[:3,:3] @ cam_goal + basePSM_T_cam[:3,3]
            To transform a direction from camera to RCM:
                rcm_direction = basePSM_T_cam[:3,:3] @ cam_direction
        """
        if bool(getattr(player_opts, "use_calibrated_function", False)):
            proxy_ecm = getattr(self, "p2", None)
            if proxy_ecm is None:
                raise RuntimeError(
                    "PSA2 proxy is unavailable for the calibrated camera-to-RCM transform."
                )
            cam_T_basePSM = compute_cam_T_rcmtool(
                proxy_tool=arm,
                proxy_ecm=proxy_ecm,
            )
        else:
            # Get tip pose (from read_pose_twist_jaw) - position in CAMERA frame
            arm.read_pose_twist_jaw()
            ecm_pos = arm.pose.p
            ecm_rot = arm.pose.M
            tip_pose_psm = np.array([[ecm_rot[0,0], ecm_rot[0,1], ecm_rot[0,2], ecm_pos[0]],
                                    [ecm_rot[1,0], ecm_rot[1,1], ecm_rot[1,2], ecm_pos[1]],
                                    [ecm_rot[2,0], ecm_rot[2,1], ecm_rot[2,2], ecm_pos[2]],
                                    [0,0,0,1]])

            # Get RCM pose (from measured_cp) - position in RCM frame - MUST be same arm!
            psm_pose = read_command_cp(arm)
            psm_pos = psm_pose.p
            psm_rot = psm_pose.M
            rcm_pose_psm = np.array([[psm_rot[0,0], psm_rot[0,1], psm_rot[0,2], psm_pos[0]],
                                    [psm_rot[1,0], psm_rot[1,1], psm_rot[1,2], psm_pos[1]],
                                    [psm_rot[2,0], psm_rot[2,1], psm_rot[2,2], psm_pos[2]],
                                    [0,0,0,1]])
            cam_T_basePSM = tip_pose_psm @ np.linalg.inv(rcm_pose_psm)

        # Also compute inverse: basePSM_T_cam transforms FROM camera TO RCM
        basePSM_T_cam = np.linalg.inv(cam_T_basePSM)
        
        return cam_T_basePSM, basePSM_T_cam

    def read_current_pose(self, arm):
        """Read current pose of the given arm proxy."""
        robot_pose = read_command_cp(arm)
        robot_pos = robot_pose.p
        robot_rot = robot_pose.M
        return robot_pos, robot_rot

    def load_arms(self):
        # Simplified: Always load PSM2 (camera) and PSM4 (arm)
        print("Loading PSM2 (camera) and PSM4 (arm)...")
        
        # Load PSM2 for camera control
        print("Connecting to PSM2 (camera)...")
        self.p2 = ArmProxy(node_, "psa2")
        while(not self.p2.is_connected):
            print("Waiting for PSM2 connection...")
            read_measured_cp(self.p2)
        print("PSM2 connected successfully!")
        
        # Load PSM4 for arm control
        print("Connecting to PSM4 (arm)...")
        # self.p4 = ArmProxy(node_, "psa1")
        # while(not self.p4.is_connected):
        #     print("Waiting for PSM4 connection...")
        #     self.p4.measured_cp()
        # print("PSM4 connected successfully!")
        
        print("Both arms loaded: PSM2 (camera) and PSM4 (arm)")
        
    def get_action_cam_frame(self, text, current_pos, current_rot):
        """
        Move arm in camera-relative directions.
        
        Uses basePSM_T_cam (camera → RCM) to transform directions,
        matching the pattern in manipulation_csr_with_pre_grasp.py:
            rcm_direction = basePSM_T_cam[:3,:3] @ cam_direction
        """
        words = set(re.findall(r"[a-z0-9]+", text.lower()))
        current_pos_np = np.array([current_pos[0], current_pos[1], current_pos[2]])
        jaw = -1
        
        # Define direction in camera frame
        if "left" in words:
            cam_direction = np.array([-0.02, 0, 0])  # Left in camera view
        elif "right" in words:
            cam_direction = np.array([0.02, 0, 0])   # Right in camera view
        elif "up" in words:
            cam_direction = np.array([0, -0.02, 0])  # Up in camera view (Y points down)
        elif "down" in words:
            cam_direction = np.array([0, 0.02, 0])   # Down in camera view
        elif "in" in words:
            cam_direction = np.array([0, 0, 0.02])   # Into the scene (along optical axis)
        elif "out" in words:
            cam_direction = np.array([0, 0, -0.02])  # Out of the scene
        elif 'open' in words:
            # No movement, just open jaw
            new_pos = PyCSR.Vector(current_pos_np[0], current_pos_np[1], current_pos_np[2])
            move_goal = PyCSR.Frame(current_rot, new_pos)
            return move_goal, 0.5
        else:
            print(f"Invalid action command: '{text}'. Please try: up, down, left, right, in, out")
            return None, None
        
        # Transform direction FROM camera frame TO RCM frame
        # Using basePSM_T_cam directly (same as manipulation_csr_with_pre_grasp.py line 224)
        action = self.basePSM_T_cam[:3, :3] @ cam_direction
        
        assert np.linalg.norm(action) <= 0.03
        new_pos = current_pos_np + action
        new_pos = PyCSR.Vector(new_pos[0], new_pos[1], new_pos[2])
        move_goal = PyCSR.Frame(current_rot, new_pos)
        return move_goal, jaw
    
    def get_action(self, text, current_pos, current_rot):
        current_pos_np = np.array([current_pos[0],current_pos[1],current_pos[2]])
        # result = self.whisper_model.transcribe(audio_path)
        # print(result["text"])
        if "left" in text:
            action = np.array([-0.02, 0, 0])
        elif "right" in text:
            action = np.array([0.02, 0, 0])
        elif "up" in text:
            action = np.array([0, 0.02, 0])
        elif "down" in text:
            action = np.array([0, -0.02, 0])
        elif "in" in text:
            action = np.array([0, 0, -0.02])
        elif "out" in text:
            action = np.array([0, 0, 0.02])
        else:
            print(f"Invalid action command: '{text}'. Please try: up, down, left, right, forward, backward")
            return None
        assert np.linalg.norm(action) <= 0.03
        new_pos = current_pos_np + action
        new_pos=PyCSR.Vector(new_pos[0], new_pos[1], new_pos[2])
        move_goal = PyCSR.Frame(current_rot, new_pos)
        return move_goal
                
    def select_arm_from_text(self, text: str) -> Optional[str]:
        t = text.lower()
        # PSA4 is the only arm controlled by the AI/voice workflow.
        if any(keyword in t for keyword in ["camera", "cam", "镜头", "内镜", "psm2", "2"]):
            return None
        
        # For arm/instrument control, always use PSM4
        if any(keyword in t for keyword in ["arm", "psm", "psm4", "4", "instrument", "tool"]):
            return 'PSM4' if hasattr(self, 'p4') else None
            
        # Default fallback for arm control
        return 'PSM4' if hasattr(self, 'p4') else None

    def get_proxy_by_id(self, arm_id):
        # Handle list input (e.g., player_opts.psa_num = ["psa4", "psa2", "psa1"])
        if isinstance(arm_id, list):
            arm_id = arm_id[0] if arm_id else None
        if arm_id is None:
            print("No arm_id provided.")
            return None
        
        # Normalize arm_id to handle different naming conventions
        arm_id_lower = str(arm_id).lower()
        
        # Check for PSM2/psa2 (camera)
        if any(x in arm_id_lower for x in ['psm2', 'psa2', '2']) and hasattr(self, 'p2'):
            return self.p2
        # Check for PSM4/psa4 (arm)
        if any(x in arm_id_lower for x in ['psm4', 'psa4', '4']) and hasattr(self, 'p4'):
            return self.p4
        # Check for PSM1/psa1
        if any(x in arm_id_lower for x in ['psm1', 'psa1', '1']) and hasattr(self, 'p1'):
            return self.p1
        # Check for PSM3/psa3
        if any(x in arm_id_lower for x in ['psm3', 'psa3', '3']) and hasattr(self, 'p3'):
            return self.p3
        
        print(f"Arm {arm_id} not available or not initialized.")
        return None

    def check_reachability(self, target_pos: np.ndarray, current_pos: np.ndarray = None, arm_id: str = None) -> Tuple[bool, str]:
        """
        Check if target position is reachable by the arm.
        
        Args:
            target_pos: Target position as np.array([x, y, z]) in RCM frame
            current_pos: Current position as np.array([x, y, z]) in RCM frame (optional, for step distance check)
            arm_id: Arm identifier (optional, for reading current position if not provided)
        
        Returns:
            (is_reachable: bool, warning_message: str)
            - If is_reachable is False, warning_message contains the reason
            - If is_reachable is True, warning_message is empty or contains info
        """
        # Optional step-distance check with current pose.
        if current_pos is None and arm_id is not None:
            try:
                proxy = self.get_proxy_by_id(arm_id)
                if proxy is not None:
                    current_pose = read_command_cp(proxy)
                    current_pos = np.array([current_pose.p[0], current_pose.p[1], current_pose.p[2]])
            except Exception:
                pass
        return check_position_reachability(
            target_pos=np.asarray(target_pos),
            workspace_limits=self.workspace_limits,
            current_pos=np.asarray(current_pos) if current_pos is not None else None,
        )

    def read_current_pose_by_id(self, arm_id: str):
        arm = self.get_proxy_by_id(arm_id)
        if arm is None:
            print(f"Cannot read pose: arm {arm_id} not available")
            return None, None
        robot_pose = read_command_cp(arm)
        robot_pos = robot_pose.p
        robot_rot = robot_pose.M
        return robot_pos, robot_rot

    def read_current_pose_with_camTworld(self, arm_id: str):
        """
        Read the current pose of the specified arm and compute camera-to-RCM transformation.
        
        The transformation is computed from the TOOL ARM being controlled because:
        - read_pose_twist_jaw() on tool arm → tool tip in CAMERA frame
        - measured_cp() on tool arm → tool tip in RCM frame
        
        Sets both:
        - cam_T_basePSM: RCM → camera
        - basePSM_T_cam: camera → RCM (used for transforming directions)
        """
        arm = self.get_proxy_by_id(arm_id)
        if arm is None:
            print(f"Cannot read pose: arm {arm_id} not available")
            return None, None
        
        # Get current pose of the arm being controlled (in RCM frame)
        robot_pose = read_command_cp(arm)
        robot_pos = robot_pose.p
        robot_rot = robot_pose.M
        
        # Compute both transformation matrices from the TOOL ARM
        # Matches the pattern in super_player_voice_control_visualize_cool_new_pipeline.py
        self.cam_T_basePSM, self.basePSM_T_cam = self.calculate_camTbase_matrices(arm)
        
        return robot_pos, robot_rot


if __name__=="__main__":
    player = VoicePlayer()
    # player.load_whisper_model()
    player.load_oow_model()  # Load the wake word model
    player.load_arms()  # Load both PSM2 (camera) and PSM4 (arm)
    breakpoint()
    # player.p.jaw.move_jp(np.array([-0.5]))
    import time

    for i in range(100):
        player.load_oow_model()
        print("Listening for wake word...")
        while True:
            if player._detect_wake_word():
                print("Wake word detected! Breaking out of loop.")
                break
            time.sleep(0.1)  # Small delay to prevent excessive CPU usage
        
        print("Listening for command...")
        while True:
            starttime = time.time()
            text, audio = player._listen_for_command()
            if text:
                endtime = time.time()
                print(endtime-starttime)
                print(f"Recognized command: {text}")
                break
            

            time.sleep(0.1)  # Small delay to prevent excessive CPU usage
        # exit()
        # # Clean up audio stream
        if player.stream:
            player.stream.stop_stream()
            player.stream.close()
            player.stream=None
        # player.audio.terminate()
        
        # Handle arm commands (PSM4)
        if any(keyword in text for keyword in ['arm', 'psm4', 'instrument', 'tool', 'on']):
            current_pos, current_rot = player.read_current_pose_with_camTworld('PSM4')
            if current_pos is not None and current_rot is not None:
                move_goal, jaw = player.get_action_cam_frame(text, current_pos, current_rot)
                if move_goal is not None:
                    move_command_cp(player.p4, move_goal, acc=1, duration=3, jaw=jaw)
                    print(f"PSM4 (arm) moved: {text}")
                else:
                    print("Invalid arm command")
            else:
                print("Could not read PSM4 pose")
                
        # Handle camera commands (PSM2)
        # elif any(keyword in text for keyword in ['camera', 'cam', 'psm2', '镜头', '内镜']):
        #     current_pos, current_rot = player.read_current_pose_by_id('PSM2')
        #     if current_pos is not None and current_rot is not None:
        #         move_goal = player.get_action(text, current_pos, current_rot)
        #         if move_goal is not None:
        #             print(move_goal)
        #             player.p2.move_cp(move_goal, acc=1, duration=3, jaw=-1.0)
        #             print(f"PSM2 (camera) moved: {text}")
        #         else:
        #             print("Invalid camera command")
        #     else:
        #         print("Could not read PSM2 pose")
        # print("Wake word detection finished.")

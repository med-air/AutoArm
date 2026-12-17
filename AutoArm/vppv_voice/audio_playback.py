"""Play pre-recorded audio files only (no TTS). Raises if playback is not possible."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional

from playsound import playsound


def play_prerecorded_audio(path: str, *, block: bool = False) -> None:
    """
    Play ``path`` using playsound, then mpv/ffplay if needed.
    Raises FileNotFoundError if the file is missing, RuntimeError if all backends fail.
    """
    path = os.path.normpath(os.path.abspath(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Audio file not found: {path}")

    last_exc: Optional[BaseException] = None
    try:
        playsound(path, block=block)
        return
    except Exception as e:
        last_exc = e

    specs = (
        (["mpv", "--no-terminal", "--really-quiet", path], 120),
        (["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path], 120),
    )
    for cmd, timeout_sec in specs:
        exe = cmd[0]
        if shutil.which(exe) is None:
            continue
        try:
            if block:
                subprocess.run(
                    cmd,
                    check=False,
                    timeout=timeout_sec,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            return
        except Exception as e2:
            last_exc = e2
            continue

    raise RuntimeError(
        f"Could not play audio file {path!r}. "
        f"playsound failed ({last_exc!r}). "
        "mpv/ffplay fallback did not succeed; install mpv or ffmpeg (ffplay), "
        "or use a WAV format supported by playsound on this system."
    ) from last_exc

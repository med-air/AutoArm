"""Bounded, best-effort voice WAV/JSON writer; no microphone or robot reads."""
import atexit
import datetime
import functools
import json
from pathlib import Path
import queue
import sys
import threading
import time
import uuid
import wave


_queue = queue.Queue(maxsize=64)
_start_lock = threading.Lock()
_worker = None
_disabled = False
dropped_records = 0


def _write(item):
    path, pcm, metadata, patch = item
    path.parent.mkdir(parents=True, exist_ok=True)
    if patch:
        if not path.exists():
            return  # Original may have been dropped under overload.
        metadata = {**json.loads(path.read_text()), **metadata}
    elif pcm is not None:
        with wave.open(str(path.with_suffix('.wav')), 'wb') as stream:
            stream.setnchannels(1)
            stream.setsampwidth(metadata['sample_width_bytes'])
            stream.setframerate(metadata['sample_rate_hz'])
            stream.writeframes(pcm)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def _run():
    global _disabled
    while True:
        item = _queue.get()
        try:
            if item is None:
                return
            _write(item)
        except Exception as exc:
            _disabled = True
            print(f'[VOICE_RECORDING] Recording disabled: {exc}', flush=True)
            return
        finally:
            _queue.task_done()


def _offer(path, pcm, metadata, patch=False):
    global _worker, dropped_records
    try:
        if _disabled:
            return None
        if _worker is None:
            if not _start_lock.acquire(blocking=False):
                dropped_records += 1
                return None
            try:
                if _worker is None:
                    worker = threading.Thread(target=_run, name='VoiceRecording', daemon=True)
                    worker.start()
                    _worker = worker
            finally:
                _start_lock.release()
        _queue.put_nowait((path, pcm, metadata, patch))
        return str(path.with_suffix('.wav')) if pcm is not None else str(path)
    except Exception:
        dropped_records += 1
        return None


def _path(kind):
    opts = getattr(sys.modules.get('config.runtime_options'), 'player_opts', None)
    root = getattr(opts, 'task_recording_root', None) or Path(__file__).resolve().parents[2] / 'datasets'
    now = datetime.datetime.now()
    identifier = now.strftime('%H%M%S_%f_') + uuid.uuid4().hex[:8]
    return Path(root) / now.strftime('%Y-%m-%d') / 'voice_records' / kind / (identifier + '.json')


def wakeword(player, prediction, score, accepted, started):
    try:
        if not player.save_audio_data:
            return
        elapsed = time.perf_counter() - started
        pcm = player._buffered_wake_word_pcm()
        path = _path('wakewords')
        player._voice_wakeword_id = path.stem if accepted else None
        _offer(path, pcm.astype('<i2').tobytes() if pcm is not None else None,
               dict(id=path.stem, recorded_at_unix=time.time(), accepted=bool(accepted),
                    wakeword_score=float(score), model_scores={k: float(v) for k, v in prediction.items()},
                    wakeword_threshold=float(player.wakeword_score_threshold),
                    speaker_score=getattr(player, '_last_speaker_score', None),
                    speaker_verification_enabled=bool(getattr(player, 'speaker_verification_enabled', False)),
                    speaker_threshold=getattr(player, 'speaker_threshold', None),
                    processing_time_s=elapsed, timing_scope='model prediction and speaker gate; excludes capture and saving',
                    sample_rate_hz=int(player.target_rate), sample_width_bytes=2,
                    audio_available=pcm is not None))
    except Exception:
        pass


def command_audio(player, audio):
    state = getattr(player, '_voice_record', None)
    if state is not None:
        state['audio'] = audio
        state['processing_started'] = time.perf_counter()


def record_command(fn):
    @functools.wraps(fn)
    def wrapped(player, *args, **kwargs):
        if not getattr(player, 'save_audio_data', False):
            return fn(player, *args, **kwargs)
        state = dict(started=time.perf_counter(), audio=None)
        player._voice_record = state
        player._voice_command_path = None
        player._last_speaker_score = None
        result, error = None, None
        try:
            result = fn(player, *args, **kwargs)
            return result
        except Exception as exc:
            error = str(exc)
            raise  # Preserve the recognition error policy.
        finally:
            try:
                ended = time.perf_counter()
                audio = state['audio']
                text = result[0] if result else None
                path = _path('commands')
                player._voice_command_path = path
                _offer(path, audio.get_raw_data() if audio is not None else None,
                       dict(id=path.stem, wakeword_id=getattr(player, '_voice_wakeword_id', None),
                            recorded_at_unix=time.time(), recognized_text=text,
                            recognition_accepted=bool(text), dispatch_accepted=None, dispatch_status=None,
                            speaker_score=getattr(player, '_last_speaker_score', None),
                            speaker_verification_enabled=bool(getattr(player, 'speaker_verification_enabled', False)),
                            speaker_filter_commands=bool(getattr(player, 'speaker_filter_commands', False)),
                            speaker_threshold=getattr(player, 'command_speaker_threshold', None),
                            processing_time_s=ended - state['processing_started'] if 'processing_started' in state else None,
                            total_time_s=ended - state['started'],
                            timing_scope='processing excludes capture; total includes listening',
                            error=error, audio_available=audio is not None,
                            sample_rate_hz=int(audio.sample_rate) if audio is not None else None,
                            sample_width_bytes=int(audio.sample_width) if audio is not None else None))
            except Exception:
                pass
            player._voice_record = None
    return wrapped


def command_result(player, status, text=None):
    try:
        path = getattr(player, '_voice_command_path', None)
        if player.save_audio_data and path is not None:
            _offer(path, None, dict(dispatch_status=status, dispatch_accepted=status in ('move', 'handled'),
                                   dispatched_text=text), patch=True)
    except Exception:
        pass


def _shutdown():
    try:
        _queue.put_nowait(None)
    except queue.Full:
        pass
    if _worker is not None and _worker is not threading.current_thread():
        _worker.join(timeout=1.0)  # Only at process exit, never in voice control.


atexit.register(_shutdown)

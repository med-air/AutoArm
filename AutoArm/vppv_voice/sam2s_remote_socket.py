"""TCP client for ``agent/sam2s_socket_server.py`` (stdlib + NumPy only)."""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, Dict, List

import numpy as np

_JSON_LEN = struct.Struct("!I")
_UINT32 = struct.Struct("!I")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks: List[bytes] = []
    remaining = n
    while remaining > 0:
        part = sock.recv(remaining)
        if not part:
            raise ConnectionError("socket closed while receiving data")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def _recv_json(sock: socket.socket) -> Dict[str, Any]:
    (jl,) = _JSON_LEN.unpack(_recv_exact(sock, 4))
    raw = _recv_exact(sock, jl)
    return json.loads(raw.decode("utf-8"))


def _send_json(sock: socket.socket, payload: Dict[str, Any]) -> None:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sock.sendall(_UINT32.pack(len(data)) + data)


def _send_image(sock: socket.socket, image_rgb_uint8: np.ndarray) -> None:
    if image_rgb_uint8.dtype != np.uint8:
        raise TypeError("image must be uint8 RGB HWC")
    if image_rgb_uint8.ndim != 3 or image_rgb_uint8.shape[2] != 3:
        raise ValueError("image must be HxWx3 RGB")
    flat = np.ascontiguousarray(image_rgb_uint8).tobytes()
    sock.sendall(_UINT32.pack(len(flat)) + flat)


def _recv_segment_response(sock: socket.socket) -> np.ndarray:
    meta = _recv_json(sock)
    if not meta.get("ok"):
        raise RuntimeError(meta.get("error", "unknown server error"))
    (bl,) = _JSON_LEN.unpack(_recv_exact(sock, 4))
    raw = _recv_exact(sock, bl)
    h = int(meta["height"])
    w = int(meta["width"])
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size != h * w:
        raise ValueError(f"mask size mismatch: got {arr.size}, expected {h * w}")
    return arr.reshape(h, w)


def _normalize_client_host(host: str) -> str:
    """0.0.0.0 is valid for server bind() only; clients must use 127.0.0.1 or a real IP."""
    h = (host or "").strip()
    if h in ("0.0.0.0", "::"):
        return "127.0.0.1"
    return h


class Sam2sRemoteClient:
    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout_sec: float = 120.0,
    ) -> None:
        self.host = _normalize_client_host(host)
        self.port = int(port)
        self.timeout_sec = float(timeout_sec)

    def ping(self) -> bool:
        try:
            with socket.create_connection((self.host, self.port), timeout=5.0) as s:
                s.settimeout(5.0)
                _send_json(s, {"op": "ping"})
                meta = _recv_json(s)
                return bool(meta.get("ok"))
        except OSError:
            return False

    def segment(
        self,
        image_rgb_uint8: np.ndarray,
        *,
        points: List[List[float]],
        labels: List[int],
        obj_id: int = 1,
    ) -> np.ndarray:
        h, w = image_rgb_uint8.shape[:2]
        req: Dict[str, Any] = {
            "op": "segment",
            "height": int(h),
            "width": int(w),
            "points": points,
            "labels": [int(x) for x in labels],
            "obj_id": int(obj_id),
        }
        with socket.create_connection((self.host, self.port), timeout=self.timeout_sec) as s:
            s.settimeout(self.timeout_sec)
            _send_json(s, req)
            _send_image(s, image_rgb_uint8)
            return _recv_segment_response(s)

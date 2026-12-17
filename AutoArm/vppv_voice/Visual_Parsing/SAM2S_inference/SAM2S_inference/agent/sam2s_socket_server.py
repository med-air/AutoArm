#!/usr/bin/env python3
"""
Optional TCP server: same segmentation as the file daemon, for low-latency RPC.

Run from this directory or ensure ``agent/`` is on PYTHONPATH::

    python sam2s_socket_server.py --host 0.0.0.0 --port 17345 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
from typing import Any, Dict, List

import numpy as np
import torch

_agent_dir = os.path.dirname(os.path.abspath(__file__))
if _agent_dir not in sys.path:
    sys.path.insert(0, _agent_dir)

from sam2s_engine import (  # noqa: E402
    default_sam2_repo_root,
    load_sam2_video_predictor,
    segment_once,
)

_JSON_LEN = struct.Struct("!I")
_UINT32 = struct.Struct("!I")


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks: List[bytes] = []
    remaining = n
    while remaining > 0:
        part = conn.recv(remaining)
        if not part:
            raise ConnectionError("connection closed")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def _recv_json(conn: socket.socket) -> Dict[str, Any]:
    (jl,) = _JSON_LEN.unpack(_recv_exact(conn, 4))
    raw = _recv_exact(conn, jl)
    return json.loads(raw.decode("utf-8"))


def _send_json(conn: socket.socket, payload: Dict[str, Any]) -> None:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    conn.sendall(_UINT32.pack(len(data)) + data)


def _recv_image(conn: socket.socket) -> bytes:
    (il,) = _JSON_LEN.unpack(_recv_exact(conn, 4))
    return _recv_exact(conn, il)


def _send_mask(conn: socket.socket, mask_hw_u8: np.ndarray) -> None:
    if mask_hw_u8.dtype != np.uint8:
        mask_hw_u8 = mask_hw_u8.astype(np.uint8)
    h, w = mask_hw_u8.shape[:2]
    flat = np.ascontiguousarray(mask_hw_u8).tobytes()
    meta = {"ok": True, "height": h, "width": w, "dtype": "uint8"}
    _send_json(conn, meta)
    conn.sendall(_UINT32.pack(len(flat)) + flat)


def _send_error(conn: socket.socket, message: str) -> None:
    _send_json(conn, {"ok": False, "error": message})


def handle_client(
    conn: socket.socket,
    predictor,
    device: torch.device,
) -> None:
    try:
        req = _recv_json(conn)
        op = req.get("op", "")
        if op == "ping":
            _send_json(conn, {"ok": True, "op": "pong"})
            return

        if op != "segment":
            _send_error(conn, f"unknown op: {op!r}")
            return

        raw = _recv_image(conn)
        n = len(raw)
        if n % 3 != 0:
            _send_error(conn, "invalid image byte length (not divisible by 3)")
            return
        if "height" not in req or "width" not in req:
            _send_error(conn, "request must include height and width for image")
            return
        h = int(req["height"])
        w = int(req["width"])
        if h * w * 3 != n:
            _send_error(conn, f"image size mismatch: bytes={n}, expected {h}x{w}x3")
            return

        image = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)

        points = req["points"]
        labels = req["labels"]
        obj_id = int(req.get("obj_id", 1))

        mask = segment_once(predictor, device, image, points, labels, obj_id)
        _send_mask(conn, mask)
    except Exception as e:  # noqa: BLE001
        try:
            _send_error(conn, str(e))
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="SAM2S TCP server (model stays loaded)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=17345)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--sam2-repo-root",
        default=os.environ.get("SAM2S_REPO_ROOT", default_sam2_repo_root()),
    )
    parser.add_argument("--sam2-cfg", default=None)
    parser.add_argument("--sam2-ckpt", default=None)
    args = parser.parse_args()

    sam2_root = os.path.abspath(args.sam2_repo_root)
    device = torch.device(args.device)

    print(f"[sam2s_socket_server] loading model from {sam2_root} on {device} ...")
    predictor = load_sam2_video_predictor(
        sam2_root,
        config_file=args.sam2_cfg,
        ckpt_path=args.sam2_ckpt,
        device=args.device,
    )
    print(f"[sam2s_socket_server] listening on {args.host}:{args.port}")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((args.host, args.port))
        sock.listen(5)
        while True:
            conn, _addr = sock.accept()
            with conn:
                conn.settimeout(600.0)
                handle_client(conn, predictor, device)


if __name__ == "__main__":
    main()

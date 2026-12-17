#!/usr/bin/env python3
"""
Always-on SAM2S agent: loads the model once, then processes segmentation jobs from disk.

Workflow (external process / robot stack):
  1. Write ``prompt.json`` with points and labels (see below).
  2. Write the RGB frame as PNG (or any OpenCV-readable image) to ``image_path``.
  3. Atomically drop a request JSON into the inbox directory (see ``--inbox-dir``).

Request JSON (one file per job, e.g. ``<uuid>.json``)::

    {
      "request_id": "optional-id",
      "image_path": "/abs/path/to/frame.png",
      "prompt_path": "/abs/path/to/prompt.json",
      "output_mask_path": "/abs/path/to/mask.npy",
      "output_status_path": "/abs/path/to/status.json"
    }

``prompt.json``::

    {
      "points": [[x, y], ...],
      "labels": [1, 0, ...],
      "obj_id": 1
    }

The daemon writes ``status.json``::

    {"ok": true, "request_id": "...", "message": "done"}
    {"ok": false, "request_id": "...", "error": "..."}

and saves the binary mask as ``uint8`` ``.npy`` at ``output_mask_path``.

Run (Python 3.10+, CUDA recommended) from this ``agent`` directory::

    python sam2s_daemon.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import torch

_agent_dir = os.path.dirname(os.path.abspath(__file__))
if _agent_dir not in sys.path:
    sys.path.insert(0, _agent_dir)

from sam2s_engine import (  # noqa: E402
    default_sam2_repo_root,
    load_image_rgb,
    load_sam2_video_predictor,
    segment_once,
)


def _ensure_dir_for_file(path: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    _ensure_dir_for_file(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=0)
    os.replace(tmp, path)


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _list_pending_requests(inbox_dir: str) -> list:
    out = []
    if not os.path.isdir(inbox_dir):
        return out
    for name in os.listdir(inbox_dir):
        if not name.endswith(".json"):
            continue
        full = os.path.join(inbox_dir, name)
        if os.path.isfile(full):
            out.append(full)
    return sorted(out, key=os.path.getmtime)


def _process_one(
    request_path: str,
    predictor,
    device: torch.device,
) -> None:
    try:
        req = _read_json(request_path)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
        print(f"[sam2s_daemon] invalid request {request_path}: {e}", file=sys.stderr)
        try:
            os.remove(request_path)
        except OSError:
            pass
        return

    rid = str(req.get("request_id", os.path.basename(request_path)))

    image_path = req["image_path"]
    prompt_path = req["prompt_path"]
    output_mask_path = req["output_mask_path"]
    output_status_path = req["output_status_path"]

    try:
        prompt = _read_json(prompt_path)
        points = prompt["points"]
        labels = [int(x) for x in prompt["labels"]]
        obj_id = int(prompt.get("obj_id", 1))

        image_rgb = load_image_rgb(image_path)
        mask = segment_once(predictor, device, image_rgb, points, labels, obj_id=obj_id)

        _ensure_dir_for_file(output_mask_path)
        np.save(output_mask_path, mask)

        _write_json(
            output_status_path,
            {"ok": True, "request_id": rid, "message": "done"},
        )
    except Exception as e:  # noqa: BLE001
        try:
            _write_json(
                output_status_path,
                {"ok": False, "request_id": rid, "error": str(e)},
            )
        except OSError as err:
            print(f"[sam2s_daemon] failed to write error status: {err}", file=sys.stderr)
        print(f"[sam2s_daemon] job failed: {e}", file=sys.stderr)
    finally:
        try:
            os.remove(request_path)
        except OSError:
            pass


def main() -> None:
    default_inbox = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "io",
        "inbox",
    )
    parser = argparse.ArgumentParser(description="SAM2S always-on file agent")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--sam2-repo-root",
        default=os.environ.get("SAM2S_REPO_ROOT", default_sam2_repo_root()),
        help="Root that contains sam2/ and checkpoints/",
    )
    parser.add_argument("--sam2-cfg", default=None)
    parser.add_argument("--sam2-ckpt", default=None)
    parser.add_argument(
        "--inbox-dir",
        default=os.environ.get("SAM2S_AGENT_INBOX", default_inbox),
        help="Watch this directory for *.json job descriptors",
    )
    parser.add_argument("--poll-sec", type=float, default=0.15, help="Inbox poll interval")
    args = parser.parse_args()

    sam2_root = os.path.abspath(args.sam2_repo_root)
    device = torch.device(args.device)

    print(f"[sam2s_daemon] loading model from {sam2_root} on {device} ...")
    predictor = load_sam2_video_predictor(
        sam2_root,
        config_file=args.sam2_cfg,
        ckpt_path=args.sam2_ckpt,
        device=args.device,
    )
    print(f"[sam2s_daemon] ready. Inbox: {args.inbox_dir}")
    os.makedirs(args.inbox_dir, exist_ok=True)

    while True:
        pending = _list_pending_requests(args.inbox_dir)
        if not pending:
            time.sleep(args.poll_sec)
            continue
        path = pending[0]
        # Wait until file size stable (atomic rename from writer)
        try:
            s0 = os.path.getsize(path)
            time.sleep(0.05)
            s1 = os.path.getsize(path)
            if s0 != s1:
                time.sleep(args.poll_sec)
                continue
        except OSError:
            time.sleep(args.poll_sec)
            continue

        try:
            _process_one(path, predictor, device)
            print(f"[sam2s_daemon] processed {path}")
        except OSError as e:
            print(f"[sam2s_daemon] I/O error: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()

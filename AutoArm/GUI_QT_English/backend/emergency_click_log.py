"""Append browser click times independently of the emergency-stop command."""

import logging
import threading
from collections import OrderedDict
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "emergency_stop_clicks.txt"
router = APIRouter(prefix="/api/emergency-clicks")
_lock = threading.Lock()
# Retry deduplication for the current backend process. The text log itself
# deliberately contains only timestamps, without IDs or other event metadata.
_written = OrderedDict()


class ClickRequest(BaseModel):
    event_id: str = Field(min_length=1, max_length=160)
    unix_seconds: float = Field(gt=0, lt=100_000_000_000)


@router.post("")
def record_click(payload: ClickRequest):
    # A synchronous FastAPI route runs in a worker thread. No robot imports,
    # commands, or runtime locks are involved in saving the captured timestamp.
    with _lock:
        if payload.event_id in _written:
            return {"saved": True}
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="ascii") as stream:
                stream.write(f"{payload.unix_seconds:.6f}\n")
        except OSError as exc:
            logging.getLogger(__name__).exception("Cannot save emergency click to %s", LOG_PATH)
            raise HTTPException(status_code=503, detail="Cannot save emergency click timestamp") from exc
        _written[payload.event_id] = None
        if len(_written) > 4096:
            _written.popitem(last=False)
    return {"saved": True}

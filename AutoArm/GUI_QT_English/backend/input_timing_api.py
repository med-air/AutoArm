"""Optional timing endpoints, independent of robot initialization and navigation."""

import time
from typing import Dict, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from safety.input_timing import recorder

router = APIRouter(prefix="/api/input-timing")


class StartRequest(BaseModel):
    timeout_seconds: float = Field(default=15, ge=1, le=120)


class ReadyRequest(BaseModel):
    trial_id: str
    client_id: str
    offset_ms: float
    uncertainty_ms: float
    rect: Dict[str, float]
    viewport: Dict[str, float]
    page: str


class MouseRequest(BaseModel):
    trial_id: str
    client_id: str
    event_id: str = Field(max_length=200)
    browser_press_ms: float
    listener_delay_ms: float
    page: str
    x: float
    y: float
    target_kind: Literal["stop_control", "original_stop_area", "elsewhere"]
    viewport_changed: bool
    pointer_type: str = "mouse"


class CancelRequest(BaseModel):
    trial_id: str


@router.get("/clock")
def clock_sample():
    return {"monotonic_ms": time.monotonic() * 1000}


@router.get("/status")
def status():
    return recorder.status()


@router.post("/start")
def start(payload: StartRequest):
    try:
        return recorder.start(payload.timeout_seconds)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/ready")
def ready(payload: ReadyRequest):
    try:
        return recorder.ready(payload.trial_id, payload.client_id, payload.offset_ms,
                              payload.uncertainty_ms, payload.rect, payload.viewport, payload.page)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/mouse")
def mouse(payload: MouseRequest):
    data = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    trial_id, client_id = data.pop("trial_id"), data.pop("client_id")
    try:
        recorder.mouse(trial_id, client_id, data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"accepted": True}


@router.post("/cancel")
def cancel(payload: CancelRequest):
    recorder.cancel(payload.trial_id)
    return {"accepted": True}

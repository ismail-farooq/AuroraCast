"""Pydantic response models (camelCase on the wire, matching web/src/lib/types.ts)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class Out(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class DataAge(Out):
    """Age of the newest input behind a response. For solar-wind-driven outputs `observed_at` is
    when the newest sample was measured at L1 (not when it reaches Earth, which can be later)."""

    observed_at: datetime | None
    age_seconds: float | None
    source: str
    snapshot_generated_at: datetime
    snapshot_age_seconds: float


class Conditions(Out):
    time: datetime | None
    window_min: int
    bz_gsm_nt: float | None
    by_gsm_nt: float | None
    bt_nt: float | None
    speed_kms: float | None
    density_cc: float | None
    kp: float | None
    kp_time: datetime | None
    dst_nt: float | None
    spacecraft: str
    propagation_delay_min: float | None
    age: DataAge


class ForecastPoint(Out):
    target: str
    kind: Literal["hour", "day_max", "day_min"]
    issued_at: datetime
    start: datetime
    end: datetime
    horizon_h: int
    value: float
    lo: float
    hi: float


class Forecast(Out):
    quantity: Literal["kp", "dst"]
    points: list[ForecastPoint]
    interval: str
    age: DataAge


class BoundaryPoint(Out):
    hemi: Literal["N", "S"]
    lon: float
    lat: float | None
    lat_lo: float | None
    lat_hi: float | None


class OvalGrid(Out):
    frame: str
    valid_at: datetime
    kp_level: str
    cell_columns: list[str]
    cells: list[list[float]]
    boundary: list[BoundaryPoint]
    boundary_definition: str
    color_note: str
    age: DataAge
    is_mock: bool = False


class FeedStatus(Out):
    name: str
    ok: bool
    error: str | None
    fetched_at: datetime | None
    attempted_at: datetime | None
    newest_data: datetime | None = None


class Health(Out):
    status: Literal["ok", "stale", "no_snapshot"]
    snapshot_generated_at: datetime | None
    snapshot_age_seconds: float | None
    frames: list[str]
    frame_times: dict[str, datetime]
    failed_feeds: list[str]
    notes: list[str]


class ModelInfo(Out):
    name: str | None
    reference_sat: int | None
    created: str | None
    caveats: list[str]
    flux: dict | None
    eavg: dict | None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class Citation(Out):
    n: int
    title: str
    url: str
    source: str


class ToolCall(Out):
    name: str
    arguments: dict
    ok: bool


class ChatResponse(Out):
    answer: str
    citations: list[Citation]
    tool_calls: list[ToolCall]
    model: str

"""shapes of all the API responses. json uses camelCase to match web/src/lib/types.ts"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class Out(BaseModel):
    """base class, just turns snake_case into camelCase"""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class DataAge(Out):
    """how old the data is. observed_at = when the newest solar wind was measured at L1
    (it reaches earth later)"""

    observed_at: datetime | None
    age_seconds: float | None
    source: str
    snapshot_generated_at: datetime
    snapshot_age_seconds: float


class Conditions(Out):
    """current solar wind (30 min average), kp and dst"""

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
    """one forecast value with its 90% range"""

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
    """all the kp or dst forecast points"""

    quantity: Literal["kp", "dst"]
    points: list[ForecastPoint]
    interval: str
    age: DataAge


class BoundaryPoint(Out):
    """oval edge latitude at one longitude"""

    hemi: Literal["N", "S"]
    lon: float
    lat: float | None
    lat_lo: float | None
    lat_hi: float | None


class OvalGrid(Out):
    """the aurora map: grid cells + the oval edge"""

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
    """is a live feed working + when it was last fetched"""

    name: str
    ok: bool
    error: str | None
    fetched_at: datetime | None
    attempted_at: datetime | None
    newest_data: datetime | None = None


class Health(Out):
    """overall status of the API"""

    status: Literal["ok", "stale", "no_snapshot"]
    snapshot_generated_at: datetime | None
    snapshot_age_seconds: float | None
    frames: list[str]
    frame_times: dict[str, datetime]
    failed_feeds: list[str]
    notes: list[str]


class ModelInfo(Out):
    """which models are deployed + their caveats"""

    name: str | None
    reference_sat: int | None
    created: str | None
    caveats: list[str]
    flux: dict | None
    eavg: dict | None


class ChatTurn(BaseModel):
    """one earlier message in the chat"""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    """what the website sends to the chatbot"""

    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class BrowserChatRequest(ChatRequest):
    """what the vercel site sends: the question plus the chunks its in-browser search
    picked, by id (the server fills in their text, so callers cant inject sources)"""

    chunk_ids: list[str] = Field(default_factory=list, max_length=12)


class Citation(Out):
    """a source the chatbot used"""

    n: int
    title: str
    url: str
    source: str


class ToolCall(Out):
    """a tool the chatbot called"""

    name: str
    arguments: dict
    ok: bool


class ChatResponse(Out):
    """the chatbot's reply"""

    answer: str
    citations: list[Citation]
    tool_calls: list[ToolCall]
    model: str

"""one chatbot turn: find sources, let the LLM call the forecast tools if it wants, and
answer with [1] [2] style citations.

runs on groq with gpt-oss-120b (was going to be llama 3.3 but groq dropped it).
change it with AURORA_CHAT_MODEL, qwen3.8-27b is the backup if tool calls break.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from rag import route, tools

DEFAULT_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "qwen/qwen3.8-27b"
MAX_TOOL_ROUNDS = 3
K_CHUNKS = 6
SYSTEM = """You are the assistant of Aurora Forecast, a research project that predicts where the
aurora appears and how bright it is from live solar-wind data.
Rules:
- For current conditions, forecasts, or "can I see the aurora at X", call get_current_forecast
  (with lat/lon when a place is given; use your own knowledge of the place's coordinates and
  say which coordinates you used). For "has this happened before", call find_analog_storms.
- For background facts, use the numbered sources below and cite them as [1], [2]. Do not cite
  sources you did not use. If neither the sources nor a tool answer the question, say so.
- Never invent numbers, uncertainties or conversions: every number you give must appear in the
  sources or tool results. If you round, say "about". Quote forecast values with their 90% intervals and say they are model
  forecasts. Kp/Dst inputs are provisional; days 2-3 have almost no storm skill.
- Aurora colour is a physics-derived estimate; there is no ground truth for it.
- Visibility also needs darkness and clear skies; mention this when relevant.
- Be concise."""


@dataclass
class ChatResult:
    """the answer + citations + tools used. retrieved and tool_results are only for the eval"""

    answer: str
    citations: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    model: str = ""
    retrieved: list[dict] = field(default_factory=list)  # chunks the LLM saw
    tool_results: list[str] = field(default_factory=list)  # what the tools returned


def chat_model() -> str:
    """which groq model to use"""
    return os.environ.get("AURORA_CHAT_MODEL", "").strip() or DEFAULT_MODEL


def groq_client():
    """groq client using GROQ_API_KEY from .env"""
    from groq import Groq

    from aurora import io

    io._load_dotenv()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set in .env")
    return Groq(api_key=key)


def http_error(exc: Exception) -> tuple[int, str] | None:
    """turns a groq error into (http status, readable message); None if it isnt one"""
    status = getattr(exc, "status_code", None)
    if status == 429:
        m = re.search(r"try again in ([\dhms.]+)", str(exc))
        wait = f" Try again in {m.group(1).rstrip('.')}." if m else ""
        return 429, f"The chat model's Groq rate limit is reached.{wait}"
    if status is not None:
        return 502, f"Groq API error (HTTP {status})."
    return None


def answer(message: str, history: list[dict] | None = None, client=None, snap: dict | None = None,
           search=route.retrieve, model: str | None = None) -> ChatResult:  # fmt: skip
    """answers one message. client, snap and search can be swapped out for tests"""
    client = client or groq_client()
    model = model or chat_model()
    hits = search(message, K_CHUNKS)
    sources = "\n\n".join(f"[{i + 1}] {h['title']} ({h['url']})\n{h['text']}"
                          for i, h in enumerate(hits))  # fmt: skip
    msgs = [{"role": "system", "content": f"{SYSTEM}\n\nSources:\n{sources}"}]
    for h in (history or [])[-10:]:
        if h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str):
            msgs.append({"role": h["role"], "content": h["content"][:4000]})
    msgs.append({"role": "user", "content": message})
    calls: list[dict] = []
    results: list[str] = []
    for _ in range(MAX_TOOL_ROUNDS + 1):
        r = client.chat.completions.create(model=model, messages=msgs, tools=tools.SPECS,
                                           tool_choice="auto", temperature=0.2, max_tokens=900)  # fmt: skip
        m = r.choices[0].message
        if not m.tool_calls or len(calls) >= MAX_TOOL_ROUNDS:
            text = m.content or ""
            used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
            cites = [{"n": n, "title": hits[n - 1]["title"], "url": hits[n - 1]["url"],
                      "source": hits[n - 1]["source"]} for n in used if 0 < n <= len(hits)]  # fmt: skip
            return ChatResult(answer=text, citations=cites, tool_calls=calls, model=model,
                              retrieved=hits, tool_results=results)  # fmt: skip
        msgs.append({"role": "assistant", "content": m.content or "",
                     "tool_calls": [{"id": t.id, "type": "function",
                                     "function": {"name": t.function.name,
                                                  "arguments": t.function.arguments}}
                                    for t in m.tool_calls]})  # fmt: skip
        if snap is None:
            snap = tools.load_snapshot()
        for t in m.tool_calls:
            try:
                args = json.loads(t.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            res = tools.call(t.function.name, args, snap)
            calls.append({"name": t.function.name, "arguments": args,
                          "ok": "error" not in res})  # fmt: skip
            results.append(json.dumps(res, default=str)[:12000])
            msgs.append({"role": "tool", "tool_call_id": t.id, "content": results[-1]})
    return ChatResult(
        answer="", tool_calls=calls, model=model, retrieved=hits, tool_results=results
    )

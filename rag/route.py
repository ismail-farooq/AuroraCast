"""Retrieval routing (user decision 2026-11-27).

- Questions about this project's models (accuracy, errors, uncertainty, limitations, data,
  method): the project-reports collection first, then SWPC references.
- All other questions: SWPC sources first, then DONKI CME notes to fill; the project reports
  are not searched.
"""

from __future__ import annotations

import re

from rag import index

PROJECT_PATTERNS = [
    r"\baccura", r"\berrors?\b", r"\brmse\b", r"\bmae\b", r"\bbias", r"\bskill",
    r"\buncertain", r"\bconfiden", r"\binterval", r"\bcoverage\b", r"\bcalibrat",
    r"\blimitation", r"\bweakness", r"\breliab", r"\btrust", r"\bvalidat", r"\bevaluat",
    r"\bbaseline", r"\bovation\b", r"\bhow good\b", r"\bhow well\b", r"\bwrong\b",
    r"\bmodel card\b", r"\bground truth\b", r"\btraining\b", r"\btrained\b", r"\bdmsp\b",
    r"\bsatellite term\b", r"\breference satellite\b", r"\bf1[678]\b", r"\blightgbm\b",
    r"\bfeatures?\b", r"\bunderpredict", r"\boverpredict", r"\bsensitiv", r"\bprovisional\b",
    r"\b(your|this|the) (model|forecast|prediction|app|project|map|globe)s?\b",
    r"\bcolou?rs?\b", r"\bpredicted\b", r"\bmean energy\b", r"\benergy flux\b",
]  # fmt: skip
_PROJECT = re.compile("|".join(PROJECT_PATTERNS), re.IGNORECASE)
MIN_SCORE = 0.25  # cosine similarity below which a chunk is dropped


def is_project_question(q: str) -> bool:
    return bool(_PROJECT.search(q))


CURRENT = re.compile(
    r"\b(latest|today|tonight|current(ly)?|right now|this week|discussion|"
    r"3-day|three-day|alerts?|watch(es)?|warnings?|bulletin|outlook)\b",
    re.IGNORECASE,
)
STATIC_SWPC = ["swpc_scales", "swpc_glossary"]  # reference pages
LIVE_SWPC = ["swpc_discussion", "swpc_3day", "swpc_alerts"]  # current products


def _take(groups: list[tuple[list[dict], int]], k: int) -> list[dict]:
    """Up to the quota from each group in order, then fill to `k` from the leftovers in order."""
    out, rest = [], []
    for hits, quota in groups:
        out += hits[:quota]
        rest += hits[quota:]
    return (out + rest)[:k]


def retrieve(q: str, k: int = 6) -> list[dict]:
    """Chunks for question `q`, in the order they are shown to the LLM.

    Project questions: project reports (k - 2), then SWPC reference pages (2).
    General questions: SWPC reference pages (3), current SWPC products (1), DONKI notes (2);
    questions about current products ("latest", "alert", "3-day", ...): products (3) first;
    unused quota is filled in the same order. Chunks below MIN_SCORE are dropped.
    """
    emb = index.embed([q])[0]

    def get(name: str, sources: list[str] | None = None) -> list[dict]:
        return [h for h in index.search(q, k, name, sources, emb=emb) if h["score"] >= MIN_SCORE]

    static = get(index.REFERENCE, STATIC_SWPC)
    if is_project_question(q):
        return _take([(get(index.PROJECT), k - 2), (static, 2)], k)
    live = get(index.REFERENCE, LIVE_SWPC)
    donki = get(index.REFERENCE, ["donki_cme"])
    if CURRENT.search(q):  # asks about current SWPC products: those first
        return _take([(live, 3), (static, 2), (donki, 1)], k)
    return _take([(static, 3), (live, 1), (donki, 2)], k)

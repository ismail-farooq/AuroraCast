"""decides where the chatbot looks for sources depending on the question.

- questions about our own models (accuracy, errors, limits, data, method) -> our project
  reports first, then SWPC pages
- everything else -> SWPC pages first, then DONKI CME notes. project reports arent searched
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
MIN_SCORE = 0.25  # chunks less similar than this get dropped


def is_project_question(q: str) -> bool:
    """True if the question is about our project (matches any of the patterns above)"""
    return bool(_PROJECT.search(q))


CURRENT = re.compile(
    r"\b(latest|today|tonight|current(ly)?|right now|this week|discussion|"
    r"3-day|three-day|alerts?|watch(es)?|warnings?|bulletin|outlook)\b",
    re.IGNORECASE,
)
STATIC_SWPC = ["swpc_scales", "swpc_glossary"]  # pages that dont change
LIVE_SWPC = ["swpc_discussion", "swpc_3day", "swpc_alerts"]  # stuff that updates daily


def _take(groups: list[tuple[list[dict], int]], k: int) -> list[dict]:
    """takes up to quota hits from each group, then fills up to k with whats left over"""
    out, rest = [], []
    for hits, quota in groups:
        out += hits[:quota]
        rest += hits[quota:]
    return (out + rest)[:k]


# where each kind of question looks: (group, how many chunks from it). a negative number
# means k minus that many. leftovers fill up to k. the website's in-browser search
# (web/src/lib/browserRag.ts) reads these from browser_config(), so they live only here
GROUPS = {
    "project": (index.PROJECT, None),
    "static": (index.REFERENCE, STATIC_SWPC),
    "live": (index.REFERENCE, LIVE_SWPC),
    "donki": (index.REFERENCE, ["donki_cme"]),
}
PLANS = {
    "project": [("project", -2), ("static", 2)],  # 4 from our reports, 2 SWPC pages
    "current": [("live", 3), ("static", 2), ("donki", 1)],  # latest/alerts/3-day etc
    "general": [("static", 3), ("live", 1), ("donki", 2)],  # 3 SWPC pages, 1 product, 2 DONKI
}


def plan_for(q: str) -> str:
    """which plan a question uses"""
    if is_project_question(q):
        return "project"
    return "current" if CURRENT.search(q) else "general"


def retrieve(q: str, k: int = 6) -> list[dict]:
    """gets the k chunks to give the LLM for a question (see PLANS)"""
    emb = index.embed([q])[0]
    found: dict[str, list[dict]] = {}

    def get(group: str) -> list[dict]:
        """search one group and drop weak matches"""
        if group not in found:
            name, sources = GROUPS[group]
            found[group] = [h for h in index.search(q, k, name, sources, emb=emb)
                            if h["score"] >= MIN_SCORE]  # fmt: skip
        return found[group]

    return _take([(get(g), n if n >= 0 else k + n) for g, n in PLANS[plan_for(q)]], k)


def browser_config(k: int = 6) -> dict:
    """the routing rules as json for the website's in-browser search"""
    return {
        "k": k,
        "min_score": MIN_SCORE,
        "project_patterns": PROJECT_PATTERNS,
        "current_pattern": CURRENT.pattern,
        "groups": {g: {"collection": c, "sources": s} for g, (c, s) in GROUPS.items()},
        "plans": PLANS,
    }

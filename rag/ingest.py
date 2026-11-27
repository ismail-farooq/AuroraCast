"""Collect the chatbot's reference corpus into data/raw/rag/ (gitignored) as JSONL documents.

Sources (reachability checked in reports/source_check.md; each run records status again in
data/raw/rag/ingest_status.json):
- SWPC: NOAA space weather scales explanation, glossary (HTML pages), current alerts, forecast
  discussion and 3-day forecast (live products: re-run ingest to refresh them);
- NASA DONKI CME analysis notes (local raw files from `make data`, 2010 on);
- this project's own documentation: model card notes, evaluation, inference checks, README.
No papers: the paper list awaits approval at gate 5.

Usage: python -m rag.ingest
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from aurora import io

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "rag"
SWPC = io.SWPC
WEB = {
    "swpc_scales": ("NOAA Space Weather Scales (SWPC)", "https://www.swpc.noaa.gov/noaa-scales-explanation"),
    "swpc_glossary": ("Space Weather Glossary (SWPC)", "https://www.swpc.noaa.gov/content/space-weather-glossary"),
    "swpc_discussion": ("SWPC Forecast Discussion", f"{SWPC}/text/discussion.txt"),
    "swpc_3day": ("SWPC 3-Day Forecast", f"{SWPC}/text/3-day-forecast.txt"),
    "swpc_alerts": ("SWPC alerts, watches and warnings", f"{SWPC}/products/alerts.json"),
}  # fmt: skip
PROJECT_DOCS = {
    "model_card_notes": ("Aurora Forecast model card notes", "reports/model_card_notes.md"),
    "evaluation_07": ("Aurora Forecast evaluation (notebook 07)", "reports/evaluation_07.md"),
    "inference_checks": ("Aurora Forecast sensitivity checks", "reports/inference_checks.md"),
    "model_card": ("Aurora Forecast model card", "MODEL_CARD.md"),
    "readme": ("Aurora Forecast README", "README.md"),
}


def html_text(html: str | bytes) -> str:
    """Main text of an SWPC page: drop scripts, navigation, header and footer."""
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "header", "footer", "noscript", "form"]):
        t.decompose()
    # SWPC (Drupal): the page body is in .region-content; #main-content is an empty anchor
    main = soup.select_one(".region-content") or soup.find("main") or soup.body or soup
    text = main.get_text("\n")
    text = re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t ]+", " ", text)).strip()
    # SWPC writes "G 3" (as a table label on its own line); people write "G3"
    return re.sub(r"(?m)^([GSR]) (\d)$", r"\1\2", text)


SCALE_KIND = {"G": "Geomagnetic Storms", "S": "Solar Radiation Storms", "R": "Radio Blackouts"}


def split_scales(text: str, title: str, url: str) -> list[dict]:
    """The NOAA scales page as one document per level (G1-G5, S1-S5, R1-R5) plus the
    introduction, so that a level's effects, physical measure and frequency stay together."""
    marks = list(re.finditer(r"(?m)^([GSR][1-5])$", text))
    docs = [{"id": "swpc_scales:intro", "title": title, "url": url, "source": "swpc_scales",
             "text": text[: marks[0].start()] if marks else text}]  # fmt: skip
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end() : end]
        for h in SCALE_KIND.values():  # drop the next section's heading
            body = body.split(h)[0]
        lvl = m.group(1)
        kind = SCALE_KIND[lvl[0]]
        docs.append({"id": f"swpc_scales:{lvl}", "title": f"NOAA scale {lvl} ({kind}, SWPC)",
                     "url": url, "source": "swpc_scales",
                     "text": f"NOAA scale {lvl}, {kind.lower()[:-1]}:{body}".strip()})  # fmt: skip
    return docs


def fetch_web() -> tuple[list[dict], dict]:
    docs, status = [], {}
    s = io.session()
    for key, (title, url) in WEB.items():
        try:
            r = s.get(url, timeout=60)
            r.raise_for_status()
            if key == "swpc_alerts":
                for a in r.json():
                    docs.append({"id": f"{key}:{a['product_id']}:{a['issue_datetime']}",
                                 "title": f"SWPC {a['product_id']} {a['issue_datetime']}",
                                 "url": url, "source": key, "text": a["message"].strip()})  # fmt: skip
            else:
                # decode HTML from bytes so BeautifulSoup uses the page's declared charset
                text = r.text if url.endswith(".txt") else html_text(r.content)
                if key == "swpc_scales":
                    docs += split_scales(text, title, url)
                else:
                    docs.append(
                        {"id": key, "title": title, "url": url, "source": key, "text": text}
                    )
            status[key] = {"ok": True, "http": r.status_code, "chars": len(r.text)}
        except Exception as exc:
            status[key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    return docs, status


def donki_notes() -> list[dict]:
    docs = []
    for p in sorted((io.RAW / "cme" / "donki").glob("donki_cme_*.json")):
        for r in json.loads(p.read_text(encoding="utf-8") or "[]"):
            note = (r.get("note") or "").strip()
            if len(note) < 40:
                continue
            aid = r.get("activityID")
            docs.append({"id": f"donki:{aid}", "title": f"DONKI CME {aid}",
                         "url": r.get("link") or "https://kauai.ccmc.gsfc.nasa.gov/DONKI/",
                         "source": "donki_cme", "text": f"CME {aid} (start {r.get('startTime')}): {note}"})  # fmt: skip
    return docs


def project_docs() -> tuple[list[dict], dict]:
    docs, status = [], {}
    for key, (title, rel) in PROJECT_DOCS.items():
        p = ROOT / rel
        if p.exists():
            docs.append({"id": key, "title": title, "url": rel, "source": "project",
                         "text": p.read_text(encoding="utf-8")})  # fmt: skip
        status[key] = {"ok": p.exists()}
    return docs, status


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    web, st_web = fetch_web()
    proj, st_proj = project_docs()
    notes = donki_notes()
    docs = web + proj + notes
    with open(OUT / "corpus.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    status = {"ingested_at": datetime.now(UTC).isoformat(timespec="seconds"),
              "web": st_web, "project": st_proj, "donki_notes": len(notes), "documents": len(docs)}  # fmt: skip
    (OUT / "ingest_status.json").write_text(json.dumps(status, indent=1) + "\n")
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()

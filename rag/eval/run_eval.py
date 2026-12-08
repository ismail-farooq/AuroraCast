"""tests the chatbot on 50 questions (rag/eval/questions.jsonl).

what it checks:
- routing: did it treat project vs general questions right
- hit rate @3 and @6: was the right document in the chunks the LLM got
- tool selection: did it call the right tool (or no tool when it didnt need one)
- citations: does every [n] point to a real chunk
- faithfulness (rough check): how many numbers in the answer also show up in the
  question, the chunks or the tool output. if all of them do its "fully supported"

run: python -m rag.eval.run_eval [--model openai/gpt-oss-120b] [--retrieval-only]
saves reports/rag_eval_<model>.md and .json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from rag import chat as C
from rag import route

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = Path(__file__).with_name("questions.jsonl")
NUM = re.compile(r"(?<![\w.])[-+−]?\d+(?:[.,]\d+)?(?![\w])")


def numbers(text: str) -> list[str]:
    """finds all the numbers in a text (handles 1,000 and the unicode minus sign)"""
    out = []
    for m in NUM.finditer(text):
        t = m.group().replace("−", "-")
        t = t.replace(",", "") if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+", t) else t.replace(",", ".")
        out.append(t)
    return out


def supported(n: str, context_nums: set[float]) -> bool:
    """True if the number matches one in the context (after rounding to the same decimals)"""
    try:
        v = float(n)
    except ValueError:
        return True
    dec = len(n.split(".")[1]) if "." in n else 0
    return any(abs(round(c, dec) - v) < 1e-9 or abs(abs(c) - abs(v)) < 1e-9 for c in context_nums)


def hit(docs: list[str], retrieved: list[dict], k: int) -> bool:
    """True if any expected doc is in the top k retrieved"""
    ids = [h["doc_id"] for h in retrieved[:k]]
    # "donki" or "swpc_scales:" match any doc starting with that
    return any(i == d or (d == "donki" and i.startswith("donki:"))
               or (d.endswith(":") and i.startswith(d)) for d in docs for i in ids)  # fmt: skip


def ask(q: str, client, model: str) -> tuple[C.ChatResult | None, str | None]:
    """asks the chatbot, waits and retries if groq rate limits us"""
    for attempt in range(6):
        try:
            return C.answer(q, client=client, model=model), None
        except Exception as exc:  # rate limited, wait and try again
            msg = f"{type(exc).__name__}: {exc}"
            if attempt == 5 or ("429" not in msg and "rate" not in msg.lower()):
                return None, msg[:300]
            time.sleep(20 * (attempt + 1))
    return None, "retries exhausted"


def main(argv: list[str] | None = None) -> None:
    """runs all the questions and writes the report"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--retrieval-only", action="store_true")
    a = ap.parse_args(argv)
    qs = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    client = None if a.retrieval_only else C.groq_client()
    rows = []
    for i, q in enumerate(qs):
        row = {"i": i + 1, **q}
        if q["route"]:
            row["route_ok"] = route.is_project_question(q["q"]) == (q["route"] == "project")
        hits = route.retrieve(q["q"], C.K_CHUNKS)
        if q["expect_docs"]:
            row["hit3"] = hit(q["expect_docs"], hits, 3)
            row["hit6"] = hit(q["expect_docs"], hits, 6)
        row["retrieved"] = [h["doc_id"] for h in hits]
        if not a.retrieval_only:
            r, err = ask(q["q"], client, a.model)
            if err:  # errors count as a fail
                row["error"] = err
                row["tool_ok"] = False
            if r is not None:
                called = [t["name"] for t in r.tool_calls]
                row["tools"] = called
                row["tool_ok"] = (q["expect_tool"] in called) if q["expect_tool"] else not called
                ctx = " ".join([q["q"], *(h["text"] for h in r.retrieved), *r.tool_results])
                cn = set()
                for n in numbers(ctx):
                    try:
                        cn.add(float(n))
                    except ValueError:
                        pass
                ans_nums = numbers(re.sub(r"\[\d+\]", "", r.answer))
                sup = [supported(n, cn) for n in ans_nums]
                row["n_numbers"], row["n_supported"] = len(sup), sum(sup)
                row["unsupported"] = [n for n, ok in zip(ans_nums, sup, strict=True) if not ok][:10]
                cited = [int(n) for n in re.findall(r"\[(\d+)\]", r.answer)]
                row["citations_ok"] = all(1 <= n <= len(r.retrieved) for n in cited)
                row["n_citations"] = len(set(cited))
                row["answer"] = r.answer
        rows.append(row)
        print(f"{i + 1:2d} route={row.get('route_ok')} hit6={row.get('hit6')} "
              f"tool={row.get('tool_ok')} nums={row.get('n_supported')}/{row.get('n_numbers')}"
              f"{' ERROR ' + row['error'][:80] if 'error' in row else ''}", flush=True)  # fmt: skip

    def rate(key, sel=lambda r: True):
        """fraction of True for a metric + how many questions it covers"""
        v = [r[key] for r in rows if key in r and sel(r)]
        return (sum(v) / len(v), len(v)) if v else (float("nan"), 0)

    s = {"model": None if a.retrieval_only else a.model, "n_questions": len(rows),
         "routing_accuracy": rate("route_ok"),
         "hit_rate_at_3": rate("hit3"), "hit_rate_at_6": rate("hit6"),
         "hit_rate_at_6_general": rate("hit6", lambda r: r["route"] == "general"),
         "hit_rate_at_6_project": rate("hit6", lambda r: r["route"] == "project")}  # fmt: skip
    if not a.retrieval_only:
        nn = sum(r.get("n_numbers", 0) for r in rows)
        ns = sum(r.get("n_supported", 0) for r in rows)
        withnum = [r for r in rows if r.get("n_numbers")]
        full = sum(r["n_supported"] == r["n_numbers"] for r in withnum)
        s |= {"tool_selection_accuracy": rate("tool_ok"),
              "tool_selection_tool_questions": rate("tool_ok", lambda r: bool(r["expect_tool"])),
              "tool_selection_no_tool_questions": rate("tool_ok", lambda r: not r["expect_tool"]),
              "citation_validity": rate("citations_ok"),
              "numbers_supported": (ns / nn if nn else float("nan"), nn),
              "answers_fully_supported": (full / len(withnum) if withnum else float("nan"),
                                          len(withnum)),
              "errors": sum("error" in r for r in rows)}  # fmt: skip
    tag = "retrieval" if a.retrieval_only else a.model.replace("/", "_")
    out = ROOT / "reports" / f"rag_eval_{tag}"
    out.with_suffix(".json").write_text(json.dumps({"summary": s, "rows": rows}, indent=1) + "\n")
    lines = [f"# Chatbot evaluation ({s['model'] or 'retrieval only'})\n",
             "Generated by `python -m rag.eval.run_eval`. 50 questions (`rag/eval/questions.jsonl`): "
             "24 general (SWPC glossary, scales and forecasts; DONKI), 14 about this project's "
             "models, 8 needing the forecast tool, 4 needing the analog tool. Value, then the number "
             "of questions (or numbers) scored.\n",
             "| metric | value | n |", "|---|---|---|"]  # fmt: skip
    for k, v in s.items():
        if isinstance(v, tuple):
            lines.append(f"| {k} | {v[0]:.3f} | {v[1]} |")
    if not a.retrieval_only:
        lines += ["", f"Errors: {s['errors']}."]
    lines += ["", "## Misses", ""]
    for r in rows:
        bad = [k for k in ("route_ok", "hit6", "tool_ok", "citations_ok") if r.get(k) is False]
        if r.get("unsupported"):
            bad.append(f"unsupported numbers {r['unsupported']}")
        if bad or "error" in r:
            err = f" error {r['error']}" if "error" in r else ""
            lines.append(f"- Q{r['i']} \"{r['q']}\": {', '.join(bad)}{err} "
                         f"(tools {r.get('tools')}, retrieved {r['retrieved'][:3]})")  # fmt: skip
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

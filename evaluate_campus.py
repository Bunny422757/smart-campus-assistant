"""Evaluate the default local answer path and the unchanged legacy retriever."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from backend.campus.answer import CampusAssistant
from backend.campus.index import CampusIndex, ROOT, index_path

SUITE = ROOT / "evaluation" / "fixtures" / "campus_grounding.json"


def matches(expected, actual, *, page_level=False):
    source, page, section = expected
    return source == actual[0] and (not page_level or (page == actual[1] and section.casefold() == actual[2].casefold()))


def run(legacy=None, *, suite=SUITE, split=None):
    app = CampusAssistant(CampusIndex(index_path()))
    cases = json.loads(suite.read_text(encoding="utf-8-sig"))
    if split:
        cases = [case for case in cases if case["split"] == split]
    app.index.embed("campus index warmup")
    rows = []
    for case in cases:
        question = case["question"]
        history = case.get("history", [])
        started = perf_counter()
        answer = app.answer(question, history=history)
        latency = (perf_counter() - started) * 1000
        ranked = []
        for plan in app.plans(app.questions(question), history=history):
            results = app.retrieval.retrieve(plan)
            ranked.extend((c.source, c.page, c.section) for c in results)
        ranked = list(dict.fromkeys(ranked))
        refs = [tuple(ref) for ref in case.get("evidence", [])]
        expected = [fact for fact in case.get("expected", []) if fact not in case.get("source_expected", [])]
        expected_sources = case.get("source_expected", [])
        cited = [(c.source, c.page, c.section) for c in answer.sources]
        urls = sorted({c.source_url for c in answer.sources if c.source_url})
        markers = set(int(marker) for marker in re.findall(r"\[(\d+)\]", answer.text))
        missing = [f for f in expected if f.casefold() not in answer.text.casefold()]
        missing.extend(f for f in expected_sources if not any(
            f.casefold() in (c.code + " " + c.text).casefold() for c in answer.sources))
        unexpected = [f for f in case.get("forbidden", []) if f.casefold() in answer.text.casefold()]
        facts_in_evidence = case.get("grounded_facts")
        evidence_valid = None if facts_in_evidence is None else all(
            any(fact.casefold() in re.sub(r"\s+", " ", c.text).casefold() for c in answer.sources)
            for fact in facts_in_evidence)
        scope = case.get("source_scope")
        scope_valid = None if scope is None else bool(answer.sources) and all(
            all(getattr(c, key) in allowed for key, allowed in scope.items()) for c in answer.sources)
        row = {"id": case["id"], "split": case["split"], "route_correct": answer.category == case["category"],
               "group": case.get("group", "original"),
               "status_correct": answer.status == case.get("status", "answered"),
               "fact_checks_pass": not (missing or unexpected) if expected or expected_sources or unexpected else None,
               "citations_valid": markers == set(range(1, len(cited) + 1)) and
               (all(any(matches(ref, chunk, page_level=True) for chunk in cited) for ref in refs) if refs else not cited),
               "abstention_correct": answer.status == "abstained" if case.get("status") == "abstained" else None,
               "answer_ms": round(latency, 2), "answer": answer.text, "cited": cited,
               "official_urls": urls,
               "grounded_facts_valid": evidence_valid, "source_scope_valid": scope_valid,
               "missing_facts": missing, "unexpected_facts": unexpected}
        if "official_urls" in case:
            row["official_urls_valid"] = urls == sorted(case["official_urls"])
        row["complete_pass"] = all(row[k] is not False for k in ("route_correct", "status_correct", "fact_checks_pass", "citations_valid"))
        row["complete_pass"] &= row.get("official_urls_valid", True)
        row["complete_pass"] &= evidence_valid is not False and scope_valid is not False
        if refs:
            row["page_section_recall_at_5"] = mean(any(matches(ref, hit, page_level=True) for hit in ranked[:5]) for ref in refs)
            row["source_recall_at_5"] = mean(any(matches(ref, hit) for hit in ranked[:5]) for ref in refs)
            row["source_rr_at_5"] = next((1 / i for i, hit in enumerate(ranked[:5], 1) if any(matches(ref, hit) for ref in refs)), 0)
            if legacy and case["category"] and not history:
                started = perf_counter()
                try:
                    docs = legacy.retrieve(question, case["category"]).documents[:5]
                    hits = [str(d.metadata.get("source", "")).replace("\\", "/") for d in docs]
                    hits = [h if h.startswith("data/") else "data/" + h for h in hits if h]
                except (ValueError, RuntimeError) as exc:
                    row["baseline_error"] = type(exc).__name__
                    hits = []
                sources = {ref[0] for ref in refs}
                row.update(baseline_source_recall_at_5=len(sources.intersection(hits)) / len(sources),
                           baseline_rr_at_5=next((1 / i for i, hit in enumerate(hits, 1) if hit in sources), 0),
                           baseline_ms=round((perf_counter() - started) * 1000, 2))
        rows.append(row)
    metrics = ("complete_pass", "route_correct", "status_correct", "fact_checks_pass", "citations_valid", "official_urls_valid", "abstention_correct",
               "grounded_facts_valid", "source_scope_valid",
               "page_section_recall_at_5", "source_recall_at_5", "source_rr_at_5", "baseline_source_recall_at_5",
               "baseline_rr_at_5")
    summary = {}
    for subset in sorted({r["split"] for r in rows}):
        selected = [r for r in rows if r["split"] == subset]
        summary[subset] = {metric: {"n": len(values), "mean": round(mean(values), 4)}
                          for metric in metrics
                          if (values := [r[metric] for r in selected if r.get(metric) is not None])}
        summary[subset]["median_answer_ms"] = round(median(r["answer_ms"] for r in selected), 2)
        paired = [r for r in selected if "baseline_rr_at_5" in r]
        if paired:
            summary[subset]["paired_source_comparison"] = {
                "n": len(paired),
                **{key: round(mean(r[key] for r in paired), 4) for key in (
                    "source_recall_at_5", "source_rr_at_5", "baseline_source_recall_at_5", "baseline_rr_at_5")},
            }
    return {"summary": summary, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--split", choices=("dev", "held_out"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    legacy = None
    if args.baseline:
        from backend.config import Settings
        from backend.retrieval import SharedRetrieval
        from backend.vector_store import VectorStoreProvider

        legacy = SharedRetrieval(VectorStoreProvider(Settings()).get())
        legacy.vectorstore.max_marginal_relevance_search("warmup", k=1)
    report = run(legacy, suite=args.suite, split=args.split)
    print(json.dumps(report["summary"], indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

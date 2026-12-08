"""Measure ranked evidence independently of answer synthesis."""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from backend.campus.answer import CampusAssistant
from backend.campus.index import CampusIndex, index_path

SUITE = Path("evaluation/fixtures/campus_retrieval_held_out.json")
RANKS = (1, 3, 5, 10)


def reference(chunk):
    return chunk.source, chunk.page, chunk.section


def evaluate(app, cases, mode=None, *, answers=False):
    clear = getattr(app.index.embed, "cache_clear", None)
    if clear:
        clear()
    rows = []
    for case in cases:
        started = perf_counter()
        plans = list(app.plans(app.questions(case["question"]), history=case.get("history", [])))
        traces = [{} for _ in plans] if mode == "rerank" else None
        if traces is not None:
            ranks = [app.retrieval.retrieve(p, mode=mode, diagnostics=t) for p, t in zip(plans, traces)]
        elif mode in {None, "full"}:
            ranks = [app.retrieval.adaptive(p, mode=mode) for p in plans]
        else:
            ranks = [app.retrieval.retrieve(p, mode=mode) for p in plans]
        elapsed = (perf_counter() - started) * 1000
        ranked = list(dict.fromkeys(reference(group[i]) for i in range(max(map(len, ranks), default=0))
                                   for group in ranks if len(group) > i))
        expected = {tuple(ref) for ref in case["evidence"]}
        row = {"id": case["id"], "split": case["split"], "retrieval_ms": round(elapsed, 3),
               "metadata_valid": all(app.retrieval.plan_matches(p, c) for p, group in zip(plans, ranks) for c in group),
               "expected": sorted(expected), "retrieved": ranked[:10]}
        if traces is not None:
            row["reranked"] = any(t.get("reranked") for t in traces)
        if expected:
            for k in RANKS:
                count = len(expected.intersection(ranked[:k]))
                row[f"page_section_recall@{k}"] = count / len(expected)
                row[f"precision@{k}"] = count / k
                row[f"source_recall@{k}"] = len({r[0] for r in expected} & {r[0] for r in ranked[:k]}) / len({r[0] for r in expected})
            row["mrr@10"] = next((1 / i for i, r in enumerate(ranked[:10], 1) if r in expected), 0)
            row["ndcg@10"] = (sum(1 / math.log2(i + 2) for i, r in enumerate(ranked[:10]) if r in expected)
                              / sum(1 / math.log2(i + 2) for i in range(min(10, len(expected)))))
            if len(expected) > 1:
                row["complete_evidence@10"] = expected.issubset(ranked[:10])
        if answers:
            answer = app.answer(case["question"], history=case.get("history", []))
            cited = {reference(c) for c in answer.sources}
            row.update(answer_status=answer.status, status_correct=answer.status == case["status"],
                       citation_coverage=expected.issubset(cited) if expected else not cited, cited=sorted(cited))
            if case.get("expected"):
                row["answer_correct"] = row["status_correct"] and all(
                    fact.casefold() in answer.text.casefold() for fact in case["expected"])
            if case["status"] == "abstained":
                row["abstention_correct"] = answer.status == "abstained"
        rows.append(row)
    held = [r for r in rows if r["split"] == "held_out"]
    latency = sorted(r["retrieval_ms"] for r in held)
    metrics = {key for r in held for key, value in r.items()
               if isinstance(value, (int, float)) and key != "retrieval_ms"}
    summary = {k: round(mean(r[k] for r in held if k in r), 4) for k in sorted(metrics)}
    summary.update(cases=len(held), median_ms=round(median(latency), 3), p95_ms=latency[math.ceil(.95 * len(latency)) - 1])
    return {"held_out": summary, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--modes", nargs="+")
    parser.add_argument("--embedding-study", choices=("bge-small-en-v1.5", "bge-base-en-v1.5"))
    parser.add_argument("--diagnose", help="Print a local trace for a synthetic developer query")
    parser.add_argument("--history", action="append", default=[])
    args = parser.parse_args()
    app = CampusAssistant(CampusIndex(index_path()))
    if args.diagnose:
        traces = []
        for plan in app.plans(app.questions(args.diagnose), history=args.history):
            trace = {"entities_and_filters": asdict(plan)}
            app.retrieval.adaptive(plan, diagnostics=trace)
            traces.append(trace)
        answer = app.answer(args.diagnose, history=args.history)
        print(json.dumps({"original": args.diagnose, "plans": traces, "answer_status": answer.status,
                          "cited": [c.id for c in answer.sources]}, indent=2))
        return
    if args.output is None:
        parser.error("--output is required for benchmark runs")
    cases = json.loads(args.suite.read_text(encoding="utf-8-sig"))
    app.index.embed("retrieval evaluation warmup")
    results = (compare_embedding(app, cases, args.embedding_study) if args.embedding_study else
               {mode or "default": evaluate(app, cases, mode, answers=mode is None)
                for mode in (args.modes or [None])})
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["held_out"] for k, v in results.items()}, indent=2))


def compare_embedding(app, cases, model_name):
    from functools import lru_cache
    from importlib.util import find_spec

    import numpy as np
    from sentence_transformers import SentenceTransformer

    index = app.index
    memory = lambda: None
    if find_spec("psutil"):
        import psutil
        memory = lambda: psutil.Process().memory_info().rss
    elif os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemory(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak", "working_set", "pool_peak_paged", "pool_paged",
                                                    "pool_peak_nonpaged", "pool_nonpaged", "pagefile", "peak_pagefile")]

        def memory():
            counters = ProcessMemory(size=ctypes.sizeof(ProcessMemory))
            get_handle = ctypes.windll.kernel32.GetCurrentProcess
            get_handle.restype = wintypes.HANDLE
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(get_handle()), ctypes.byref(counters), counters.size)
            return counters.working_set if ok else None
    # No model can rank a chunk outside the mandatory scope. Encode the union
    # of all eligible candidates so each model sees the same complete pool.
    ids = sorted({i for case in cases for p in app.plans(app.questions(case["question"]), history=case.get("history", []))
                  if not p.unavailable for i in app.retrieval.scoped_ids(p)})
    documents = [index.chunks[i].search_text for i in ids]
    rss = memory()
    started = perf_counter()
    baseline = index._encoder.encode(documents, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    baseline_seconds = round(perf_counter() - started, 2)
    results = {"MiniLM": evaluate(app, cases, "dense")}
    results["MiniLM"]["resources"] = {
        "encoded_chunks": len(ids), "corpus_chunks": len(index.chunks), "vector_bytes": index.vectors.nbytes,
        "embedding_generation_seconds": baseline_seconds,
        "working_set_delta_bytes": None if rss is None else memory() - rss}
    del baseline
    rss = memory()
    model = SentenceTransformer("BAAI/" + model_name, device="cpu", local_files_only=True)
    started = perf_counter()
    vectors = model.encode(documents, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    build_seconds = round(perf_counter() - started, 2)
    index.vectors = np.full((len(index.chunks), vectors.shape[1]), np.nan, dtype=vectors.dtype)
    index.vectors[ids] = vectors
    prefix = "Represent this sentence for searching relevant passages: "
    index.embed = lru_cache(maxsize=128)(lambda q: model.encode(prefix + q, normalize_embeddings=True))
    index.embed("retrieval evaluation warmup")
    results[model_name] = evaluate(app, cases, "dense")
    results[model_name]["resources"] = {
        "encoded_chunks": len(ids), "corpus_chunks": len(index.chunks), "vector_bytes": index.vectors.nbytes,
        "embedding_generation_seconds": build_seconds,
        "working_set_delta_bytes": None if rss is None else memory() - rss}
    return results


if __name__ == "__main__":
    main()

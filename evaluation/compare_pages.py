"""Compare private browser results with the frozen CampusAssistant suites."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def ref(chunk):
    return chunk["source"], chunk["page"], chunk["section"]


def compare(results, fixtures, native):
    groups = defaultdict(list)
    for row in results:
        groups[row["suite"]].append(row)
    report = {}
    for suite, rows in groups.items():
        cases = {r["id"]: r for r in read(fixtures / suite)}
        reference = {r["id"]: r for r in read(native / suite)["cases"]}
        if len(rows) != len(cases) or len(rows) != len(reference) or {r["id"] for r in rows} != cases.keys():
            raise ValueError(f"Missing or duplicate benchmark cases in {suite}")
        outcomes = []
        for row in rows:
            case, prior = cases[row["id"]], reference[row["id"]]
            answer, chunks = row["answer"], row["evidence"]
            text = answer["response"].casefold()
            citations = [ref(chunk) for chunk in chunks]
            expected = {tuple(value) for value in case.get("evidence", [])}
            facts = case.get("expected", [])
            status = row["status"] == case.get("status", "answered")
            rank = [tuple(value) for value in row["ranked"]]
            result = {"id": row["id"], "status": status,
                      "recall5": len(expected.intersection(rank[:5])) / len(expected) if expected else None}
            if suite.startswith("campus_retrieval"):
                result["citation"] = expected.issubset(citations) if expected else not citations
                result["parity"] = (sorted(set(citations)) == [tuple(r) for r in prior["cited"]]
                                    and row["status"] == prior["answer_status"])
                result["complete"] = (status and result["citation"] and row["metadataValid"]
                                      and all(fact.casefold() in text for fact in facts))
                result["rank_changed"] = rank != [tuple(r) for r in prior["retrieved"]]
                result["prior_recall5"] = prior.get("page_section_recall@5")
            else:
                source_facts = case.get("source_expected", [])
                all_facts = all(f.casefold() in text for f in facts if f not in source_facts) and all(
                    any(f.casefold() in (chunk["code"] + " " + chunk["text"]).casefold() for chunk in chunks)
                    for f in source_facts)
                markers = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
                result["citation"] = (markers == set(range(1, len(citations) + 1))
                                      and (expected.issubset(citations) if expected else not citations))
                urls = sorted({chunk["source_url"] for chunk in chunks if chunk["source_url"]})
                scope = case.get("source_scope")
                result["complete"] = (status and answer["category"] == case["category"] and all_facts
                    and result["citation"] and not any(f.casefold() in text for f in case.get("forbidden", []))
                    and all(any(f.casefold() in " ".join(chunk["text"].split()).casefold() for chunk in chunks)
                            for f in case.get("grounded_facts", []))
                    and (scope is None or bool(chunks) and all(all(chunk[key] in allowed for key, allowed in scope.items())
                                                               for chunk in chunks))
                    and ("official_urls" not in case or urls == sorted(case["official_urls"])))
                result["parity"] = (answer["response"] == prior["answer"]
                                    and citations == [tuple(r) for r in prior["cited"]])
                result["gate_changed"] = result["complete"] != prior["complete_pass"]
                result["prior_recall5"] = prior.get("page_section_recall_at_5")
            outcomes.append(result)
        report[suite] = {
            "cases": len(outcomes),
            "parity": sum(r["parity"] for r in outcomes),
            "complete": sum(r["complete"] for r in outcomes),
            "status": sum(r["status"] for r in outcomes),
            "citations": sum(r["citation"] for r in outcomes),
            "recall5": mean(r["recall5"] for r in outcomes if r["recall5"] is not None),
            "native_recall5": mean(r["prior_recall5"] for r in outcomes if r["prior_recall5"] is not None),
            "median_ms": median(r["ms"] for r in rows),
            "changed": [r for r in outcomes if not r["parity"] or r.get("gate_changed")
                        or r.get("rank_changed") or r["recall5"] != r["prior_recall5"]],
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.results), args.fixtures, args.native), indent=2))

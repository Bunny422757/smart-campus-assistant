"""Run the explicitly selected synthetic-only offline RAG evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from backend.rag_evaluation import (
    EvaluationError,
    evaluate,
    load_dataset,
    validate_new_output_path,
)
from evaluation.synthetic_retriever import synthetic_search

PROJECT_ROOT = Path(__file__).resolve().parent
SYNTHETIC_DATASET = PROJECT_ROOT / "evaluation" / "fixtures" / "synthetic_v1.json"


def _write_new_report(path: Path, report: dict) -> None:
    # Exclusive creation ensures an existing report can never be overwritten.
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Offline synthetic SCA RAG retrieval benchmark.")
    parser.add_argument("--fixture", choices=("synthetic",), required=True,
                        help="Explicit offline fixture selection; no live index option exists.")
    parser.add_argument("--output", required=True,
                        help="New absolute report file path outside the project; parent must already exist.")
    parser.add_argument("--generation-id", default=None,
                        help="Optional descriptive synthetic/test generation identifier.")
    args = parser.parse_args(argv)

    try:
        output_path = validate_new_output_path(args.output, project_root=PROJECT_ROOT)
        dataset = load_dataset(SYNTHETIC_DATASET)
        case_by_id = {case.case_id: case for case in dataset.cases}
        report = evaluate(
            dataset,
            lambda question, category: synthetic_search(
                next(case_id for case_id, case in case_by_id.items() if case.question == question and case.category == category)
            ),
            retrieval_config_id="synthetic-fixed-results-v1",
            generation_id=args.generation_id,
            k_values=(1, 3, 5),
            abstention_fn=lambda case, results: not results,
        )
        _write_new_report(output_path, report)
    except (EvaluationError, OSError, StopIteration) as exc:
        parser.error(str(exc))
    print(f"Synthetic offline benchmark report written: {output_path}")
    print(json.dumps(report["aggregate_metrics"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

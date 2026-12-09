"""Fixed, fully synthetic retrieval responses for the offline benchmark demo."""

from backend.rag_evaluation import RetrievedItem

SYNTHETIC_RESULTS = {
    "tt-rank-2": (
        RetrievedItem("source:irrelevant-atlas", "chunk:irrelevant-1"),
        RetrievedItem("source:atlas-timetable", "chunk:tt-atlas-2"),
    ),
    "syllabus-graded": (
        RetrievedItem("source:birch-syllabus", "chunk:syl-birch-main"),
        RetrievedItem("source:birch-syllabus", "chunk:syl-birch-extra"),
    ),
    "regulation-empty-retrieval": (),
    "placement-rank-3": (
        RetrievedItem("source:noise-one", "chunk:noise-one"),
        RetrievedItem("source:noise-two", "chunk:noise-two"),
        RetrievedItem("source:delta-placements", "chunk:place-delta-company"),
    ),
    # Synthetic example of a relevant record missed by a metadata filter.
    "metadata-filter-miss": (RetrievedItem("source:echo-other-day", "chunk:tt-echo-other-day"),),
    "unanswerable-no-evidence": (),
    "unjudged-example": (),
}


def synthetic_search(case_id):
    return SYNTHETIC_RESULTS[case_id]

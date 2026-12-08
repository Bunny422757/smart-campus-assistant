"""Conservative direct extraction for common regulation and conduct questions."""

from __future__ import annotations

import re

_TOPICS = {
    "attendance": ("attendance",),
    "mobile": ("mobile", "phone"),
    "identity": ("identity", "id card"),
    "conduct": ("conduct", "disciplinary", "respectful", "polite"),
    "timing": ("timing", "class time", "late", "arrive"),
    "examination": ("examination", "exam"),
    "backlog": ("backlog",),
    "grading": ("grading", "grade"),
}


def _topic_for(question: str) -> tuple[str, ...] | None:
    lowered = question.lower()
    for keywords in _TOPICS.values():
        if any(keyword in lowered for keyword in keywords):
            return keywords
    return None


def try_regulation_direct_answer(question, docs):
    """Return only verbatim document statements relevant to a recognised topic.

    Returning ``None`` deliberately leaves complex/ambiguous questions to the
    grounded LLM prompt; it never fabricates a rule number or policy detail.
    """
    keywords = _topic_for(question)
    if not keywords:
        return None

    matches: list[str] = []
    for doc in docs:
        if str(doc.metadata.get("doc_type", "")).lower() != "regulations":
            continue
        # Regulatory PDFs are ordinarily numbered lists. Preserve a complete
        # numbered item so a clipped semantic chunk does not change its meaning.
        text = re.sub(r"\s+", " ", doc.page_content).strip()
        items = re.split(r"(?=\b\d+\.\s)", text)
        for item in items:
            if any(re.search(rf"\b{re.escape(keyword)}\b", item, re.I) for keyword in keywords):
                clean = item.strip()
                if clean and clean not in matches:
                    matches.append(clean)
    if not matches:
        return None
    return "**Relevant campus regulation:**\n" + "\n".join(f"- {item}" for item in matches[:3])

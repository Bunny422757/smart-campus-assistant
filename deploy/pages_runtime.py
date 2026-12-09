"""Browser adapter for the same extractive campus engine used by FastAPI."""
import gzip
import json
from dataclasses import asdict

from browser_vectors import scores

from backend.campus.answer import CampusAssistant
from backend.campus.ingest import Chunk


class MissingEmbedding(Exception):
    pass


class BrowserIndex:
    def __init__(self, documents):
        self.chunks = tuple(Chunk(**chunk) for row in documents for chunk in row["chunks"])

    def dense_scores(self, ids, query):
        values = scores(query, ids)
        if len(values) == 0:
            raise MissingEmbedding(query)
        return list(values)


def initialize(path, private=False):
    global assistant, documents, official_links_only
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        export = json.load(stream)
    if not private and not export["releaseAuthorized"]:
        raise ValueError("The selected corpus is a local review artifact.")
    official_links_only = export.get("officialLinksOnly", False)
    rows = export["documents"]
    documents = {row["source"]: (row["id"], row["filename"]) for row in rows}
    assistant = CampusAssistant(BrowserIndex(rows))
    return len(assistant.index.chunks)


def evaluate(message, category=None, history="[]", rankings=False):
    history = json.loads(history)
    category = category or None
    try:
        result = assistant.answer(message, category, history)
        diagnostics = {}
        if rankings:
            plans = assistant.plans(assistant.questions(message), category, history)
            search = assistant.retrieval.adaptive if rankings == "adaptive" else assistant.retrieval.retrieve
            groups = [search(plan) for plan in plans]
            ref = lambda c: (c.source, c.page, c.section)
            if rankings == "adaptive":
                hits = (ref(group[i]) for i in range(max(map(len, groups), default=0))
                        for group in groups if len(group) > i)
            else:
                hits = (ref(chunk) for group in groups for chunk in group)
            diagnostics.update(ranked=list(dict.fromkeys(hits))[:10],
                               metadataValid=all(assistant.retrieval.plan_matches(plan, chunk)
                                                 for plan, group in zip(plans, groups) for chunk in group),
                               evidence=[asdict(chunk) for chunk in result.sources])
        sources = []
        for chunk in result.sources:
            document_id, filename = documents[chunk.source]
            source_url = chunk.source_url or None
            if source_url and official_links_only:
                source_url = f"{source_url}#page={chunk.page}"
            sources.append({
                "source": chunk.source, "source_url": source_url,
                "document_id": document_id, "chunk_id": chunk.id, "filename": filename,
                "page": chunk.page, "category": chunk.category, "heading": chunk.section,
                "regulation": chunk.regulation or None, "academic_year": chunk.academic_year or None,
                "semester": chunk.semester or None, "subject": chunk.subject or None, "excerpt": chunk.text,
            })
        return json.dumps({
            "answer": {"response": result.text, "category": result.category, "sources": sources},
            "status": result.status, **diagnostics,
        })
    except MissingEmbedding as error:
        return json.dumps({"query": error.args[0]})

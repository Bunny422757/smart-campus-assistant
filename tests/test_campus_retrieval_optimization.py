from dataclasses import replace
from types import SimpleNamespace

from backend.campus.answer import CampusAssistant
from backend.campus.ingest import Chunk
from backend.campus.retrieval import normalize_query, semester_numbers


def test_equivalent_scope_expressions_keep_legacy_regulations_distinct():
    assert semester_numbers("third-year first semester") == (5,)
    assert semester_numbers("final-year second semester") == (8,)
    assert normalize_query("COs for GR22 A3013, GRIET Regulation 2022") == "course outcomes for GR22A3013, GR22"
    assert normalize_query("R22 CSE") == "R22 CSE"


def test_structured_followup_and_sibling_scope_never_relax_filters():
    base = Chunk("base", "data/a.pdf", 7, "Syllabus", "Semester 5 course structure", "Source row",
                 "curriculum", kind="curriculum", branch="CSE", regulation="GR22", academic_year="2022-23", semester=5)
    next_term = replace(base, id="next", semester=6, section="Semester 6 course structure")
    other = replace(base, id="other", branch="ECE", source="data/b.pdf")
    app = CampusAssistant(SimpleNamespace(chunks=(base, next_term, other)))
    history = ["Show the GR22 CSE semester 5 courses"]
    plans = list(app.plans(["What about the next semester?"], history=history))
    assert plans[0].semesters == (6,)
    trace = {}
    assert app.retrieval.adaptive(plans[0], diagnostics=trace) == [next_term]
    assert trace["attempts"][0]["dense"] == []
    plans = list(app.plans(["Compare that with ECE"], history=history))
    assert [app.retrieval.retrieve(p) for p in plans] == [[base], [other]]

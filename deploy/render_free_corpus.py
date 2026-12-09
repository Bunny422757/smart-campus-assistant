"""Generate original fictional documents for the public demo."""
import json
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from fpdf import FPDF


DOCUMENTS = {
    "placements/fictional-placement-report.pdf": (
        "Fictional Demonstration Institute\nSynthetic demo only. These are not GRIET placement figures.\n"
        "Placements 2042-43:\nDuring the fictional academic year 2042-43, a total of 123 students were recruited.\n"
        "Placements 2043-44:\nDuring the fictional academic year 2043-44, a total of 87 students were recruited."
    ),
    "regulations/fictional-attendance-policy.pdf": (
        "Fictional Demonstration Institute\nSynthetic demo only. This policy does not apply to GRIET.\n"
        "1. Exam attendance policy: Students must maintain at least 72% attendance to sit the fictional final exam. "
        "Attendance is calculated against the scheduled instructional sessions."
    ),
    "syllabus/fictional-data-systems.pdf": (
        "Fictional Data Systems\nCourse Code: GR991001 L/T/P/C: 3/0/0/3\nII Year I Semester\n"
        "Course Objectives\nThis is fictional teaching material for the synthetic assistant demo.\n"
        "UNIT I\nRelational tables, primary keys, and introductory database normalization.\n"
        "UNIT II\nIndexes, query planning, and transaction isolation."
    ),
}


def generate(root: Path) -> None:
    records = []
    for relative, body in DOCUMENTS.items():
        document = root / "data" / relative
        document.parent.mkdir(parents=True, exist_ok=True)
        pdf = FPDF()
        pdf.set_creation_date(datetime(2024, 1, 1, tzinfo=timezone.utc))
        pdf.set_title("Synthetic demo - " + document.stem)
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, body)
        pdf.output(str(document))
        records.append({"path": relative, "sha256": sha256(document.read_bytes()).hexdigest()})
    (root / "approval.json").write_text(json.dumps({"files": records}), encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))

"""Generate a test-only corpus for CI. Never deploy this directory."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from fpdf import FPDF


def generate(root: Path) -> None:
    relative = "placements/smoke-only.pdf"
    document = root / "data" / relative
    document.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 7, "Test-only campus placement report.\nPlacements 2015-16:\n"
                   "During the academic year 2015-16, a total of 123 students were recruited. "
                   "This generated evidence is intended only to exercise the public demo startup, chat, and cited PDF routes.")
    pdf.output(str(document))
    (root / "approval.json").write_text(json.dumps({"files": [
        {"path": relative, "sha256": sha256(document.read_bytes()).hexdigest()}]}), encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))

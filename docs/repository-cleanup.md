# Pre-deployment repository cleanup

Reviewed against GitHub main at `08140e598869ce508125571b99b164eb51ef7bdf`. The cleanup changes the current tree. Git history and source documents are preserved.

## Proposed removals

- `scratch_query.py` connects to an obsolete Chroma directory and prints sampled source chunks. The maintained retrieval evaluators cover this workflow.
- `test_syllabus_queries.py`, `test_timetable_final.py`, and `test_validation.py` are standalone manual scripts. They rely on deprecated imports, a removed entry point, or workspace credentials at import time. The pytest suite still covers routing, timetable and syllabus retrieval, and vectorization.
- `tests/phase_1_6l_real_integration.py` and `tests/phase_1_6l_runtime_continuation.py` only re-export a workstation-specific module already excluded from GitHub. The maintained generation, index, and runtime tests remain.
- The unused React source comprises `SuggestionCards`, `DocumentLibrary`, `ExportButton`, `useTimetableFilters`, and the badge, scroll-area, select, separator, and skeleton primitives. Removed their orphaned client wrappers and types, plus unused hero and shimmer CSS. The active chat, citations, and PDF links use separate code. The server PDF export and timetable metadata routes remain available where configured.
- The unused `icons.svg` sprite and three screenshots of the retired interface are removed. The favicon, current desktop and mobile screenshots, and campus imagery remain.

## Retained paths

- The FastAPI service, SQLite campus index, source approval, acquisition pipeline, and public security controls remain in place.
- Chroma, the router, handlers, prompts, vectorization CLI, and generation and retrieval modules support legacy and pointer-based runtime paths. Imports include late-bound providers and test entry points.
- The active chat still uses React Query, lazy page loading, theme and conversation providers, and the existing citation drawer.
- Both Render and Railway descriptors remain as optional hosting configurations. The production workflow keeps its corpus and approval gates.
- The maintained backend suite stays in place. The synthetic evaluation CLI, support code, and fictional fixture are now tracked. Original campus fixtures and full evaluation outputs stayed local. Workspace-only debug scripts, validation drafts, and reports were excluded from the proposed commit and left in the original checkout.

## Dependencies and CI

Removed direct Python requirements for `langchain`, `langchain-community`, `nltk`, `pytesseract`, and `python-magic-bin`. Production imports `langchain-core` and `groq` directly, so both are declared explicitly. NumPy stays on the 1.x line used by the previous Python 3.11 container.

Removed `@hookform/resolvers`, `react-hook-form`, `zod`, and the Radix scroll-area, select, and separator packages. Existing retained frontend versions stay locked.

The [last main CI run](https://github.com/Bunny422757/smart-campus-assistant/actions/runs/48245693270) failed because a Python contract test reads the frontend chat hook source. The workflow now mounts that source read-only for Linux tests and disables the pytest disk cache in that read-only checkout. The production image still serves compiled frontend assets.

## Tracked campus documents

The eight previously tracked PDFs remain byte-identical. They comprise six semester syllabi, the student code of conduct, and one timetable. A text and repository provenance review found no documented redistribution approval for those files. The timetable has faculty-linked schedule information and merits specific clearance before public use. The text search found no email addresses in the extracted PDF text. Public availability and institutional redistribution permission require separate review.

The repository already has these files in Git history. The Docker context excludes the original data directory, and the release corpus directory contains only its placeholder. No new source document or corpus approval is part of this cleanup.

## Validation

- Complete backend suite with the authorized local corpus and fixtures: 340 passed, 3 skipped.
- Frozen benchmark: 125/133, with the previous seven withdrawn-source cases and one outdated abstention expectation. Expanded supported cases: 16/16. Held-out retrieval: all eight cases found the correct top-ranked source with complete citation coverage.
- Frontend TypeScript and production build passed. The npm audit reported zero vulnerabilities.
- Local Linux CI subset: 55 passed. The production image passed its package compatibility check. Smoke tests passed with a fresh synthetic index and with the authorized campus index on loopback, covering frontend and health endpoints, concurrent chat, a follow-up, and private-route restrictions. A GR22 CSE answer reported the documented 20 credits, and its citation served the original PDF bytes.
- PyPI version advisories covered all installed Python distributions in both images. The number of distributions flagged fell from 12 to 9, with 225 to 115 advisory matches. Remaining flagged packages are ChromaDB, filelock, langchain-core, langchain-text-splitters, langsmith, PyPDF2, setuptools, torch, and transformers. Matches apply to installed versions. Exposure through this application's enabled paths still needs triage and validated upgrades before public deployment.
- The full campus suite needs the local placement, programme, and other corpus files plus the corresponding `evaluation/fixtures/campus_*.json` files. Copy authorized fixtures into those paths locally before running the relevant tests or retrieval benchmarks. Run the full suite with `python -m pytest -q`. Run `evaluate_campus.py --suite <campus-case-set>` and `evaluate_retrieval.py --suite <held-out-case-set> --output <local-report>` with `SCA_CAMPUS_INDEX` pointing to the matching SQLite snapshot. The synthetic evaluation requires no campus data.

## Size

- Before cleanup: 177 tracked files and 4,944,747 bytes of Git blobs.
- After cleanup, excluding this report: 163 tracked files and 3,807,802 bytes of Git blobs. The old blobs remain in history.
- Direct Python requirements: 23 to 20. Direct frontend dependencies, including dev dependencies: 31 to 25. npm lockfile package entries: 300 to 289.
- Docker image: 605,238,366 to 586,573,453 bytes (18,664,913 bytes smaller, 3.1%). Installed Python distributions: 135 to 126.

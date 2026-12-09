# Smart Campus Assistant

[**Open Smart Campus Assistant**](https://bunny422757.github.io/smart-campus-assistant/) · Free and available without a sign-in.

Smart Campus Assistant is an independent student-support initiative for GRIET students. The public app searches verified course, lab, and credit facts from eight GR22 handbooks and links to the relevant pages of the official PDFs.

![Smart Campus Assistant desktop welcome screen](images/campus_welcome.png)

[Narrow-screen preview](images/campus_mobile.png)

## What it does

- Search and compare GR22 course structures by programme, semester, course code, and cohort.
- Ask follow-up questions and check credits, labs, and elective listings.
- Open the official PDF at the cited page.
- Use the assistant on desktop or mobile in either theme. Conversations are stored in the current browser.

## Architecture

GitHub Pages serves the React interface and a compact index of verified academic facts. The browser uses the shared campus retrieval code for metadata filters, exact matching and BM25 rank fusion with MiniLM, which loads when semantic retrieval is needed.

The local FastAPI app uses SQLite and MiniLM over an operator-managed corpus. It can answer questions about document text, additional regulations and historical placements when its index contains supporting evidence. A separate acquisition CLI can discover and stage sources for operator review.

## Verified evaluation

The public profile returned the expected facts, status, and cited pages in all 37 frozen cases whose labeled evidence was fully present in its index. The full 243-case suite also ran to check behavior on the narrower corpus. [Source and evaluation notes](docs/campus-pages-release.md)

On the active local corpus, the 30-case retrieval audit measured 100% page-and-section Recall@5, up from 74%. The eight-case final holdout found the expected unit at rank one for all eight cases. The historical benchmark passed 125 of 133 cases, with seven expectations depending on withdrawn documents and one expecting abstention for a question supported by the expanded corpus.

## Run locally

Use Python 3.11 or 3.12 and Node.js 22.12 or later. Populate the local `data/` directory with your authorized campus files.

```sh
python -m venv .venv
# Activate .venv for your shell before continuing.
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; from backend.campus.index import MODEL, REVISION; snapshot_download(MODEL, revision=REVISION, allow_patterns=['*.json','*.txt','model.safetensors'])"
npm ci --prefix frontend
```

Copy `.env.example` to `.env` for loopback development. Run these commands from the repository root.

```sh
python build_campus_index.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In a second terminal run `npm run dev --prefix frontend` and open [the local app](http://127.0.0.1:5173).

## Tests and benchmarks

The default installation supports the SQLite campus assistant. For the legacy Chroma and pointer workflows, install `python -m pip install -r requirements-legacy.txt` in an isolated development environment. Those packages are excluded from the public image.

Run the full backend suite with the optional legacy requirements, pytest, and the authorized campus PDF and JSON fixtures in the paths expected by the tests. Keep campus benchmark fixtures and evaluation results local until cleared for publication. The [cleanup review](docs/repository-cleanup.md) records the validation runs and fixture requirements.

## Deploy

The [GitHub Pages deployment guide](docs/campus-pages-release.md) covers source verification, browser builds and browser tests.

See the [production runbook](docs/production-deployment.md) for Docker, an approved public corpus, readiness checks, hosting costs, and the gated GitHub Actions workflow. The [dependency hardening report](docs/dependency-hardening.md) records the production lock, advisory dispositions, and validation.

## Known limitations

The public app covers structured GR22 curriculum facts. Topics that require syllabus prose, detailed academic rules, placements or other programmes may need the linked source or an expanded corpus. When a curriculum total or other fact cannot be verified, the assistant gives a partial answer or abstains.

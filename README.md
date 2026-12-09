# Smart Campus Assistant

[**Open the Live Demo**](https://bunny422757.github.io/smart-campus-assistant/) · Browser-only, with fictional documents and no sign-in.

Smart Campus Assistant is an independent student project for exploring GRIET campus documents. It provides extractive answers with page-level citations and does not represent an official GRIET service.

![Smart Campus Assistant desktop welcome screen](images/campus_welcome.png)

[Narrow-screen preview](images/campus_mobile.png)

## What it does

- Search GR22 syllabi and academic regulations by programme, semester, course code, and cohort.
- Look up documented historical placement results, ask follow-up questions, and compare available records.
- Inspect a cited excerpt and open the original PDF at its cited page.
- Use the assistant on desktop or mobile in either theme. Conversations are stored in the current browser.

## Architecture

FastAPI serves React and Vite plus the same-origin API. SQLite stores the document inventory and MiniLM vectors. Retrieval applies metadata filters, fuses MiniLM and BM25 ranks with exact structured matching, and includes adjacent sections when needed. A local cross-encoder is optional. The assistant extracts answers from source material and calculates totals from verified values. The default path requires no hosted LLM.

The separate acquisition CLI can discover and stage official sources. A corpus operator reviews approval, source provenance, file hashes, and document scope before indexing. Public deployment uses its own hash-verified PDF bundle and index.

## Verified evaluation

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

Run the synthetic benchmark without an institutional corpus:

```sh
python evaluate_rag.py --fixture synthetic --output /tmp/sca-synthetic.json
```

The default installation supports the SQLite campus assistant. For the legacy Chroma and pointer workflows, install `python -m pip install -r requirements-legacy.txt` in an isolated development environment. Those packages are excluded from the public image.

Run the full backend suite with the optional legacy requirements, pytest, and the authorized campus PDF and JSON fixtures in the paths expected by the tests. Keep campus benchmark fixtures and evaluation results local until cleared for publication. The [cleanup review](docs/repository-cleanup.md) records the validation runs and fixture requirements.

## Deploy

The [browser-only deployment guide](docs/browser-demo.md) covers the synthetic GitHub Pages build and its browser tests.

The [Render Free profile](docs/render-free-demo.md) describes the lightweight synthetic demo and its release gates.

See the [production runbook](docs/production-deployment.md) for Docker, an approved public corpus, readiness checks, hosting costs, and the gated GitHub Actions workflow. The [dependency hardening report](docs/dependency-hardening.md) records the production lock, advisory dispositions, and validation.

## Known limitations

Current knowledge covers GR22 and available historical placements. Coverage of individual institutions, programme versions, and company criteria depends on the indexed sources. When a curriculum table cannot be reconciled or a needed source is unavailable, the assistant gives a partial answer or abstains. Answers and local evaluations reflect the files present in the selected index.

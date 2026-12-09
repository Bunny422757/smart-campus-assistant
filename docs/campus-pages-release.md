# Original campus documents on GitHub Pages

The public Pages workflow builds the verified GR22 facts profile. The full-text profile remains available locally. Publishing original PDF copies, extracted prose or a searchable copy of the documents requires separate authorization.

## Public facts profile

The eight GR22 handbooks under `data/syllabus/` match their official GRIET PDFs byte for byte. The public artifact derives course names, codes, semester assignments, credits and workload values from those verified sources. Each citation points to the official PDF and its physical PDF page. The GitHub Pages artifact contains neither PDF files nor a copy of their text. The index searches the individually factual fields and uses its own answer and display templates. The Indian Copyright Office explains the distinction between factual information and protected expression. GRIET's robots file permits crawling, and the site carries an all-rights-reserved notice. These facts do not establish a license for publishing the college's full content. [GRIET syllabus](https://griet.ac.in/academics/syllabus) · [GRIET website](https://griet.ac.in/) · [Indian Copyright Office guidance](https://copyright.gov.in/Documents/handbook.html)

The official code-of-conduct URL returned a different file from the local copy. A byte-matched source was not established for the placement report or the six standalone semester PDFs. Those files, the deferred calendars and timetable, and the prose from the handbooks are outside this release. Questions requiring that evidence can abstain. The factual projection and original SHA-256 values are recorded in `deploy/pages-facts.json`. Build using `python -m deploy.pages_facts build --facts deploy/pages-facts.json --output frontend/campus-pages-public`, followed by `npm run build -- --mode pages-campus` in the frontend. Full PDFs and raw extracts stay in the operator workspace.

The public index contains 696 evidence records, including 64 semester structures. The full 243-case benchmark was run on the public profile. All 37 cases whose labeled references were fully present returned the expected facts, status, and citations. Other cases include material omitted from the public scope and historical expectations for local rather than official URL citations. The three-engine local smoke test measured 8.2–12.3 seconds to the first curriculum answer and 0.3–0.9 seconds for its follow-up. The first answer did not need to fetch the model or dense vectors. The benchmark triggered one model load for semantic retrieval.

Chromium, Firefox and mobile WebKit passed on GitHub Actions. First answers on the Actions runner took 2.4–4.2 seconds. The anonymous live Chromium check took 12.7 seconds for the first answer and 0.32 seconds for a follow-up. [Pages validation](https://github.com/Bunny422757/smart-campus-assistant/actions/runs/48372202243) · [Live website](https://bunny422757.github.io/smart-campus-assistant/)

## Corpus reviewed

The local inventory contains 25 PDFs (1,993 pages) and one explanatory Markdown file. The active candidate contains 16 PDFs (1,984 pages and 6,548 chunks), all with SHA-256 matches against the existing index. There are no identical PDF hashes. The eight academic calendars and the timetable are deferred pending separate review. The Markdown file is an upload guide with no campus knowledge.

- Placements and regulations include `placements/UG_Placement.pdf` and `regulations/Code of conduct for Students.pdf`.
- The eight GR22 syllabus handbooks are `GR22_civil-engineering.pdf`, `GR22_cse-ai-and-ml.pdf`, `GR22_cse-ai.pdf`, `GR22_cse-data-science.pdf`, `GR22_cse.pdf`, `GR22_ece.pdf`, `GR22_eee.pdf`, and `GR22_mechanical-engineering.pdf`.
- The other six academic PDFs are `syllabus/sem1.pdf` through `syllabus/sem6.pdf`.

The reviewed repository and local records contain no publication permission for these files. The official site carries an all-rights-reserved notice. Record the license or written approval, PDF SHA-256, permitted uses, and any restrictions before release. [GRIET website](https://griet.ac.in/) · [GRIET syllabus directory](https://griet.ac.in/academics/syllabus) · [GRIET contact directory](https://griet.ac.in/contact)

## Validation build

Stage only the reviewed original PDFs under a separate data directory. Keep the rights records outside that directory. Check the exact files and hashes against the SQLite snapshot and use the same quantized MiniLM model as the snapshot. Run `python -m deploy.export_pages_campus` with `--data`, `--manifest`, `--index`, `--model` and `--output frontend/campus-pages-public`. The validation manifest carries the relative paths and SHA-256 values. The release export also requires `--release` and a separate rights-holder permission reference on each record.

Build with `SCA_PAGES_LOCAL_REVIEW=1 npm run build -- --mode pages-campus` from `frontend` and preview with `npm run preview -- --mode pages-campus --host 127.0.0.1`. Use the local profile only for documents awaiting approval. Keep `campus-pages-public`, `dist-pages-campus` and evaluation outputs out of Git and all public artifacts. `pages-tests/evaluate-campus.mjs` runs private parity queries against the loopback preview. `pages-tests/campus-smoke.mjs` exercises the UI and PDF citations in desktop Chromium and Firefox and mobile WebKit emulation.

## Browser behavior

The Web Worker runs the same query normalization, metadata filters, BM25, rank fusion, evidence selection and extractive answering as the standard campus backend. It uses the existing browser ONNX MiniLM for dense scoring. The worker loads the model only for queries that require an embedding, keeps vectors in a compact Float32 buffer, and requests original PDFs only when opened. The campus profile uses its own conversation history key and shows the standard Smart Campus Assistant UI.

On the 243 frozen cases against the private full corpus, the browser matched the same-model FastAPI engine on answer text and ordered citations for all 173 answer cases. On 70 ranked cases it matched citation sets and status throughout. One ranked case reordered secondary results with identical page-and-section Recall@5. Against production PyTorch, the validation split's Recall@5 moved from 100% to 91.7%. The reference for practical exam duration moved from rank 2 to rank 6 under quantized inference. The final answer cited the same page and section. The production-quality holdout's Recall@5 remained 100%. These measurements describe the private full corpus.

Both engines passed 164 of 173 answer cases. Seven failures belong to the acquired-source suite, whose expected documents are outside the reviewed original directory. Two historical cases still expect abstention for branch queries that now have indexed handbook evidence. No benchmark expectations were edited.

The validation artifact is 84.1 MB before HTTP compression, including 19.7 MB of PDFs fetched on demand. The compressed chunk and metadata index is 1.31 MB, and the normalized vectors are 10.06 MB. One Chromium smoke run measured 325 MB of renderer RSS with the model active. First answers can take tens of seconds. Browser timing depends on the device, network and cache state.

Record permission before updating Pages to include PDFs or full-text material. Review the resulting artifact for unexpected files and verify anonymous HTTPS, citations and benchmark scope with each corpus change.

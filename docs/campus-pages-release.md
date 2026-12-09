# Original campus documents on GitHub Pages

The campus browser profile is prepared for local validation. The public Pages workflow still publishes the existing release. An original-corpus release requires authorization from the rights holder for the exact PDF bytes, public downloads, and the redistribution of indexed text and answer excerpts.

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

On the 243 frozen cases, the browser matched the same-model FastAPI engine on answer text and ordered citations for all 173 answer cases. On 70 ranked cases it matched citation sets and status throughout. One ranked case reordered secondary results with identical page-and-section Recall@5. Against production PyTorch, the validation split's Recall@5 moved from 100% to 91.7%. The reference for practical exam duration moved from rank 2 to rank 6 under quantized inference. The final answer cited the same page and section. The production-quality holdout's Recall@5 remained 100%.

Both engines passed 164 of 173 answer cases. Seven failures belong to the acquired-source suite, whose expected documents are outside the reviewed original directory. Two historical cases still expect abstention for branch queries that now have indexed handbook evidence. No benchmark expectations were edited.

The validation artifact is 84.1 MB before HTTP compression, including 19.7 MB of PDFs fetched on demand. The compressed chunk and metadata index is 1.31 MB, and the normalized vectors are 10.06 MB. One Chromium smoke run measured 325 MB of renderer RSS with the model active. First answers can take tens of seconds. Browser timing depends on the device, network and cache state.

Record permitted assets and confirmation of publication rights before changing the Pages workflow to this profile. Review the resulting public artifact for unexpected files and verify anonymous HTTPS, official or local PDF links, and benchmark parity. Update the README and About description to reflect the actual published scope at that point.

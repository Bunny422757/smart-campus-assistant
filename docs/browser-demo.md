# Browser-only synthetic demo

This document records the retired browser-only deployment. The Windows installation is described in the [README](../README.md).

The GitHub Pages build reuses the existing chat interface and stores conversations in the browser. It serves three fictional PDFs and their excerpts. Queries, hybrid retrieval and extractive responses run in a local Web Worker. No credentials or API calls are needed. The standard frontend, FastAPI application and container security policy continue to use the existing production configuration.

The build exports precomputed evidence and normalized embeddings from the synthetic SQLite snapshot. It validates the source manifest and allows only the synthetic document generator's three paths. The browser loads the same pinned quantized MiniLM graph and tokenizer revision. ONNX Runtime Web computes query vectors using single-threaded WebAssembly. BM25 and cosine ranks are fused after deterministic filters for explicit years, course codes, units and category. Source excerpt, PDF document ID and page number come from the indexed chunks.

## Run locally

```sh
docker build -f Dockerfile.render-free -t sca-pages-assets .
mkdir -p frontend/pages-public
docker run --rm --network none --user "$(id -u):$(id -g)" -e PYTHONPATH=/opt/sca \
  --entrypoint python -v "$PWD/deploy/export_pages_demo.py:/tmp/export_pages_demo.py:ro" \
  -v "$PWD/frontend/pages-public:/out" sca-pages-assets /tmp/export_pages_demo.py /out
cd frontend
npm ci
npm run build -- --mode pages
npx playwright install chromium firefox webkit
npx playwright test -c playwright.pages.config.ts
```

To open the local build, run `npm run preview -- --mode pages` and visit the `/smart-campus-assistant/` path. The Pages workflow publishes only `dist-pages` after its browser tests pass. It uses the container as a build tool. Visitors load static files from GitHub Pages.

## Demo coverage

The demo covers two fictional placement years, one fictional attendance clause and one fictional syllabus. It supports relevant follow-ups, fixed-year comparisons, referenced PDF excerpts, and grounded numerical answers. The small browser implementation uses a narrower set of routing and evidence-selection rules than FastAPI. It does not provide institutional answers, server-side exports, general academic comparisons, or shared conversation storage. Opening an original example PDF uses the browser's PDF viewer or downloader.

The first question downloads the model and its WebAssembly runtime. Subsequent questions reuse the worker session. The browser needs modern WebAssembly and worker support. The initial interface uses system fallback fonts to keep the demo's network requests on the Pages origin.

The frozen browser check asserts placement counts, a year-to-year difference, a year follow-up, attendance with a spelling variant, two course units, credits, and abstention on the unsupported questions. On eight overlapping checks against the existing synthetic Python demo, six matched the substantive answer or abstention. The browser also recovered the supported next-year follow-up and misspelled attendance query that the Python demo abstained on. This comparison applies to the fictional corpus only.

The static artifact was 39.4 MB uncompressed, including the 23.0 MB model and 14.8 MB WebAssembly binary. On one GitHub Actions run, the interface was ready in 0.4–0.6 seconds, the first answer took 1.5–4.5 seconds, and a warm follow-up took 0.09–0.18 seconds across Chromium, Firefox, and mobile WebKit emulation. Chromium renderer RSS, including the browser renderer processes and model worker, was sampled at 150 MB before the first query and 384 MB after the chat smoke sequence. These were runner measurements, and first loads on mobile networks can take longer.

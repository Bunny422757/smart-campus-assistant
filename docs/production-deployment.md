# Production deployment

Follow the [current readiness checklist](deployment-readiness.md) and [security exception review](security-exception-approval.md) before choosing a host or preparing a release corpus.

## Approval and release

The public build expects a separate `deploy/corpus/data/` directory and `deploy/corpus/approval.json`. Copy only documents you have permission to redistribute, keeping the `syllabus/`, `regulations/`, or `placements/` paths. List each approved path relative to that directory and its SHA-256. Confirm both the contents and the redistribution rights before creating the manifest. The local knowledge inventory is a review aid. The approval file is a separate operator-controlled record.

```json
{"files":[{"path":"syllabus/approved-document.pdf","sha256":"<64 lowercase hexadecimal characters>"}]}
```

Build and test on loopback:

```sh
docker build --platform linux/amd64 --target release -t sca-release .
docker run --rm --cap-drop=ALL --security-opt no-new-privileges -p 127.0.0.1:7860:7860 sca-release
```

The runtime uses a digest-pinned Python 3.11 Trixie image and [signed Debian snapshots](../deploy/debian-trixie.sources). The [container security review](container-security-review.md) records the remaining deployment decisions.

The container uses `requirements-production.lock`, a hash-locked set of CPython 3.11 Linux x86-64 wheels, including the PyTorch CPU wheel. The builder verifies the complete lock. The final image omits pip and its vendored code, as well as Python bootstrap wheels. Update the lock and run the corpus benchmarks together. The optional local Chroma and pointer dependencies in `requirements-legacy.txt` are outside this image.

The release build verifies the PDF allowlist, prepares SQLite, and caches the pinned MiniLM model. The public process loads the existing SQLite snapshot on startup. With the `runtime` target, mount an approved corpus at `/opt/sca/corpus:ro` and a trusted writable volume at `/var/lib/sca`. Set `SCA_BUILD_PUBLIC_INDEX=1` to initialize that volume on first use. The index build is locked and an unchanged snapshot is reused. Do not mount the original project data or its local SQLite volume into a public container.

For a controlled local build through a TLS-inspecting network, supply the already-trusted root certificate as a BuildKit secret:

```sh
docker build --secret id=local_ca,src=/path/to/approved-root.pem --target runtime -t sca-local .
```

Use `/api/ready` for readiness and `/api/live` for liveness. Set the hosting service to use HTTPS at the provider ingress. Leave trusted proxies restricted to known peers. The public API only serves chat, approved citation PDFs, PDF export, and health. Static files are served from the frontend build directory. Chat requests are subject to body, length, queue, concurrency, and rate limits. The production workflow keeps diagnostics, maintenance, and the unrestricted document listing outside the public route set. The default container has no chat-provider API key.

## Hosting

Begin with **1 or 2 vCPUs and 2 GiB RAM**, one worker, a startup allowance of 180 seconds, and about 2 GiB for the compressed image and build working storage as a planning allowance. Retain MiniLM and the existing retrieval settings. Use the local cross-encoder only after measuring its additional memory headroom and latency.

The local Linux Docker image measured 605 MB and ran as UID/GID 10001. The warmed process used 518 MiB after the smoke test. With the verified 27 MiB index mounted, startup took about 16 seconds. The Windows preview took about 77 seconds to verify and reconcile the 16-PDF snapshot and peaked at 583 MiB working set. A full index build can take longer. These measurements use the current local corpus with reranking disabled.

- **Render.** The 1 CPU, 2 GB Standard service costs approximately **US$25/month** at list price. It meets the memory budget. Verify the runtime controls before selecting the service. Its free service has 512 MB and can sleep. [Render Docker hosting](https://render.com/hosting/docker)
- **Railway.** Hobby starts at a **US$5/month** minimum, and usage beyond the allowance is metered. An always-running service holding about 0.8 GiB and averaging 0.1 vCPU would be roughly **US$10/month** before network and storage costs at listed rates. The free service is limited to 0.5 GB RAM. [Railway pricing](https://railway.com/pricing)
- **Hugging Face Docker Spaces.** CPU Basic runtime is listed with 2 vCPUs and 16 GB memory. A paid plan is required to create a compute-backed Space under the current policy. A public Space also publishes its repository. [Spaces overview](https://huggingface.co/docs/hub/spaces-overview)
- **Google Cloud Run.** A request-billed service with zero minimum instances can suit low traffic when an approved billing project and equivalent runtime security controls are available. Set a maximum instance count, request concurrency, and billing alerts before enabling public access. Free allowances may cover a lightly used demo. Artifact Registry, egress, and any usage over allowances can still incur charges. [Cloud Run pricing](https://cloud.google.com/run/pricing)

## GitHub Actions

The workflow builds React and the Linux container, then checks API limits, document access, health, and cited retrieval using an isolated synthetic fixture. On an approved Render repository integration, configure a protected GitHub `production` environment, put the deploy hook in `RENDER_DEPLOY_HOOK`, and set repository variable `ENABLE_PUBLIC_DEPLOY=1`. The hook receives the tested main commit SHA. Keep Render automatic deploys off. Use the release target only when the corresponding build context supplies the approved corpus. The Cloud Run route can use the same release container through a separately authorized registry and service account.

Before adding the Live Demo badge to the README, check the public HTTPS URL, the frontend and API readiness, a corpus-grounded syllabus and placement answer, conversation follow-ups, citation PDF links, and a mobile layout. Record the verified URL at that point.

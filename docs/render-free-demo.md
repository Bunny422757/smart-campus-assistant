# Render Free synthetic demo

The lightweight profile uses `Dockerfile.render-free` and the separate `render.free.yaml` Blueprint path. Select that path explicitly in Render. The default `render.yaml`, production Dockerfile, and production dependency lock retain their existing behavior. The Free Blueprint declares one web service, with automatic deploys off and no managed datastore, paid service, or disk. Render's Free web service has ephemeral storage and suspends after 15 idle minutes. Do not add a payment method or enable paid resources. [Render Free limits](https://render.com/docs/free) ? [Render Blueprint paths](https://render.com/docs/infrastructure-as-code)

## What is in the image

The demo generates three fictional PDF examples at build time and precomputes a SQLite index. The production and local campus corpora are outside the image build context. The web interface and PDFs are labeled as synthetic. The application reads the bundled index and PDFs without needing model downloads, a datastore, or a paid API at runtime. Chat history remains in the browser. Public API route restrictions, input limits, citation previews, rate limits, and request admission are inherited from the production public API.

The model uses the official INT8 AVX2 MiniLM graph and tokenizer from the same pinned source revision as the production model. The build validates both SHA-256 hashes. ONNX Runtime performs masked mean pooling and normalization on one CPU thread with telemetry disabled. The demo index records the quantized encoder identity and refuses to open a PyTorch index. [Official quantized graph](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/c9745ed1d9f207416be6d2e6f8de32d1f16199bf/onnx/model_quint8_avx2.onnx)

## Local verification

```sh
docker build --platform linux/amd64 -f Dockerfile.render-free -t sca-render-free .
docker run --rm --name sca-render-free --cpus=0.1 --memory=512m --memory-swap=512m \
  --cap-drop=ALL --security-opt no-new-privileges -p 127.0.0.1:7860:7860 sca-render-free
```

From another terminal, run `python deploy/smoke_public.py http://127.0.0.1:7860 123 2042-43`. Read total cgroup peak memory with `docker exec sca-render-free cat /sys/fs/cgroup/memory.peak` on a cgroup v2 host. Release checks should use a Free profile, anonymous HTTPS access, and the synthetic PDF and follow-up examples.

### Local validation on 9 December 2026

- The Linux/amd64 image measured 184,223,563 bytes. The synthetic end-to-end smoke test peaked at 151,478,272 bytes of total cgroup memory with 0.1 CPU, 512 MiB of RAM and swap disabled. It exercised frontend and health endpoints, concurrent chat, a placement follow-up, syllabus and regulation answers, PDF preview and export, and abstention on an institutional question. Startup without the required privilege restrictions failed as intended.
- The production-mode backend regression suite recorded 344 passes, one skip and 230 passing subtests. Both standard and demo frontend builds passed.
- Python reported SQLite 3.46.1 linked to Debian `libsqlite3-0` version `3.46.1-7+deb13u2`. The runtime contained glibc `2.41-12+deb13u6`.
- The final image scan reported zero Python advisories, critical findings or secrets. It reported 89 distinct Debian advisories, including 11 high-severity findings, across 187 package matches. These OS findings remain subject to the linked exception review.
- The campus benchmark ran offline on a private copy of the existing index with 6,548 vectors regenerated from the same chunks. All four answer suites matched the PyTorch baseline case by case apart from timing, with 164 of 173 full passes for each encoder. Across 70 ranked queries, the held-out, blind and final-holdout quality metrics matched. On the validation split, one reference moved out of the top five but stayed within the top ten. Page-and-section Recall@5 declined from 1.000 to 0.917, and MRR@10 from 0.958 to 0.931. The benchmark detected no change in answer status, answer correctness or citation outcomes. The production profile continues to use PyTorch.

## Hosting gate

The demo exits before opening a port if it cannot verify UID/GID 10001, zero Linux capabilities including the bounding set, no-new-privileges, and the bundled corpus and index being read-only to the service user. Render documents a Docker command override and free service provisioning. Its public service documentation does not establish controls equivalent to Docker's `--cap-drop=ALL` and `--security-opt no-new-privileges`. Obtain evidence that the Free runtime satisfies the guard and review the existing OS exceptions before creating a public demo URL. Keep the usual release controls in place for any campus-data service. [Render Docker controls](https://render.com/docs/docker) ? [OS security exception review](security-exception-approval.md)

A Linux host already supplied by the institution can run the protected container at zero incremental hosting cost. For a short demo, an approved existing host can use an account-free Cloudflare Quick Tunnel to a loopback bind. The URL ends when the tunnel process stops, so this is suited to a temporary demonstration. Hugging Face's current rules require a paid plan to create Docker Spaces. [Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) ? [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-overview)

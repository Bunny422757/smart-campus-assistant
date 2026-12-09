# Pre-deployment readiness

**Public deployment remains on hold.** The tested commit and local validation results cover the candidate runtime. Publishing still requires verified hosting controls, a recorded security review, authorization to deploy, and explicit redistribution permission for the exact release corpus.

## Runtime update

The current official `python:3.11-slim-trixie` Linux x86-64 image resolves to the same already-pinned manifest digest and ships glibc `2.41-12+deb13u5`. The build retains that upstream digest and advances only the signed Debian security archive to `20261209T080000Z`. The snapshot resolves `libc6` and `libc-bin` to `2.41-12+deb13u6`. A build guard requires both packages to meet that version floor. The Python wheel lock, MiniLM model, frontend, and application code are unchanged. [Debian security snapshot](https://snapshot.debian.org/archive/debian-security/20261209T080000Z/) ? [Debian glibc tracker](https://security-tracker.debian.org/tracker/source-package/glibc)

The local runtime image is `sha256:e795873b481e39196dea76c6e1ee853d66bc35a04622d32b2f18e6643fbcf3fe` (555.25 MB). Runtime package inventory confirmed both glibc packages at `deb13u6`, and Python's standard `_sqlite3` extension still links Debian's `libsqlite3.so.0`. The installed package is `3.46.1-7+deb13u2` and Python reports SQLite 3.46.1. The read-only integrity check, backup of 6,548 vectors, transactional rollback, and original snapshot hash check passed.

The fresh Trivy scan compared against the preceding Trixie scan using the same advisory database. OS matches fell from 203 to 187 and unique OS IDs from 97 to 89. All eight glibc IDs disappeared, and the same eleven high IDs remain for exception review. No new IDs, critical findings, Python findings, or secrets were reported. The unchanged set of 66 runtime Python packages also returned zero matches in the PyPI check.

## Hosting shortlist

Start with a **2 GiB minimum service memory budget** and confirm headroom under concurrent load and first-time index creation on the chosen platform. A previous same-workload run reached about 615 MiB process RSS. The 512 MiB free tiers provide insufficient headroom. Keep HTTPS termination in a reverse proxy or managed ingress and restrict the public network to the application listener.

- **Linux VM with Docker.** A DigitalOcean Basic Droplet with 2 GiB and one vCPU is listed at US$12/month. With the host OS and TLS proxy sharing RAM, the 4 GiB, two-vCPU option at US$24/month provides more room for a 2 GiB container limit. Docker directly supports `--user=10001:10001 --cap-drop=ALL --security-opt=no-new-privileges` and a read-only corpus mount. The operator owns TLS, firewall, updates, monitoring, and backups. This offers the clearest evidence for the required controls. [Droplet pricing](https://www.digitalocean.com/pricing/droplets) ? [Docker run controls](https://docs.docker.com/reference/cli/docker/container/run/)
- **Existing institutional Kubernetes.** A restricted pod can enforce `runAsUser: 10001`, `runAsGroup: 10001`, `runAsNonRoot: true`, `allowPrivilegeEscalation: false`, `privileged: false`, and `capabilities.drop: [ALL]`. Set the corpus volume mount read-only, provide at least 2 GiB service memory, and use institution-managed HTTPS ingress. This is practical when a cluster and an operator already exist. The institution determines capacity and cost. [Kubernetes security context](https://kubernetes.io/docs/tasks/configure-pod-container/security-context/)
- **Render Standard.** Its Docker service with 2 GB and one CPU is advertised at US$25/month and managed TLS is included. The public Docker service documentation does not establish that the exact capability bounding set, no-new-privileges flag, and read-only corpus access can be enforced together. Treat Render as unverified until the platform and staging process settings demonstrate equivalence. [Render Docker hosting](https://render.com/hosting/docker) ? [Render Docker docs](https://render.com/docs/docker) ? [Render TLS](https://render.com/docs/tls)
- **Google Cloud Run.** Offers HTTPS ingress and memory configuration with usage-based pricing. Its container sandbox excludes privileged mode, but the runtime contract does not establish the required Linux capability and no-new-privileges settings as enforceable deployment controls for this image. Treat it as unverified until equivalent controls and corpus access are demonstrated. [Cloud Run contract](https://docs.cloud.google.com/run/docs/container-contract) ? [Memory limits](https://docs.cloud.google.com/run/docs/configuring/services/memory-limits) ? [Cloud Run pricing](https://cloud.google.com/run/pricing)

Verify the actual app in staging. Check UID/GID, `CapEff=0`, `CapBnd=0`, and `NoNewPrivs=1` in the service process. Confirm the corpus mount is read-only, privileged mode and host namespace access are disabled, and host or Docker sockets are unreachable. Keep production maintenance and debug routes private. Record this evidence with the candidate digest.

## Corpus permissions

The repository's `deploy/corpus/` has only its placeholder. The local preview manifest lists 16 hash-matched candidate files: one placement report, one regulations PDF, eight programme handbooks, and six semester syllabi. A preview hash records which bytes were tested. Obtain explicit redistribution permission from the rights holder for each exact PDF, including public previews and quoted excerpts. The placement office should review student or employer information, and the academic office should confirm the editions and any third-party material. Record the approval, allowed uses, exact SHA-256, reviewer, date, and any expiry or attribution requirement. The eight local calendars and timetable are excluded from this rollout. The named checklist is kept local.

## Verification results

- The complete Linux backend suite passed 343 tests and 230 subtests, with one Windows-specific skip. The production-only API suite passed 54 tests and 22 subtests, with the optional legacy router test skipped. The frontend production build passed.
- All 243 campus outcomes and seven synthetic outcomes matched the previous Trixie build after timing fields were excluded. The comparison included exact citation and retrieved evidence outcomes.
- The loopback smoke passed health and readiness, fresh index creation and integrity, concurrent chat, follow-ups, PDF preview and export, and the private-route checks. In the 2 GiB-capped run, the service process had UID/GID 10001, zero effective and bounding capabilities, no-new-privileges, and a read-only corpus mount.
- The local campus preview passed byte-for-byte verification of a cited syllabus PDF. A 32-request loopback run under the 2 GiB cap recorded 614.9 MiB peak process RSS. Treat this as a single-host measurement and validate headroom on the selected host.

## Go/no-go checklist

- [ ] Record review of the [security exceptions](security-exception-approval.md) against the exact image digest.
- [ ] Verify host UID/GID, capabilities, privilege escalation, and read-only corpus controls with staging evidence.
- [ ] Verify HTTPS, health, API limits, citation previews, and 2 GiB memory headroom on the chosen host.
- [ ] Attach written redistribution approval for each exact PDF and create the release manifest from the approved set.
- [ ] Obtain explicit authorization for any hosting purchase, registry publication, PDF upload, or public deployment.

Keep automatic deployment disabled until these gates are complete. The local preview, synthetic fixtures, and technical checks do not grant permissions.

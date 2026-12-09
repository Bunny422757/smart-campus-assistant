# Security exception approval

**Decision pending.** This document records eleven high-severity Debian advisories retained in the fresh release-candidate scan for individual review. The raw scan and severity remain intact. Record a decision against the exact release image digest, the reviewer, evidence, and an expiry or next review date. Reopen an exception when Debian publishes a fix, the exposed interface changes, or a stated hosting control changes. The [previous vulnerability disposition](container-vulnerability-disposition.csv) retains the underlying scanner records.

## Mitigated findings requiring approval

- [ ] [CVE-2025-69720](https://security-tracker.debian.org/tracker/CVE-2025-69720) affects the installed ncurses `infocmp` utility. The app does not launch it or accept terminfo files. Keep arbitrary process invocation and file uploads outside the public interface.
- [ ] [CVE-2026-119373](https://security-tracker.debian.org/tracker/CVE-2026-119373) concerns malformed FTS5 data. The approved index has ordinary tables only. Its read-only opening and operator-controlled provenance limit access to the affected path.
- [ ] [CVE-2026-119374](https://security-tracker.debian.org/tracker/CVE-2026-119374) concerns a corrupted FTS5 index. Keep SQLite uploads off and use only the checked and operator-generated database with no FTS5 virtual table.
- [ ] [CVE-2026-119379](https://security-tracker.debian.org/tracker/CVE-2026-119379) concerns SQLite session changesets. The API accepts neither changesets nor user-provided SQL. The affected system library remains installed.
- [ ] [CVE-2026-54369](https://security-tracker.debian.org/tracker/CVE-2026-54369) concerns privileged ACL operations through symlinks. The app has no privileged ACL or arbitrary filesystem endpoint. Require UID and GID 10001, no capabilities, and no privilege escalation.
- [ ] [CVE-2026-76642](https://security-tracker.debian.org/tracker/CVE-2026-76642) concerns privileged mount helper processing. The app does not mount filesystems. Require the shared runtime restrictions below, including no host mounts or container socket.
- [ ] [CVE-2026-78408](https://security-tracker.debian.org/tracker/CVE-2026-78408) concerns namespace entry and cgroup migration. The app does not call `nsenter`. Keep host namespaces and cgroup administration outside the container's access.
- [ ] [CVE-2026-78409](https://security-tracker.debian.org/tracker/CVE-2026-78409) concerns detached mount subpaths. The operator supplies the mounted corpus. Public requests cannot specify mounts or subpaths.
- [ ] [CVE-2026-78410](https://security-tracker.debian.org/tracker/CVE-2026-78410) concerns bind-mount ownership and mode changes. Use fixed, operator-controlled mounts with no request-driven mount parameters and no capabilities.

## Component absent

- [ ] [CVE-2026-16742](https://security-tracker.debian.org/tracker/CVE-2026-16742) applies to `systemd-homed`. The daemon is absent from the image. The scanner matches installed libraries from the same source-package family.
- [ ] [CVE-2026-9538](https://security-tracker.debian.org/tracker/CVE-2026-9538) applies to Perl `Archive::Tar`. The module is absent. The scanner matches the installed `perl-base` package.

## Required controls and sign-off

Run the unchanged production entry point as non-root UID/GID 10001:10001 with all capabilities dropped, no-new-privileges, no privileged mode, no host namespaces, and no host sockets or cgroup administration. Preserve the image's removal of set-ID bits. Serve the production API only through HTTPS. Keep the corpus read-only and any writable index storage operator-controlled. The service must continue to reject public SQL, database and file uploads, and administrative routes.

Candidate local image digest: `sha256:e795873b481e39196dea76c6e1ee853d66bc35a04622d32b2f18e6643fbcf3fe`. The Debian security scan reported the same eleven high IDs and no new advisory IDs. In the loopback smoke test, the process reported UID/GID 10001, zero effective and bounding capabilities, no-new-privileges, and a read-only corpus. The two absent affected components and removed set-ID bits were checked again in this image.

Record the release image digest, hosting evidence, each advisory decision, reviewer and date, and expiry or review date before release. Availability of a vendor fix supersedes an exception at the next review. Preserve the raw scan and [release checklist](deployment-readiness.md).

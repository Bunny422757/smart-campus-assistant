# Container security review

This review compares the Bookworm image built from `a55fbe1665342c057f4c8a9267ee79e778ee40f2` with the Linux x86-64 Trixie candidate. It covers the effective production filesystem. The [vulnerability inventory](container-vulnerability-disposition.csv) records one row per canonical advisory and keeps package matches, Debian bulletins, package versions, fix status, and evidence.

## Build and runtime

Bookworm remains the comparison baseline because Debian does not backport CVE-2025-7458 to that release. Alpine would require replacing the existing glibc-targeted wheel lock or adding a compatibility layer. The official Trixie slim image retains Python 3.11 and installs the existing Linux wheels unchanged.

Both the Python and Node base images are pinned by manifest digest. The Python stages use the Debian main, updates, and security archives frozen at the same timestamp. APT verifies signatures with Debian's archive keyring. The freshness check is disabled only for those historical snapshot entries so that a later rebuild can use the same signed packages. Apply future security updates by advancing the snapshot and repeating the tests and scan. The Python lock and MiniLM revision are unchanged.

The 67-wheel build lock includes pip for hash verification and package installation. The final container copies the environment after pip and its vendored packages are removed. Its Python base no longer contains the global package installers or `ensurepip` wheels. CI mounts its test tools from outside the runtime. The app still runs as UID 10001. The runtime removes set-ID bits from system executables, and the smoke checks use dropped capabilities and no-new-privileges.

## Key findings

- **SQLite.** Python imports the standard `_sqlite3` extension and dynamically links Debian's `libsqlite3.so.0`. Bookworm used SQLite `3.40.1` from Debian package `3.40.1-2+deb12u2`. The candidate links SQLite `3.46.1` from `3.46.1-7+deb13u2`, which Debian lists as fixed for CVE-2025-7458. The public API executes application-owned SQL against a read-only, operator-provided index, with no SQL, changeset, or database-upload interface. [Debian SQLite advisory](https://security-tracker.debian.org/tracker/CVE-2025-7458)
- **MiniZip.** The original scanner mapped CVE-2023-45853 to the Bookworm zlib source package. Debian documents that this build of `zlib1g` omits the affected contrib/MiniZip code, and the separate MiniZip package was absent from the original image. The replacement Trixie zlib version is listed as fixed. [Debian MiniZip advisory](https://security-tracker.debian.org/tracker/CVE-2023-45853)
- **Setuptools.** The installed distribution was already 84.1.0. Pip 26.3 declared Setuptools 70.3.0 because it vendors `pkg_resources`; the affected `package_index`, source-distribution, and Windows wheel-installation components were absent from that vendored tree. The Linux public app does not install packages or build source distributions. The base also carried older bootstrap wheels separate from the installed version. The final image omits pip, its vendored code, and the bootstrap wheels. [PackageIndex](https://github.com/advisories/GHSA-5rjg-fvgr-3xxf) ? [Source distributions](https://github.com/advisories/GHSA-h35f-9h28-mq5c) ? [Windows wheel installation](https://github.com/advisories/GHSA-xmj3-9gf7-h52w)
- **Trixie security updates.** Scanning the stock Trixie image exposed additional fixable findings. The signed snapshots update OpenSSL to `3.5.10-1~deb13u1` and Zstandard to `1.5.7+dfsg-1+deb13u1`. Their patched versions are verified in the final image. [Debian OpenSSL advisory](https://security-tracker.debian.org/tracker/CVE-2026-107494) ? [Debian Zstandard advisory](https://security-tracker.debian.org/tracker/CVE-2026-124851)

Debian DSA and DLA references are advisories that may cover several CVEs. They are listed separately and do not merge otherwise distinct CVEs. The 14 Debian TEMP identifiers were checked against Debian's tracker and retained as separate provisional records. The comparison deduplicates repeated findings across installed binary packages by canonical vulnerability ID.

## Scan and disposition

Trivy 0.77.0 used the same December 9, 2026 advisory database for both images. Bookworm yielded 392 binary-package matches across 181 unique OS IDs. The final scan yielded 203 matches across 97 OS IDs, including zero critical and 11 high. Trivy found no Python advisories or secrets in the final image. An independent PyPI scan found no active reports for the 66 installed Python distributions. An independent build of the signed Trixie base matched the final runtime's complete Debian package inventory.

The signed Trixie snapshot fixes the high OpenSSL and Zstandard findings identified in the stock base. Trivy reports no available Trixie fix for any remaining high finding. Nine are mitigated by the public interface and runtime controls. The affected executables or modules are absent for the other two. Trivy still lists them at their original severity in the raw scan.

- The three SQLite high findings concern FTS5 data and session changesets. The trusted index has only ordinary snapshot and vector tables. Public requests cannot submit SQL, upload databases, or apply changesets. Serving opens the verified index read-only. The affected system library remains installed. [Debian SQLite tracker](https://security-tracker.debian.org/tracker/source-package/sqlite3)
- The four util-linux findings involve privileged mount helpers, restricted mount options, or namespace access. The public app does not invoke the utilities. Runtime system executables have no set-ID bits, and the smoke tests verified the app under no-new-privileges and with all Linux capabilities dropped. The flagged packages remain installed. [Debian util-linux tracker](https://security-tracker.debian.org/tracker/source-package/util-linux)
- The ncurses finding is in the `infocmp` CLI. The service does not call it or accept terminfo databases. The ACL finding concerns symlink traversal by a privileged process. The non-root, capability-dropped app provides no privileged ACL or arbitrary filesystem operation. [Debian ncurses advisory](https://security-tracker.debian.org/tracker/CVE-2025-69720) ? [Debian ACL advisory](https://security-tracker.debian.org/tracker/CVE-2026-54369)
- The affected `systemd-homed` executable and Perl `Archive::Tar` module were absent from the final runtime. Trivy reports the related Debian source package matches because systemd libraries and `perl-base` are installed. [Debian systemd advisory](https://security-tracker.debian.org/tracker/CVE-2026-16742) ? [Debian Perl advisory](https://security-tracker.debian.org/tracker/CVE-2026-9538)
- Trivy lists glibc `2.41-12+deb13u6` as fixing eight lower-severity advisories. An authenticated APT refresh and install simulation against the configured snapshot could resolve only `2.41-12+deb13u5`, so the findings remain open. [Debian glibc tracker](https://security-tracker.debian.org/tracker/source-package/glibc)

## Application verification

- The complete Linux regression suite passed 343 tests and 230 subtests, with one Windows-specific skip. The production-only set passed 54 tests and 22 subtests, with its optional legacy router test skipped. The frontend production build and npm production audit passed.
- The patched SQLite library opened the existing campus snapshot, passed an integrity check, copied all 6,548 vectors through SQLite's backup API, rolled back a write transaction on the copy, and left the source hash unchanged. The Docker smoke test created a new synthetic index, passed its integrity check, and verified readiness, concurrent chat, follow-ups, PDF citation and preview, PDF export, and the public route boundary.
- All 243 campus benchmark cases matched the Bookworm baseline on answers, retrieval rankings, and citations. The historical combined set remained 125/133, the expanded-corpus update set remained 16/16, and the final holdout remained 8/8. All seven synthetic benchmark cases had identical outcome data.

## Measurements

One back-to-back local Docker run used the same read-only campus snapshot and 32 chat requests per image, with all capabilities dropped and no-new-privileges on both. Image size was 550.05 MB on Bookworm and 548.92 MB on Trixie. Readiness took 29.56 s and 14.53 s. Peak process resident memory was 615.9 MiB and 614.7 MiB. Median chat latency was 32.75 ms and 25.58 ms, and p95 was 56.68 ms and 39.88 ms. The cited GR22 PDF matched its source bytes in both runs. These are local measurements, and startup and latency can vary by host load.

## Deployment decision

**No-go for public deployment pending review of the nine mitigated high-severity findings and confirmation that the hosting runtime can enforce the tested capability restrictions.** Record the outstanding glibc update and obtain documented redistribution clearance for the release corpus. The patched SQLite version and final scan meet the critical-vulnerability criterion. Trivy retained the residual advisory matches for review.

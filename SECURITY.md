# VGCL Security & Candidate Execution Architecture

This document specifies the security policy, execution isolation boundaries, remote probe-integrity boundaries, and residual risks for the VGCL Pipeline.

---

## 1. Threat Model

The VGCL Pipeline generates, verifies, probes, and ingests synthetic Python code and remote probe outputs. Untrusted code and unauthenticated remote metadata are treated as potentially hostile.

### Untrusted Inputs

1. **Model-Generated Candidate Code (`solve_code`)**: Completions from `Qwen/Qwen2.5-1.5B-Instruct` or other models.
2. **Externally Supplied / LLM Reference Code (`solve_brute_code`)**: Sourced from manifests, LLM passes, or JSONL corpora.
3. **Externally Supplied / LLM Test Generators (`test_gen_code`)**: Code generating differential inputs.
4. **Oracle & Legacy Curriculum Code (`full_code`, `code_str`)**: Verified via `oracle_refactor.py`, `legacy/verifier.py`, and `legacy/audit_curriculum.py`.
5. **Remote Probe Result Files (`data/v7_kaggle_probe_results.jsonl`)**: External JSONL records ingested by `merge_probe_results.py`.

### Protected Assets & Boundaries

- **Host Confidentiality**: Parent environment secrets (`GEMINI_API_KEY`, `KAGGLE_DATA_PROXY_TOKEN`, `HF_TOKEN`, SSH/cloud keys), parent process memory, `/proc/<ppid>/environ`, inherited file descriptors, and host files.
- **Host Integrity**: Repository source code, `.git/`, experiment ledgers (`data/v7_experiment_ledger.db`), and host temp directories.
- **Host Availability**: Protection against CPU starvation, memory exhaustion, fork/process bombs, disk/file flooding, and fd/stdout flooding.
- **Network Isolation**: OS/kernel-enforced denial of IPv4, IPv6, TCP, UDP, DNS, and host-loopback access during untrusted code execution.
- **Execution-Result Integrity**: Protection against candidate tampering with `solve_brute`, `generate_test_cases`, `are_results_equal`, or worker IPC verdicts.
- **Local Eligibility Integrity**: Protection against contradictory, malformed, or outer-field-spoofed probe metadata entering `PRIMARY_ELIGIBLE`.

---

## 2. Separate-Context & Three-Process Trusted-Runner Architecture

All candidate, oracle (`oracle_refactor.py`), and legacy (`legacy/verifier.py`, `legacy/audit_curriculum.py`) execution routes exclusively through `isolated_executor.py` (audited in PR #1 and preserved unchanged at implementation commit `1e83162e95f6e4cd839c60b551c079c92eb6f16c`):

1. **Separate Sandbox Contexts**: `generate_test_cases`, `solve`, and `solve_brute` execute in separate sandbox invocations. Neither `solve` nor `solve_brute` shares memory, globals, or runtime state with sibling untrusted functions.
2. **Three-Process Boundary Inside Each Sandbox**:
   - A non-dumpable **supervisor** (`PR_SET_DUMPABLE=0`) owns the host response channel. It generates a per-run random nonce, spawns the trusted runner, and accepts exactly one nonce-authenticated, bounded, single-frame response.
   - A non-dumpable **trusted runner** holds the supervisor response pipe write end (inherited via `pass_fds`, never exposed to candidate code). It spawns the candidate with `stdout=DEVNULL`, `stderr=DEVNULL`, and only a private data-pipe write end inherited. The runner independently enforces the wall-clock deadline, measures `execution_time` (candidate spawn to exit) and `memory_mb` (`getrusage(RUSAGE_CHILDREN).ru_maxrss`), enforces bounded output and single-frame framing, validates the data-only schema, and constructs the trusted envelope.
   - The **candidate** executes untrusted code. Its data frame may carry semantic results only (`status`, `outputs`, `cases`, `per_case_times`, `fail_idx`, diagnostics); any attempt to assert `execution_time`, `memory_mb`, or `passed` is rejected as `WorkerProtocolError`. A schema-valid forged `ok` frame written to an inherited descriptor therefore cannot become the trusted response or forge metrics.
3. **Trusted Parent Comparison**: Raw outputs are decoded losslessly in the trusted host parent, where `are_results_equal()` derives pass/fail verdicts.

---

## 3. Compliant Isolation Backends & Fail-Closed Policy

Backend selection is controlled by `VGCL_SANDBOX_BACKEND` (`auto`, `container`, `linux_ns`). Unknown or process-only values fail closed with `SandboxUnavailableError`. No process-only or in-process `exec()` fallback exists. Setting `VGCL_REQUIRE_SANDBOX=1` (used by CI) turns any backend-unavailable skip in `test_security_sandbox.py` into a hard failure, so required infrastructure cannot silently skip.

1. **OCI Container Backend (`ContainerSandbox` — Docker / Podman / optional `VGCL_CONTAINER_RUNTIME=runsc`)**:
   - Flags: `--rm --init --pull=never --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m --cap-drop ALL --security-opt no-new-privileges --ipc none --user 65534:65534 --memory 512m --memory-swap 512m --cpus 1.0 --pids-limit 16 --ulimit fsize=1048576:1048576 --ulimit nofile=64:64 --ulimit cpu=... -w /tmp -i`.
   - Zero host bind mounts (`-v`). Image defaults to the digest-pinned `python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b` (manifest digest of `python:3.12-slim`). Mutable tags — including bare `python:3.12-slim` and `:latest` — are rejected at construction time (`@sha256:<64 hex>` required). The image must already exist in the local daemon cache (`image inspect` preflight); `--pull=never` forbids runtime downloads. Forces `rm -f` cleanup on timeout.
2. **Linux Namespace + Seccomp-BPF Backend (`LinuxNamespaceSandbox`)**:
   - Uses `unshare --user --map-root-user --net --pid --mount --fork` with `pivot_root` into an ephemeral minimal read-only rootfs (`/usr`, `/lib`, `/lib64`, `/bin`, plus read-only Python runtime prefix if external), fresh `/proc`, minimal `/dev/{null,zero,urandom}`, and private `noexec,nosuid,nodev` `tmpfs` `/tmp`.
   - Enforces `PR_SET_PDEATHSIG=SIGKILL`, `PR_SET_DUMPABLE=0`, `PR_SET_NO_NEW_PRIVS=1`, checked `setrlimit` (`RLIMIT_AS=512MB`, `RLIMIT_CPU`, `RLIMIT_FSIZE=1MB`, `RLIMIT_CORE=0`, `RLIMIT_NOFILE=64`, UID-relative `RLIMIT_NPROC`), and architecture-verified `seccomp-bpf` (`x86_64` / `aarch64`) blocking `socket`, `connect`, `bind`, `listen`, `accept`, `accept4`, `sendto`, `sendmsg`, `sendmmsg`, `ptrace`, `prctl`, `unshare`, `setns`, `mount`, `umount2`, `pivot_root`, `chroot`, `process_vm_readv`, `process_vm_writev`, `bpf`, `userfaultfd`, `io_uring_setup`, `keyctl`, and `clone(CLONE_NEW*)`.
   - Requires a live capability self-check at runtime before acceptance.

### Platform Constraints (Windows & Kaggle)

- **Windows**: Native Win32 Job Objects alone do not isolate filesystem reads or kernel networking and are rejected. Compliant execution on Windows requires `ContainerSandbox` (Docker Desktop / Podman with cached Linux Python image); otherwise execution fails closed with `SandboxUnavailableError`. On a Windows host with Docker Desktop stopped, the 10 live-sandbox tests in `pytest -v` fail with `SandboxUnavailableError` and 40 sandbox integration/seccomp tests in `test_security_sandbox.py` skip (54 non-live codec/policy/BPF tests pass).
- **Kaggle Notebooks**: A Kaggle container is not inherently a compliant isolation environment. Standard Kaggle containers typically lack a Docker/Podman daemon and block unprivileged `unshare` namespaces, so probing untrusted candidates requires an appropriate Linux VM or host that provides and passes `ContainerSandbox` or `LinuxNamespaceSandbox` verification. When neither backend is available, `kaggle_probe.py` fails closed via `get_active_sandbox()` before downloading or loading `Qwen/Qwen2.5-1.5B-Instruct` weights.

---

## 4. Safe IPC, Supply-Chain Hardening & Residual Sandbox Risks

- **Lossless Tagged JSON IPC**: Zero `pickle` deserialization anywhere in execution paths. Supports `None`, `bool`, `int`, `float` (`nan`/`inf`/`-inf` tagged), lossless `str`, `bytes`, `list`, `tuple`, `set`, `frozenset`, `dict` (preserving non-string keys), and NumPy scalar unwrapping; rejects unsupported custom objects explicitly with `UnsupportedReturnTypeError`.
- **Bounded Framing**: Rejects non-finite JSON literals, trailing/multi-frame outputs, and unexpected keys; caps standard worker responses at `256 KB` and Phase B large test-gen inputs at `16 MB`. Infrastructure errors (`SandboxInfrastructureError`) propagate explicitly without mislabeling candidates as failed or quarantined.
- **Model Supply-Chain**: `trust_remote_code=False` is enforced across `base_model_prober.py`, `phase0_calibration/extract_trajectories.py`, and `phase0_calibration/prepare_calibration_data.py`.
- **Residual Sandbox Risks**: Standard OCI containers and Linux namespaces share the host kernel (mitigable on Docker hosts using gVisor via `VGCL_CONTAINER_RUNTIME=runsc` or dedicated MicroVMs); kernel zero-days, hardware side channels, and compromised container daemons remain outside this boundary.
- **Metric Trust Scope**: The trusted runner independently observes wall-clock `execution_time` and child peak `memory_mb`; its runner response rejects candidate attempts to assert those fields. `per_case_times` is measured inside the candidate worker for Phase B but is not independently re-measured by the runner. It is type-validated and is used alongside the trusted wall-clock deadline, not as a trusted standalone timing oracle.
- **Backend Trust Scope**: The custom seccomp-BPF filter is enforced by `linux_ns`; `ContainerSandbox` relies on the OCI runtime's default seccomp profile plus capabilities/rlimits/network isolation (candidate runs as `65534`, non-dumpable runner blocks `/proc` descriptor inspection). In `linux_ns`, the candidate is root only inside an unprivileged user namespace, not host root. The per-run nonce defeats blind descriptor writes, and ptrace plus `process_vm_readv/writev` are seccomp-blocked, but namespace escape vulnerabilities or kernel/user-namespace zero-days remain residual risks shared with the host kernel.

---

## 5. Remote Probe Ingestion Boundary (`merge_probe_results.py`)

Local sandbox isolation protects the host while running untrusted code, **but does not authenticate the identity of a remote probe producer**. The remote ingestion boundary in `merge_probe_results.py` strictly separates three properties:

1. **Content Integrity (`probe_result_hash` / optional `probe_result_sha256`)**:
   - `merge_probe_results.py` verifies the truncated `SHA-256[:16]` digest over `json.dumps(raw_probe_result, sort_keys=True, allow_nan=False)` (preserving historical compatibility) and verifies `probe_result_sha256` if present.
   - **Limitation**: This digest is **unkeyed**. It detects accidental corruption or outer-field tampering relative to `raw_probe_result`, but **does not provide cryptographic origin authentication**. No HMAC, PKI signature, or remote attestation from Kaggle is implemented; anyone with write access to the probe JSONL file can compute a valid digest over fabricated `raw_probe_result` JSON.
2. **Metadata Consistency & Ledger Reconciliation**:
   - `raw_probe_result` (validated against the complete `ProbingResult` schema) and the trusted local SQLite ledger (`data/v7_experiment_ledger.db`) are authoritative.
   - `condition_type` is derived exclusively from the local ledger's `target_failure_cluster` (`UNIFORM_CONTROL` vs `FC_01`–`FC_08`); a remote outer `condition_type` cannot convert a targeted candidate to uniform or vice versa.
   - `base_pass1`, `base_pass10`, `empirical_difficulty` (`1.0 - pass10`), `target_validation_status`, and `target_evidence` are derived from `raw_probe_result` and the local ledger, and all duplicated outer fields are cross-checked against canonical values (any contradiction aborts the entire batch before SQLite/JSONL writes).
   - Duplicate `problem_id` entries within the probe file or re-merges against ledger rows that already carry a non-empty `probe_result_hash` are rejected.
3. **Failure Evidence Reclassification & Legacy Telemetry Limitation**:
   - `merge_probe_results.py` validates `failure_evidence` types/bounds and invokes `failure_mapper.classify_failure()` to confirm that matched (`VALIDATED`) targeted evidence classifies to the declared `failure_cluster_id`.
   - `quality_gates.check_primary_eligibility()` additionally enforces non-empty string `exception_type`, string `error_msg` (when present), and full fallback checking (`fallback_used`, `fallback_used_pass1`, `fallback_used_pass2`).
   - **Limitation**: Where minimal or legacy probe fixtures omit full execution telemetry (`execution_time_s`, `memory_usage_mb`, `small_scale_passed`, `large_scale_failed`), `merge_probe_results.py` can still reject rule-contradicting exception types (such as `IndexError` claiming `FC_01_MICRO_CORRECTNESS`), but cannot independently verify runtime telemetry that was never recorded in the payload.

---

## 6. Verification Evidence Scope

- **CI Verification**: GitHub Actions run [`47627534131`](https://github.com/tazwaryayyyy/VGCL_Pipeline/actions/runs/47627534131) ran at implementation commit `1e83162e95f6e4cd839c60b551c079c92eb6f16c` and passed all 4 jobs (`security-tests` on Ubuntu 22.04 Python 3.10, 3.11, 3.12 with `VGCL_REQUIRE_SANDBOX=1` across `linux_ns` and `container`, plus `windows-fail-closed`).
- **Scope Boundary**: Passing the regression suites confirms enforcement of declared sandbox, IPC, and probe-reconciliation controls under tested threat scenarios; it does not constitute an independent penetration test, formal verification, or remote cryptographic origin proof.

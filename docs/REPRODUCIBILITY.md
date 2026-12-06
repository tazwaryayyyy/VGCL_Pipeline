# VGCL Phase 0: Reproducibility Protocol & External Audit Specification

## I. Executive Summary & Current State

This specification documents the execution protocols, parameters, data contracts, statistical analysis configuration, and verification outcomes of **VGCL Phase 0** across its frozen V7 methodology (`phase0-experiment-freeze-v7`, `98398d6e49736d83fa3c39560d4d556a8a760419`), V8 execution-isolation freeze (`phase0-experiment-freeze-v8`, `126ed4351ef2a7176b94004babaafb2ad7dad968`), and the V9 integrity maintenance candidate (PR #1, implementation commit `1e83162e95f6e4cd839c60b551c079c92eb6f16c`, merge commit `8fb0ab529f0c3e0e34aed87eea249e466d1f0e02`, untagged).

The protocol is designed to evaluate the following hypothesis under controlled conditions:

> **"Failure-targeted verified synthetic curricula produce greater capability transfer than uniformly sampled verified synthetic curricula under identical compute budgets."**

**Empirical Status**: **Reproducing the software setup and test suite reproduces the software infrastructure only; no completed empirical fine-tuning or treatment-versus-control evaluation study exists in this repository.**

---

## II. End-to-End Pipeline Execution Stages

The Phase 0 architecture separates local generation/verification, remote GPU probing, local ingestion/gating, and statistical evaluation, with all untrusted code execution routed through `isolated_executor.py`.

```
+-----------------------------------------------------------------------------+
| 1. LOCAL GENERATION & VERIFICATION                                          |
|    python targeted_generation.py --target-failure-cluster FC_01_MICRO_CORRECTNESS --num-samples 50 --mode local
|    python uniform_generation.py --num-samples 50 --mode local               |
|                                                                             |
|    - Generator: gemini-3.6-flash (EXPERIMENTAL_GENERATOR_POLICY)            |
|    - Pre-oracle syntax repair (max 1 component retry; propagates fallback)  |
|    - Reference independence check (threshold 0.85)                          |
|    - Subtype validity & cluster compatibility (Types A-F)                   |
|    - Two-phase differential oracle via isolated_executor.py                 |
|      (Phase A: N<=8/5, Phase B: N>=100; separate sandbox invocations)       |
|    - Structural deduplication (AST/CFG similarity < 0.70)                   |
|    - Outputs candidate manifest: data/v7_probe_manifest.jsonl               |
|    - Guarded: Qwen weight downloading is blocked locally                    |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| 2. REMOTE BASE-MODEL PROBING (Compliant GPU Host)                           |
|    python kaggle_probe.py --input data/v7_probe_manifest.jsonl              |
|                           --output data/v7_kaggle_probe_results.jsonl       |
|                                                                             |
|    - Preflight: get_active_sandbox() fails closed if no compliant backend   |
|    - Base Model: Qwen/Qwen2.5-1.5B-Instruct (trust_remote_code=False)       |
|    - Probing Policy: Greedy Pass@1, Sampled Pass@10 (k=10, T=0.8, top-p=0.95)
|    - Candidate, reference, and test_gen evaluated via isolated_executor.py  |
|    - Deterministic failure classification (FC_01 through FC_08)             |
|    - Outputs probe records with unkeyed SHA-256[:16] content digests        |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| 3. LOCAL INGESTION & PRIMARY ELIGIBILITY GATING                             |
|    python merge_probe_results.py --probes data/v7_kaggle_probe_results.jsonl|
|                                  --db data/v7_experiment_ledger.db          |
|                                  --approved-jsonl data/v7_approved_curriculum.jsonl
|                                  --aux-jsonl data/v7_auxiliary_curriculum.jsonl
|                                                                             |
|    - Validates raw_probe_result digest, 14-field ProbingResult schema,      |
|      model/policy identity, and metric bounds before any DB/JSONL write     |
|    - Derives condition_type from local SQLite ledger                        |
|    - Cross-checks outer metadata and reclassifies matched failure evidence  |
|    - Rejects duplicate probe merges (in-file and already-probed DB rows)    |
|    - Routes PRIMARY_ELIGIBLE vs AUXILIARY_NON_PRIMARY / REJECTED            |
+-----------------------------------------------------------------------------+
```

*(Note: `targeted_generation.py` and `uniform_generation.py` write to `data/v7_experiment_ledger.db` and `data/v7_uniform_experiment_ledger.db` respectively by default; pass `--db-path` / function arguments if merging separate condition ledgers.)*

---

### Historical Protocol Comparison

| Historical behavior | Current implemented protocol |
| :--- | :--- |
| Candidate difficulty used PRNG-derived values (`random.uniform`) rather than observed model behavior. | `BaseModelProber` measures greedy Pass@1 and sampled Pass@10 on `Qwen/Qwen2.5-1.5B-Instruct`; empirical difficulty is `1.0 - pass10`. |
| Pre-V8 candidate/reference/test-generator code ran through in-process `exec()` or multiprocessing paths using `pickle`. | `isolated_executor.py` runs untrusted functions in separate compliant sandbox contexts over bounded tagged JSON IPC with no `pickle` deserialization. |
| Alternative generator models could enter the same curriculum stream when API fallbacks occurred. | Pass 1, Pass 2, and syntax-retry fallback provenance are recorded; fallback-produced candidates are routed to auxiliary datasets. |
| Model loading used earlier permissive trust settings. | Model and tokenizer loading sets `trust_remote_code=False`, and local Qwen weight loading is guarded. |
| Local or in-process probing could be attempted without a verified isolation boundary. | Local model loading is blocked by default, and remote probing fails closed unless a verified container or Linux namespace sandbox is active. |

---

## III. Protocol Components & Exact Parameters

### 1. Model Identities & Policies

| Role | Identifier | Configuration Parameters |
| :--- | :--- | :--- |
| **Primary Generator** | `gemini-3.6-flash` | Temperature: `0.4`, Pacing: `15 RPM`, Timeout: `30.0s` |
| **Fallback Generators** | `[gemini-3.1-flash-lite, gemini-3.5-flash-lite, gemini-flash-latest]` | Invoked on rate limit / quota / error fallback across Pass 1, Pass 2, or syntax retry; isolated to auxiliary datasets |
| **Frozen Base Model** | `Qwen/Qwen2.5-1.5B-Instruct` | Greedy Pass@1 ($T=0.0$), Sampled Pass@10 ($k=10, T=0.8$, top-$p=0.95$, `max_new_tokens=512`, `trust_remote_code=False`) |
| **Probing Policy Hash** | `_PROBING_POLICY_HASH` | `SHA-256[:16]` of canonical JSON `PROBING_POLICY` (`policy_version="v1.0_qwen25_1.5b_instruct"`) |
| **Initial Seed Policy** | `generation_manifest.py` / `config.yaml` | `targeted_initial_seed=1000`, `uniform_initial_seed=5000` |

### 2. Local Hardware Guard & Sandbox Preflight (`base_model_prober.py`, `kaggle_probe.py`)

`BaseModelProber._ensure_model()` raises `RuntimeError: [VGCL LOCAL GUARD]` unless one of the following holds:
- `KAGGLE_KERNEL_RUN_TYPE` or `KAGGLE_DATA_PROXY_TOKEN` is present in `os.environ`;
- `allow_local_probe=True` is passed to `BaseModelProber(...)`; or
- `VGCL_ALLOW_LOCAL_QWEN_PROBE=1` is exported.

All Hugging Face model and tokenizer loads enforce `trust_remote_code=False`. In `kaggle_probe.py`, `run_kaggle_probing()` calls `get_active_sandbox()` before constructing `BaseModelProber`, failing closed with `SandboxUnavailableError` when neither `ContainerSandbox` nor `LinuxNamespaceSandbox` passes capability verification.

### 3. Quality Gates, Verification Invariants & Probe Ingestion

1. **Pre-Oracle Syntax Repair (`syntax_repair.py`)**:
   - Normalizes markdown code fences and trailing whitespace, then attempts at most one component regeneration via `regenerate_syntax_component()`.
   - Supports both 4-tuple mock returns and 6-tuple `_call_llm_paced()` returns, recording `model_name`, `fallback_used`, and `fallback_reason` in `retry_provenance`; `targeted_generation.py` and `uniform_generation.py` propagate retry fallbacks into `fallback_used` and `effective_model`.
2. **Reference Independence Gate (`quality_gates.py`)**:
   - Function-only normalized AST n-gram Jaccard similarity between `solve` and `solve_brute`; rejects $S \ge 0.85$ or identical AST/CFG shape.
   - Calibrated against 11 pre-experiment pairs in `phase0_calibration/reference_fixture.py` (fixture hash `707762ab31720b7c`).
3. **Subtype Validity & Cluster Compatibility (`quality_gates.py`, `targeted_generation.py`)**:
   - Deterministic AST feature checks for Types A–F; `CLUSTER_SUBTYPE_COMPATIBILITY` restricts targeted sampling to cluster-compatible subtypes.
4. **Two-Phase Differential Verification Oracle (`oracle_refactor.py`, `isolated_executor.py`)**:
   - Executes `generate_test_cases`, `solve`, and `solve_brute` in separate sandbox invocations (`VGCL_SANDBOX_BACKEND` = `auto`, `container`, or `linux_ns`; optional `VGCL_CONTAINER_RUNTIME`, `VGCL_SANDBOX_IMAGE` pinned by `@sha256` digest).
   - Phase A ($N \le 5$ for recursive/combinatorial brute solvers, $N \le 8$ otherwise) checks output equivalence via `are_results_equal()` in the trusted parent; Phase B ($N \ge 100$) checks scaling, 2.0s per-case time limit, 12.0s sandbox timeout, 512MB cap, and AST nested-loop compatibility for $N \ge 5000$.
5. **Structural Deduplication (`cfg_dedup.py`)**:
   - Scope-aware AST normalization and CFG hashing; rejects $S_{\text{AST}} \ge 0.70$.
6. **Remote Probe Ingestion (`merge_probe_results.py`)**:
   - Validates `raw_probe_result` presence/type, `SHA-256[:16]` `probe_result_hash` (and optional full `probe_result_sha256`), all 14 `ProbingResult` fields, `BASE_MODEL_ID`, `tokenizer_name_or_path`, `policy_version`, `_PROBING_POLICY_HASH`, `0.0 <= pass1 <= pass10 <= 1.0`, and `empirical_difficulty == 1.0 - pass10`.
   - Derives `condition_type` from the local SQLite ledger, derives `target_validation_status` and `target_evidence` from `raw_probe_result`, rejects outer-metadata contradictions, reclassifies matched targeted failure evidence via `failure_mapper.classify_failure`, rejects duplicate probe merges (in-file and non-empty ledger `probe_result_hash`), and validates the entire batch before persisting SQLite or JSONL updates.
   - `probe_result_hash` is an unkeyed content-integrity digest and does **not** cryptographically authenticate the remote Kaggle producer.
7. **Authoritative Primary Eligibility Gate (`quality_gates.py`)**:
   - `check_primary_eligibility(entry, condition_type)` requires primary generator `gemini-3.6-flash` without fallback across `fallback_used`, `fallback_used_pass1`, and `fallback_used_pass2`, Phase A/B oracle approval, deduplication ($S < 0.70$), valid Type A–F subtype, and:
     - For `TARGETED`: `target_validation_status == "VALIDATED"`, non-empty `probe_result_hash`, compatible cluster/subtype, and `target_evidence` with a non-empty string `exception_type` (and string `error_msg` if present).
     - For `UNIFORM`: `target_failure_cluster == "UNIFORM_CONTROL"`, `target_validation_status == "NOT_APPLICABLE"`, and non-empty `probe_result_hash`.

### 4. Statistical Analysis Module (`statistical_analysis.py`)

- `VGCLStatisticalAnalyzer(alpha=0.05, minimum_detectable_effect=0.25, design="independent")`:
  - `design="independent"` (default): runs `welch_t_test()` (Welch's t-statistic, Welch-Satterthwaite `df`, exact Student-t tail via `student_t_two_sided_p_value()`, independent Cohen's $d$). Note: `df` uses the Welch-Satterthwaite approximation, and 3-seed cohorts cannot verify normality.
  - `design="paired"`: runs `paired_t_test()` on equal-length matched pairs ($x_i - y_i$) with paired Cohen's $d_z$.
  - `run_full_statistical_audit(targeted_data, uniform_data, endpoint_tiers=None)`: requires identical non-empty endpoint keys across both dicts (raises `KeyError` on missing treatment or control endpoints), validates 1D finite non-boolean sequences, and applies Holm-Bonferroni adjustment within each tier (`PRIMARY`, `SECONDARY`, `UNSPECIFIED`).
  - Returns descriptive-only outputs (`p_value=None`, `statistically_significant=None`) with `inference_status="NOT_EVALUATED_INSUFFICIENT_SAMPLES"` ($n < 2$) or `"NOT_EVALUATED_ZERO_VARIANCE"` (zero dispersion).
  - Running `python statistical_analysis.py` executes `_build_synthetic_demo_data()` tagged `SYNTHETIC_ILLUSTRATIVE_EXAMPLE` and prints a non-empirical banner; `print_statistical_report(..., is_empirical=True)` rejects synthetic or unspecified provenance.

### 5. Evaluation Data Separation Invariant

$$\text{Calibration} \cap \text{Training} \cap \text{Evaluation} = \emptyset$$

- **Calibration Split**: `google-research-datasets/mbpp` (`train` split, `sanitized`).
- **Evaluation Splits**: `HumanEval` (`data/human-eval.jsonl`) and `MBPP` (`test` split).

---

## IV. Ledger Schema & Data Contracts

The SQLite ledger (`data/v7_experiment_ledger.db`) and JSONL streams store 37 columns (`experiment_ledger.py`):
`problem_id`, `seed`, `timestamp`, `generator_model`, `generator_version`, `prompt_hash`, `target_failure_cluster`, `monotonic_queue_subtype`, `target_validation_status`, `target_evidence`, `probe_result_hash`, `generator_policy`, `generator_model_pass1`, `generator_model_pass2`, `fallback_used`, `fallback_used_pass1`, `fallback_used_pass2`, `fallback_reason`, `fallback_reason_pass1`, `fallback_reason_pass2`, `primary_eligibility_status`, `primary_eligibility_reason`, `base_pass1`, `base_pass10`, `empirical_difficulty`, `oracle_confidence`, `phase_a_pass_count`, `phase_b_pass`, `verification_status`, `ast_hash`, `cfg_hash`, `similarity_score`, `acceptance_reason`, `reviewer_override`, `quarantine_reference`, `code_content`, `spec`.

---

## V. Pre-Registered Fine-Tuning Protocol (Unexecuted)

Recorded for reference only; **this fine-tuning study has not been executed**:

- **Target Architecture**: `Qwen/Qwen2.5-1.5B-Instruct`
- **LoRA**: Rank `16`, Alpha `32`, target modules `["q_proj", "k_proj", "v_proj", "o_proj"]`
- **Optimization**: `AdamW` ($\beta_1=0.9, \beta_2=0.999, \epsilon=1\times 10^{-8}$), LR `2e-4`, Cosine scheduler with 5% warmup, weight decay `0.01`, 1 epoch, effective batch size `8` (`2 x 4`)
- **Seeds**: `[42, 1337, 2026]` under equal total token and candidate budgets

---

## VI. Verification Commands & Recorded Outcomes

### Verification Commands

```bash
# 1. Verify compilation (matching CI exclusions)
python -m compileall -q -x "(\.venv|legacy/salvage_and_audit\.py|legacy/test_llm\.py)" .

# 2. Verify whitespace / patch cleanliness
git diff --check

# 3. Verify reference independence calibration fixture (11 assertions)
python phase0_calibration/reference_fixture.py

# 4. Verify local Qwen guard fails closed locally (raises RuntimeError)
python -c "from base_model_prober import BaseModelProber; p = BaseModelProber(); p._ensure_model()"

# 5. Run full suite (requires compliant Docker/Podman or Linux namespace sandbox)
VGCL_REQUIRE_SANDBOX=1 pytest -v

# 6. Run suites individually
pytest test_phase0_pipeline.py -v
pytest test_security_sandbox.py -v
```

### Observed Test & CI Outcomes (Commit `1e83162e95f6e4cd839c60b551c079c92eb6f16c`)

| Environment | Command / Scope | Observed Outcome |
| :--- | :--- | :--- |
| **Local Windows Host** (Docker Desktop stopped) | `pytest -v` | **208 collected: 158 passed, 10 failed, 40 skipped.** All 10 failures raised `SandboxUnavailableError: docker daemon unreachable` (9 live-sandbox tests in `test_phase0_pipeline.py`, 1 in `legacy/test_production_engine.py::test_full_sandbox_verification`). |
| **Local Windows Host** (Docker Desktop stopped) | `pytest test_phase0_pipeline.py -v` | **106 collected: 97 passed, 9 failed, 0 skipped.** All 29 new regression tests (`TestStatisticalAnalysisIntegrity`, `TestProbeResultIntegrity`, `TestSyntaxRetryFallbackIntegrity`) passed. |
| **Local Windows Host** (Docker Desktop stopped) | `pytest test_security_sandbox.py -v` | **94 collected: 54 passed, 0 failed, 40 skipped** (31 container/integration skipped due to unreachable Docker daemon; 9 Linux seccomp integration tests skipped on `win32`). |
| **Local Windows Host** | Static & guard checks | `compileall` exit `0`; `git diff --check` exit `0`; `reference_fixture.py` `11/11` passed (`707762ab31720b7c`); local Qwen guard exited `1` with `RuntimeError: [VGCL LOCAL GUARD]`. |
| **GitHub Actions CI** (Run [`47627534131`](https://github.com/tazwaryayyyy/VGCL_Pipeline/actions/runs/47627534131)) | Ubuntu 22.04 (Python 3.10, 3.11, 3.12) + Windows fail-closed | **All 4 jobs completed with `conclusion: success`**: `compileall`, `linux_ns` + `VGCL_REQUIRE_SANDBOX=1`, `container` (`python@sha256:5e2bdb1b...`) + `VGCL_REQUIRE_SANDBOX=1` on `test_security_sandbox.py` and full `pytest -v`, plus Windows `test_19_fail_closed_deterministic_backend_policy`. *(Raw Ubuntu job logs are access-restricted via unauthenticated API, so exact CI per-test counts are not quoted beyond job success.)* |

*(Historical counts for reference: V7 `phase0-experiment-freeze-v7` had 77 tests in `test_phase0_pipeline.py`; V8 `phase0-experiment-freeze-v8` had 179 tests across `pytest.ini`.)*

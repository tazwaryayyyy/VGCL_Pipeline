# VGCL Phase 0: Authoritative Experiment Freeze Specification

## Current Status: Frozen (V9 Integrity Freeze — tag `phase0-experiment-freeze-v9`). Fine-tuning was never executed.

| Metadata Field | Authoritative Value |
| :--- | :--- |
| **Methodology Freeze Tag (V7)** | `phase0-experiment-freeze-v7` (`98398d6e49736d83fa3c39560d4d556a8a760419`, `2026-09-11`) |
| **Documentation Commit (V7)** | `acbea4949747a0966c2cc059418f960f5c506545` (`acbea49`) |
| **Security Freeze Tag (V8)** | `phase0-experiment-freeze-v8` (`main` `126ed4351ef2a7176b94004babaafb2ad7dad968`, `2026-11-19`) |
| **V9 Integrity Freeze Tag** | `phase0-experiment-freeze-v9` (PR #1 implementation commit `1e83162e95f6e4cd839c60b551c079c92eb6f16c`, merge commit `8fb0ab529f0c3e0e34aed87eea249e466d1f0e02`, finalized with `requirements.txt` / doc / test-discovery alignment) |
| **Development Status** | **Frozen (`phase0-experiment-freeze-v9`). Fine-tuning was never executed.** |
| **Automated Test Suite (`pytest.ini`)** | Configured across `test_phase0_pipeline.py` and `test_security_sandbox.py` (`legacy/`, `.git`, `.venv`, `data` excluded via `norecursedirs`). *(Historical baselines: V7 had 77 tests in `test_phase0_pipeline.py`; V8 had 179 tests across `pytest.ini`; PR #1 had 208 tests including legacy.)* |
| **Bytecode Compilation** | **Clean** (`python -m compileall -q -x "(\.venv|legacy/salvage_and_audit\.py|legacy/test_llm\.py)" .`, exit code 0) |
| **Primary Generator Model** | `gemini-3.6-flash` (temperature `0.4`, `15 RPM` client pacing, `30.0s` timeout) |
| **Fallback Generator Models** | `[gemini-3.1-flash-lite, gemini-3.5-flash-lite, gemini-flash-latest]` (auxiliary-isolated) |
| **Frozen Base Model** | `Qwen/Qwen2.5-1.5B-Instruct` (`trust_remote_code=False`) |
| **Base Model Probing Policy** | `pass1` = 1 greedy completion ($T=0.0$); `pass10` = mixed-decoding 10-completion union (`1` greedy at $T=0.0$ + `9` sampled at $T=0.8$, top-$p=0.95$, `max_new_tokens=512`, `policy_version="v1.0_qwen25_1.5b_instruct"`), ensuring `pass1 <= pass10`; records `tokenizer_name_or_path` and `tokenizer_vocab_size` (no `tokenizer_hash` or `model_weight_hash`) |
| **Generation Seed Policy** | `targeted_initial_seed=1000`, `uniform_initial_seed=5000` (`generation_manifest.py` / `phase0_calibration/config.yaml`) |
| **Candidate Execution Sandbox** | Fail-closed `isolated_executor.py` (`ContainerSandbox` pinned by `@sha256` digest or `LinuxNamespaceSandbox` + seccomp-BPF) |
| **Probing Environment** | Remote GPU runner (`kaggle_probe.py`) with compliant sandbox preflight |
| **Local Machine Guard** | Active (`base_model_prober.py` blocks local model weight loading) |
| **Calibration Split** | `google-research-datasets/mbpp` (`train` split only, `sanitized`) |
| **Evaluation Splits** | `HumanEval`, `MBPP` (`test` split) - strictly disjoint from calibration |
| **Dataset Separation** | $\text{Calibration} \cap \text{Training} \cap \text{Evaluation} = \emptyset$ |

---

## Frozen Specification (`phase0-experiment-freeze-v9`)

Experimental methodology development on the VGCL Pipeline was frozen on 11 September 2026 (V7). On 19 November 2026 (V8), a security-hardening freeze replaced in-process `exec()` and ad-hoc multiprocessing workers with fail-closed OS/container execution isolation in `isolated_executor.py`.

The V9 Integrity Freeze (`phase0-experiment-freeze-v9`, building on PR #1 `1e83162e95f6e4cd839c60b551c079c92eb6f16c`) does **not** alter the frozen research hypothesis, prompts, model identities, probing policy, failure-cluster definitions, differential oracle contracts, or `isolated_executor.py`. It corrects implementation defects discovered during audit across:

1. **Statistical analysis** (`statistical_analysis.py`): exact Student-t tail computation, missing-endpoint and input validation, descriptive-only handling for underpowered/zero-variance comparisons, tier-scoped Holm-Bonferroni adjustment, and synthetic-demo provenance guarding.
2. **Remote probe ingestion & eligibility** (`merge_probe_results.py`, `quality_gates.py`, `kaggle_probe.py`): canonical `raw_probe_result` schema/bounds verification, local-ledger condition reconciliation, outer metadata cross-checking, `failure_mapper.classify_failure` verification, duplicate-merge rejection, atomic batch commit, and strict `target_evidence["exception_type"]` validation.
3. **Syntax-retry fallback tracking** (`syntax_repair.py`, `targeted_generation.py`, `uniform_generation.py`): unpacking compatibility for 6-tuple `_call_llm_paced` returns and propagation of syntax-retry fallbacks into `fallback_used` provenance.

This implementation-integrity freeze does **not** produce empirical training results. Fine-tuning was never executed.

---

## Final Scientific Status

The central research hypothesis formulated for this project is:

> **"Failure-targeted verified synthetic curricula produce greater capability transfer than uniformly sampled verified synthetic curricula under identical compute budgets."**

**The central treatment-vs-control hypothesis has NOT been tested by a completed training and evaluation study.**

- No `Qwen/Qwen2.5-1.5B-Instruct` LoRA fine-tuning or VGCL-versus-control evaluation comparison has been executed.
- No positive performance advantage, negative effect, or null result has been established.
- Passing software, probe-integrity, and sandbox regression suites certifies code behavior, boundary enforcement, and declared protocol invariants; it does not constitute scientific evidence for the curriculum hypothesis.

---

## Architectural Specification (V7 + V8 + V9 Integrity Freeze)

```
+-------------------------------------------------------------------------------+
| LOCAL WORKSTATION STAGE                                                       |
|                                                                               |
|  1. Candidate Generation (Gemini-3.6-Flash, Decoupled 2-Pass)                  |
|     Seeds: targeted_initial_seed=1000 | uniform_initial_seed=5000             |
|  2. Pre-Oracle Syntax Repair & Whitespace Normalization (Max 1 retry)          |
|     Propagates retry model/fallback provenance into fallback_used             |
|  3. Reference Independence Gate (AST n-gram similarity < 0.85)                 |
|  4. Subtype Validity Gate & Cluster Compatibility (Types A-F)                  |
|  5. Two-Phase Differential Oracle via isolated_executor.py                    |
|     (Phase A Small N<=8/5, Phase B Large N>=100; separate sandbox contexts)   |
|  6. Structural Deduplication (Normalized AST + CFG graph hash, S < 0.70)       |
|  7. Ledger Staging (PENDING_KAGGLE_PROBE in SQLite ledger)                     |
|  8. Manifest Export (data/v7_probe_manifest.jsonl)                             |
|                                                                               |
|  [Local Guard]: Blocks Qwen/Qwen2.5-1.5B-Instruct weight download / loading    |
+-------------------------------------------------------------------------------+
                                      |
                                      v
+-------------------------------------------------------------------------------+
| REMOTE PROBING STAGE (kaggle_probe.py)                                        |
|                                                                               |
|  1. Preflight check: get_active_sandbox() fails closed if no compliant        |
|     container or Linux namespace sandbox exists                               |
|  2. Ingest Candidates from data/v7_probe_manifest.jsonl (--input)             |
|  3. Load Frozen Qwen/Qwen2.5-1.5B-Instruct (trust_remote_code=False)           |
|  4. Execute pass1 (1 greedy, T=0.0) & pass10 (1 greedy + 9 sampled, T=0.8)    |
|  5. Evaluate generate_test_cases, solve, solve_brute via isolated_executor.py |
|  6. Deterministic Failure Classification (FC_01 through FC_08)                |
|  7. Compute Unkeyed SHA-256[:16] Content-Integrity Digest & Policy Hashes     |
|  8. Export Probe Results to data/v7_kaggle_probe_results.jsonl (--output)     |
+-------------------------------------------------------------------------------+
                                      |
                                      v
+-------------------------------------------------------------------------------+
| LOCAL INGESTION, GATING & ANALYSIS STAGE                                      |
|                                                                               |
|  1. Ingest data/v7_kaggle_probe_results.jsonl via merge_probe_results.py        |
|  2. Verify SHA-256[:16] digest (content integrity, not origin authentication) |
|     and full ProbingResult schema / bounds (0<=pass1<=pass10<=1, diff=1-p10)  |
|  3. Reconcile condition_type from local SQLite ledger; cross-check outer      |
|     metadata; reclassify matched evidence via failure_mapper.classify_failure |
|     (atomic batch check before SQLite/JSONL writes; duplicate merges blocked) |
|  4. Evaluate Primary Eligibility (quality_gates.check_primary_eligibility):   |
|       - Primary model used without fallback (Pass 1, Pass 2, or syntax retry) |
|       - Oracle verified and structurally deduplicated                         |
|       - Subtype valid within declared common support                          |
|       - Targeted condition: VALIDATED + non-empty string exception_type       |
|  5. Final Dataset Routing:                                                    |
|       - PRIMARY_ELIGIBLE      --> data/v7_approved_curriculum.jsonl            |
|       - AUXILIARY_NON_PRIMARY --> data/v7_auxiliary_curriculum.jsonl           |
|  6. Statistical Analysis (statistical_analysis.py, unexecuted on empirical):  |
|       - Default design="independent" (Welch's t-test, exact Student-t CDF)    |
|       - Optional design="paired" (paired t-test on matched differences)       |
|       - Tier-scoped Holm-Bonferroni adjustment; descriptive-only on n<2 / 0var|
+-------------------------------------------------------------------------------+
```

### Statistical Analysis Specification (`statistical_analysis.py`)

- **Registered Endpoints**:
  - **Primary Endpoint**: Cluster-specific Pass@1 improvement (`PRIMARY` tier).
  - **Secondary Endpoints**: Overall Pass@1, Pass@10, Transfer Matrix Density, Cross-Cluster Transfer, Difficulty-Stratified Improvement (`SECONDARY` tier).
- **Default Independent Design (`design="independent"`)**:
  - Uses `welch_t_test()` (two-sided Welch's t-test with Welch-Satterthwaite degrees of freedom) and independent-samples Cohen's $d$ (`compute_cohens_d(..., paired=False)`).
  - Independent is the default because targeted and uniform cohorts are generated from disjoint seed streams (`targeted_initial_seed=1000`, `uniform_initial_seed=5000`) and trained as separate runs.
  - Exact two-sided Student-t tail probabilities are evaluated via `student_t_two_sided_p_value()` using the regularized incomplete beta function $I_{\nu / (\nu + t^2)}(\nu/2, 1/2)$ for the computed statistic and Welch-Satterthwaite degrees of freedom (the Welch-Satterthwaite degrees of freedom formula itself remains an approximation for unequal-variance two-sample problems).
  - **Small-sample caveat**: With 3 seeds per arm (the pre-registered `Seeds: [42, 1337, 2026]` schedule), the sample size is insufficient to test or verify parametric normality assumptions.
- **Optional Paired Design (`design="paired"`)**:
  - Uses `paired_t_test()` on within-seed differences ($x_i - y_i$, $df = n - 1$) and paired Cohen's $d_z$, requiring equal observation counts. Pairing is never inferred automatically from unrelated seed lists; the caller must explicitly select `design="paired"`.
- **Multiplicity & Input Validation**:
  - `run_full_statistical_audit()` requires matching non-empty string endpoint keys across `targeted_data` and `uniform_data` (missing treatment or control endpoints raise `KeyError`, never zero-filled), validates 1D finite non-boolean numeric series, and applies Holm-Bonferroni step-down adjustment within each declared endpoint tier (`PRIMARY`, `SECONDARY`, `UNSPECIFIED`).
- **Disabled Inference States & Provenance Guard**:
  - When $n < 2$ in either arm (`NOT_EVALUATED_INSUFFICIENT_SAMPLES`) or dispersion is zero (`NOT_EVALUATED_ZERO_VARIANCE`), descriptive means, standard deviations, and deltas are returned while `p_value`, `p_value_adjusted`, `statistically_significant`, `statistically_significant_adjusted`, `t_statistic`, `degrees_of_freedom`, `effect_size_cohens_d`, and `meets_minimum_detectable_effect` are set to `None`.
  - The hardcoded `__main__` demonstration uses `_build_synthetic_demo_data()` tagged `SYNTHETIC_ILLUSTRATIVE_EXAMPLE`; `print_statistical_report(..., is_empirical=True)` raises `ValueError` for synthetic or unspecified provenance.

### Component Details

1. **Local Execution Guard (`base_model_prober.py`)**:
   - Blocks downloading and initialization of `Qwen/Qwen2.5-1.5B-Instruct` locally unless `KAGGLE_KERNEL_RUN_TYPE` or `KAGGLE_DATA_PROXY_TOKEN` is set, `allow_local_probe=True` is passed, or `VGCL_ALLOW_LOCAL_QWEN_PROBE=1` is exported. Enforces `trust_remote_code=False`.

2. **Centralized Fail-Closed Sandbox (`isolated_executor.py`)**:
   - Preserved unchanged from V8. Executes `generate_test_cases`, `solve`, and `solve_brute` in separate sandbox invocations with differential comparison (`are_results_equal()`) in the trusted parent over bounded lossless tagged JSON IPC.
   - Enforces a three-process non-dumpable supervisor/trusted-runner/candidate boundary with per-run nonce authentication across `ContainerSandbox` (`python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b`) and `LinuxNamespaceSandbox` + seccomp-BPF, failing closed with `SandboxUnavailableError` / `SandboxInfrastructureError`.

3. **Primary Generator Policy (`EXPERIMENTAL_GENERATOR_POLICY`)**:
   - Identical across targeted and uniform pipelines: primary `gemini-3.6-flash`, fallbacks `[gemini-3.1-flash-lite, gemini-3.5-flash-lite, gemini-flash-latest]`, temperature `0.4`, client timeout `30.0s`, pacing `15 RPM`.
   - Fallback in Pass 1, Pass 2, or syntax retry (`fallback_used`, `fallback_used_pass1`, `fallback_used_pass2`) marks the candidate `AUXILIARY_NON_PRIMARY` and isolates it in `data/v7_auxiliary_curriculum.jsonl`.

4. **Operational Failure Clusters (`failure_mapper.py`)**:
   - `FC_01_MICRO_CORRECTNESS` through `FC_08_UNKNOWN` classify observable runtime exceptions/timeouts deterministically (`classify_failure`). Infrastructure errors (`SandboxInfrastructureError`) propagate independently.

5. **Reference Independence Gate (`quality_gates.py`)**:
   - Evaluates function-only AST n-gram token similarity between `solve` and `solve_brute` against threshold `0.85` (calibrated in `phase0_calibration/reference_fixture.py`, 11 pairs, fixture hash `707762ab31720b7c`).

6. **Two-Phase Differential Oracle (`oracle_refactor.py`)**:
   - Phase A ($N \le 5$ for recursive/combinatorial brute solvers, $N \le 8$ otherwise) and Phase B ($N \ge 100$ with AST constraint regime checks) via `isolated_executor.py`. Confirms behavioral compliance on tested inputs; does not constitute a formal proof of correctness or asymptotic complexity.

7. **Structural Deduplication (`cfg_dedup.py`)**:
   - Scope-aware AST normalization + CFG basic-block/edge hashing; rejects $S \ge 0.70$.

8. **Remote Probe Ingestion & Target Attribution (`merge_probe_results.py`, `quality_gates.py`)**:
   - `raw_probe_result` + local SQLite ledger are authoritative; outer-field contradictions, wrong model/policy metadata, invalid bounds, and duplicate merges raise errors before committing.
   - `probe_result_hash` (`SHA-256[:16]`) verifies content integrity only, not cryptographic remote producer identity. Legacy minimal probe fixtures lacking full execution telemetry cannot have unrecorded telemetry independently verified.

9. **Control Condition Symmetry (`uniform_generation.py`)**:
   - Shares identical Types A–F domain support, generator policy, quality gates, and differential oracle without failure-cluster targeting (`target_failure_cluster="UNIFORM_CONTROL"`, `target_validation_status="NOT_APPLICABLE"`).

---

## Chronological Evolution: V1 through V9 Integrity Freeze

- **Phase 0 Prototype (Pre-Freeze)**: Unstratified paradigm prompting; no base-model probing, deduplication, or verification gates.
- **V1 (`phase0-experiment-freeze-v1`, `d0a6570`)**: Initial pipeline freeze; later audit found HumanEval/MBPP-test items in calibration data.
- **V2 (`phase0-experiment-freeze-v2`, `674a66d`)**: Restricted calibration strictly to `google-research-datasets/mbpp` (`train` split), establishing $\text{Calibration} \cap \text{Training} \cap \text{Evaluation} = \emptyset$.
- **V3 (`phase0-experiment-freeze-v3`, `4e29e0a`)**: Added AST reference independence (`0.85`), subtype validation (Types A–F), complexity-aware Phase A scaling ($N \le 5$ cap), and 1-shot syntax repair.
- **V4 (`phase0-experiment-freeze-v4`, `c4b2411`)**: Locked `EXPERIMENTAL_GENERATOR_POLICY`, calibration fixture (`707762ab31720b7c`), and `generation_manifest.py`.
- **V5 (`phase0-experiment-freeze-v5`, `5ff6c3f`)**: Added exact Phase A scale propagation, multi-scale Phase B constraint validation ($N \ge 5000$ nested-loop rejection), and structured API error classification.
- **V6 (`phase0-experiment-freeze-v6`, `98c9969`)**: Replaced PRNG difficulty with `BaseModelProber` (`Qwen/Qwen2.5-1.5B-Instruct`), added `failure_mapper.py`, `target_validation_status`/`target_evidence`, and `CLUSTER_SUBTYPE_COMPATIBILITY`.
- **V7 (`phase0-experiment-freeze-v7`, `98398d6e49736d83fa3c39560d4d556a8a760419`, 2026-09-11)**: Split local generation and remote Kaggle probing (`kaggle_probe.py`, `merge_probe_results.py`), added local Qwen hardware guard, authoritative `check_primary_eligibility`, and symmetric uniform control (`77/77` tests in `test_phase0_pipeline.py`).
- **V8 (`phase0-experiment-freeze-v8`, `126ed4351ef2a7176b94004babaafb2ad7dad968`, 2026-11-19)**: Replaced in-process `exec()` and `multiprocessing` + `pickle` with fail-closed `isolated_executor.py`, enforced `trust_remote_code=False`, added `SECURITY.md`, `pytest.ini`, CI matrix, and `test_security_sandbox.py` (`179` tests across `pytest.ini`).
- **V9 Integrity Freeze (`phase0-experiment-freeze-v9`, building on PR #1 `1e83162e95f6e4cd839c60b551c079c92eb6f16c`)**: Replaced misnamed normal-tail statistical test with exact Student-t Welch/paired inference, disabled inference on `n < 2`/zero-variance, removed zero control fallback, guarded synthetic demo output, reconciled `merge_probe_results.py` against canonical `raw_probe_result` and the local SQLite ledger with atomic batch validation, tightened `quality_gates.py` evidence/fallback checks, fixed 6-tuple syntax-retry fallback tracking, clarified mixed-decoding `pass10` and fingerprint metadata, added `requirements.txt` / `requirements-probing.txt`, and excluded `legacy/` in `pytest.ini`.

---

## Tag and Commit Integrity Record

- **Research Methodology Freeze (V7)**: Tag `phase0-experiment-freeze-v7` → `98398d6e49736d83fa3c39560d4d556a8a760419`
- **V7 Documentation Update**: Commit `acbea4949747a0966c2cc059418f960f5c506545`
- **Security Hardening Freeze (V8)**: Tag `phase0-experiment-freeze-v8` → `d4e63ee3c9b8ed10fd53149ab3c2c1d2acae141c` (pointing to `126ed4351ef2a7176b94004babaafb2ad7dad968`)
- **V9 Integrity Freeze (`phase0-experiment-freeze-v9`)**: Built on PR #1 implementation commit `1e83162e95f6e4cd839c60b551c079c92eb6f16c` (merge commit `8fb0ab529f0c3e0e34aed87eea249e466d1f0e02`) and tagged `phase0-experiment-freeze-v9`. Fine-tuning was never executed.

---

## Unanswered Research Questions

1. Does failure-targeted synthetic curriculum learning produce statistically significant improvements in capability transfer compared to uniform curriculum learning under matched compute budgets?
2. What is the empirical transfer matrix $M_{k,j}$ across failure clusters when fine-tuning `Qwen/Qwen2.5-1.5B-Instruct`?
3. How do findings from 1.5B base models transfer to larger dense or mixture-of-experts architectures?
4. How well do runtime-exception failure clusters (`FC_01`–`FC_08`) align with underlying latent failure distributions?

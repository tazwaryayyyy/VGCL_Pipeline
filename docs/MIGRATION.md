# VGCL Phase 0: Historical Architecture & Migration Record

## Executive Notice

This document records the architectural and behavioral migrations across **VGCL Phase 0** through the V7 experimental freeze (`phase0-experiment-freeze-v7`, `98398d6e49736d83fa3c39560d4d556a8a760419`, 11 September 2026), the V8 security-hardening freeze (`phase0-experiment-freeze-v8`, `126ed4351ef2a7176b94004babaafb2ad7dad968`, 19 November 2026), and the **V9 Integrity Freeze (`phase0-experiment-freeze-v9`)** (building on PR #1 `1e83162e95f6e4cd839c60b551c079c92eb6f16c`, merge commit `8fb0ab529f0c3e0e34aed87eea249e466d1f0e02`).

Current Status: Frozen (V9 Integrity Freeze — tag `phase0-experiment-freeze-v9`). Fine-tuning was never executed. These migration notes describe software, data-contract, and methodological integrity transitions rather than empirical model training outcomes.

---

## 1. Summary of Major Systemic Migrations (V1–V9)

1. **V1–V2 (Calibration Leakage Removal)**: Excluded HumanEval and MBPP-test from calibration; restricted calibration to `google-research-datasets/mbpp` (`train` split).
2. **V3–V5 (Verification & Scale Hardening)**: Added AST reference independence (`0.85`), Types A–F subtype checks, 1-shot syntax repair, `EXPERIMENTAL_GENERATOR_POLICY`, Phase A complexity-aware scale caps ($N \le 5$ / $N \le 8$), and Phase B multi-scale AST regime validation ($N \ge 5000$).
3. **V6 (Real Probing & Target Attribution)**: Replaced PRNG difficulty simulation with `BaseModelProber` (`Qwen/Qwen2.5-1.5B-Instruct`), added deterministic failure classification (`failure_mapper.py`), and added `CLUSTER_SUBTYPE_COMPATIBILITY`.
4. **V7 (Two-Stage Probing & Primary Gating)**: Split local generation (`--mode local` -> `data/v7_probe_manifest.jsonl`) from remote GPU probing (`kaggle_probe.py`) and local ingestion (`merge_probe_results.py`), added the local Qwen hardware guard, quarantined fallback outputs to `data/v7_auxiliary_curriculum.jsonl`, and enforced control symmetry (`uniform_generation.py`).
5. **V8 (Fail-Closed Execution Isolation)**: Replaced in-process `exec()` and `multiprocessing` + `pickle` with `isolated_executor.py` (`ContainerSandbox` pinned by `@sha256` digest and `LinuxNamespaceSandbox` + seccomp-BPF), separate sandbox invocations per untrusted function, lossless tagged JSON IPC, and `trust_remote_code=False`.
6. **V9 Integrity Freeze (`phase0-experiment-freeze-v9`)**: Fixed statistical test math/API/validation, closed outer-metadata spoofing paths in `merge_probe_results.py`, tightened `quality_gates.py`, fixed 6-tuple syntax-retry fallback propagation, clarified mixed-decoding `pass10` and fingerprint metadata, added `requirements.txt` / `requirements-probing.txt`, and excluded `legacy/` in `pytest.ini`.

### Detailed V1-V8 migration rationale

- **Failure targeting replaced thematic prompting.** Early candidates were classified mainly by broad algorithmic themes. V6 introduced `BaseModelProber`, `failure_mapper.py`, and measured target evidence so that a requested cluster was no longer treated as validated target attribution.
- **PRNG difficulty was replaced by empirical execution.** Earlier pseudo-random difficulty values were not measurements of the frozen base model. V6 defined empirical difficulty as `1.0 - pass10` using greedy `pass1` plus mixed-decoding 10-completion union `pass10`.
- **Local model loading became a two-stage workflow.** Limited local hardware could not reliably support Qwen weight loading. V7 kept generation and verification local, exported candidates for compliant GPU probing, and required local ingestion of the resulting probe records.
- **Fallback output became auxiliary state.** Silent fallback to alternative Gemini models introduced generator variance. V7 added two-pass generator/fallback fields and required `quality_gates.check_primary_eligibility()` to exclude fallback-produced candidates from primary eligibility.
- **Subtype scheduling became cluster-compatible.** Unconstrained retries could drift to easily generated subtypes unrelated to the requested failure. V6 and later releases enforce `CLUSTER_SUBTYPE_COMPATIBILITY` and route incompatible candidates to auxiliary or rejected status.
- **V8 consolidated untrusted execution behind fail-closed sandboxes.** In-process `exec()`, `multiprocessing`/`pickle`, shared namespaces, and `trust_remote_code=True` were replaced by `isolated_executor.py`, separate candidate/reference/test-generator contexts, bounded tagged JSON IPC, and `trust_remote_code=False`.

---

## 2. V9 Integrity Freeze Behavioral & API Changes (`phase0-experiment-freeze-v9`)

No automatic migration utility is provided; callers and historical fixtures that violate the stricter V9 contracts must be updated explicitly.

### A. Statistical Analysis (`statistical_analysis.py`)

- **Removed Misnamed Test**: `permutation_test_p_value()`—which previously computed a Welch t-statistic and Welch-Satterthwaite `df` but evaluated a normal-tail `math.erfc()` approximation—has been removed. Callers importing `permutation_test_p_value` must migrate to:
  - `welch_t_test(x, y)` (default independent two-sample two-sided Welch's t-test)
  - `paired_t_test(x, y)` (explicitly matched paired two-sided Student's t-test on $x - y$)
  - `student_t_two_sided_p_value(t_stat, df)` (exact two-sided Student-t tail probability via `_regularized_incomplete_beta()`)
- **Design Selection**: `VGCLStatisticalAnalyzer(alpha=0.05, minimum_detectable_effect=0.25, design="independent")` defaults to `"independent"` (matching `targeted_initial_seed=1000` vs `uniform_initial_seed=5000`); `"paired"` must be opted into explicitly and raises `ValueError` on unequal sample lengths.
- **Missing Endpoints & Input Validation**: `run_full_statistical_audit(targeted_data, uniform_data, endpoint_tiers=None)` no longer substitutes `[0.0] * len(tgt_runs)` for missing control keys. Mismatched endpoint key sets raise `KeyError`; empty/non-dict mappings, empty series, non-1D arrays, booleans, strings, and `NaN`/`Inf` values raise `ValueError` or `TypeError`.
- **Descriptive-Only Inference States**: When $n < 2$ (`NOT_EVALUATED_INSUFFICIENT_SAMPLES`) or variance is zero (`NOT_EVALUATED_ZERO_VARIANCE`, checked via `_exact_sample_variance()` to avoid float64 cancellation noise), `EndpointResult` populates descriptive means/stds/delta while setting `p_value`, `p_value_adjusted`, `statistically_significant`, `statistically_significant_adjusted`, `t_statistic`, `degrees_of_freedom`, `effect_size_cohens_d`, and `meets_minimum_detectable_effect` to `None`.
- **Multiplicity & Reporting Guard**: `run_full_statistical_audit()` applies Holm-Bonferroni step-down adjustment within each declared tier (`PRIMARY`, `SECONDARY`, `UNSPECIFIED`). `print_publication_report()` is replaced by `print_statistical_report(audit_results, is_empirical=False, data_provenance="UNSPECIFIED")`, which raises `ValueError` if `is_empirical=True` is passed with synthetic, demo, illustrative, or unspecified provenance. `__main__` uses `_build_synthetic_demo_data()` tagged `SYNTHETIC_ILLUSTRATIVE_EXAMPLE`.

### B. Remote Probe Ingestion (`merge_probe_results.py`)

- **Canonical `raw_probe_result` Schema**: Missing or non-dict `raw_probe_result` payloads are rejected (no longer defaulted to `{}`). When `problem_id` exists in the ledger, `raw_probe_result` must contain all 14 `ProbingResult` fields (`problem_id`, `base_model_id`, `probing_policy_version`, `probing_policy_hash`, `probe_timestamp`, `probe_seeds`, `pass1`, `pass10`, `empirical_difficulty`, `failure_cluster_id`, `failure_category`, `failure_evidence`, `tokenizer_vocab_size`, `tokenizer_name_or_path`), with `0.0 <= pass1 <= pass10 <= 1.0` and `abs(empirical_difficulty - (1.0 - pass10)) <= 1e-6`.
- **Digests**: Preserves `SHA-256[:16]` `probe_result_hash` verification over sorted canonical JSON (`allow_nan=False`) and additionally verifies `probe_result_sha256` if present. This verifies content integrity, not remote origin authentication.
- **Ledger-Derived Condition & Cross-Checks**: `condition_type` (`TARGETED` vs `UNIFORM`) is derived from the local SQLite row's `target_failure_cluster` rather than trusted from the outer JSON record. `base_pass1`, `base_pass10`, `empirical_difficulty`, `target_validation_status`, and `target_evidence` are derived from `raw_probe_result` and the local ledger; any contradiction in outer fields raises `ValueError`.
- **Evidence Reclassification**: For matched (`VALIDATED`) targeted probes, `failure_evidence` must include a non-empty string `exception_type` and string `error_msg`, and `failure_mapper.classify_failure()` must agree with `failure_cluster_id` (legacy minimal fixtures omitting runtime telemetry still reject contradicting exception types, though unrecorded telemetry cannot be independently verified).
- **Duplicate Rejection & Batch Atomicity**: Rejects duplicate `problem_id` entries within the probes file and rejects re-merging into ledger rows that already carry a non-empty `probe_result_hash`. All records are validated in memory before any SQLite `UPDATE` or JSONL append occurs.
- **Breaking Compatibility Note**: Legacy probe JSONL records lacking `raw_probe_result` or any of the 14 required `ProbingResult` keys, containing inconsistent pass/difficulty values, or re-targeting already-probed ledger rows will fail `merge_probe_results()`.

### C. Quality Gates & Syntax-Retry Provenance (`quality_gates.py`, `syntax_repair.py`, `targeted_generation.py`, `uniform_generation.py`)

- `quality_gates.check_primary_eligibility()` now requires `target_evidence["exception_type"]` to be a non-empty `str` (and `error_msg`, if present, to be a `str`) for `TARGETED` primary eligibility, and consistently checks `fallback_used or fb_p1 or fb_p2` when assigning `AUXILIARY_NON_PRIMARY`.
- `syntax_repair.regenerate_syntax_component()` accepts both 4-tuple mocked `llm_caller` returns and 6-tuple `_call_llm_paced()` returns `(text, model, latency, api_calls, fallback_used, fallback_reason)`, recording `model_name`, `fallback_used`, and `fallback_reason` in `retry_provenance`.
- `run_targeted_generation_pipeline()` and `run_uniform_generation_pipeline()` propagate syntax-retry fallback metadata into `gen_fallback_used`, `gen_fallback_reason`, and `effective_model`, preventing candidates rescued by a fallback model during syntax retry from entering `PRIMARY_ELIGIBLE`.

---

## 3. Historical Data Schema Reference (Pre-V7 Flat Files to SQLite Ledger)

Historical pre-Phase-0 flat files (`data/archive/run_08_pre_phase0_approved_curriculum/approved_curriculum.jsonl`) lacked empirical base-model probing (`target_validation_status="UNVERIFIED"`, `probe_result_hash=""`, `primary_eligibility_status="AUXILIARY_NON_PRIMARY"`) and remain excluded from `ExperimentLedger.get_primary_entries()`. Note that under V9 `merge_probe_results.py`, such historical records cannot be retroactively promoted to `PRIMARY_ELIGIBLE` without a valid canonical `raw_probe_result` matching an unmerged local ledger entry.

The legacy flat-file representation was later mapped into the 37-column ledger format. That 37-column layout is a historical V7-compatible description, not the earlier flat-file schema; the implementation creates a smaller base table and adds V7/V6 provenance columns with idempotent `ALTER TABLE` calls. The historical migration fields included:

```text
problem_id, seed, timestamp, generator_model, generator_version, prompt_hash,
target_failure_cluster, monotonic_queue_subtype,
target_validation_status, target_evidence, probe_result_hash,
generator_policy, generator_model_pass1, generator_model_pass2,
fallback_used, fallback_used_pass1, fallback_used_pass2,
fallback_reason, fallback_reason_pass1, fallback_reason_pass2,
primary_eligibility_status, primary_eligibility_reason,
base_pass1, base_pass10, empirical_difficulty,
oracle_confidence, phase_a_pass_count, phase_b_pass,
verification_status, ast_hash, cfg_hash, similarity_score,
acceptance_reason, reviewer_override, quarantine_reference,
code_content, spec
```

Historical records could not supply real probing fields, so their probe and target-attribution fields remained unverified or empty. The ledger implementation supports V7 column backfill, but this document does not claim automatic promotion of legacy records; promotion requires a matching canonical `raw_probe_result` and an unmerged ledger entry.

---

## 4. Current Execution Commands

```bash
# 1. Local Candidate Generation & Oracle Verification (Targeted)
python targeted_generation.py --target-failure-cluster FC_01_MICRO_CORRECTNESS --num-samples 50 --mode local

# 2. Local Candidate Generation & Oracle Verification (Uniform Control)
python uniform_generation.py --num-samples 50 --mode local

# 3. Remote Base-Model Probing (Executed on compliant GPU host with Docker/Podman or Linux namespaces)
python kaggle_probe.py --input data/v7_probe_manifest.jsonl --output data/v7_kaggle_probe_results.jsonl

# 4. Local Ingestion & Primary Eligibility Merge
python merge_probe_results.py --probes data/v7_kaggle_probe_results.jsonl

# 5. Full Integration & Security Test Verification (`test_phase0_pipeline.py` + `test_security_sandbox.py`; requires compliant sandbox)
VGCL_REQUIRE_SANDBOX=1 pytest -v
```

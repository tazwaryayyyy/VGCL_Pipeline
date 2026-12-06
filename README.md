# VGCL Pipeline

Verification-Guided Curriculum Learning (VGCL) is an experimental framework designed to test whether synthetic training curricula targeted at empirically measured execution failure modes of a frozen base language model outperform uniformly sampled synthetic curricula under identical compute budgets. Candidates are generated via LLM passes, evaluated through an execution-grounded two-phase differential verification oracle, checked for structural novelty, and probed against a frozen base model to attribute observable execution failure evidence before curriculum ingestion.

## Research Question

The central hypothesis investigated by this project is:

> **"Failure-targeted verified synthetic curricula produce greater capability transfer than uniformly sampled verified synthetic curricula under identical compute budgets."**

This hypothesis specifies a controlled treatment-versus-control intervention. It is not an inquiry into general intelligence, universal curriculum superiority, or unconstrained synthetic data scaling.

## Current Status (V9 Integrity Candidate)

- **Frozen Methodology & Security Baselines**: V7 methodology freeze (`phase0-experiment-freeze-v7`, `98398d6e49736d83fa3c39560d4d556a8a760419`, 11 September 2026) and V8 security-hardening freeze (`phase0-experiment-freeze-v8`, `main` `126ed4351ef2a7176b94004babaafb2ad7dad968`, 19 November 2026).
- **V9 Integrity Maintenance Candidate**: PR #1 merged implementation commit `1e83162e95f6e4cd839c60b551c079c92eb6f16c` through merge commit `8fb0ab529f0c3e0e34aed87eea249e466d1f0e02`. No V9 tag has been created. This pass hardens `statistical_analysis.py`, `merge_probe_results.py`, `quality_gates.py`, and syntax-retry fallback provenance tracking (`syntax_repair.py`, `targeted_generation.py`, `uniform_generation.py`), while preserving V7/V8 prompts, model identity, failure-cluster definitions, and `isolated_executor.py`.
- **Empirical Status**: **No `Qwen/Qwen2.5-1.5B-Instruct` LoRA fine-tuning or VGCL-versus-control evaluation comparison has been completed.** The central research hypothesis remains empirically untested. Neither a positive result, a negative result, nor a null result has been established.

Software integrity, execution isolation, and empirical training results are separate concerns: passing unit, integration, and sandbox regression tests verifies code behavior and protocol invariants, not scientific confirmation of the VGCL hypothesis.

## Architecture Overview (V7 Methodology + V8 Execution Isolation + V9 Integrity Fixes)

The Phase 0 pipeline separates generation, execution probing, curriculum ingestion, and statistical evaluation into distinct stages, with all untrusted code execution routed through `isolated_executor.py`:

1. **Local Candidate Generation & Verification (`targeted_generation.py`, `uniform_generation.py`)**:
   - Generates problem specifications, optimal solutions, isolated brute-force references, and test generators using `gemini-3.6-flash` under `EXPERIMENTAL_GENERATOR_POLICY` (`targeted_initial_seed=1000`, `uniform_initial_seed=5000`).
   - Pre-oracle syntax validation (`syntax_repair.py`) normalizes markdown fences/whitespace and allows at most one component-level regeneration retry, propagating any retry model fallback into `fallback_used` provenance.
   - Reference independence (`quality_gates.check_reference_independence`, AST n-gram similarity `< 0.85`), subtype checks (`validate_subtype` across Types Aâ€“F), two-phase differential oracle execution (`oracle_refactor.py` via `isolated_executor.py`), and structural deduplication (`cfg_dedup.py`, similarity `< 0.70`) gate candidates before export to `data/v7_probe_manifest.jsonl`.
   - Local loading of `Qwen/Qwen2.5-1.5B-Instruct` is blocked by default (`base_model_prober.py`), and `trust_remote_code=False` is set across model/tokenizer loaders.

2. **Remote Base-Model Probing (`kaggle_probe.py`, `base_model_prober.py`)**:
   - Checks `get_active_sandbox()` before loading `Qwen/Qwen2.5-1.5B-Instruct` and fails closed with `SandboxUnavailableError` when no compliant container or Linux namespace + seccomp-BPF sandbox exists.
   - Evaluates greedy Pass@1 ($T=0.0$) and sampled Pass@10 ($k=10, T=0.8$, top-$p=0.95$) in separate sandbox invocations over bounded lossless tagged JSON IPC (no `pickle`), computing `empirical_difficulty = 1.0 - pass10` and classifying execution failures (`FC_01`â€“`FC_08` in `failure_mapper.py`).

3. **Local Ingestion & Primary Eligibility Gating (`merge_probe_results.py`, `quality_gates.py`)**:
   - Treats the digest-checked `raw_probe_result` payload and the trusted local SQLite ledger (`data/v7_experiment_ledger.db`) as the canonical sources.
   - Verifies the historical `SHA-256[:16]` digest (`probe_result_hash`) and optional full `probe_result_sha256`, validates the full `ProbingResult` schema and metric bounds (`0.0 <= pass1 <= pass10 <= 1.0`, `empirical_difficulty == 1.0 - pass10`), derives `condition_type` from the local ledger, derives validation status and evidence from `raw_probe_result`, rejects contradictions in duplicated outer metadata, reclassifies failure evidence via `failure_mapper.classify_failure` where telemetry is present, rejects duplicate probe merges, and validates the entire batch before committing SQLite or JSONL updates.
   - Because `probe_result_hash` is an unkeyed SHA-256 digest (not an HMAC or asymmetric signature), it checks content integrity and internal consistency rather than cryptographically authenticating the remote Kaggle producer.
   - `quality_gates.check_primary_eligibility` routes validated non-fallback records to `data/v7_approved_curriculum.jsonl` (`PRIMARY_ELIGIBLE`) and routes unverified targets or fallback outputs (including syntax-retry fallbacks) to `data/v7_auxiliary_curriculum.jsonl` (`AUXILIARY_NON_PRIMARY`).

4. **Statistical Analysis (`statistical_analysis.py`)**:
   - Defaults to `design="independent"`, running two-sided Welch's t-tests (`welch_t_test()`) with Welch-Satterthwaite degrees of freedom, exact two-sided Student-t tail probabilities (`student_t_two_sided_p_value()` via regularized incomplete beta), and independent-samples Cohen's $d$.
   - Supports an explicit `design="paired"` (`paired_t_test()` and paired Cohen's $d_z$) only when the caller specifies matched pairs.
   - Applies tier-scoped Holm-Bonferroni adjustment (`PRIMARY`, `SECONDARY`, `UNSPECIFIED`) in `run_full_statistical_audit()`, rejects missing endpoint parity or invalid/non-finite inputs without zero-filling, returns descriptive-only `NOT_EVALUATED_INSUFFICIENT_SAMPLES` / `NOT_EVALUATED_ZERO_VARIANCE` states with `None` inferential fields when $n < 2$ or variance is zero, and tags `__main__` demo inputs as `SYNTHETIC_ILLUSTRATIVE_EXAMPLE`.

## Methodological findings and limitations

- **Target requests are not target attribution.** An instruction to generate a problem for a failure cluster does not establish that the problem elicits that failure; V6 onward added measured execution evidence and target-validation status.
- **Synthetic difficulty heuristics were not base-model measurements.** PRNG difficulty was superseded by greedy Pass@1 and sampled Pass@10 results from `Qwen/Qwen2.5-1.5B-Instruct`, with empirical difficulty defined as $1.0 - \text{Pass@10}$.
- **Fallback models can contaminate a controlled generator policy.** Generator fallback events are tracked separately and fallback-produced candidates are routed to auxiliary, not primary, datasets.
- **Subtype scheduling requires cluster compatibility.** Adaptive selection is constrained by the cluster-subtype compatibility rules that prevent semantic drift during retries.
- **Calibration and evaluation data must remain disjoint.** The calibration dataset is limited to `google-research-datasets/mbpp` (`train`, `sanitized`); HumanEval and MBPP test data are not calibration data.
- **In-process `exec()` and shared worker state were inadequate for untrusted code.** V8 moved execution into `isolated_executor.py` with fail-closed sandbox boundaries, separate contexts, and lossless IPC.
- **Verified implementation behavior is not scientific validation.** Passing tests demonstrates code and protocol behavior, while the central treatment-versus-control hypothesis remains untested. No completed LoRA fine-tuning and Qwen/Qwen2.5-1.5B-Instruct VGCL-versus-control evaluation has established a positive, negative, or null result.

The operational clusters classify observable runtime failures; they are not proven mechanistic descriptions of model reasoning. Differential oracle results establish behavioral agreement on tested inputs, not formal correctness or asymptotic complexity. Conclusions are limited to the 1.5B probe target until broader fine-tuning experiments are completed.

## Verification & CI Summary

- **Historical Baselines**: V7 (`phase0-experiment-freeze-v7`) recorded 77 passing tests in `test_phase0_pipeline.py`; V8 (`phase0-experiment-freeze-v8`) recorded 179 tests across `pytest.ini` (77 in `test_phase0_pipeline.py`, 94 in `test_security_sandbox.py`, plus legacy suites).
- **Current V9 Candidate (`1e83162e95f6e4cd839c60b551c079c92eb6f16c`, 208 collected tests across `pytest.ini`)**:
  - **GitHub Actions CI (run [`47627534131`](https://github.com/tazwaryayyyy/VGCL_Pipeline/actions/runs/47627534131))**: All 4 jobs completed with `conclusion: success`: Ubuntu 22.04 Python 3.10, 3.11, and 3.12 (each running `compileall`, `VGCL_SANDBOX_BACKEND=linux_ns VGCL_REQUIRE_SANDBOX=1 pytest test_security_sandbox.py -v`, `VGCL_SANDBOX_BACKEND=container VGCL_REQUIRE_SANDBOX=1 pytest test_security_sandbox.py -v`, and `VGCL_SANDBOX_BACKEND=container VGCL_REQUIRE_SANDBOX=1 pytest -v`), plus the Windows `test_19_fail_closed_deterministic_backend_policy` job.
  - **Local Windows Host (Docker Desktop daemon stopped)**: `pytest -v` collected 208 tests: 158 passed, 10 failed (`SandboxUnavailableError: docker daemon unreachable` on 9 live-sandbox tests in `test_phase0_pipeline.py` and `legacy/test_production_engine.py::test_full_sandbox_verification`), 40 skipped in `test_security_sandbox.py` (31 container integration + 9 Linux seccomp tests). All 29 new statistical, probe-integrity, and syntax-retry regression tests in `test_phase0_pipeline.py` passed.
  - **Static & Policy Checks**: `compileall` exited 0; `git diff --check` exited 0; `phase0_calibration/reference_fixture.py` passed 11/11 assertions (hash `707762ab31720b7c`); local Qwen guard raised `RuntimeError: [VGCL LOCAL GUARD]`.

## Repository Documentation Guide

- [docs/EXPERIMENT_FREEZE.md](docs/EXPERIMENT_FREEZE.md): Authoritative freeze configuration, statistical and probe-integrity specifications, historical V1â€“V8 record, and V9 freeze-candidate status.
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): Setup, exact CLI commands, data contracts, sandbox requirements, and recorded test/CI outcomes.
- [docs/MIGRATION.md](docs/MIGRATION.md): Behavioral changes across V1â€“V8 and the V9 maintenance pass, including breaking validation contracts for callers and probe fixtures.
- [SECURITY.md](SECURITY.md): Isolated candidate execution threat model, sandbox backends, unkeyed SHA-256 probe-integrity boundaries, and platform limitations.

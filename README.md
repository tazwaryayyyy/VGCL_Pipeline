# VGCL Pipeline

Verification-Guided Curriculum Learning (VGCL) is an experimental framework designed to test whether synthetic training curricula targeted at empirically measured execution failure modes of a frozen base language model outperform uniformly sampled synthetic curricula under identical compute budgets. Candidates are generated via LLM passes, evaluated through an execution-grounded two-phase differential verification oracle, checked for structural novelty, and probed against a frozen base model to attribute observable execution failure evidence before curriculum ingestion.

## Research Question

The central hypothesis investigated by this project is:

> **"Failure-targeted verified synthetic curricula produce greater capability transfer than uniformly sampled verified synthetic curricula under identical compute budgets."**

This hypothesis specifies a controlled treatment-versus-control intervention. It is not an inquiry into general intelligence, universal curriculum superiority, or unconstrained synthetic data scaling.

## Current Status: Frozen (V9 Integrity Freeze — tag `phase0-experiment-freeze-v9`). Fine-tuning was never executed.

- **Frozen Methodology & Security Baselines**: V7 methodology freeze (`phase0-experiment-freeze-v7`, `98398d6e49736d83fa3c39560d4d556a8a760419`, 11 September 2026) and V8 security-hardening freeze (`phase0-experiment-freeze-v8`, `main` `126ed4351ef2a7176b94004babaafb2ad7dad968`, 19 November 2026).
- **V9 Integrity Freeze (`phase0-experiment-freeze-v9`)**: PR #1 implementation commit `1e83162e95f6e4cd839c60b551c079c92eb6f16c` (merge commit `8fb0ab529f0c3e0e34aed87eea249e466d1f0e02`) finalized for tag `phase0-experiment-freeze-v9`. This pass hardens `statistical_analysis.py`, `merge_probe_results.py`, `quality_gates.py`, and syntax-retry fallback provenance tracking (`syntax_repair.py`, `targeted_generation.py`, `uniform_generation.py`), while preserving V7/V8 prompts, model identity, failure-cluster definitions, and `isolated_executor.py`.
- **Empirical Status**: **No `Qwen/Qwen2.5-1.5B-Instruct` LoRA fine-tuning or VGCL-versus-control evaluation comparison has been completed.** The central research hypothesis remains empirically untested. Neither a positive result, a negative result, nor a null result has been established.

Software integrity, execution isolation, and empirical training results are separate concerns: passing unit, integration, and sandbox regression tests verifies code behavior and protocol invariants, not scientific confirmation of the VGCL hypothesis.

## Architecture Overview (V7 Methodology + V8 Execution Isolation + V9 Integrity Freeze)

The Phase 0 pipeline separates generation, execution probing, curriculum ingestion, and statistical evaluation into distinct stages, with all untrusted code execution routed through `isolated_executor.py`:

1. **Local Candidate Generation & Verification (`targeted_generation.py`, `uniform_generation.py`)**:
   - Generates problem specifications, optimal solutions, isolated brute-force references, and test generators using `gemini-3.6-flash` under `EXPERIMENTAL_GENERATOR_POLICY` (`targeted_initial_seed=1000`, `uniform_initial_seed=5000`).
   - Pre-oracle syntax validation (`syntax_repair.py`) normalizes markdown fences/whitespace and allows at most one component-level regeneration retry, propagating any retry model fallback into `fallback_used` provenance.
   - Reference independence (`quality_gates.check_reference_independence`, AST n-gram similarity `< 0.85`), subtype checks (`validate_subtype` across Types A–F), two-phase differential oracle execution (`oracle_refactor.py` via `isolated_executor.py`), and structural deduplication (`cfg_dedup.py`, similarity `< 0.70`) gate candidates before export to `data/v7_probe_manifest.jsonl`.
   - Local loading of `Qwen/Qwen2.5-1.5B-Instruct` is blocked by default (`base_model_prober.py`), and `trust_remote_code=False` is set across model/tokenizer loaders.

2. **Remote Base-Model Probing (`kaggle_probe.py`, `base_model_prober.py`)**:
   - Checks `get_active_sandbox()` before loading `Qwen/Qwen2.5-1.5B-Instruct` and fails closed with `SandboxUnavailableError` when no compliant container or Linux namespace + seccomp-BPF sandbox exists.
   - Evaluates `pass1` via 1 greedy completion ($T=0.0$) and `pass10` as a **mixed-decoding 10-completion union** (`1` greedy completion at $T=0.0$ + `9` sampled completions at $T=0.8$, top-$p=0.95$) so `pass1 <= pass10` holds by construction (`empirical_difficulty = 1.0 - pass10`). Untrusted `generate_test_cases`, `solve`, and `solve_brute` execute inside `isolated_executor.py` over bounded lossless tagged JSON IPC (no `pickle`), classifying execution failures (`FC_01`–`FC_08` in `failure_mapper.py`).
   - Records `base_model_id`, `probing_policy_hash`, `tokenizer_name_or_path`, `tokenizer_vocab_size`, decoding config, and `probe_seeds` in `ProbingResult` (no `tokenizer_hash` or `model_weight_hash` is computed; no probe JSON artifacts are committed in the repository).

3. **Local Ingestion & Primary Eligibility Gating (`merge_probe_results.py`, `quality_gates.py`)**:
   - Treats the digest-checked `raw_probe_result` payload and the trusted local SQLite ledger (`data/v7_experiment_ledger.db`) as the canonical sources.
   - Verifies the historical `SHA-256[:16]` digest (`probe_result_hash`) and optional full `probe_result_sha256`, validates the full `ProbingResult` schema and metric bounds (`0.0 <= pass1 <= pass10 <= 1.0`, `empirical_difficulty == 1.0 - pass10`), derives `condition_type` from the local ledger, derives validation status and evidence from `raw_probe_result`, rejects contradictions in duplicated outer metadata, reclassifies failure evidence via `failure_mapper.classify_failure` where telemetry is present, rejects duplicate probe merges, and validates the entire batch before committing SQLite or JSONL updates.
   - Because `probe_result_hash` is an unkeyed SHA-256 digest (not an HMAC or asymmetric signature), it checks content integrity and internal consistency rather than cryptographically authenticating the remote Kaggle producer.
   - `quality_gates.check_primary_eligibility` routes validated non-fallback records to `data/v7_approved_curriculum.jsonl` (`PRIMARY_ELIGIBLE`) and routes unverified targets or fallback outputs (including syntax-retry fallbacks) to `data/v7_auxiliary_curriculum.jsonl` (`AUXILIARY_NON_PRIMARY`).

4. **Statistical Analysis (`statistical_analysis.py`)**:
   - Defaults to `design="independent"`, running two-sided Welch's t-tests (`welch_t_test()`) with Welch-Satterthwaite degrees of freedom, exact two-sided Student-t tail probabilities (`student_t_two_sided_p_value()` via regularized incomplete beta), and independent-samples Cohen's $d$.
   - Supports an explicit `design="paired"` (`paired_t_test()` and paired Cohen's $d_z$) only when the caller specifies matched pairs.
   - Applies tier-scoped Holm-Bonferroni adjustment (`PRIMARY`, `SECONDARY`, `UNSPECIFIED`) in `run_full_statistical_audit()`, rejects missing endpoint parity or invalid/non-finite inputs without zero-filling, returns descriptive-only `NOT_EVALUATED_INSUFFICIENT_SAMPLES` / `NOT_EVALUATED_ZERO_VARIANCE` states with `None` inferential fields when $n < 2$ or variance is zero, and tags `__main__` demo inputs as `SYNTHETIC_ILLUSTRATIVE_EXAMPLE`.

## Task Subtypes (`Types A–F`) & Failure Cluster Mapping (`FC_01`–`FC_08`)

VGCL Phase 0 uses **6 monotonic-queue/deque subtypes (`Types A–F`)** and **8 deterministic failure classes (`FC_01`–`FC_08`)**; there is no `Type G` and no static prompt bank (prompts are generated dynamically via `targeted_generation.py` and `uniform_generation.py` from `SUBTYPES` and `CLUSTER_BEHAVIOR_PROMPTS`).

- **Subtypes (`targeted_generation.py:67-74`, `quality_gates.py:509-516`)**:
  - `Type A`: sliding-window extrema
  - `Type B`: bounded-transition DP
  - `Type C`: prefix-sum deque optimization
  - `Type D`: convex optimization deque
  - `Type E`: shortest-path deque variants
  - `Type F`: hybrid stack/deque structures

| Cluster ID | `FailureCategory` (`failure_mapper.py`) | Behavioral Profile (`targeted_generation.py`) | Compatible Subtypes (`CLUSTER_SUBTYPE_COMPATIBILITY`) |
| :--- | :--- | :--- | :--- |
| `FC_01_MICRO_CORRECTNESS` | `CORRECTNESS_FAILURE_MICRO` | Off-by-one errors, edge-case index handling, or boundary mismatches on small-scale domains | `Type A`, `Type B`, `Type D`, `Type F` |
| `FC_02_SCALE_DIVERGENCE` | `SCALE_DIVERGENCE` | Passes small-scale tests; quadratic or complexity blowup on large-scale instances | `Type B`, `Type C`, `Type D` |
| `FC_03_TERMINATION` | `TERMINATION_FAILURE` | Infinite loops, unbounded recursion depth, or non-terminating iteration cycles | `Type C`, `Type E`, `Type F` |
| `FC_04_BOUNDS_VIOLATION` | `BOUNDS_VIOLATION` | `IndexError`, `KeyError`, or out-of-bounds container pointer traversal | `Type A`, `Type D`, `Type E` |
| `FC_05_RESOURCE_FAILURE` | `RESOURCE_FAILURE` | Memory limit exceedance or excessive auxiliary space allocation | `Type C`, `Type D`, `Type E` |
| `FC_06_FORMAT_CONTRACT` | `FORMAT_CONTRACT_FAILURE` | Return type mismatch, malformed output shape, or function signature violation | `Type A`, `Type F` |
| `FC_07_STATE_INCONSISTENCY` | `STATE_INCONSISTENCY` | Unintended in-place input mutation or state corruption across successive calls | `Type B`, `Type E`, `Type F` |
| `FC_08_UNKNOWN` | `UNKNOWN_DETERMINISTIC_FAILURE` | General unclassified deterministic execution divergence | `Type A`, `Type B`, `Type C`, `Type D`, `Type E`, `Type F` |

## Methodological findings and limitations

- **Target requests are not target attribution.** An instruction to generate a problem for a failure cluster does not establish that the problem elicits that failure; V6 onward added measured execution evidence and target-validation status.
- **Synthetic difficulty heuristics were not base-model measurements.** PRNG difficulty was superseded by greedy Pass@1 and mixed-decoding 10-completion union (`pass10`) results from `Qwen/Qwen2.5-1.5B-Instruct`, with empirical difficulty defined as $1.0 - \text{pass10}$.
- **Fallback models can contaminate a controlled generator policy.** Generator fallback events are tracked separately and fallback-produced candidates are routed to auxiliary, not primary, datasets.
- **Subtype scheduling requires cluster compatibility.** Adaptive selection is constrained by the cluster-subtype compatibility rules that prevent semantic drift during retries.
- **Calibration and evaluation data must remain disjoint.** The calibration dataset is limited to `google-research-datasets/mbpp` (`train`, `sanitized`); HumanEval and MBPP test data are not calibration data.
- **In-process `exec()` and shared worker state were inadequate for untrusted code.** V8 moved execution into `isolated_executor.py` with fail-closed sandbox boundaries, separate contexts, and lossless IPC.
- **Verified implementation behavior is not scientific validation.** Passing tests demonstrates code and protocol behavior, while the central treatment-versus-control hypothesis remains untested. No completed LoRA fine-tuning and Qwen/Qwen2.5-1.5B-Instruct VGCL-versus-control evaluation has established a positive, negative, or null result.

The operational clusters classify observable runtime failures; they are not proven mechanistic descriptions of model reasoning. Differential oracle results establish behavioral agreement on tested inputs, not formal correctness or asymptotic complexity. Conclusions are limited to the 1.5B probe target until broader fine-tuning experiments are completed.

## Installation & Verification Summary

- **Dependencies**:
  - Core generation/oracle/test runtime: `pip install -r requirements.txt` (`pytest`, `numpy`, `pyyaml`, `python-dotenv`, `openai`).
  - Optional GPU probing & `phase0_calibration/` extras: `pip install -r requirements-probing.txt` (adds `torch`, `transformers`, `datasets`, `scikit-learn`, `tqdm`).
- **Historical Baselines**: V7 (`phase0-experiment-freeze-v7`) recorded 77 passing tests in `test_phase0_pipeline.py`; V8 (`phase0-experiment-freeze-v8`) recorded 179 tests across `pytest.ini`.
- **V9 Integrity Freeze (`phase0-experiment-freeze-v9`, implementation commit `1e83162e95f6e4cd839c60b551c079c92eb6f16c`)**:
  - **GitHub Actions CI ([`security-tests.yml`](https://github.com/tazwaryayyyy/VGCL_Pipeline/actions/workflows/security-tests.yml))**: Runs Ubuntu 22.04 Python 3.10, 3.11, and 3.12 (`compileall`, `VGCL_SANDBOX_BACKEND=linux_ns VGCL_REQUIRE_SANDBOX=1 pytest test_security_sandbox.py -v`, `VGCL_SANDBOX_BACKEND=container VGCL_REQUIRE_SANDBOX=1 pytest test_security_sandbox.py -v`, and `VGCL_SANDBOX_BACKEND=container VGCL_REQUIRE_SANDBOX=1 pytest -v`), plus Windows `test_19_fail_closed_deterministic_backend_policy`.
  - **Local Behavior Without Sandbox Runtime**: `test_phase0_pipeline.py` and `test_security_sandbox.py` skip live-sandbox integration tests only when `VGCL_REQUIRE_SANDBOX != "1"` and no compliant sandbox backend is available; setting `VGCL_REQUIRE_SANDBOX=1` fails closed. `pytest.ini` excludes `legacy/`, `.git`, `.venv`, and `data` from default test discovery.

## Repository Documentation Guide

- [docs/EXPERIMENT_FREEZE.md](docs/EXPERIMENT_FREEZE.md): Authoritative freeze configuration, statistical and probe-integrity specifications, historical V1–V8 record, and V9 freeze (`phase0-experiment-freeze-v9`).
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): Setup, exact CLI commands, data contracts, sandbox requirements, and verification summary.
- [docs/MIGRATION.md](docs/MIGRATION.md): Behavioral changes across V1–V9, including breaking validation contracts for callers and probe fixtures.
- [SECURITY.md](SECURITY.md): Isolated candidate execution threat model, sandbox backends, unkeyed SHA-256 probe-integrity boundaries, and platform limitations.

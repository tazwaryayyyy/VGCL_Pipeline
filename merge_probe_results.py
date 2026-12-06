"""merge_probe_results.py

Merges empirical Kaggle base-model probe results into the Phase 0 experiment ledger.

Security & Integrity Boundaries:
  - Content integrity: Verifies the truncated SHA-256[:16] digest over canonical
    JSON serialization of ``raw_probe_result`` (preserving historical format
    compatibility) and optional full SHA-256 if present. Note: a SHA-256 digest
    verifies content integrity and internal consistency only; it does NOT provide
    cryptographic origin authentication of the remote runner.
  - Authoritative payload & ledger reconciliation: Treats the digest-checked
    ``raw_probe_result`` and the local SQLite ledger as authoritative. Derives
    condition type, Pass@1, Pass@10, empirical difficulty, target validation
    status, and failure evidence from those canonical sources, and rejects any
    contradiction in duplicated outer metadata.
  - Primary eligibility gating: Routes validated records through
    ``quality_gates.check_primary_eligibility`` so malformed, contradictory, or
    unverified remote records can never enter ``PRIMARY_ELIGIBLE``.

Usage:
    python merge_probe_results.py \
        --probes data/v7_kaggle_probe_results.jsonl \
        --db data/v7_experiment_ledger.db \
        --approved-jsonl data/v7_approved_curriculum.jsonl \
        --aux-jsonl data/v7_auxiliary_curriculum.jsonl
"""

import argparse
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from base_model_prober import BASE_MODEL_ID, PROBING_POLICY, _PROBING_POLICY_HASH
from experiment_ledger import ExperimentLedger, LedgerEntry
from failure_mapper import CLUSTER_MAP, FailureCategory, classify_failure
from quality_gates import check_primary_eligibility


_VALID_CLUSTERS = set(CLUSTER_MAP.values())
_EXPECTED_POLICY_VERSION = str(PROBING_POLICY["policy_version"])
_FULL_TELEMETRY_KEYS = {
    "exception_type",
    "error_msg",
    "execution_time_s",
    "memory_usage_mb",
    "small_scale_passed",
    "large_scale_failed",
}


def _is_finite_number(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def _compute_probe_digests(raw_probe: Dict[str, Any]) -> Tuple[str, str]:
    canonical = json.dumps(raw_probe, sort_keys=True, allow_nan=False).encode("utf-8")
    full_sha = hashlib.sha256(canonical).hexdigest()
    return full_sha[:16], full_sha


def _validate_raw_probe_schema(raw_probe: Dict[str, Any], problem_id: str) -> None:
    """Validates required ProbingResult fields, types, and policy invariants."""
    required_keys = {
        "problem_id",
        "base_model_id",
        "probing_policy_version",
        "probing_policy_hash",
        "probe_timestamp",
        "probe_seeds",
        "pass1",
        "pass10",
        "empirical_difficulty",
        "failure_cluster_id",
        "failure_category",
        "failure_evidence",
        "tokenizer_vocab_size",
        "tokenizer_name_or_path",
    }
    missing = sorted(required_keys - set(raw_probe.keys()))
    if missing:
        raise ValueError(f"Malformed raw_probe_result for {problem_id}: missing keys {missing}")

    if raw_probe["problem_id"] != problem_id:
        raise ValueError(
            f"problem_id mismatch for {problem_id}: "
            f"raw_probe_result.problem_id={raw_probe['problem_id']!r} != outer {problem_id!r}"
        )

    if raw_probe["base_model_id"] != BASE_MODEL_ID:
        raise ValueError(
            f"Base model mismatch in raw_probe_result for {problem_id}: "
            f"{raw_probe['base_model_id']!r} != {BASE_MODEL_ID!r}"
        )

    if raw_probe["tokenizer_name_or_path"] != BASE_MODEL_ID:
        raise ValueError(
            f"Tokenizer identity mismatch in raw_probe_result for {problem_id}: "
            f"{raw_probe['tokenizer_name_or_path']!r} != {BASE_MODEL_ID!r}"
        )

    vocab_size = raw_probe["tokenizer_vocab_size"]
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"Invalid tokenizer_vocab_size in raw_probe_result for {problem_id}: {vocab_size!r}")

    if raw_probe["probing_policy_version"] != _EXPECTED_POLICY_VERSION:
        raise ValueError(
            f"Probing policy version mismatch in raw_probe_result for {problem_id}: "
            f"{raw_probe['probing_policy_version']!r} != {_EXPECTED_POLICY_VERSION!r}"
        )

    if raw_probe["probing_policy_hash"] != _PROBING_POLICY_HASH:
        raise ValueError(
            f"Probing policy hash mismatch in raw_probe_result for {problem_id}: "
            f"{raw_probe['probing_policy_hash']!r} != {_PROBING_POLICY_HASH!r}"
        )

    if not _is_finite_number(raw_probe["probe_timestamp"]) or float(raw_probe["probe_timestamp"]) <= 0.0:
        raise ValueError(f"Invalid probe_timestamp in raw_probe_result for {problem_id}")

    seeds = raw_probe["probe_seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)
    ):
        raise ValueError(f"Invalid probe_seeds in raw_probe_result for {problem_id}: {seeds!r}")

    for rate_key in ("pass1", "pass10"):
        val = raw_probe[rate_key]
        if not _is_finite_number(val) or not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"Invalid {rate_key} in raw_probe_result for {problem_id}: {val!r}")

    pass1 = float(raw_probe["pass1"])
    pass10 = float(raw_probe["pass10"])
    if pass1 > pass10 + 1e-9:
        raise ValueError(
            f"Inconsistent pass rates in raw_probe_result for {problem_id}: "
            f"pass1 ({pass1}) > pass10 ({pass10})"
        )

    diff = raw_probe["empirical_difficulty"]
    if not _is_finite_number(diff) or abs(float(diff) - (1.0 - pass10)) > 1e-6:
        raise ValueError(
            f"Empirical difficulty mismatch in raw_probe_result for {problem_id}: "
            f"{diff!r} != 1.0 - {pass10}"
        )

    cluster_id = raw_probe["failure_cluster_id"]
    if cluster_id is not None and (not isinstance(cluster_id, str) or cluster_id not in _VALID_CLUSTERS):
        raise ValueError(
            f"Invalid failure_cluster_id in raw_probe_result for {problem_id}: {cluster_id!r}"
        )

    category = raw_probe["failure_category"]
    if category is not None and not isinstance(category, str):
        raise ValueError(
            f"Invalid failure_category in raw_probe_result for {problem_id}: {category!r}"
        )

    if not isinstance(raw_probe["failure_evidence"], dict):
        raise ValueError(f"failure_evidence must be a dict in raw_probe_result for {problem_id}")


def _validate_evidence_and_reclassify(
    raw_probe: Dict[str, Any],
    problem_id: str,
    require_target_evidence: bool,
) -> None:
    """Validates failure_evidence against failure_mapper schema and reclassifies when possible."""
    evidence = raw_probe["failure_evidence"]
    cluster_id = raw_probe["failure_cluster_id"]
    category = raw_probe["failure_category"]

    if "exception_type" in evidence and not isinstance(evidence["exception_type"], str):
        raise ValueError(f"Malformed evidence.exception_type for {problem_id}")
    if "error_msg" in evidence and not isinstance(evidence["error_msg"], str):
        raise ValueError(f"Malformed evidence.error_msg for {problem_id}")
    for num_field in ("execution_time_s", "memory_usage_mb"):
        if num_field in evidence:
            if not _is_finite_number(evidence[num_field]) or float(evidence[num_field]) < 0.0:
                raise ValueError(f"Malformed evidence.{num_field} for {problem_id}: {evidence[num_field]!r}")
    for bool_field in ("small_scale_passed", "large_scale_failed"):
        if bool_field in evidence and not isinstance(evidence[bool_field], bool):
            raise ValueError(f"Malformed evidence.{bool_field} for {problem_id}: {evidence[bool_field]!r}")
    if "last_failing_code_snippet" in evidence and not isinstance(evidence["last_failing_code_snippet"], str):
        raise ValueError(f"Malformed evidence.last_failing_code_snippet for {problem_id}")

    if category is not None:
        try:
            cat_enum = FailureCategory(category)
        except ValueError:
            if require_target_evidence:
                raise ValueError(
                    f"Unknown failure_category {category!r} in validated targeted probe {problem_id}"
                )
        else:
            if CLUSTER_MAP[cat_enum] != cluster_id:
                raise ValueError(
                    f"Inconsistent failure_category {category!r} vs failure_cluster_id {cluster_id!r} "
                    f"for {problem_id}"
                )

    if not require_target_evidence:
        return

    exc_type = evidence.get("exception_type", "")
    error_msg = evidence.get("error_msg")
    if not isinstance(exc_type, str) or not exc_type.strip() or not isinstance(error_msg, str):
        raise ValueError(
            f"Missing or malformed target failure_evidence for validated probe {problem_id}: "
            "non-empty string 'exception_type' and string 'error_msg' are required"
        )

    # Deterministically reclassify using failure_mapper.classify_failure.
    # When full telemetry is present, all classifier inputs come from evidence.
    # When partial telemetry lacks small_scale_passed/large_scale_failed, we can
    # still detect contradicting exception/resource rules; for FC_02_SCALE_DIVERGENCE
    # without explicit scale flags we pass small_passed=True, large_failed=True to
    # check whether a higher-priority rule (e.g., IndexError/Timeout/MemoryError) contradicts FC_02.
    has_full = _FULL_TELEMETRY_KEYS.issubset(evidence.keys())
    small_passed = (
        bool(evidence["small_scale_passed"])
        if has_full or "small_scale_passed" in evidence
        else (cluster_id == "FC_02_SCALE_DIVERGENCE")
    )
    large_failed = (
        bool(evidence["large_scale_failed"])
        if has_full or "large_scale_failed" in evidence
        else (cluster_id == "FC_02_SCALE_DIVERGENCE")
    )
    _, reclassified_cluster = classify_failure(
        exception_type=exc_type,
        error_msg=error_msg,
        execution_time=float(evidence.get("execution_time_s", 0.0)),
        memory_usage_mb=float(evidence.get("memory_usage_mb", 0.0)),
        is_small_scale=True,
        small_passed=small_passed,
        large_failed=large_failed,
    )
    if reclassified_cluster != cluster_id:
        raise ValueError(
            f"Failure evidence contradicts declared failure_cluster_id for {problem_id}: "
            f"evidence classifies as '{reclassified_cluster}', payload claims '{cluster_id}'"
        )


def _cross_check_outer_metadata(
    probe: Dict[str, Any],
    raw_probe: Dict[str, Any],
    row_dict: Dict[str, Any],
    cond_type: str,
    derived_val_status: str,
) -> None:
    """Cross-checks duplicated outer fields against canonical raw_probe and local ledger."""
    problem_id = row_dict["problem_id"]

    if "condition_type" in probe:
        outer_cond = str(probe["condition_type"]).upper()
        if outer_cond != cond_type:
            raise ValueError(
                f"Condition type contradiction for {problem_id}: "
                f"outer condition_type={outer_cond!r} != ledger-derived {cond_type!r}"
            )

    if "target_failure_cluster" in probe:
        if probe["target_failure_cluster"] != row_dict["target_failure_cluster"]:
            raise ValueError(
                f"target_failure_cluster mismatch for {problem_id}: "
                f"outer {probe['target_failure_cluster']!r} != ledger {row_dict['target_failure_cluster']!r}"
            )

    if "monotonic_queue_subtype" in probe and probe["monotonic_queue_subtype"]:
        if probe["monotonic_queue_subtype"] != row_dict["monotonic_queue_subtype"]:
            raise ValueError(
                f"monotonic_queue_subtype mismatch for {problem_id}: "
                f"outer {probe['monotonic_queue_subtype']!r} != ledger {row_dict['monotonic_queue_subtype']!r}"
            )

    if "probing_policy_version" in probe:
        if probe["probing_policy_version"] != raw_probe["probing_policy_version"]:
            raise ValueError(
                f"probing_policy_version mismatch for {problem_id}: "
                f"outer {probe['probing_policy_version']!r} != raw {raw_probe['probing_policy_version']!r}"
            )

    if "probe_timestamp" in probe:
        outer_ts = probe["probe_timestamp"]
        if not _is_finite_number(outer_ts) or abs(float(outer_ts) - float(raw_probe["probe_timestamp"])) > 1e-6:
            raise ValueError(
                f"probe_timestamp mismatch for {problem_id}: "
                f"outer {outer_ts!r} != raw {raw_probe['probe_timestamp']!r}"
            )

    if "base_pass1" in probe:
        outer_p1 = probe["base_pass1"]
        if not _is_finite_number(outer_p1) or abs(float(outer_p1) - float(raw_probe["pass1"])) > 1e-9:
            raise ValueError(
                f"base_pass1 mismatch for {problem_id}: "
                f"outer {outer_p1!r} != raw {raw_probe['pass1']!r}"
            )

    if "base_pass10" in probe:
        outer_p10 = probe["base_pass10"]
        if not _is_finite_number(outer_p10) or abs(float(outer_p10) - float(raw_probe["pass10"])) > 1e-9:
            raise ValueError(
                f"base_pass10 mismatch for {problem_id}: "
                f"outer {outer_p10!r} != raw {raw_probe['pass10']!r}"
            )

    if "empirical_difficulty" in probe:
        outer_diff = probe["empirical_difficulty"]
        if not _is_finite_number(outer_diff) or abs(float(outer_diff) - float(raw_probe["empirical_difficulty"])) > 1e-6:
            raise ValueError(
                f"empirical_difficulty mismatch for {problem_id}: "
                f"outer {outer_diff!r} != raw {raw_probe['empirical_difficulty']!r}"
            )

    if "target_evidence" in probe:
        if probe["target_evidence"] != raw_probe["failure_evidence"]:
            raise ValueError(
                f"target_evidence mismatch for {problem_id}: "
                "outer target_evidence differs from canonical raw_probe_result.failure_evidence"
            )

    if "target_validation_status" in probe:
        if probe["target_validation_status"] != derived_val_status:
            raise ValueError(
                f"target_validation_status contradiction for {problem_id}: "
                f"outer {probe['target_validation_status']!r} != derived {derived_val_status!r}"
            )


def merge_probe_results(
    probes_path: str = "data/v7_kaggle_probe_results.jsonl",
    db_path: str = "data/v7_experiment_ledger.db",
    approved_jsonl: str = "data/v7_approved_curriculum.jsonl",
    aux_jsonl: str = "data/v7_auxiliary_curriculum.jsonl",
) -> Dict[str, Any]:
    """Imports and merges Kaggle probe result records into the experiment ledger."""
    p_file = Path(probes_path)
    if not p_file.exists():
        raise FileNotFoundError(f"Probe results file not found: {probes_path}")

    ledger = ExperimentLedger(db_path=db_path, jsonl_path=approved_jsonl, aux_jsonl_path=aux_jsonl)

    probes: List[Dict[str, Any]] = []
    with open(p_file, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError(f"Record {line_no} in {probes_path} must be a JSON object")
            probes.append(parsed)

    print("=== MERGING KAGGLE PROBE RESULTS ===")
    print(f"  [INPUT] Probe results: {probes_path} ({len(probes)} records)")
    print(f"  [LEDGER] SQLite DB: {db_path}")
    print(f"  [TARGET JSONL] Primary Approved: {approved_jsonl}")
    print(f"  [AUX JSONL] Auxiliary: {aux_jsonl}")

    seen_problem_ids = set()
    validated_updates: List[Dict[str, Any]] = []

    # Pass 1: Validate all incoming probe records and reconcile against local ledger
    # before writing any SQLite or JSONL mutations (atomic batch validation).
    for idx, probe in enumerate(probes, 1):
        problem_id = probe.get("problem_id", "")
        if not isinstance(problem_id, str) or not problem_id.strip():
            raise ValueError(f"Record {idx} missing valid problem_id")

        if problem_id in seen_problem_ids:
            raise ValueError(f"Duplicate probe result observed for problem_id: {problem_id}")
        seen_problem_ids.add(problem_id)

        if "raw_probe_result" not in probe or not isinstance(probe["raw_probe_result"], dict):
            raise ValueError(f"Missing or malformed raw_probe_result for {problem_id}")
        raw_probe: Dict[str, Any] = probe["raw_probe_result"]

        recomputed_hash, recomputed_full_sha = _compute_probe_digests(raw_probe)
        declared_hash = probe.get("probe_result_hash", "")
        if not isinstance(declared_hash, str) or declared_hash != recomputed_hash:
            raise ValueError(
                f"Provenance hash mismatch for {problem_id}: "
                f"declared '{declared_hash}' != recomputed '{recomputed_hash}'"
            )

        if "probe_result_sha256" in probe and probe["probe_result_sha256"] != recomputed_full_sha:
            raise ValueError(
                f"Full SHA-256 provenance mismatch for {problem_id}: "
                f"declared '{probe['probe_result_sha256']}' != recomputed '{recomputed_full_sha}'"
            )

        model_id = probe.get("base_model_id", "")
        if model_id != BASE_MODEL_ID:
            raise ValueError(
                f"Base model mismatch for {problem_id}: '{model_id}' != '{BASE_MODEL_ID}'"
            )

        policy_hash = probe.get("probing_policy_hash", "")
        if policy_hash != _PROBING_POLICY_HASH:
            raise ValueError(
                f"Probing policy hash mismatch for {problem_id}: '{policy_hash}' != '{_PROBING_POLICY_HASH}'"
            )

        with sqlite3.connect(ledger.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM ledger WHERE problem_id = ?", (problem_id,))
            row = cursor.fetchone()

        if not row:
            raise KeyError(f"Candidate problem_id '{problem_id}' not found in ledger {db_path}")

        row_dict = dict(row)
        if row_dict.get("probe_result_hash"):
            raise ValueError(
                f"Duplicate probe merge rejected for {problem_id}: "
                f"ledger already records probe_result_hash '{row_dict['probe_result_hash']}'"
            )

        # Validate complete canonical raw_probe_result schema
        _validate_raw_probe_schema(raw_probe, problem_id)

        # Derive condition exclusively from the trusted local ledger
        ledger_cluster = str(row_dict.get("target_failure_cluster", ""))
        if ledger_cluster == "UNIFORM_CONTROL":
            cond_type = "UNIFORM"
        elif ledger_cluster in _VALID_CLUSTERS:
            cond_type = "TARGETED"
        else:
            raise ValueError(
                f"Invalid local ledger target_failure_cluster {ledger_cluster!r} for {problem_id}"
            )

        # Derive validation status from canonical raw_probe vs trusted ledger cluster
        observed_cluster = raw_probe["failure_cluster_id"]
        if cond_type == "UNIFORM":
            derived_val_status = "NOT_APPLICABLE"
            _validate_evidence_and_reclassify(raw_probe, problem_id, require_target_evidence=False)
        else:
            is_target_match = observed_cluster == ledger_cluster
            derived_val_status = "VALIDATED" if is_target_match else "UNVERIFIED"
            _validate_evidence_and_reclassify(
                raw_probe,
                problem_id,
                require_target_evidence=is_target_match,
            )

        # Reject any contradiction between duplicated outer metadata and canonical sources
        _cross_check_outer_metadata(
            probe=probe,
            raw_probe=raw_probe,
            row_dict=row_dict,
            cond_type=cond_type,
            derived_val_status=derived_val_status,
        )

        # Derive metrics exclusively from canonical raw_probe_result
        base_pass1 = float(raw_probe["pass1"])
        base_pass10 = float(raw_probe["pass10"])
        diff = 1.0 - base_pass10
        evidence_json = json.dumps(raw_probe["failure_evidence"], sort_keys=True, allow_nan=False)

        row_dict["base_pass1"] = base_pass1
        row_dict["base_pass10"] = base_pass10
        row_dict["empirical_difficulty"] = diff
        row_dict["target_validation_status"] = derived_val_status
        row_dict["target_evidence"] = evidence_json
        row_dict["probe_result_hash"] = declared_hash

        eligibility = check_primary_eligibility(row_dict, condition_type=cond_type)
        status = eligibility["status"]
        reasons = "; ".join(eligibility["reasons"]) if eligibility["reasons"] else "Meets all primary invariants"

        row_dict["primary_eligibility_status"] = status
        row_dict["primary_eligibility_reason"] = reasons

        validated_updates.append({
            "problem_id": problem_id,
            "row_dict": row_dict,
            "base_pass1": base_pass1,
            "base_pass10": base_pass10,
            "diff": diff,
            "target_val_status": derived_val_status,
            "evidence_json": evidence_json,
            "declared_hash": declared_hash,
            "status": status,
            "reasons": reasons,
            "is_primary": bool(eligibility["is_primary"]),
        })

    # Pass 2: Persist validated updates atomically to SQLite, then append JSONLs
    primary_approved = 0
    auxiliary_routed = 0

    with sqlite3.connect(ledger.db_path) as conn:
        cursor = conn.cursor()
        for item in validated_updates:
            cursor.execute(
                """
                UPDATE ledger SET
                    base_pass1 = ?,
                    base_pass10 = ?,
                    empirical_difficulty = ?,
                    target_validation_status = ?,
                    target_evidence = ?,
                    probe_result_hash = ?,
                    primary_eligibility_status = ?,
                    primary_eligibility_reason = ?
                WHERE problem_id = ?
                """,
                (
                    item["base_pass1"],
                    item["base_pass10"],
                    item["diff"],
                    item["target_val_status"],
                    item["evidence_json"],
                    item["declared_hash"],
                    item["status"],
                    item["reasons"],
                    item["problem_id"],
                ),
            )
        conn.commit()

    for item in validated_updates:
        row_dict = item["row_dict"]
        problem_id = item["problem_id"]
        diff = item["diff"]
        target_val_status = item["target_val_status"]
        status = item["status"]
        reasons = item["reasons"]

        entry = LedgerEntry(
            problem_id=row_dict["problem_id"],
            seed=int(row_dict["seed"]),
            generator_model=row_dict["generator_model"],
            generator_version=row_dict.get("generator_version", "v1.0"),
            prompt_hash=row_dict["prompt_hash"],
            target_failure_cluster=row_dict["target_failure_cluster"],
            monotonic_queue_subtype=row_dict["monotonic_queue_subtype"],
            target_validation_status=target_val_status,
            target_evidence=item["evidence_json"],
            probe_result_hash=item["declared_hash"],
            generator_policy=row_dict.get("generator_policy", "EXPERIMENTAL_GENERATOR_POLICY"),
            generator_model_pass1=row_dict.get("generator_model_pass1", row_dict["generator_model"]),
            generator_model_pass2=row_dict.get("generator_model_pass2", row_dict["generator_model"]),
            fallback_used=bool(row_dict.get("fallback_used", False)),
            fallback_used_pass1=bool(row_dict.get("fallback_used_pass1", False)),
            fallback_used_pass2=bool(row_dict.get("fallback_used_pass2", False)),
            fallback_reason=row_dict.get("fallback_reason", ""),
            fallback_reason_pass1=row_dict.get("fallback_reason_pass1", ""),
            fallback_reason_pass2=row_dict.get("fallback_reason_pass2", ""),
            base_pass1=item["base_pass1"],
            base_pass10=item["base_pass10"],
            empirical_difficulty=diff,
            oracle_confidence=float(row_dict.get("oracle_confidence", 1.0)),
            phase_a_pass_count=int(row_dict.get("phase_a_pass_count", 0)),
            phase_b_pass=bool(row_dict.get("phase_b_pass", True)),
            verification_status=row_dict.get("verification_status", "APPROVED"),
            ast_hash=row_dict.get("ast_hash", ""),
            cfg_hash=row_dict.get("cfg_hash", ""),
            similarity_score=float(row_dict.get("similarity_score", 0.0)),
            acceptance_reason=row_dict.get("acceptance_reason", ""),
            code_content=row_dict.get("code_content", ""),
            spec=row_dict.get("spec", ""),
            primary_eligibility_status=status,
            primary_eligibility_reason=reasons,
        )

        if item["is_primary"]:
            primary_approved += 1
            out_path = approved_jsonl
            print(
                f"  [OK] MERGED AS PRIMARY: {problem_id} "
                f"(Diff: {diff:.2f}, Target: {target_val_status}) -> {approved_jsonl}"
            )
        else:
            auxiliary_routed += 1
            out_path = aux_jsonl
            print(
                f"  [-] MERGED AS AUXILIARY ({status}): {problem_id} "
                f"-- {reasons} -> {aux_jsonl}"
            )

        target_f = Path(out_path)
        target_f.parent.mkdir(parents=True, exist_ok=True)
        with open(target_f, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")

    summary = {
        "total_merged": len(probes),
        "primary_approved": primary_approved,
        "auxiliary_routed": auxiliary_routed,
        "db_path": db_path,
        "approved_jsonl": approved_jsonl,
        "aux_jsonl": aux_jsonl,
    }

    print(f"\n[OK] MERGE COMPLETE: {len(probes)} records processed.")
    print(f"    Primary Approved: {primary_approved}")
    print(f"    Auxiliary / Non-Primary: {auxiliary_routed}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Kaggle Probe Results into Phase 0 Ledger")
    parser.add_argument(
        "--probes",
        type=str,
        default="data/v7_kaggle_probe_results.jsonl",
        help="Path to Kaggle probe results JSONL file.",
    )
    parser.add_argument(
        "--db",
        type=str,
        default="data/v7_experiment_ledger.db",
        help="Path to SQLite experiment ledger DB.",
    )
    parser.add_argument(
        "--approved-jsonl",
        type=str,
        default="data/v7_approved_curriculum.jsonl",
        help="Path to primary approved curriculum JSONL file.",
    )
    parser.add_argument(
        "--aux-jsonl",
        type=str,
        default="data/v7_auxiliary_curriculum.jsonl",
        help="Path to auxiliary/non-primary curriculum JSONL file.",
    )
    args = parser.parse_args()

    merge_probe_results(
        probes_path=args.probes,
        db_path=args.db,
        approved_jsonl=args.approved_jsonl,
        aux_jsonl=args.aux_jsonl,
    )

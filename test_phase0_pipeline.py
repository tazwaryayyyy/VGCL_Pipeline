"""test_phase0_pipeline.py

Comprehensive Phase 0 Integration Test Suite.
Validates end-to-end functionality across all 8 core Phase 0 modules:
1. failure_mapper.py
2. oracle_refactor.py
3. cfg_dedup.py
4. experiment_ledger.py
5. targeted_generation.py
6. uniform_generation.py
7. transfer_matrix.py
8. statistical_analysis.py
"""

import math
import os
import shutil
import tempfile
import unittest
import numpy as np

from cfg_dedup import StructuralDeduplicationEngine, compute_ast_hashes
from experiment_ledger import ExperimentLedger, LedgerEntry
from failure_mapper import FailureCategory, FailureMapper, classify_failure
from oracle_refactor import VerificationOracle
from pipeline_metrics import PipelineMetrics
from quality_gates import (
    case_within_phase_a_policy,
    check_reference_independence,
    derive_phase_a_scale_policy,
    validate_subtype,
)
from statistical_analysis import VGCLStatisticalAnalyzer
from syntax_repair import (
    SyntaxDiagnostic,
    check_and_repair,
    identify_malformed_component,
    regenerate_syntax_component,
)
from targeted_generation import SUBTYPES, SubtypeScheduler
from transfer_matrix import TransferMatrixCalculator


def _skip_if_sandbox_unavailable(test_case: unittest.TestCase) -> None:
    """Skip live-sandbox integration tests locally when no compliant backend is available.

    When VGCL_REQUIRE_SANDBOX=1 (e.g. CI), this is a no-op so missing sandbox
    infrastructure fails closed instead of skipping.
    """
    if os.environ.get("VGCL_REQUIRE_SANDBOX") == "1":
        return
    from isolated_executor import SandboxUnavailableError, get_active_sandbox

    try:
        get_active_sandbox()
    except SandboxUnavailableError as exc:
        test_case.skipTest(f"No compliant sandbox backend on this host: {exc}")


class TestPhase0Pipeline(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_ledger.db")
        self.jsonl_path = os.path.join(self.test_dir, "test_ledger.jsonl")
        self.quarantine_dir = os.path.join(self.test_dir, "quarantine")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_failure_mapper(self):
        mapper = FailureMapper(model_version="Qwen2.5-1.5B-Test")
        rec = mapper.record_failure(
            problem_id="TEST_P1",
            prompt="Test prompt",
            generated_code="def solve(): pass",
            execution_result="IndexError: list index out of range",
            exception_type="IndexError",
            is_small_scale=True,
        )
        self.assertEqual(rec.failure_category, FailureCategory.BOUNDS_VIOLATION)
        self.assertEqual(rec.cluster_id, "FC_04_BOUNDS_VIOLATION")

    def test_verification_oracle_success(self):
        _skip_if_sandbox_unavailable(self)
        oracle = VerificationOracle(quarantine_dir=self.quarantine_dir)
        valid_code = (
            "def solve(nums):\n    return sum(nums)\n\n"
            "def solve_brute(nums):\n    s = 0\n    for x in nums:\n        s += x\n    return s\n\n"
            "import random\n"
            "def generate_test_cases(seed, scale):\n"
            "    random.seed(seed)\n"
            "    if scale == 'small':\n"
            "        return [([random.randint(1, 10) for _ in range(5)],) for _ in range(3)]\n"
            "    else:\n"
            "        return [([random.randint(1, 10) for _ in range(100)],) for _ in range(2)]\n"
        )
        res = oracle.verify(valid_code, seed=42)
        self.assertTrue(res["verified"])
        self.assertEqual(res["confidence"], 1.0)
        self.assertTrue(res["phase_a_pass"])
        self.assertTrue(res["phase_b_pass"])

    def test_verification_oracle_mismatch_quarantine(self):
        _skip_if_sandbox_unavailable(self)
        oracle = VerificationOracle(quarantine_dir=self.quarantine_dir)
        mismatch_code = (
            "def solve(nums):\n    return sum(nums) + 1\n\n"  # Wrong answer!
            "def solve_brute(nums):\n    return sum(nums)\n\n"
            "import random\n"
            "def generate_test_cases(seed, scale):\n"
            "    random.seed(seed)\n"
            "    if scale == 'small':\n"
            "        return [([random.randint(1, 10) for _ in range(5)],) for _ in range(3)]\n"
            "    else:\n"
            "        return [([random.randint(1, 10) for _ in range(100)],) for _ in range(2)]\n"
        )
        res = oracle.verify(mismatch_code, seed=42)
        self.assertFalse(res["verified"])
        self.assertIsNotNone(res["quarantine_id"])
        self.assertTrue(os.path.exists(os.path.join(self.quarantine_dir, f"{res['quarantine_id']}.json")))

    def test_cfg_deduplication(self):
        engine = StructuralDeduplicationEngine(similarity_threshold=0.70)
        code1 = "def solve(a, b):\n    if a > b:\n        return a\n    return b"
        code2 = "def solve(x, y):\n    if x > y:\n        return x\n    return y"
        code3 = "def solve(arr):\n    return sorted(arr)"

        res1 = engine.register_candidate("P1", code1)
        self.assertFalse(res1.is_duplicate)

        res2 = engine.check_candidate("P2", code2)
        self.assertTrue(res2.is_duplicate)  # Structurally identical!

        res3 = engine.check_candidate("P3", code3)
        self.assertFalse(res3.is_duplicate)  # Structurally distinct!

    def test_experiment_ledger(self):
        ledger = ExperimentLedger(db_path=self.db_path, jsonl_path=self.jsonl_path)
        entry = LedgerEntry(
            problem_id="P_TEST_LEDGER",
            seed=42,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            code_content="def solve(): pass",
        )
        ledger.record_entry(entry)

        entries = ledger.get_entries("FC_01_MICRO_CORRECTNESS")
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["problem_id"], "P_TEST_LEDGER")
        
        balance = ledger.get_cluster_balance_stats()
        self.assertIn("FC_01_MICRO_CORRECTNESS", balance)
        self.assertEqual(balance["FC_01_MICRO_CORRECTNESS"]["sample_count"], 1)

    def test_evaluation_leakage_guard(self):
        mapper = FailureMapper(model_version="Qwen2.5-1.5B-Test")
        mapper.record_failure(
            problem_id="TRAIN_PROB_001",
            prompt="Prompt",
            generated_code="def solve(): pass",
            execution_result="Error",
        )
        # Disjoint set passes
        self.assertTrue(mapper.verify_no_evaluation_leakage(["EVAL_PROB_001", "EVAL_PROB_002"]))
        # Overlapping set raises ValueError
        with self.assertRaises(ValueError):
            mapper.verify_no_evaluation_leakage(["TRAIN_PROB_001", "EVAL_PROB_002"])

    def test_calibration_dataset_leakage_guard(self):
        import json
        raw_calib_path = "data/raw_calibration.json"
        if os.path.exists(raw_calib_path):
            with open(raw_calib_path, "r", encoding="utf-8") as f:
                calib_data = json.load(f)
            calib_ids = {item["task_id"] for item in calib_data}
            # Enforce zero HumanEval IDs or MBPP test IDs in calibration set
            humaneval_in_calib = [tid for tid in calib_ids if "HumanEval" in tid or tid.startswith("HumanEval/")]
            mbpp_test_in_calib = [tid for tid in calib_ids if tid.startswith("MBPP/")]
            self.assertEqual(len(humaneval_in_calib), 0, f"HumanEval problems found in calibration set: {humaneval_in_calib}")
            self.assertEqual(len(mbpp_test_in_calib), 0, f"MBPP test problems found in calibration set: {mbpp_test_in_calib}")

    def test_transfer_matrix(self):
        calc = TransferMatrixCalculator()
        clusters = calc.clusters
        base_rates = {c: 0.10 for c in clusters}
        ft_rates = {
            c_k: {e_j: (0.50 if c_k == e_j else 0.15) for e_j in clusters}
            for c_k in clusters
        }
        res = calc.calculate_transfer_matrix(base_rates, ft_rates)
        self.assertGreater(np.mean(list(res.within_cluster.values())), res.cross_cluster_avg)

    def test_statistical_analyzer(self):
        analyzer = VGCLStatisticalAnalyzer(alpha=0.05)
        tgt_runs = [0.45, 0.48, 0.46]
        uni_runs = [0.15, 0.18, 0.16]
        res = analyzer.evaluate_endpoint("Test Endpoint", tgt_runs, uni_runs)
        self.assertTrue(res.statistically_significant)
        self.assertGreater(res.effect_size_cohens_d, 2.0)

    # ------------------------------------------------------------------
    # New tests for throughput optimization modules
    # ------------------------------------------------------------------

    def test_syntax_repair_strips_fences(self):
        """Verifies that markdown fence stripping produces valid-parseable code."""
        fenced = (
            "```python\n"
            "def solve(arr):\n"
            "    return sorted(arr)\n"
            "\n"
            "def solve_brute(arr):\n"
            "    res = list(arr)\n"
            "    for i in range(len(res)):\n"
            "        for j in range(i+1, len(res)):\n"
            "            if res[i] > res[j]:\n"
            "                res[i], res[j] = res[j], res[i]\n"
            "    return res\n"
            "\n"
            "import random\n"
            "def generate_test_cases(seed, scale):\n"
            "    random.seed(seed)\n"
            "    if scale == 'small':\n"
            "        return [([1, 2, 3],)]\n"
            "    else:\n"
            "        return [([1] * 100,)]\n"
            "```"
        )
        diag, repaired_code = check_and_repair(fenced)
        self.assertTrue(diag.passed, f"Expected parsed OK after fence strip, got: {diag.error_msg}")
        self.assertTrue(diag.repaired, "Expected repaired=True when fences were stripped")
        self.assertIn("stripped_markdown_fences", diag.repair_applied)
        self.assertEqual(diag.error_category, "none")

    def test_syntax_repair_no_op_on_clean_code(self):
        """Verifies that already-valid code returns repaired=False and passes immediately."""
        clean = (
            "def solve(x):\n"
            "    return x * 2\n"
            "\n"
            "def solve_brute(x):\n"
            "    result = 0\n"
            "    for _ in range(x):\n"
            "        result += 2\n"
            "    return result\n"
            "\n"
            "import random\n"
            "def generate_test_cases(seed, scale):\n"
            "    random.seed(seed)\n"
            "    if scale == 'small':\n"
            "        return [(random.randint(1, 5),) for _ in range(3)]\n"
            "    else:\n"
            "        return [(random.randint(100, 500),) for _ in range(2)]\n"
        )
        diag, returned_code = check_and_repair(clean)
        self.assertTrue(diag.passed)
        self.assertFalse(diag.repaired)
        self.assertEqual(diag.repair_applied, "none")
        self.assertEqual(diag.error_category, "none")
        self.assertEqual(returned_code, clean)

    def test_pipeline_metrics_records_approval(self):
        """Unit test: PipelineMetrics counters are mutated correctly across attempt/approval."""
        m = PipelineMetrics()
        m.record_attempt(subtype="Type A: sliding-window extrema", cluster="FC_01_MICRO_CORRECTNESS")
        m.record_gen_latency(3.5)
        m.record_api_calls(2)
        m.record_syntax_repair()
        m.record_oracle_attempt()
        m.record_phase_a_pass()
        m.record_phase_b_pass()
        m.record_approved(subtype="Type A: sliding-window extrema", cluster="FC_01_MICRO_CORRECTNESS")

        snap = m.snapshot()
        self.assertEqual(snap["attempts"], 1)
        self.assertEqual(snap["approved"], 1)
        self.assertEqual(snap["syntax_repairs"], 1)
        self.assertEqual(snap["oracle_attempts"], 1)
        self.assertEqual(snap["phase_a_passes"], 1)
        self.assertEqual(snap["phase_b_passes"], 1)
        self.assertEqual(snap["approval_rate"], 1.0)
        self.assertEqual(snap["api_calls"], 2)
        self.assertIn("Type A: sliding-window extrema", snap["approval_rate_by_subtype"])
        self.assertEqual(snap["approval_rate_by_subtype"]["Type A: sliding-window extrema"], 1.0)
        self.assertIn("FC_01_MICRO_CORRECTNESS", snap["approval_rate_by_cluster"])

    def test_pipeline_metrics_denominators(self):
        """Known event sequence yields exact rate denominators."""
        m = PipelineMetrics()

        # Attempt 1: generation/block parsing failure, so syntax was never attempted.
        m.record_attempt(subtype="A", cluster="FC")
        m.record_api_calls(1)
        m.record_gen_error()

        # Attempt 2: generation succeeded, syntax failed before oracle.
        m.record_attempt(subtype="A", cluster="FC")
        m.record_api_calls(2)
        m.record_syntax_failure()

        # Attempt 3: verified by oracle, then rejected by deduplication.
        m.record_attempt(subtype="B", cluster="FC")
        m.record_api_calls(2)
        m.record_oracle_attempt()
        m.record_phase_a_pass()
        m.record_phase_b_pass()
        m.record_dedup_rejection()

        # Attempt 4: accepted into the ledger.
        m.record_attempt(subtype="B", cluster="FC")
        m.record_api_calls(2)
        m.record_oracle_attempt()
        m.record_phase_a_pass()
        m.record_phase_b_pass()
        m.record_approved(subtype="B", cluster="FC")

        snap = m.snapshot()
        self.assertEqual(snap["attempts"], 4)
        self.assertEqual(snap["syntax_attempts"], 3)
        self.assertEqual(snap["syntax_passes"], 2)
        self.assertEqual(snap["dedup_submissions"], 2)
        self.assertEqual(snap["approval_rate"], 0.25)
        self.assertAlmostEqual(snap["syntax_pass_rate"], 2 / 3, places=6)
        self.assertEqual(snap["phase_a_pass_rate"], 1.0)
        self.assertEqual(snap["phase_b_pass_rate"], 1.0)
        self.assertEqual(snap["dedup_rejection_rate"], 0.5)
        self.assertEqual(snap["api_calls_per_approved"], 7.0)

    def test_subtype_scheduler_seed_determinism_and_batch_coverage(self):
        """Same seed path is deterministic and planned batch slots cover subtypes."""
        scheduler_a = SubtypeScheduler(subtypes=SUBTYPES)
        scheduler_b = SubtypeScheduler(subtypes=SUBTYPES)

        planned_a = {}
        planned_b = {}
        seq_a = []
        seq_b = []
        for seed in range(1001, 1001 + len(SUBTYPES)):
            st_a = scheduler_a.select(planned_a, seed)
            st_b = scheduler_b.select(planned_b, seed)
            seq_a.append(st_a)
            seq_b.append(st_b)
            planned_a[st_a] = planned_a.get(st_a, 0) + 1
            planned_b[st_b] = planned_b.get(st_b, 0) + 1

        self.assertEqual(seq_a, seq_b)
        self.assertEqual(seq_a, SUBTYPES)
        self.assertEqual(set(seq_a), set(SUBTYPES))

    def test_oracle_returns_rejection_diagnostics(self):
        """Verifies that the new rejection_diagnostics key is present on both failed and
        successful oracle results, and that its structure is stable and machine-readable."""
        _skip_if_sandbox_unavailable(self)
        oracle = VerificationOracle(quarantine_dir=self.quarantine_dir)

        # Case 1: mismatching code should produce a non-verified result with diagnostics
        mismatch_code = (
            "def solve(nums):\n    return sum(nums) + 99\n\n"
            "def solve_brute(nums):\n    return sum(nums)\n\n"
            "import random\n"
            "def generate_test_cases(seed, scale):\n"
            "    random.seed(seed)\n"
            "    if scale == 'small':\n"
            "        return [([random.randint(1, 5) for _ in range(3)],) for _ in range(3)]\n"
            "    else:\n"
            "        return [([random.randint(1, 5) for _ in range(100)],) for _ in range(2)]\n"
        )
        res_fail = oracle.verify(mismatch_code, seed=42)
        self.assertFalse(res_fail["verified"])
        self.assertIn("rejection_diagnostics", res_fail)
        diag_fail = res_fail["rejection_diagnostics"]
        # Required keys must all be present
        for key in [
            "syntax_category", "parse_failure_location", "phase_a_mismatch_type",
            "phase_b_failure", "is_timeout", "is_memory", "is_duplicate",
            "is_security", "is_anti_cheat",
        ]:
            self.assertIn(key, diag_fail, f"Missing key '{key}' in rejection_diagnostics")
        # A Phase A mismatch should be classified correctly
        self.assertEqual(diag_fail["phase_a_mismatch_type"], "output_mismatch")
        self.assertFalse(diag_fail["is_security"])
        self.assertFalse(diag_fail["is_anti_cheat"])

        # Case 2: valid code should also carry the key (all-"none" sentinel)
        valid_code = (
            "def solve(nums):\n    return sum(nums)\n\n"
            "def solve_brute(nums):\n    s = 0\n    for x in nums:\n        s += x\n    return s\n\n"
            "import random\n"
            "def generate_test_cases(seed, scale):\n"
            "    random.seed(seed)\n"
            "    if scale == 'small':\n"
            "        return [([random.randint(1, 10) for _ in range(5)],) for _ in range(3)]\n"
            "    else:\n"
            "        return [([random.randint(1, 10) for _ in range(100)],) for _ in range(2)]\n"
        )
        res_ok = oracle.verify(valid_code, seed=42)
        self.assertTrue(res_ok["verified"])
        self.assertIn("rejection_diagnostics", res_ok)
        diag_ok = res_ok["rejection_diagnostics"]
        self.assertEqual(diag_ok["syntax_category"], "none")
        self.assertEqual(diag_ok["phase_a_mismatch_type"], "none")
        self.assertEqual(diag_ok["phase_b_failure"], "none")
        self.assertFalse(diag_ok["is_timeout"])
        self.assertFalse(diag_ok["is_memory"])

    # ------------------------------------------------------------------
    # Tests for the Four Surgical Scientific Corrections
    # ------------------------------------------------------------------

    def test_01_reference_independence_rejection(self):
        """Test 1: Optimized/reference structural similarity rejection."""
        # Both solve and solve_brute implement identical deque shift loops
        solve_opt = (
            "from collections import deque\n"
            "def solve(nums, k):\n"
            "    d = deque()\n"
            "    for i, x in enumerate(nums):\n"
            "        while d and d[-1] < x:\n"
            "            d.pop()\n"
            "        d.append(x)\n"
            "    return list(d)\n"
        )
        solve_brute = (
            "from collections import deque\n"
            "def solve_brute(nums, k):\n"
            "    d = deque()\n"
            "    for i, x in enumerate(nums):\n"
            "        while d and d[-1] < x:\n"
            "            d.pop()\n"
            "        d.append(x)\n"
            "    return list(d)\n"
        )
        res = check_reference_independence(solve_opt, solve_brute)
        self.assertEqual(res["status"], "REJECT")
        self.assertGreaterEqual(res["similarity_score"], 0.85)
        self.assertEqual(res["threshold"], 0.85)

    def test_02_reference_independence_passes_structurally_distinct(self):
        """Test 2: Legitimate structurally different optimized/reference pair passes."""
        # solve: linear sliding window with deque
        solve_opt = (
            "from collections import deque\n"
            "def solve(nums, k):\n"
            "    q = deque()\n"
            "    res = []\n"
            "    for i, x in enumerate(nums):\n"
            "        if q and q[0] <= i - k:\n"
            "            q.popleft()\n"
            "        while q and nums[q[-1]] <= x:\n"
            "            q.pop()\n"
            "        q.append(i)\n"
            "        if i >= k - 1:\n"
            "            res.append(nums[q[0]])\n"
            "    return res\n"
        )
        # solve_brute: naive O(N*K) slice maximum
        solve_brute = (
            "def solve_brute(nums, k):\n"
            "    out = []\n"
            "    for i in range(len(nums) - k + 1):\n"
            "        cur_max = nums[i]\n"
            "        for j in range(i, i + k):\n"
            "            if nums[j] > cur_max:\n"
            "                cur_max = nums[j]\n"
            "        out.append(cur_max)\n"
            "    return out\n"
        )
        res = check_reference_independence(solve_opt, solve_brute)
        self.assertEqual(res["status"], "PASS")
        self.assertLess(res["similarity_score"], 0.85)

    def test_03_subtype_mismatch_rejected(self):
        """Test 3: Subtype mismatch is rejected."""
        spec = "Find the maximum of each sliding window of size k."
        # Declared Type A (sliding-window extrema), but solution is a simple sum
        invalid_opt = "def solve(nums, k):\n    return sum(nums)"
        res = validate_subtype("Type A: sliding-window extrema", spec, invalid_opt)
        self.assertEqual(res["status"], "REJECT")
        self.assertIn("declared subtype lacks deterministic structural evidence", res["reason"])

    def test_04_validator_supported_subtypes_pass(self):
        """Test 4: At least one valid instance of each validator-supported subtype passes."""
        subtypes_and_code = [
            (
                "Type A: sliding-window extrema",
                "Find maximum in sliding window",
                "from collections import deque\ndef solve(nums, k):\n    q = deque()\n    for x in nums:\n        while q and q[-1] < x: q.pop()\n        q.append(x)\n    return list(q)",
            ),
            (
                "Type B: bounded-transition DP",
                "Dynamic programming transition with memoization",
                "def solve(n, k):\n    dp = [0] * (n + 1)\n    for i in range(1, n + 1):\n        for j in range(max(0, i - k), i):\n            dp[i] = max(dp[i], dp[j] + 1)\n    return dp[n]",
            ),
            (
                "Type C: prefix-sum deque optimization",
                "Subarray prefix sum optimization",
                "from collections import deque\ndef solve(nums, k):\n    prefix = [0]\n    for x in nums: prefix.append(prefix[-1] + x)\n    q = deque([0])\n    ans = 0\n    for i in range(1, len(prefix)):\n        while q and prefix[i] - prefix[q[0]] > k: q.popleft()\n        ans = max(ans, prefix[i] - prefix[q[0]])\n        q.append(i)\n    return ans",
            ),
            (
                "Type D: convex optimization deque",
                "Convex hull line container slope trick",
                "from collections import deque\ndef solve(lines, x):\n    hull = deque()\n    for m, c in lines:\n        while len(hull) >= 2:\n            pass\n        hull.append((m, c))\n    return len(hull)",
            ),
            (
                "Type E: shortest-path deque variants",
                "0-1 BFS graph shortest path on grid",
                "from collections import deque\ndef solve(graph, start):\n    q = deque([start])\n    dist = {start: 0}\n    while q:\n        u = q.popleft()\n        for v, w in graph.get(u, []):\n            if v not in dist:\n                dist[v] = dist[u] + w\n                q.append(v)\n    return dist",
            ),
            (
                "Type F: hybrid stack/deque structures",
                "Hybrid monotonic stack and deque parser",
                "from collections import deque\ndef solve(tokens):\n    stack = []\n    q = deque()\n    for t in tokens:\n        stack.append(t)\n        q.append(t)\n    return len(stack) + len(q)",
            ),
        ]
        for st, spec, code in subtypes_and_code:
            res = validate_subtype(st, spec, code)
            self.assertEqual(res["status"], "PASS", f"Subtype '{st}' failed validation: {res}")

    def test_05_phase_a_complexity_policy_lowers_scale_for_pathological_brute(self):
        """Test 5: Phase A complexity policy lowers test scale for a pathological brute solver."""
        pathological_brute = (
            "def solve_brute(arr):\n"
            "    if not arr:\n"
            "        return 0\n"
            "    # Recursive combinatorial tree exploration\n"
            "    return solve_brute(arr[1:]) + solve_brute(arr[1:])\n"
        )
        policy = derive_phase_a_scale_policy(pathological_brute)
        self.assertEqual(policy["maximum_dimension"], 5)
        self.assertEqual(policy["policy"], "pathological_bruteforce_cap")

    def test_06_phase_a_complexity_policy_normal_brute_unchanged(self):
        """Test 6: Phase A remains unchanged for a normal brute solver."""
        normal_brute = (
            "def solve_brute(arr):\n"
            "    total = 0\n"
            "    for x in arr:\n"
            "        total += x\n"
            "    return total\n"
        )
        policy = derive_phase_a_scale_policy(normal_brute)
        self.assertEqual(policy["maximum_dimension"], 8)
        self.assertEqual(policy["policy"], "default_small_scale")

    def test_07_exactly_one_syntax_retry_occurs(self):
        """Test 7: Exactly one syntax retry occurs."""
        blocks = {
            "spec": "Calculate sum of numbers.",
            "solve_opt": "def solve(nums):\n    return sum(nums)",
            "solve_brute": "def solve_brute(nums)\n    return sum(nums)",  # Missing colon SyntaxError
            "test_gen": "def generate_test_cases(seed, scale):\n    return [([1, 2],)]",
        }
        malformed, diag = identify_malformed_component(blocks)
        self.assertEqual(malformed, "solve_brute")

        call_count = 0
        def mock_llm(sys_prompt, user_prompt):
            nonlocal call_count
            call_count += 1
            return "### SOLVE_BRUTE\ndef solve_brute(nums):\n    return sum(nums)", "mock-model", 0.1, 1

        retry_ok, new_blocks, prov, calls = regenerate_syntax_component(
            component_name=malformed,
            blocks=blocks,
            cluster_id="FC_01_MICRO_CORRECTNESS",
            subtype="Type A: sliding-window extrema",
            seed=42,
            llm_caller=mock_llm,
            original_error=diag.error_msg,
        )
        self.assertEqual(call_count, 1)
        self.assertTrue(retry_ok)
        self.assertTrue(prov["retry_succeeded"])
        self.assertEqual(calls, 1)

    def test_08_syntax_failure_after_retry_quarantined(self):
        """Test 8: Syntax failure after the retry enters quarantine."""
        oracle = VerificationOracle(quarantine_dir=self.quarantine_dir)
        blocks = {
            "spec": "Calculate sum of numbers.",
            "solve_opt": "def solve(nums):\n    return sum(nums)",
            "solve_brute": "def solve_brute(nums)\n    invalid python code ::::",
            "test_gen": "def generate_test_cases(seed, scale):\n    return [([1, 2],)]",
        }
        malformed, diag = identify_malformed_component(blocks)

        def mock_failing_llm(sys_prompt, user_prompt):
            # Model returns another syntax error
            return "### SOLVE_BRUTE\ndef solve_brute(nums)\n    still bad syntax", "mock-model", 0.1, 1

        retry_ok, _, prov, _ = regenerate_syntax_component(
            component_name=malformed,
            blocks=blocks,
            cluster_id="FC_01_MICRO_CORRECTNESS",
            subtype="Type A: sliding-window extrema",
            seed=42,
            llm_caller=mock_failing_llm,
            original_error=diag.error_msg,
        )
        self.assertFalse(retry_ok)
        self.assertFalse(prov["retry_succeeded"])

        # Quarantine candidate
        art_id = oracle.quarantine(
            seed=42,
            prompt_hash="hash_test",
            generator_model="mock-model",
            generator_version="v1.0",
            optimized_code=blocks["solve_opt"],
            reference_code=blocks["solve_brute"],
            test_generator_code=blocks["test_gen"],
            quarantine_reason=f"Syntax Failure: {diag.error_category}",
        )
        self.assertTrue(os.path.exists(os.path.join(self.quarantine_dir, f"{art_id}.json")))

    def test_09_successful_syntax_retry_reaches_oracle(self):
        """Test 9: Successful syntax retry reaches the oracle."""
        _skip_if_sandbox_unavailable(self)
        oracle = VerificationOracle(quarantine_dir=self.quarantine_dir)
        blocks = {
            "spec": "Calculate sum of numbers.",
            "solve_opt": "def solve(nums):\n    return sum(nums)",
            "solve_brute": "def solve_brute(nums)\n    broken",
            "test_gen": (
                "import random\n"
                "def generate_test_cases(seed, scale):\n"
                "    random.seed(seed)\n"
                "    return [([1, 2, 3],)]\n"
            ),
        }
        malformed, diag = identify_malformed_component(blocks)

        def mock_fixing_llm(sys_prompt, user_prompt):
            return "### SOLVE_BRUTE\ndef solve_brute(nums):\n    return sum(nums)", "mock-model", 0.1, 1

        retry_ok, fixed_blocks, prov, _ = regenerate_syntax_component(
            component_name=malformed,
            blocks=blocks,
            cluster_id="FC_01_MICRO_CORRECTNESS",
            subtype="Type A: sliding-window extrema",
            seed=42,
            llm_caller=mock_fixing_llm,
            original_error=diag.error_msg,
        )
        self.assertTrue(retry_ok)
        full_code = f"{fixed_blocks['solve_opt']}\n\n{fixed_blocks['solve_brute']}\n\n{fixed_blocks['test_gen']}"
        res = oracle.verify(full_code, seed=42)
        self.assertTrue(res["verified"])

    def test_10_only_malformed_component_regenerated(self):
        """Test 10: Only the malformed component is regenerated."""
        original_spec = "Original immutable spec."
        original_solve_opt = "def solve(arr):\n    return sorted(arr)"
        original_test_gen = "def generate_test_cases(seed, scale):\n    return [([1, 2],)]"
        blocks = {
            "spec": original_spec,
            "solve_opt": original_solve_opt,
            "solve_brute": "def solve_brute(arr)\n    broken",
            "test_gen": original_test_gen,
        }

        def mock_llm(sys_prompt, user_prompt):
            return "### SOLVE_BRUTE\ndef solve_brute(arr):\n    return sorted(arr)", "mock-model", 0.1, 1

        retry_ok, new_blocks, prov, _ = regenerate_syntax_component(
            component_name="solve_brute",
            blocks=blocks,
            cluster_id="FC_01_MICRO_CORRECTNESS",
            subtype="Type A: sliding-window extrema",
            seed=42,
            llm_caller=mock_llm,
            original_error="invalid syntax",
        )
        self.assertTrue(retry_ok)
        self.assertEqual(new_blocks["spec"], original_spec)
        self.assertEqual(new_blocks["solve_opt"], original_solve_opt)
        self.assertEqual(new_blocks["test_gen"], original_test_gen)
        self.assertEqual(new_blocks["solve_brute"], "def solve_brute(arr):\n    return sorted(arr)")

    def test_11_api_call_metrics_count_retries(self):
        """Test 11: API-call metrics count retry calls correctly."""
        m = PipelineMetrics()
        m.record_attempt(subtype="Type A", cluster="FC_01")
        m.record_initial_generation_api_calls(2)
        m.record_syntax_retry_api_calls(1)
        m.record_syntax_retry_success()
        m.record_approved(subtype="Type A", cluster="FC_01")

        snap = m.snapshot()
        self.assertEqual(snap["initial_generation_api_calls"], 2)
        self.assertEqual(snap["syntax_retry_api_calls"], 1)
        self.assertEqual(snap["total_generation_api_calls"], 3)
        self.assertEqual(snap["api_calls"], 3)
        self.assertEqual(snap["syntax_retry_successes"], 1)

    def test_12_targeted_and_uniform_symmetry(self):
        """Test 12: Targeted and uniform use the same new verification gates."""
        import targeted_generation
        import uniform_generation

        # Both modules must import and use the exact same gate functions
        self.assertIs(targeted_generation.check_reference_independence, check_reference_independence)
        self.assertIs(uniform_generation.check_reference_independence, check_reference_independence)
        self.assertIs(targeted_generation.validate_subtype, validate_subtype)
        self.assertIs(uniform_generation.validate_subtype, validate_subtype)
        self.assertIs(targeted_generation.regenerate_syntax_component, regenerate_syntax_component)
        self.assertIs(uniform_generation.regenerate_syntax_component, regenerate_syntax_component)

    def test_13_cross_gate_compound_flow(self):
        """Test 13: Compound flow with syntax retry, reference independence, and subtype gates."""
        # 1. Syntax retry succeeds but reference similarity rejects near-isomorphic code
        blocks = {
            "spec": "Find maximum element.",
            "solve_opt": "def solve(arr):\n    return max(arr)",
            "solve_brute": "def solve_brute(arr)\n    broken",
            "test_gen": "def generate_test_cases(seed, scale):\n    return [([1, 2],)]",
        }
        def mock_llm(sys_p, user_p):
            return "### SOLVE_BRUTE\ndef solve_brute(arr):\n    return max(arr)", "mock-model", 0.1, 1

        retry_ok, new_blocks, _, _ = regenerate_syntax_component(
            component_name="solve_brute",
            blocks=blocks,
            cluster_id="FC_01_MICRO_CORRECTNESS",
            subtype="Type A: sliding-window extrema",
            seed=100,
            llm_caller=mock_llm,
        )
        self.assertTrue(retry_ok)
        ref_ind = check_reference_independence(new_blocks["solve_opt"], new_blocks["solve_brute"])
        self.assertEqual(ref_ind["status"], "REJECT")

        # 2. Reference independent but subtype invalid
        solve_opt = "def solve(arr):\n    return [x for x in arr if x > 0]"
        solve_brute = "def solve_brute(arr):\n    out = []\n    for x in arr:\n        if x > 0: out.append(x)\n    return out"
        st_val = validate_subtype("Type A: sliding-window extrema", "Filter positive numbers", solve_opt)
        self.assertEqual(st_val["status"], "REJECT")

    def test_14_reference_independence_missing_function_rejected(self):
        """Test 14: Missing required solution function is rejected with diagnostic."""
        solve_opt = "def wrong_name(nums):\n    return sum(nums)\n"
        solve_brute = "def solve_brute(nums):\n    return sum(nums)\n"
        res = check_reference_independence(solve_opt, solve_brute)
        self.assertEqual(res["status"], "REJECT")
        self.assertEqual(res["reason"], "required solution function missing")
        self.assertEqual(res["similarity_score"], 1.0)

    def test_15_phase_a_scale_policy_boundaries_and_combinatorial(self):
        """Test 15: Phase A scale policy bounds and combinatorial detection."""
        # Combinatorial itertools detection
        code_itertools = "import itertools\ndef solve_brute(arr):\n    return list(itertools.permutations(arr))"
        pol = derive_phase_a_scale_policy(code_itertools)
        self.assertEqual(pol["policy"], "pathological_bruteforce_cap")
        self.assertEqual(pol["maximum_dimension"], 5)

        # Boundary checks
        pol5 = {"maximum_dimension": 5}
        pol8 = {"maximum_dimension": 8}
        self.assertTrue(case_within_phase_a_policy(([1, 2, 3, 4, 5],), pol5))
        self.assertFalse(case_within_phase_a_policy(([1, 2, 3, 4, 5, 6],), pol5))
        self.assertTrue(case_within_phase_a_policy(([1, 2, 3, 4, 5, 6, 7, 8],), pol8))
        self.assertFalse(case_within_phase_a_policy(([1, 2, 3, 4, 5, 6, 7, 8, 9],), pol8))

    # ------------------------------------------------------------------
    # Tests 16-21: Generator Policy, Symmetry, Ledger, Freeze, Manifest,
    #              and Threshold Calibration Fixture
    # ------------------------------------------------------------------

    def test_16_generator_policy_primary_model_is_declared(self):
        """Test 16: EXPERIMENTAL_GENERATOR_POLICY primary model is gemini-3.6-flash."""
        from targeted_generation import EXPERIMENTAL_GENERATOR_POLICY, _MODEL_PRIORITY
        self.assertEqual(EXPERIMENTAL_GENERATOR_POLICY["primary_model"], "gemini-3.6-flash")
        # Primary model must be first in the priority list
        self.assertEqual(_MODEL_PRIORITY[0], EXPERIMENTAL_GENERATOR_POLICY["primary_model"])

    def test_17_fallback_policy_order_matches_declaration(self):
        """Test 17: _MODEL_PRIORITY follows the declared fallback order."""
        from targeted_generation import EXPERIMENTAL_GENERATOR_POLICY, _MODEL_PRIORITY
        expected = [EXPERIMENTAL_GENERATOR_POLICY["primary_model"]] + list(
            EXPERIMENTAL_GENERATOR_POLICY["fallback_models"]
        )
        self.assertEqual(_MODEL_PRIORITY, expected)

    def test_18_targeted_and_uniform_share_identical_model_policy(self):
        """Test 18: Targeted and uniform use the same EXPERIMENTAL_GENERATOR_POLICY and _MODEL_PRIORITY."""
        from targeted_generation import EXPERIMENTAL_GENERATOR_POLICY as tgt_pol, _MODEL_PRIORITY as tgt_mp
        from uniform_generation import EXPERIMENTAL_GENERATOR_POLICY as uni_pol, _MODEL_PRIORITY as uni_mp
        self.assertIs(tgt_pol, uni_pol)
        self.assertIs(tgt_mp, uni_mp)

    def test_19_ledger_entry_records_generator_model(self):
        """Test 19: Every LedgerEntry records the generator_model field."""
        ledger = ExperimentLedger(db_path=self.db_path, jsonl_path=self.jsonl_path)
        entry = LedgerEntry(
            problem_id="P_MODEL_RECORD_TEST",
            seed=99,
            generator_model="gemini-3.6-flash",
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            code_content="def solve(): pass",
        )
        ledger.record_entry(entry)
        entries = ledger.get_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["generator_model"], "gemini-3.6-flash")

    def test_20_freeze_config_reference_independence_threshold(self):
        """Test 20: The frozen reference-independence threshold is exactly 0.85."""
        from quality_gates import REFERENCE_INDEPENDENCE_THRESHOLD
        from generation_manifest import FROZEN_EXPERIMENT_CONFIG
        self.assertEqual(REFERENCE_INDEPENDENCE_THRESHOLD, 0.85)
        self.assertEqual(FROZEN_EXPERIMENT_CONFIG["reference_independence_threshold"], 0.85)

    def test_21_generation_manifest_records_config_identity(self):
        """Test 21: Generation manifest captures freeze_tag, generator_model, and calibration fixture hash."""
        from generation_manifest import create_generation_manifest
        manifest = create_generation_manifest(output_path=None)
        self.assertIn("freeze_tag", manifest)
        self.assertIn("generator_model", manifest)
        self.assertIn("reference_independence_threshold", manifest)
        self.assertIn("reference_calibration_fixture_hash", manifest)
        self.assertEqual(manifest["reference_independence_threshold"], 0.85)
        self.assertEqual(manifest["reference_calibration_fixture_hash"], "707762ab31720b7c")
        self.assertEqual(manifest["generator_model"], "gemini-3.6-flash")

    def test_22_calibration_fixture_all_assertions_pass(self):
        """Test 22: Pre-experiment calibration fixture passes all expected verdicts at threshold 0.85."""
        import sys
        import os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "phase0_calibration"))
        from reference_fixture import run_calibration_fixture
        report = run_calibration_fixture(threshold=0.85)
        self.assertTrue(
            report["all_passed"],
            f"Calibration fixture failed: "
            f"{report['failed_assertions']} assertion(s) failed out of {report['total_pairs']}. "
            f"Threshold 0.85 is not supported by the fixture."
        )
        # Reject categories must all score >= 0.85 or be identical
        reject_cats = [
            "Class 1: Exact duplicate",
            "Class 2: Identifier/literal-renamed duplicate",
            "Class 3: Superficial formatting/comment variant",
            "Class 4: Same computational strategy independently written",
        ]
        for cat in reject_cats:
            if cat in report["category_summary"]:
                self.assertGreaterEqual(
                    report["category_summary"][cat]["min"], 0.85,
                    f"Category '{cat}' has similarity < 0.85 but expected REJECT."
                )
        # Pass categories must all score < 0.85
        pass_cats = [
            "Class 5: Structurally distinct algorithms",
            "Class 6: Structurally close but genuinely different algorithms",
        ]
        for cat in pass_cats:
            if cat in report["category_summary"]:
                self.assertLess(
                    report["category_summary"][cat]["max"], 0.85,
                    f"Category '{cat}' has similarity >= 0.85 but expected PASS."
                )

    # ------------------------------------------------------------------
    # Tests 23-37: V5-A, V5-B, V5-C, V5-D, Adversarial, and Freeze-V5
    # ------------------------------------------------------------------

    def test_23_phase_a_scale_propagation_and_cap_respect(self):
        """Test 23: Phase A explicit scale cap propagation and test admissibility."""
        _skip_if_sandbox_unavailable(self)
        oracle = VerificationOracle(quarantine_dir=self.quarantine_dir)
        # Pathological brute solver with recursive search triggering cap=5
        code = (
            "def solve(nums):\n"
            "    return sum(nums)\n\n"
            "def solve_brute(nums):\n"
            "    if not nums:\n"
            "        return 0\n"
            "    return nums[0] + solve_brute(nums[1:])\n\n"
            "import random\n"
            "def generate_test_cases(seed, scale, max_small_dimension=8):\n"
            "    random.seed(seed)\n"
            "    if scale == 'small':\n"
            "        bound = min(max_small_dimension, 5)\n"
            "        return [([random.randint(1, 10) for _ in range(bound)],) for _ in range(3)]\n"
            "    else:\n"
            "        return [([random.randint(1, 10) for _ in range(100)],) for _ in range(2)]\n"
        )
        res = oracle.verify(code, seed=42)
        self.assertTrue(res["verified"])
        self.assertEqual(res["phase_a_scale_cap"], 5)
        self.assertGreater(res["phase_a_admissible_case_count"], 0)
        self.assertEqual(res["phase_a_scale_policy"], "pathological_bruteforce_cap")

    def test_24_phase_a_exact_boundary_and_rejection(self):
        """Test 24: Phase A boundary filtering accepts exact cap and rejects cap+1."""
        pol5 = {"maximum_dimension": 5, "policy": "pathological_bruteforce_cap"}
        self.assertTrue(case_within_phase_a_policy(([1, 2, 3, 4, 5],), pol5))
        self.assertFalse(case_within_phase_a_policy(([1, 2, 3, 4, 5, 6],), pol5))

    def test_25_phase_a_deterministic_case_generation(self):
        """Test 25: Phase A case generation is deterministic for fixed seed and cap."""
        import random
        def gen(seed, max_small_dim=5):
            random.seed(seed)
            return [([random.randint(1, 10) for _ in range(random.randint(1, max_small_dim))],) for _ in range(5)]

        cases1 = gen(42, 5)
        cases2 = gen(42, 5)
        self.assertEqual(cases1, cases2)

    def test_26_phase_a_zero_admissible_cases_diagnostic(self):
        """Test 26: Oracle correctly flags zero admissible cases within cap with explicit diagnostic."""
        _skip_if_sandbox_unavailable(self)
        oracle = VerificationOracle(quarantine_dir=self.quarantine_dir)
        # Brute solver is recursive (cap=5), but test generator strictly emits dimension 8
        code = (
            "def solve(nums):\n"
            "    return sum(nums)\n\n"
            "def solve_brute(nums):\n"
            "    if not nums: return 0\n"
            "    return nums[0] + solve_brute(nums[1:])\n\n"
            "import random\n"
            "def generate_test_cases(seed, scale):\n"
            "    random.seed(seed)\n"
            "    if scale == 'small':\n"
            "        return [([1, 2, 3, 4, 5, 6, 7, 8],)]\n"
            "    return [([1]*100,)]\n"
        )
        res = oracle.verify(code, seed=42)
        self.assertFalse(res["verified"])
        self.assertFalse(res["phase_a_pass"])
        self.assertIn("Phase A Scale Policy Rejected", res["reason"])
        diag = res["rejection_diagnostics"]
        self.assertEqual(diag["phase_a_mismatch_type"], "scale_policy_no_admissible_cases")
        self.assertEqual(diag["phase_a_scale_cap"], 5)
        self.assertEqual(diag["phase_a_admissible_case_count"], 0)

    def test_27_phase_b_linear_solution_passes(self):
        """Test 27: Declared N <= 100000 with optimal O(N) solution passes Phase B."""
        from quality_gates import check_constraint_regime_compatibility
        spec = "Given an array of N integers where N <= 100000 and time limit 2.0s, return max element."
        solve_opt = "def solve(nums):\n    m = nums[0]\n    for x in nums:\n        if x > m: m = x\n    return m"
        compat = check_constraint_regime_compatibility(spec, solve_opt)
        self.assertEqual(compat["status"], "PASS")

    def test_28_phase_b_quadratic_rejected_on_large_regime(self):
        """Test 28: Declared N <= 100000 with obvious O(N^2) nested loops is rejected."""
        from quality_gates import check_constraint_regime_compatibility
        spec = "Given an array of N integers where N <= 100000 and time limit 2.0s, find duplicate."
        solve_opt = (
            "def solve(nums):\n"
            "    for i in range(len(nums)):\n"
            "        for j in range(i + 1, len(nums)):\n"
            "            if nums[i] == nums[j]:\n"
            "                return nums[i]\n"
            "    return -1"
        )
        compat = check_constraint_regime_compatibility(spec, solve_opt)
        self.assertEqual(compat["status"], "REJECT")
        self.assertIn("structural scaling incompatibility", compat["reason"])

    def test_29_phase_b_exponential_rejected(self):
        """Test 29: Declared N <= 100000 with branching unmemoized recursion is rejected."""
        from quality_gates import check_constraint_regime_compatibility
        spec = "Given N <= 100000, compute recursive fibonacci sequence."
        solve_opt = (
            "def solve(n):\n"
            "    if n <= 1: return n\n"
            "    return solve(n - 1) + solve(n - 2)"
        )
        compat = check_constraint_regime_compatibility(spec, solve_opt)
        self.assertEqual(compat["status"], "REJECT")

    def test_30_phase_b_quadratic_permitted_on_small_regime(self):
        """Test 30: Declared N <= 500 with O(N^2) solution is permitted and passes."""
        from quality_gates import check_constraint_regime_compatibility
        spec = "Given an array of length N <= 500, count all pairs with sum S."
        solve_opt = (
            "def solve(nums, s):\n"
            "    count = 0\n"
            "    for i in range(len(nums)):\n"
            "        for j in range(i + 1, len(nums)):\n"
            "            if nums[i] + nums[j] == s:\n"
            "                count += 1\n"
            "    return count"
        )
        compat = check_constraint_regime_compatibility(spec, solve_opt)
        self.assertEqual(compat["status"], "PASS")
        self.assertIn("compatible with declared small constraint regime", compat["reason"])

    def test_31_phase_b_nested_loops_over_small_independent_dimension_permitted(self):
        """Test 31: Nested loops over small independent bounds (e.g. range(26)) pass on large N."""
        from quality_gates import check_constraint_regime_compatibility
        spec = "Given a string of length N <= 100000, count distinct character frequencies."
        solve_opt = (
            "def solve(s):\n"
            "    ans = 0\n"
            "    for ch in s:\n"
            "        for bit in range(26):\n"
            "            if ord(ch) - 97 == bit:\n"
            "                ans += 1\n"
            "    return ans"
        )
        compat = check_constraint_regime_compatibility(spec, solve_opt)
        self.assertEqual(compat["status"], "PASS")

    def test_32_api_error_classification_and_metrics(self):
        """Test 32: API error classification isolates infrastructure events from candidate quality."""
        from targeted_generation import classify_api_error

        # 429 rate limit
        err_cat, reason = classify_api_error(Exception("429 Too Many Requests: Rate limit exceeded"))
        self.assertEqual(err_cat, "rate_limit")

        # Quota exhaustion
        err_cat, reason = classify_api_error(Exception("RESOURCE_EXHAUSTED: quota exceeded for current project"))
        self.assertEqual(err_cat, "quota_exhaustion")

        # Transient 503
        err_cat, reason = classify_api_error(Exception("503 Service Unavailable"))
        self.assertEqual(err_cat, "transient_server_failure")

        # Metrics recording
        m = PipelineMetrics()
        m.record_attempt(cluster="FC_01")
        m.record_api_event("rate_limit", reason="429 rate limit")
        m.record_api_event("quota_exhaustion", reason="quota exceeded")
        m.record_api_event("transient_server_failure", reason="503")
        m.record_approved(cluster="FC_01")

        snap = m.snapshot()
        self.assertEqual(snap["api_rate_limit_events"], 1)
        self.assertEqual(snap["api_quota_events"], 1)
        self.assertEqual(snap["api_transient_events"], 1)
        self.assertEqual(snap["approval_rate"], 1.0)  # Approval rate unaffected by infrastructure retries

    def test_33_generator_policy_fallback_reason_recorded(self):
        """Test 33: Generator model fallback logs reason and tracks serving distribution."""
        m = PipelineMetrics()
        m.record_fallback_event(reason="quota_exhaustion: gemini-3.6-flash quota reached")
        m.record_model_serving("gemini-3.1-flash-lite")

        snap = m.snapshot()
        self.assertEqual(snap["api_fallback_events"], 1)
        self.assertEqual(snap["generator_model_counts"]["gemini-3.1-flash-lite"], 1)

    def test_34_ledger_model_distribution_audit(self):
        """Test 34: ExperimentLedger audits generator model exposure and fallback frequency."""
        ledger = ExperimentLedger(db_path=self.db_path, jsonl_path=self.jsonl_path)
        ledger.record_entry(LedgerEntry(problem_id="P1", seed=1, generator_model="gemini-3.6-flash"))
        ledger.record_entry(LedgerEntry(problem_id="P2", seed=2, generator_model="gemini-3.1-flash-lite"))
        ledger.record_entry(LedgerEntry(problem_id="P3", seed=3, generator_model="gemini-3.6-flash"))

        audit = ledger.get_generator_model_distribution()
        self.assertEqual(audit["total_entries"], 3)
        self.assertEqual(audit["primary_count"], 2)
        self.assertEqual(audit["fallback_count"], 1)
        self.assertAlmostEqual(audit["fallback_frequency"], 1.0 / 3.0)

    def test_35_empirical_difficulty_audit_and_edge_cases(self):
        """Test 35: Mathematical audit of empirical difficulty on mocked pass rates."""
        # 1. Formula: empirical_difficulty = 1.0 - base_pass10
        # Pass@1 = 0.0 -> Pass@10 = 0.0 -> diff = 1.0
        passes = 0
        pass1 = passes / 10
        pass10 = 1.0 if passes > 0 else 0.0
        diff = 1.0 - pass10
        self.assertEqual(pass1, 0.0)
        self.assertEqual(pass10, 0.0)
        self.assertEqual(diff, 1.0)

        # Pass@1 = 0.5 -> Pass@10 = 1.0 -> diff = 0.0
        passes = 5
        pass1 = passes / 10
        pass10 = 1.0 if passes > 0 else 0.0
        diff = 1.0 - pass10
        self.assertEqual(pass1, 0.5)
        self.assertEqual(pass10, 1.0)
        self.assertEqual(diff, 0.0)

        # Pass@1 = 1.0 -> Pass@10 = 1.0 -> diff = 0.0
        passes = 10
        pass1 = passes / 10
        pass10 = 1.0 if passes > 0 else 0.0
        diff = 1.0 - pass10
        self.assertEqual(pass1, 1.0)
        self.assertEqual(pass10, 1.0)
        self.assertEqual(diff, 0.0)

    def test_36_freeze_v7_tag_and_manifest_identity(self):
        """Test 36: Freeze tag is phase0-experiment-freeze-v7 in manifest and config."""
        from generation_manifest import FROZEN_EXPERIMENT_CONFIG, create_generation_manifest
        from generation_manifest import load_yaml_config

        self.assertEqual(FROZEN_EXPERIMENT_CONFIG["freeze_tag"], "phase0-experiment-freeze-v7")
        manifest = create_generation_manifest(output_path=None)
        self.assertEqual(manifest["freeze_tag"], "phase0-experiment-freeze-v7")
        cfg = load_yaml_config()
        self.assertEqual(cfg["generation_configuration"]["freeze_tag"], "phase0-experiment-freeze-v7")

    def test_37_adversarial_hidden_loops_and_misleading_comments(self):
        """Test 37: Misleading comments cannot hide dominant nested loops over large regimes."""
        from quality_gates import check_constraint_regime_compatibility
        spec = "Given an array of N numbers with N <= 100000. Time limit 2.0s."
        solve_opt = (
            "# Time Complexity: O(N) linear time\n"
            "# Space Complexity: O(1)\n"
            "def solve(nums):\n"
            "    # This is a linear algorithm\n"
            "    for i in range(len(nums)):\n"
            "        for j in range(len(nums)):\n"
            "            if nums[i] == nums[j]:\n"
            "                pass\n"
            "    return len(nums)\n"
        )
        compat = check_constraint_regime_compatibility(spec, solve_opt)
        self.assertEqual(compat["status"], "REJECT")
        self.assertIn("structural scaling incompatibility", compat["reason"])

    def test_38_base_model_prober_contract(self):
        """Test 38: BaseModelProber defines frozen Qwen-2.5-1.5B policy with immutable hash."""
        from base_model_prober import (
            BASE_MODEL_ID,
            PROBING_POLICY,
            _PROBING_POLICY_HASH,
            ProbingResult,
            BaseModelProber,
        )

        self.assertEqual(BASE_MODEL_ID, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(PROBING_POLICY["k_samples"], 10)
        self.assertEqual(PROBING_POLICY["temperature_pass1"], 0.0)
        self.assertEqual(PROBING_POLICY["temperature_pass10"], 0.8)
        self.assertTrue(len(_PROBING_POLICY_HASH) == 16)

        _skip_if_sandbox_unavailable(self)

        # Verify candidate execution engine inside prober
        solve_code = "def solve(nums):\n    return sorted(nums)\n"
        brute_code = "def solve_brute(nums):\n    return sorted(nums)\n"
        tgen_code = (
            "import random\n"
            "def generate_test_cases(seed, scale, max_small_dimension=8):\n"
            "    random.seed(seed)\n"
            "    return [([random.randint(-10, 10) for _ in range(5)],)]\n"
        )
        passed, exc, err, elapsed, mem = BaseModelProber._execute_candidate(
            solve_code, tgen_code, brute_code, seed=42
        )
        self.assertTrue(passed)
        self.assertEqual(exc, "")

        # Verify failing candidate detection
        failing_solve = "def solve(nums):\n    return nums\n"
        passed_f, exc_f, err_f, elapsed_f, mem_f = BaseModelProber._execute_candidate(
            failing_solve, tgen_code, brute_code, seed=42
        )
        self.assertFalse(passed_f)
        self.assertEqual(exc_f, "MismatchError")

    def test_39_cluster_subtype_compatibility_policy_enforcement(self):
        """Test 39: SubtypeScheduler enforces CLUSTER_SUBTYPE_COMPATIBILITY and rejects semantic drift."""
        from targeted_generation import (
            CLUSTER_SUBTYPE_COMPATIBILITY,
            SUBTYPES,
            SubtypeScheduler,
        )

        # All declared clusters have non-empty compatible subtype lists
        for cluster_id, compatible in CLUSTER_SUBTYPE_COMPATIBILITY.items():
            self.assertGreater(len(compatible), 0)
            for st in compatible:
                self.assertIn(st, SUBTYPES)

        # Scheduler must select only compatible subtypes for a cluster
        scheduler = SubtypeScheduler(subtypes=SUBTYPES)
        ledger_dist = {st: 0 for st in SUBTYPES}
        for seed_idx in range(20):
            selected = scheduler.select(
                ledger_dist=ledger_dist,
                seed=1000 + seed_idx,
                cluster_id="FC_02_SCALE_DIVERGENCE",
            )
            self.assertIn(
                selected,
                CLUSTER_SUBTYPE_COMPATIBILITY["FC_02_SCALE_DIVERGENCE"],
                f"Scheduler selected incompatible subtype '{selected}' for FC_02",
            )

        # Scheduler must raise ValueError if cluster_id is unknown
        with self.assertRaises(ValueError):
            scheduler.select(
                ledger_dist=ledger_dist,
                seed=1000,
                cluster_id="FC_NON_EXISTENT",
            )

    def test_40_ledger_v6_target_attribution_schema(self):
        """Test 40: LedgerEntry V6 fields and SQLite migration/query support."""
        from experiment_ledger import ExperimentLedger, LedgerEntry

        db_path = os.path.join(self.test_dir, "test_v6_ledger.db")
        jsonl_path = os.path.join(self.test_dir, "test_v6_ledger.jsonl")
        ledger = ExperimentLedger(db_path=db_path, jsonl_path=jsonl_path)

        entry_validated = LedgerEntry(
            problem_id="PROB_V6_001",
            seed=1001,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="VALIDATED",
            target_evidence='{"exception_type": "MismatchError"}',
            probe_result_hash="abc123def4567890",
            generator_policy="EXPERIMENTAL_GENERATOR_POLICY",
            fallback_used=False,
            fallback_reason="",
            base_pass1=0.0,
            base_pass10=0.0,
            empirical_difficulty=1.0,
        )
        ledger.record_entry(entry_validated)

        entry_unverified = LedgerEntry(
            problem_id="PROB_V6_002",
            seed=1002,
            target_failure_cluster="FC_02_SCALE_DIVERGENCE",
            monotonic_queue_subtype="Type B: bounded-transition DP",
            target_validation_status="UNVERIFIED",
            target_evidence="{}",
            probe_result_hash="",
            generator_policy="EXPERIMENTAL_GENERATOR_POLICY",
            fallback_used=True,
            fallback_reason="quota_exhaustion: 429",
            base_pass1=1.0,
            base_pass10=1.0,
            empirical_difficulty=0.0,
        )
        ledger.record_entry(entry_unverified)

        summary = ledger.get_target_validation_summary()
        self.assertEqual(summary["total_entries"], 2)
        self.assertEqual(summary["validation_counts"]["VALIDATED"], 1)
        self.assertEqual(summary["validation_counts"]["UNVERIFIED"], 1)
        self.assertAlmostEqual(summary["validated_fraction"], 0.5)

        gen_dist = ledger.get_generator_model_distribution()
        self.assertEqual(gen_dist["total_entries"], 2)
        self.assertEqual(gen_dist["primary_count"], 1)
        self.assertEqual(gen_dist["fallback_count"], 1)

    def test_41_fallback_policy_accounting(self):
        """Test 41: Fallback models are tracked in ledger without silently mutating primary status."""
        from experiment_ledger import ExperimentLedger, LedgerEntry

        db_path = os.path.join(self.test_dir, "test_fb.db")
        jsonl_path = os.path.join(self.test_dir, "test_fb.jsonl")
        ledger = ExperimentLedger(db_path=db_path, jsonl_path=jsonl_path)

        entry = LedgerEntry(
            problem_id="PROB_FB_001",
            seed=2001,
            generator_model="gemini-3.1-flash-lite",
            generator_version="v1.0",
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="VALIDATED",
            generator_policy="EXPERIMENTAL_GENERATOR_POLICY",
            fallback_used=True,
            fallback_reason="quota_exhaustion: ResourceExhausted: rate limit exceeded",
        )
        ledger.record_entry(entry)

        entries = ledger.get_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["generator_model"], "gemini-3.1-flash-lite")
        self.assertEqual(
            entries[0]["fallback_reason"],
            "quota_exhaustion: ResourceExhausted: rate limit exceeded",
        )

    def test_42_primary_targeted_eligibility_validated(self):
        """Test 42: Targeted candidate with valid probe, oracle pass, dedup pass, and primary generator is PRIMARY_ELIGIBLE."""
        from quality_gates import check_primary_targeted_eligibility
        from experiment_ledger import LedgerEntry

        entry = LedgerEntry(
            problem_id="PROB_TGT_VALID_001",
            seed=1001,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="VALIDATED",
            target_evidence='{"exception_type": "MismatchError", "error_msg": "Phase A Mismatch"}',
            probe_result_hash="abc123hash000000",
            generator_model="gemini-3.6-flash",
            generator_model_pass1="gemini-3.6-flash",
            generator_model_pass2="gemini-3.6-flash",
            generator_policy="EXPERIMENTAL_GENERATOR_POLICY",
            fallback_used=False,
            ast_hash="ast_hash_valid",
            similarity_score=0.10,
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
        )
        res = check_primary_targeted_eligibility(entry)
        self.assertTrue(res["is_primary"])
        self.assertEqual(res["status"], "PRIMARY_ELIGIBLE")
        self.assertEqual(len(res["reasons"]), 0)

    def test_43_primary_targeted_eligibility_rejected_if_unverified(self):
        """Test 43: Targeted candidate with UNVERIFIED status is rejected from primary dataset."""
        from quality_gates import check_primary_targeted_eligibility
        from experiment_ledger import LedgerEntry

        entry = LedgerEntry(
            problem_id="PROB_TGT_UNVER_001",
            seed=1002,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="UNVERIFIED",
            target_evidence="{}",
            probe_result_hash="",
            generator_model="gemini-3.6-flash",
            generator_policy="EXPERIMENTAL_GENERATOR_POLICY",
            fallback_used=False,
            ast_hash="ast_hash_valid",
            similarity_score=0.10,
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
        )
        res = check_primary_targeted_eligibility(entry)
        self.assertFalse(res["is_primary"])
        self.assertEqual(res["status"], "AUXILIARY_NON_PRIMARY")
        self.assertTrue(any("VALIDATED" in r for r in res["reasons"]))

    def test_44_primary_targeted_eligibility_fallback_rejected(self):
        """Test 44: Candidate generated via fallback in either pass cannot enter primary dataset."""
        from quality_gates import check_primary_targeted_eligibility
        from experiment_ledger import LedgerEntry

        # Pass 1 primary, Pass 2 fallback
        entry_p2_fb = LedgerEntry(
            problem_id="PROB_TGT_FB2_001",
            seed=1003,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="VALIDATED",
            target_evidence='{"exception_type": "MismatchError"}',
            probe_result_hash="probe_hash_001",
            generator_model="gemini-3.6-flash+gemini-3.1-flash-lite",
            generator_model_pass1="gemini-3.6-flash",
            generator_model_pass2="gemini-3.1-flash-lite",
            generator_policy="EXPERIMENTAL_GENERATOR_POLICY",
            fallback_used=True,
            fallback_used_pass1=False,
            fallback_used_pass2=True,
            ast_hash="ast_hash_valid",
            similarity_score=0.10,
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
        )
        res = check_primary_targeted_eligibility(entry_p2_fb)
        self.assertFalse(res["is_primary"])
        self.assertEqual(res["status"], "AUXILIARY_NON_PRIMARY")
        self.assertTrue(any("fallback" in r.lower() for r in res["reasons"]))

    def test_45_primary_uniform_eligibility_valid(self):
        """Test 45: Uniform control candidate is PRIMARY_ELIGIBLE without requiring failure target validation."""
        from quality_gates import check_primary_uniform_eligibility
        from experiment_ledger import LedgerEntry

        entry = LedgerEntry(
            problem_id="PROB_UNI_VALID_001",
            seed=5001,
            target_failure_cluster="UNIFORM_CONTROL",
            monotonic_queue_subtype="Type B: bounded-transition DP",
            target_validation_status="NOT_APPLICABLE",
            target_evidence="{}",
            probe_result_hash="probe_hash_uni_001",
            generator_model="gemini-3.6-flash",
            generator_model_pass1="gemini-3.6-flash",
            generator_model_pass2="gemini-3.6-flash",
            generator_policy="EXPERIMENTAL_GENERATOR_POLICY",
            fallback_used=False,
            ast_hash="ast_hash_valid",
            similarity_score=0.10,
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
        )
        res = check_primary_uniform_eligibility(entry)
        self.assertTrue(res["is_primary"])
        self.assertEqual(res["status"], "PRIMARY_ELIGIBLE")

    def test_46_primary_uniform_eligibility_rejects_fallback(self):
        """Test 46: Uniform control candidate generated with fallback is rejected from primary dataset."""
        from quality_gates import check_primary_uniform_eligibility
        from experiment_ledger import LedgerEntry

        entry = LedgerEntry(
            problem_id="PROB_UNI_FB_001",
            seed=5002,
            target_failure_cluster="UNIFORM_CONTROL",
            monotonic_queue_subtype="Type B: bounded-transition DP",
            target_validation_status="NOT_APPLICABLE",
            target_evidence="{}",
            probe_result_hash="probe_hash_uni_002",
            generator_model="gemini-3.1-flash-lite",
            generator_policy="EXPERIMENTAL_GENERATOR_POLICY",
            fallback_used=True,
            fallback_used_pass1=True,
            ast_hash="ast_hash_valid",
            similarity_score=0.10,
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
        )
        res = check_primary_uniform_eligibility(entry)
        self.assertFalse(res["is_primary"])
        self.assertEqual(res["status"], "AUXILIARY_NON_PRIMARY")

    def test_47_cluster_behavior_prompts_completeness(self):
        """Test 47: Every canonical failure cluster in CLUSTER_MAP has a deterministic behavioral prompt."""
        from failure_mapper import CLUSTER_MAP
        from targeted_generation import CLUSTER_BEHAVIOR_PROMPTS

        for cat, cluster_id in CLUSTER_MAP.items():
            self.assertIn(
                cluster_id,
                CLUSTER_BEHAVIOR_PROMPTS,
                f"Cluster '{cluster_id}' missing in CLUSTER_BEHAVIOR_PROMPTS",
            )
            desc = CLUSTER_BEHAVIOR_PROMPTS[cluster_id]
            self.assertTrue(len(desc) > 20, f"Prompt for '{cluster_id}' is empty or too short")

    def test_48_semantic_drift_prevention_fc03_subtype_rejection(self):
        """Test 48: SubtypeScheduler and CLUSTER_SUBTYPE_COMPATIBILITY strictly forbid incompatible subtypes for FC_03."""
        from targeted_generation import CLUSTER_SUBTYPE_COMPATIBILITY, SubtypeScheduler, SUBTYPES

        fc03_allowed = CLUSTER_SUBTYPE_COMPATIBILITY["FC_03_TERMINATION"]
        # Type A and Type B are NOT allowed for FC_03
        self.assertNotIn("Type A: sliding-window extrema", fc03_allowed)
        self.assertNotIn("Type B: bounded-transition DP", fc03_allowed)
        # Type C is allowed
        self.assertIn("Type C: prefix-sum deque optimization", fc03_allowed)

        scheduler = SubtypeScheduler(subtypes=SUBTYPES)
        # Test that select() only returns allowed subtypes for FC_03
        for seed in range(20):
            chosen = scheduler.select(ledger_dist={}, seed=seed, cluster_id="FC_03_TERMINATION")
            self.assertIn(
                chosen,
                fc03_allowed,
                f"Scheduler selected incompatible subtype '{chosen}' for FC_03_TERMINATION",
            )

    def test_49_common_domain_support_symmetry(self):
        """Test 49: Targeted and uniform pipelines share identical domain support taxonomy."""
        import targeted_generation
        import uniform_generation

        self.assertEqual(targeted_generation.SUBTYPES, uniform_generation.SUBTYPES)
        self.assertEqual(len(targeted_generation.SUBTYPES), 6)

    def test_50_historical_artifacts_not_in_primary_query(self):
        """Test 50: get_primary_entries() only returns entries with PRIMARY_ELIGIBLE status."""
        from experiment_ledger import ExperimentLedger, LedgerEntry

        db_path = os.path.join(self.test_dir, "test_primary_filter.db")
        jsonl_path = os.path.join(self.test_dir, "test_primary_filter.jsonl")
        ledger = ExperimentLedger(db_path=db_path, jsonl_path=jsonl_path)

        # 1. Primary eligible entry
        entry1 = LedgerEntry(
            problem_id="PROB_PRIM_001",
            seed=3001,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="VALIDATED",
            target_evidence='{"exception_type": "MismatchError"}',
            probe_result_hash="hash_prim_001",
            generator_model="gemini-3.6-flash",
            fallback_used=False,
            primary_eligibility_status="PRIMARY_ELIGIBLE",
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
            ast_hash="ast1",
        )
        ledger.record_entry(entry1)

        # 2. Auxiliary / legacy entry
        entry2 = LedgerEntry(
            problem_id="PROB_AUX_002",
            seed=3002,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="UNVERIFIED",
            probe_result_hash="",
            generator_model="gemini-3.1-flash-lite",
            fallback_used=True,
            primary_eligibility_status="AUXILIARY_NON_PRIMARY",
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
            ast_hash="ast2",
        )
        ledger.record_entry(entry2)

        all_entries = ledger.get_entries()
        primary_entries = ledger.get_primary_entries()

        self.assertEqual(len(all_entries), 2)
        self.assertEqual(len(primary_entries), 1)
        self.assertEqual(primary_entries[0]["problem_id"], "PROB_PRIM_001")

    def test_51_probe_hash_cross_referencing(self):
        """Test 51: ProbingResult SHA-256 hash deterministically identifies probe output record."""
        import hashlib, json
        from base_model_prober import ProbingResult

        res = ProbingResult(
            problem_id="PROB_TEST_HASH",
            base_model_id="Qwen/Qwen2.5-1.5B-Instruct",
            probing_policy_version="v1.0_qwen25_1.5b_instruct",
            probing_policy_hash="policy_hash_001",
            probe_timestamp=1787770000.0,
            probe_seeds=[101, 102],
            pass1=0.0,
            pass10=0.0,
            empirical_difficulty=1.0,
            failure_cluster_id="FC_01_MICRO_CORRECTNESS",
            failure_category="CORRECTNESS_FAILURE_MICRO",
            failure_evidence={"exception_type": "MismatchError", "error_msg": "Phase A Mismatch"},
            tokenizer_vocab_size=151936,
            tokenizer_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
        )
        json_blob = json.dumps(res.to_dict(), sort_keys=True)
        probe_hash = hashlib.sha256(json_blob.encode()).hexdigest()[:16]

        self.assertEqual(len(probe_hash), 16)
        # Verify hash changes if failure evidence changes
        res2 = ProbingResult(
            problem_id="PROB_TEST_HASH",
            base_model_id="Qwen/Qwen2.5-1.5B-Instruct",
            probing_policy_version="v1.0_qwen25_1.5b_instruct",
            probing_policy_hash="policy_hash_001",
            probe_timestamp=1787770000.0,
            probe_seeds=[101, 102],
            pass1=0.0,
            pass10=0.0,
            empirical_difficulty=1.0,
            failure_cluster_id="FC_02_SCALE_DIVERGENCE",
            failure_category="SCALE_DIVERGENCE",
            failure_evidence={"exception_type": "TimeoutError", "error_msg": "Timed out on large scale"},
            tokenizer_vocab_size=151936,
            tokenizer_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
        )
        json_blob2 = json.dumps(res2.to_dict(), sort_keys=True)
        probe_hash2 = hashlib.sha256(json_blob2.encode()).hexdigest()[:16]
        self.assertNotEqual(probe_hash, probe_hash2)

    def test_52_no_prng_difficulty_on_primary_path(self):
        """Test 52: Active generation paths use BaseModelProber difficulty formula empirical_difficulty = 1.0 - base_pass10."""
        from base_model_prober import PROBING_POLICY

        self.assertEqual(PROBING_POLICY["model_id"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(PROBING_POLICY["k_samples"], 10)
        self.assertEqual(PROBING_POLICY["temperature_pass1"], 0.0)
        self.assertEqual(PROBING_POLICY["temperature_pass10"], 0.8)

    def test_53_local_guard_blocks_qwen_download(self):
        """Test 53: BaseModelProber._ensure_model() raises RuntimeError on local machine without explicit override."""
        import os
        from base_model_prober import BaseModelProber, LOCAL_PROBE_OVERRIDE_ENV

        old_val = os.environ.pop(LOCAL_PROBE_OVERRIDE_ENV, None)
        try:
            prober = BaseModelProber(allow_local_probe=False)
            with self.assertRaises(RuntimeError) as ctx:
                prober._ensure_model()
            self.assertIn("[VGCL LOCAL GUARD]", str(ctx.exception))
            self.assertIn("Base-model probing must be performed on Kaggle", str(ctx.exception))
        finally:
            if old_val is not None:
                os.environ[LOCAL_PROBE_OVERRIDE_ENV] = old_val

    def test_54_local_targeted_generation_creates_manifest_without_qwen(self):
        """Test 54: Local targeted generation exports candidates to manifest with PENDING_PROBE status, without Qwen."""
        _skip_if_sandbox_unavailable(self)
        import json
        from unittest.mock import patch
        from targeted_generation import run_targeted_generation_pipeline
        import targeted_generation

        manifest_path = os.path.join(self.test_dir, "test_v7_probe_manifest.jsonl")
        ledger_db = os.path.join(self.test_dir, "test_local_targeted.db")
        approved_jsonl = os.path.join(self.test_dir, "test_local_approved.jsonl")
        aux_jsonl = os.path.join(self.test_dir, "test_local_aux.jsonl")

        mock_code_blocks = {
            "spec": "Solve sliding window maximum for given array and k.",
            "solve_opt": "def solve(nums, k):\n    import collections\n    d = collections.deque()\n    res = []\n    for i, x in enumerate(nums):\n        while d and d[0] <= i - k: d.popleft()\n        while d and nums[d[-1]] <= x: d.pop()\n        d.append(i)\n        if i >= k - 1: res.append(nums[d[0]])\n    return res\n",
            "solve_brute": "def solve_brute(nums, k):\n    res = []\n    for i in range(len(nums) - k + 1):\n        res.append(max(nums[i:i+k]))\n    return res\n",
            "test_gen": "import random\ndef generate_test_cases(seed, scale):\n    random.seed(seed)\n    return [([1, 3, -1, -3, 5, 3, 6, 7], 3)]\n",
        }
        # Return value: (ok, blocks, m1, m2, latency, api_calls, fb1, fb2, fb_reason1, fb_reason2)
        mock_return = (
            True,
            mock_code_blocks,
            "gemini-3.6-flash",
            "gemini-3.6-flash",
            0.5,
            2,
            False,
            False,
            "",
            "",
        )

        with patch("targeted_generation.generate_targeted_candidate", return_value=mock_return):
            run_targeted_generation_pipeline(
                target_cluster="FC_01_MICRO_CORRECTNESS",
                num_samples=1,
                batch_size=1,
                mode="local",
                probe_manifest_path=manifest_path,
                db_path=ledger_db,
                jsonl_path=approved_jsonl,
                aux_jsonl_path=aux_jsonl,
            )

        self.assertTrue(os.path.exists(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f]
        self.assertEqual(len(lines), 1)
        cand = lines[0]
        self.assertEqual(cand["condition_type"], "TARGETED")
        self.assertEqual(cand["target_failure_cluster"], "FC_01_MICRO_CORRECTNESS")
        self.assertIn("spec", cand)
        self.assertIn("solve_brute", cand)
        self.assertIn("test_gen", cand)

        ledger = ExperimentLedger(db_path=ledger_db, jsonl_path=approved_jsonl, aux_jsonl_path=aux_jsonl)
        entries = ledger.get_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["target_validation_status"], "PENDING_PROBE")
        self.assertEqual(entries[0]["primary_eligibility_status"], "PENDING_KAGGLE_PROBE")
        self.assertIsNone(targeted_generation._base_model_prober)

    def test_55_local_uniform_generation_creates_manifest_without_qwen(self):
        """Test 55: Local uniform generation exports control candidates without targeting or Qwen loading."""
        _skip_if_sandbox_unavailable(self)
        import json
        from unittest.mock import patch
        from uniform_generation import run_uniform_generation_pipeline
        import uniform_generation

        manifest_path = os.path.join(self.test_dir, "test_v7_probe_manifest_uni.jsonl")
        ledger_db = os.path.join(self.test_dir, "test_local_uniform.db")
        approved_jsonl = os.path.join(self.test_dir, "test_local_approved_uni.jsonl")
        aux_jsonl = os.path.join(self.test_dir, "test_local_aux_uni.jsonl")

        mock_code_blocks = {
            "spec": "Solve sliding window maximum for given array and k.",
            "solve_opt": "def solve(nums, k):\n    import collections\n    d = collections.deque()\n    res = []\n    for i, x in enumerate(nums):\n        while d and d[0] <= i - k: d.popleft()\n        while d and nums[d[-1]] <= x: d.pop()\n        d.append(i)\n        if i >= k - 1: res.append(nums[d[0]])\n    return res\n",
            "solve_brute": "def solve_brute(nums, k):\n    res = []\n    for i in range(len(nums) - k + 1):\n        res.append(max(nums[i:i+k]))\n    return res\n",
            "test_gen": "import random\ndef generate_test_cases(seed, scale):\n    random.seed(seed)\n    return [([1, 3, -1, -3, 5, 3, 6, 7], 3)]\n",
        }
        mock_return = (
            True,
            mock_code_blocks,
            "gemini-3.6-flash",
            "gemini-3.6-flash",
            0.5,
            2,
            False,
            False,
            "",
            "",
        )

        with patch("uniform_generation.generate_uniform_candidate", return_value=mock_return):
            run_uniform_generation_pipeline(
                num_samples=1,
                batch_size=1,
                mode="local",
                probe_manifest_path=manifest_path,
                db_path=ledger_db,
                jsonl_path=approved_jsonl,
                aux_jsonl_path=aux_jsonl,
            )

        self.assertTrue(os.path.exists(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f]
        self.assertEqual(len(lines), 1)
        cand = lines[0]
        self.assertEqual(cand["condition_type"], "UNIFORM")
        self.assertEqual(cand["target_failure_cluster"], "UNIFORM_CONTROL")

        ledger = ExperimentLedger(db_path=ledger_db, jsonl_path=approved_jsonl, aux_jsonl_path=aux_jsonl)
        entries = ledger.get_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["target_validation_status"], "NOT_APPLICABLE")
        self.assertEqual(entries[0]["primary_eligibility_status"], "PENDING_KAGGLE_PROBE")
        self.assertIsNone(uniform_generation._base_model_prober)

    def test_56_kaggle_probing_mocked_execution(self):
        """Test 56: Kaggle-side probing reads manifest, executes probe, and produces hashed probe results."""
        import json
        from unittest.mock import MagicMock
        from kaggle_probe import run_kaggle_probing
        from base_model_prober import BaseModelProber, ProbingResult

        manifest_path = os.path.join(self.test_dir, "test_manifest_for_kaggle.jsonl")
        out_path = os.path.join(self.test_dir, "test_kaggle_results.jsonl")

        cand = {
            "problem_id": "VGCL_PROB_KAGGLE_01",
            "condition_type": "TARGETED",
            "target_failure_cluster": "FC_01_MICRO_CORRECTNESS",
            "monotonic_queue_subtype": "Type A: sliding-window extrema",
            "spec": "Spec text",
            "solve_brute": "def solve_brute(x): return x",
            "test_gen": "def generate_test_cases(s, sc): return [(1,)]",
            "seed": 1001,
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(cand) + "\n")

        mock_prober = MagicMock(spec=BaseModelProber)
        mock_prober.probe.return_value = ProbingResult(
            problem_id="VGCL_PROB_KAGGLE_01",
            base_model_id="Qwen/Qwen2.5-1.5B-Instruct",
            probing_policy_version="v1.0_qwen25_1.5b_instruct",
            probing_policy_hash="policy_hash_001",
            probe_timestamp=1787770000.0,
            probe_seeds=[101],
            pass1=0.0,
            pass10=0.0,
            empirical_difficulty=1.0,
            failure_cluster_id="FC_01_MICRO_CORRECTNESS",
            failure_category="CORRECTNESS_FAILURE_MICRO",
            failure_evidence={"exception_type": "MismatchError", "error_msg": "test failure"},
            tokenizer_vocab_size=151936,
            tokenizer_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
        )

        res_summary = run_kaggle_probing(
            manifest_path=manifest_path,
            output_path=out_path,
            prober=mock_prober,
        )
        self.assertEqual(res_summary["total_probed"], 1)
        self.assertEqual(res_summary["validated_count"], 1)

        with open(out_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["problem_id"], "VGCL_PROB_KAGGLE_01")
        self.assertEqual(rec["target_validation_status"], "VALIDATED")
        self.assertTrue(len(rec["probe_result_hash"]) > 0)
        self.assertEqual(rec["base_model_id"], "Qwen/Qwen2.5-1.5B-Instruct")

    def test_57_merge_probe_results_validated_primary(self):
        """Test 57: Valid Kaggle probe result merges into ledger and approves targeted candidate as primary."""
        import json
        import hashlib
        from merge_probe_results import merge_probe_results
        from base_model_prober import _PROBING_POLICY_HASH, BASE_MODEL_ID

        db_path = os.path.join(self.test_dir, "test_merge_prim.db")
        approved_jsonl = os.path.join(self.test_dir, "test_merge_approved.jsonl")
        aux_jsonl = os.path.join(self.test_dir, "test_merge_aux.jsonl")
        probes_path = os.path.join(self.test_dir, "test_merge_probes.jsonl")

        ledger = ExperimentLedger(db_path=db_path, jsonl_path=approved_jsonl, aux_jsonl_path=aux_jsonl)
        entry = LedgerEntry(
            problem_id="PROB_MERGE_001",
            seed=2001,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="PENDING_PROBE",
            target_evidence="{}",
            probe_result_hash="",
            generator_model="gemini-3.6-flash",
            fallback_used=False,
            primary_eligibility_status="PENDING_KAGGLE_PROBE",
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
            ast_hash="ast_merge_1",
            similarity_score=0.15,
        )
        ledger.record_entry(entry)

        raw_probe = {
            "problem_id": "PROB_MERGE_001",
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": "v1.0_qwen25_1.5b_instruct",
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "probe_timestamp": 1787770000.0,
            "probe_seeds": [101],
            "pass1": 0.0,
            "pass10": 0.0,
            "empirical_difficulty": 1.0,
            "failure_cluster_id": "FC_01_MICRO_CORRECTNESS",
            "failure_category": "CORRECTNESS_FAILURE_MICRO",
            "failure_evidence": {"exception_type": "MismatchError", "error_msg": "Phase A mismatch"},
            "tokenizer_vocab_size": 151936,
            "tokenizer_name_or_path": BASE_MODEL_ID,
        }
        probe_hash = hashlib.sha256(json.dumps(raw_probe, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        probe_rec = {
            "problem_id": "PROB_MERGE_001",
            "condition_type": "TARGETED",
            "target_failure_cluster": "FC_01_MICRO_CORRECTNESS",
            "target_validation_status": "VALIDATED",
            "target_evidence": raw_probe["failure_evidence"],
            "base_pass1": 0.0,
            "base_pass10": 0.0,
            "empirical_difficulty": 1.0,
            "probe_result_hash": probe_hash,
            "probe_timestamp": 1787770000.0,
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": "v1.0_qwen25_1.5b_instruct",
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "raw_probe_result": raw_probe,
        }
        with open(probes_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(probe_rec) + "\n")

        summary = merge_probe_results(
            probes_path=probes_path,
            db_path=db_path,
            approved_jsonl=approved_jsonl,
            aux_jsonl=aux_jsonl,
        )
        self.assertEqual(summary["primary_approved"], 1)
        self.assertEqual(summary["auxiliary_routed"], 0)

        entries = ledger.get_primary_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["target_validation_status"], "VALIDATED")
        self.assertEqual(entries[0]["primary_eligibility_status"], "PRIMARY_ELIGIBLE")

    def test_58_merge_probe_results_unverified_auxiliary(self):
        """Test 58: Candidate failing empirical target validation is routed to auxiliary curriculum."""
        import json
        import hashlib
        from merge_probe_results import merge_probe_results
        from base_model_prober import _PROBING_POLICY_HASH, BASE_MODEL_ID

        db_path = os.path.join(self.test_dir, "test_merge_unv.db")
        approved_jsonl = os.path.join(self.test_dir, "test_merge_unv_app.jsonl")
        aux_jsonl = os.path.join(self.test_dir, "test_merge_unv_aux.jsonl")
        probes_path = os.path.join(self.test_dir, "test_merge_unv_probes.jsonl")

        ledger = ExperimentLedger(db_path=db_path, jsonl_path=approved_jsonl, aux_jsonl_path=aux_jsonl)
        entry = LedgerEntry(
            problem_id="PROB_MERGE_UNV_01",
            seed=2002,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="PENDING_PROBE",
            target_evidence="{}",
            probe_result_hash="",
            generator_model="gemini-3.6-flash",
            fallback_used=False,
            primary_eligibility_status="PENDING_KAGGLE_PROBE",
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
            ast_hash="ast_merge_unv",
            similarity_score=0.15,
        )
        ledger.record_entry(entry)

        raw_probe = {
            "problem_id": "PROB_MERGE_UNV_01",
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": "v1.0_qwen25_1.5b_instruct",
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "probe_timestamp": 1787770000.0,
            "probe_seeds": [101],
            "pass1": 0.0,
            "pass10": 0.0,
            "empirical_difficulty": 1.0,
            "failure_cluster_id": "FC_02_SCALE_DIVERGENCE",
            "failure_category": "SCALE_DIVERGENCE",
            "failure_evidence": {"exception_type": "TimeoutError", "error_msg": "Timeout"},
            "tokenizer_vocab_size": 151936,
            "tokenizer_name_or_path": BASE_MODEL_ID,
        }
        probe_hash = hashlib.sha256(json.dumps(raw_probe, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        probe_rec = {
            "problem_id": "PROB_MERGE_UNV_01",
            "condition_type": "TARGETED",
            "target_failure_cluster": "FC_01_MICRO_CORRECTNESS",
            "target_validation_status": "UNVERIFIED",
            "target_evidence": raw_probe["failure_evidence"],
            "base_pass1": 0.0,
            "base_pass10": 0.0,
            "empirical_difficulty": 1.0,
            "probe_result_hash": probe_hash,
            "probe_timestamp": 1787770000.0,
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": "v1.0_qwen25_1.5b_instruct",
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "raw_probe_result": raw_probe,
        }
        with open(probes_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(probe_rec) + "\n")

        summary = merge_probe_results(
            probes_path=probes_path,
            db_path=db_path,
            approved_jsonl=approved_jsonl,
            aux_jsonl=aux_jsonl,
        )
        self.assertEqual(summary["primary_approved"], 0)
        self.assertEqual(summary["auxiliary_routed"], 1)
        self.assertFalse(os.path.exists(approved_jsonl))
        self.assertTrue(os.path.exists(aux_jsonl))

    def test_59_merge_probe_results_rejects_hash_mismatch(self):
        """Test 59: Merging probe results with tampered probe_result_hash raises ValueError."""
        import json
        from merge_probe_results import merge_probe_results
        from base_model_prober import _PROBING_POLICY_HASH, BASE_MODEL_ID

        db_path = os.path.join(self.test_dir, "test_merge_tamper.db")
        probes_path = os.path.join(self.test_dir, "test_merge_tamper_probes.jsonl")

        ledger = ExperimentLedger(db_path=db_path)
        ledger._ensure_tables()

        probe_rec = {
            "problem_id": "PROB_TAMPER_01",
            "condition_type": "TARGETED",
            "target_failure_cluster": "FC_01_MICRO_CORRECTNESS",
            "target_validation_status": "VALIDATED",
            "probe_result_hash": "tampered_fake_hash",
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "raw_probe_result": {"arbitrary": "data"},
        }
        with open(probes_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(probe_rec) + "\n")

        with self.assertRaises(ValueError) as ctx:
            merge_probe_results(probes_path=probes_path, db_path=db_path)
        self.assertIn("Provenance hash mismatch", str(ctx.exception))

    def test_60_merge_probe_results_rejects_unknown_candidate(self):
        """Test 60: Merging probe results for a candidate not in the local ledger raises KeyError."""
        import json
        import hashlib
        from merge_probe_results import merge_probe_results
        from base_model_prober import _PROBING_POLICY_HASH, BASE_MODEL_ID

        db_path = os.path.join(self.test_dir, "test_merge_unknown.db")
        probes_path = os.path.join(self.test_dir, "test_merge_unknown_probes.jsonl")

        ledger = ExperimentLedger(db_path=db_path)
        ledger._ensure_tables()

        raw_probe = {"key": "val"}
        probe_hash = hashlib.sha256(json.dumps(raw_probe, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        probe_rec = {
            "problem_id": "NON_EXISTENT_PROB_999",
            "condition_type": "TARGETED",
            "target_failure_cluster": "FC_01_MICRO_CORRECTNESS",
            "target_validation_status": "VALIDATED",
            "probe_result_hash": probe_hash,
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "raw_probe_result": raw_probe,
        }
        with open(probes_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(probe_rec) + "\n")

        with self.assertRaises(KeyError) as ctx:
            merge_probe_results(probes_path=probes_path, db_path=db_path)
        self.assertIn("NON_EXISTENT_PROB_999", str(ctx.exception))

    def test_61_merge_probe_results_uniform_control(self):
        """Test 61: Uniform control candidate merges to primary without requiring failure cluster targeting."""
        import json
        import hashlib
        from merge_probe_results import merge_probe_results
        from base_model_prober import _PROBING_POLICY_HASH, BASE_MODEL_ID

        db_path = os.path.join(self.test_dir, "test_merge_uni.db")
        approved_jsonl = os.path.join(self.test_dir, "test_merge_uni_app.jsonl")
        aux_jsonl = os.path.join(self.test_dir, "test_merge_uni_aux.jsonl")
        probes_path = os.path.join(self.test_dir, "test_merge_uni_probes.jsonl")

        ledger = ExperimentLedger(db_path=db_path, jsonl_path=approved_jsonl, aux_jsonl_path=aux_jsonl)
        entry = LedgerEntry(
            problem_id="PROB_MERGE_UNI_01",
            seed=4001,
            target_failure_cluster="UNIFORM_CONTROL",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="NOT_APPLICABLE",
            target_evidence="{}",
            probe_result_hash="",
            generator_model="gemini-3.6-flash",
            fallback_used=False,
            primary_eligibility_status="PENDING_KAGGLE_PROBE",
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
            ast_hash="ast_merge_uni",
            similarity_score=0.10,
        )
        ledger.record_entry(entry)

        raw_probe = {
            "problem_id": "PROB_MERGE_UNI_01",
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": "v1.0_qwen25_1.5b_instruct",
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "probe_timestamp": 1787770000.0,
            "probe_seeds": [101],
            "pass1": 0.0,
            "pass10": 0.2,
            "empirical_difficulty": 0.8,
            "failure_cluster_id": "FC_08_UNKNOWN",
            "failure_category": "UNKNOWN_ERROR",
            "failure_evidence": {},
            "tokenizer_vocab_size": 151936,
            "tokenizer_name_or_path": BASE_MODEL_ID,
        }
        probe_hash = hashlib.sha256(json.dumps(raw_probe, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        probe_rec = {
            "problem_id": "PROB_MERGE_UNI_01",
            "condition_type": "UNIFORM",
            "target_failure_cluster": "UNIFORM_CONTROL",
            "target_validation_status": "NOT_APPLICABLE",
            "target_evidence": {},
            "base_pass1": 0.0,
            "base_pass10": 0.2,
            "empirical_difficulty": 0.8,
            "probe_result_hash": probe_hash,
            "probe_timestamp": 1787770000.0,
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": "v1.0_qwen25_1.5b_instruct",
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "raw_probe_result": raw_probe,
        }
        with open(probes_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(probe_rec) + "\n")

        summary = merge_probe_results(
            probes_path=probes_path,
            db_path=db_path,
            approved_jsonl=approved_jsonl,
            aux_jsonl=aux_jsonl,
        )
        self.assertEqual(summary["primary_approved"], 1)
        self.assertEqual(summary["auxiliary_routed"], 0)

        entries = ledger.get_primary_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["target_validation_status"], "NOT_APPLICABLE")
        self.assertEqual(entries[0]["primary_eligibility_status"], "PRIMARY_ELIGIBLE")

    def test_62_fallback_candidate_remains_auxiliary_after_merge(self):
        """Test 62: Fallback-generated candidate remains auxiliary even if empirical probe succeeds."""
        import json
        import hashlib
        from merge_probe_results import merge_probe_results
        from base_model_prober import _PROBING_POLICY_HASH, BASE_MODEL_ID

        db_path = os.path.join(self.test_dir, "test_merge_fb.db")
        approved_jsonl = os.path.join(self.test_dir, "test_merge_fb_app.jsonl")
        aux_jsonl = os.path.join(self.test_dir, "test_merge_fb_aux.jsonl")
        probes_path = os.path.join(self.test_dir, "test_merge_fb_probes.jsonl")

        ledger = ExperimentLedger(db_path=db_path, jsonl_path=approved_jsonl, aux_jsonl_path=aux_jsonl)
        entry = LedgerEntry(
            problem_id="PROB_MERGE_FB_01",
            seed=4002,
            target_failure_cluster="FC_01_MICRO_CORRECTNESS",
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="PENDING_PROBE",
            target_evidence="{}",
            probe_result_hash="",
            generator_model="gemini-3.1-flash-lite",
            fallback_used=True,
            fallback_used_pass1=True,
            fallback_reason="APITimeoutError: Request timed out.",
            primary_eligibility_status="PENDING_KAGGLE_PROBE",
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
            ast_hash="ast_merge_fb",
            similarity_score=0.10,
        )
        ledger.record_entry(entry)

        raw_probe = {
            "problem_id": "PROB_MERGE_FB_01",
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": "v1.0_qwen25_1.5b_instruct",
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "probe_timestamp": 1787770000.0,
            "probe_seeds": [101],
            "pass1": 0.0,
            "pass10": 0.0,
            "empirical_difficulty": 1.0,
            "failure_cluster_id": "FC_01_MICRO_CORRECTNESS",
            "failure_category": "CORRECTNESS_FAILURE_MICRO",
            "failure_evidence": {"exception_type": "MismatchError", "error_msg": "Mismatch"},
            "tokenizer_vocab_size": 151936,
            "tokenizer_name_or_path": BASE_MODEL_ID,
        }
        probe_hash = hashlib.sha256(json.dumps(raw_probe, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        probe_rec = {
            "problem_id": "PROB_MERGE_FB_01",
            "condition_type": "TARGETED",
            "target_failure_cluster": "FC_01_MICRO_CORRECTNESS",
            "target_validation_status": "VALIDATED",
            "target_evidence": raw_probe["failure_evidence"],
            "base_pass1": 0.0,
            "base_pass10": 0.0,
            "empirical_difficulty": 1.0,
            "probe_result_hash": probe_hash,
            "probe_timestamp": 1787770000.0,
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": "v1.0_qwen25_1.5b_instruct",
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "raw_probe_result": raw_probe,
        }
        with open(probes_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(probe_rec) + "\n")

        summary = merge_probe_results(
            probes_path=probes_path,
            db_path=db_path,
            approved_jsonl=approved_jsonl,
            aux_jsonl=aux_jsonl,
        )
        self.assertEqual(summary["primary_approved"], 0)
        self.assertEqual(summary["auxiliary_routed"], 1)
        self.assertFalse(os.path.exists(approved_jsonl))
        self.assertTrue(os.path.exists(aux_jsonl))


class TestStatisticalAnalysisIntegrity(unittest.TestCase):
    """Regression suite for statistical_analysis.py (Findings A, B, C)."""

    def test_01_no_misnamed_permutation_function(self):
        import statistical_analysis
        self.assertFalse(
            hasattr(statistical_analysis, "permutation_test_p_value"),
            "Misnamed normal-approximation function permutation_test_p_value must not exist",
        )

    def test_02_missing_control_endpoint_raises(self):
        from statistical_analysis import VGCLStatisticalAnalyzer
        analyzer = VGCLStatisticalAnalyzer()
        with self.assertRaises(KeyError):
            analyzer.run_full_statistical_audit(
                {"Primary: Pass@1": [0.4, 0.5, 0.6], "Secondary: Pass@10": [0.7, 0.8, 0.9]},
                {"Primary: Pass@1": [0.2, 0.3, 0.4]},
            )

    def test_03_missing_treatment_endpoint_raises(self):
        from statistical_analysis import VGCLStatisticalAnalyzer
        analyzer = VGCLStatisticalAnalyzer()
        with self.assertRaises(KeyError):
            analyzer.run_full_statistical_audit(
                {"Primary: Pass@1": [0.4, 0.5, 0.6]},
                {"Primary: Pass@1": [0.2, 0.3, 0.4], "Secondary: Pass@10": [0.5, 0.6, 0.7]},
            )

    def test_04_unequal_observation_counts(self):
        from statistical_analysis import VGCLStatisticalAnalyzer, welch_t_test
        # Independent Welch t-test supports unequal n >= 2
        t_stat, df, p_val, status = welch_t_test([0.42, 0.45, 0.43, 0.44], [0.15, 0.18, 0.16])
        self.assertEqual(status, "EVALUATED")
        self.assertIsNotNone(t_stat)
        self.assertIsNotNone(df)
        self.assertIsNotNone(p_val)
        self.assertAlmostEqual(df, 3.95931478, places=6)
        self.assertAlmostEqual(p_val, 1.69610705e-5, places=9)

        # Paired design rejects unequal lengths
        paired_analyzer = VGCLStatisticalAnalyzer(design="paired")
        with self.assertRaises(ValueError):
            paired_analyzer.evaluate_endpoint("Primary: Pass@1", [0.4, 0.5, 0.6], [0.1, 0.2])

    def test_05_paired_vs_independent_handling(self):
        from statistical_analysis import VGCLStatisticalAnalyzer
        tgt = [0.45, 0.48, 0.46]
        uni = [0.15, 0.18, 0.17]

        ind_res = VGCLStatisticalAnalyzer(design="independent").evaluate_endpoint("Primary: P", tgt, uni)
        pair_res = VGCLStatisticalAnalyzer(design="paired").evaluate_endpoint("Primary: P", tgt, uni)

        self.assertEqual(ind_res.test_method, "welch_t_test")
        self.assertEqual(pair_res.test_method, "paired_t_test")
        self.assertAlmostEqual(ind_res.degrees_of_freedom, 4.0, places=6)
        self.assertAlmostEqual(pair_res.degrees_of_freedom, 2.0, places=6)
        # Paired differences [0.30, 0.30, 0.29] have very small SD -> much larger |t|
        self.assertAlmostEqual(pair_res.t_statistic, 89.0, places=6)
        self.assertAlmostEqual(pair_res.p_value, 0.0001262228, places=8)

    def test_06_non_finite_and_invalid_values_rejected(self):
        from statistical_analysis import VGCLStatisticalAnalyzer
        analyzer = VGCLStatisticalAnalyzer()
        for bad in ([0.1, float("nan"), 0.3], [0.1, float("inf"), 0.3], [0.1, float("-inf"), 0.3]):
            with self.assertRaises(ValueError):
                analyzer.evaluate_endpoint("Ep", bad, [0.1, 0.2, 0.3])
        for bad_type in ([[0.1, 0.2], [0.3, 0.4]], [True, False, True], ["a", "b"], []):
            with self.assertRaises((ValueError, TypeError)):
                analyzer.evaluate_endpoint("Ep", bad_type, [0.1, 0.2, 0.3])

    def test_07_insufficient_sample_sizes_not_evaluated(self):
        from statistical_analysis import VGCLStatisticalAnalyzer
        analyzer = VGCLStatisticalAnalyzer()
        res = analyzer.evaluate_endpoint("Primary: Pass@1", [0.8], [0.2, 0.3, 0.4])
        self.assertEqual(res.inference_status, "NOT_EVALUATED_INSUFFICIENT_SAMPLES")
        self.assertIsNone(res.p_value)
        self.assertIsNone(res.statistically_significant)
        self.assertIsNone(res.t_statistic)
        self.assertIsNone(res.degrees_of_freedom)
        self.assertIsNone(res.effect_size_cohens_d)
        self.assertAlmostEqual(res.targeted_mean, 0.8)

    def test_08_zero_variance_handled_without_fabrication(self):
        from statistical_analysis import VGCLStatisticalAnalyzer
        analyzer = VGCLStatisticalAnalyzer()
        # Zero variance in both groups (even with different means): inferential test not evaluated
        res_both_zero = analyzer.evaluate_endpoint("Primary: Pass@1", [0.5, 0.5, 0.5], [0.2, 0.2, 0.2])
        self.assertEqual(res_both_zero.inference_status, "NOT_EVALUATED_ZERO_VARIANCE")
        self.assertIsNone(res_both_zero.p_value)
        self.assertIsNone(res_both_zero.statistically_significant)
        self.assertIsNone(res_both_zero.effect_size_cohens_d)
        self.assertAlmostEqual(res_both_zero.absolute_delta, 0.3)

        # Zero variance in one group only: Welch t-test IS well-defined (df = n_y - 1)
        res_one_zero = analyzer.evaluate_endpoint("Primary: Pass@1", [0.5, 0.5, 0.5], [0.1, 0.2, 0.3])
        self.assertEqual(res_one_zero.inference_status, "EVALUATED")
        self.assertAlmostEqual(res_one_zero.degrees_of_freedom, 2.0, places=8)
        self.assertAlmostEqual(res_one_zero.p_value, 0.0350987186, places=7)

    def test_09_known_welch_test_cases_against_reference(self):
        from statistical_analysis import welch_t_test, student_t_two_sided_p_value
        # Independently verified against R / SciPy ttest_ind(equal_var=False)
        t_stat, df, p_val, status = welch_t_test([1.0, 2.0, 3.0, 4.0, 5.0], [2.5, 3.5, 4.5])
        self.assertEqual(status, "EVALUATED")
        self.assertAlmostEqual(t_stat, -0.5477225575, places=8)
        self.assertAlmostEqual(df, 5.8823529412, places=8)
        self.assertAlmostEqual(p_val, 0.6040266914, places=8)

        # Verify Cauchy df=1 exact analytical identity: P(|T_1| >= 1) = 0.5
        self.assertAlmostEqual(student_t_two_sided_p_value(1.0, 1.0), 0.5, places=12)
        # Verify df=2 exact analytical identity: P(|T_2| >= t) = 1 - t / sqrt(t^2 + 2)
        # For t = sqrt(2): 1 - sqrt(2)/2 = 0.2928932188134525
        self.assertAlmostEqual(student_t_two_sided_p_value(math.sqrt(2.0), 2.0), 1.0 - math.sqrt(2.0) / 2.0, places=12)

    def test_10_invalid_endpoint_mappings_rejected(self):
        from statistical_analysis import VGCLStatisticalAnalyzer
        analyzer = VGCLStatisticalAnalyzer()
        for bad_tgt, bad_uni in (
            ({}, {"A": [1.0, 2.0]}),
            ({"A": [1.0, 2.0]}, {}),
            (["not", "a", "dict"], {"A": [1.0, 2.0]}),
            ({"": [1.0, 2.0]}, {"": [1.0, 2.0]}),
        ):
            with self.assertRaises((ValueError, TypeError)):
                analyzer.run_full_statistical_audit(bad_tgt, bad_uni)

    def test_11_multiple_endpoints_and_hierarchy_adjustment(self):
        from statistical_analysis import VGCLStatisticalAnalyzer
        analyzer = VGCLStatisticalAnalyzer(alpha=0.05)
        tgt = {
            "Primary: Cluster Pass@1": [0.45, 0.48, 0.46],
            "Secondary: Overall Pass@1": [0.30, 0.32, 0.31],
            "Secondary: Pass@10": [0.50, 0.55, 0.52],
        }
        uni = {
            "Primary: Cluster Pass@1": [0.15, 0.18, 0.16],
            "Secondary: Overall Pass@1": [0.25, 0.27, 0.26],
            "Secondary: Pass@10": [0.48, 0.50, 0.49],
        }
        report = analyzer.run_full_statistical_audit(tgt, uni)
        self.assertEqual(report["Primary: Cluster Pass@1"]["endpoint_tier"], "PRIMARY")
        self.assertEqual(report["Secondary: Overall Pass@1"]["endpoint_tier"], "SECONDARY")
        self.assertEqual(report["Secondary: Pass@10"]["endpoint_tier"], "SECONDARY")
        # Single primary endpoint: adjusted == unadjusted
        self.assertAlmostEqual(
            report["Primary: Cluster Pass@1"]["p_value_adjusted"],
            report["Primary: Cluster Pass@1"]["p_value"],
            places=12,
        )
        # Two secondary endpoints: Holm-Bonferroni adjusts smaller p by *2
        p_sec1 = report["Secondary: Overall Pass@1"]["p_value"]
        p_sec2 = report["Secondary: Pass@10"]["p_value"]
        self.assertLess(p_sec1, p_sec2)
        self.assertAlmostEqual(report["Secondary: Overall Pass@1"]["p_value_adjusted"], min(1.0, p_sec1 * 2.0), places=12)
        self.assertAlmostEqual(report["Secondary: Pass@10"]["p_value_adjusted"], min(1.0, p_sec2), places=12)

    def test_12_synthetic_demo_cannot_be_marked_empirical(self):
        from statistical_analysis import VGCLStatisticalAnalyzer, _build_synthetic_demo_data
        analyzer = VGCLStatisticalAnalyzer()
        tgt_demo, uni_demo, prov = _build_synthetic_demo_data()
        report = analyzer.run_full_statistical_audit(tgt_demo, uni_demo)
        with self.assertRaises(ValueError):
            analyzer.print_statistical_report(report, is_empirical=True, data_provenance=prov)
        with self.assertRaises(ValueError):
            analyzer.print_statistical_report(report, is_empirical=True)


class TestProbeResultIntegrity(unittest.TestCase):
    """Adversarial regression suite for remote probe-result ingestion and gating."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "probe_sec.db")
        self.approved_jsonl = os.path.join(self.test_dir, "probe_approved.jsonl")
        self.aux_jsonl = os.path.join(self.test_dir, "probe_aux.jsonl")
        self.probes_path = os.path.join(self.test_dir, "probes.jsonl")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _seed_ledger(self, problem_id="PROB_SEC_01", cluster="FC_01_MICRO_CORRECTNESS", fallback=False):
        ledger = ExperimentLedger(
            db_path=self.db_path,
            jsonl_path=self.approved_jsonl,
            aux_jsonl_path=self.aux_jsonl,
        )
        entry = LedgerEntry(
            problem_id=problem_id,
            seed=2001,
            target_failure_cluster=cluster,
            monotonic_queue_subtype="Type A: sliding-window extrema",
            target_validation_status="NOT_APPLICABLE" if cluster == "UNIFORM_CONTROL" else "PENDING_PROBE",
            target_evidence="{}",
            probe_result_hash="",
            generator_model="gemini-3.1-flash-lite" if fallback else "gemini-3.6-flash",
            generator_model_pass1="gemini-3.1-flash-lite" if fallback else "gemini-3.6-flash",
            generator_model_pass2="gemini-3.6-flash",
            fallback_used=fallback,
            fallback_used_pass1=fallback,
            primary_eligibility_status="AUXILIARY_NON_PRIMARY" if fallback else "PENDING_KAGGLE_PROBE",
            phase_a_pass_count=20,
            phase_b_pass=True,
            verification_status="APPROVED",
            ast_hash=f"ast_{problem_id}",
            similarity_score=0.10,
        )
        ledger.record_entry(entry)
        return ledger

    def _make_raw_probe(self, problem_id="PROB_SEC_01", cluster="FC_01_MICRO_CORRECTNESS", **overrides):
        from base_model_prober import BASE_MODEL_ID, PROBING_POLICY, _PROBING_POLICY_HASH
        raw = {
            "problem_id": problem_id,
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": PROBING_POLICY["policy_version"],
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "probe_timestamp": 1787770000.0,
            "probe_seeds": [101, 102],
            "pass1": 0.0,
            "pass10": 0.0,
            "empirical_difficulty": 1.0,
            "failure_cluster_id": cluster,
            "failure_category": "CORRECTNESS_FAILURE_MICRO" if cluster == "FC_01_MICRO_CORRECTNESS" else "SCALE_DIVERGENCE",
            "failure_evidence": {
                "exception_type": "MismatchError",
                "error_msg": "Phase A mismatch",
                "execution_time_s": 0.02,
                "memory_usage_mb": 12.0,
                "small_scale_passed": False,
                "large_scale_failed": False,
            },
            "tokenizer_vocab_size": 151936,
            "tokenizer_name_or_path": BASE_MODEL_ID,
        }
        raw.update(overrides)
        return raw

    def _make_outer_record(self, raw_probe, condition="TARGETED", target_cluster="FC_01_MICRO_CORRECTNESS", val_status="VALIDATED", **overrides):
        import hashlib, json
        from base_model_prober import BASE_MODEL_ID, PROBING_POLICY, _PROBING_POLICY_HASH
        probe_hash = hashlib.sha256(json.dumps(raw_probe, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        rec = {
            "problem_id": raw_probe["problem_id"],
            "condition_type": condition,
            "target_failure_cluster": target_cluster,
            "monotonic_queue_subtype": "Type A: sliding-window extrema",
            "target_validation_status": val_status,
            "target_evidence": raw_probe["failure_evidence"],
            "base_pass1": raw_probe["pass1"],
            "base_pass10": raw_probe["pass10"],
            "empirical_difficulty": raw_probe["empirical_difficulty"],
            "probe_result_hash": probe_hash,
            "probe_timestamp": raw_probe["probe_timestamp"],
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": PROBING_POLICY["policy_version"],
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "raw_probe_result": raw_probe,
        }
        rec.update(overrides)
        return rec

    def _write_and_merge(self, records):
        import json
        from merge_probe_results import merge_probe_results
        with open(self.probes_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        return merge_probe_results(
            probes_path=self.probes_path,
            db_path=self.db_path,
            approved_jsonl=self.approved_jsonl,
            aux_jsonl=self.aux_jsonl,
        )

    def test_01_modified_outer_validation_status_rejected(self):
        ledger = self._seed_ledger()
        raw = self._make_raw_probe(
            failure_cluster_id="FC_02_SCALE_DIVERGENCE",
            failure_category="SCALE_DIVERGENCE",
            failure_evidence={"exception_type": "TimeoutError", "error_msg": "Timeout", "small_scale_passed": True, "large_scale_failed": True},
        )
        # Raw failed in FC_02 (so derived is UNVERIFIED), but outer lies and says VALIDATED
        rec = self._make_outer_record(raw, val_status="VALIDATED")
        with self.assertRaises(ValueError):
            self._write_and_merge([rec])
        self.assertEqual(len(ledger.get_primary_entries()), 0)

    def test_02_modified_outer_evidence_rejected(self):
        ledger = self._seed_ledger()
        raw = self._make_raw_probe()
        rec = self._make_outer_record(raw, target_evidence={"exception_type": "FabricatedError", "error_msg": "fake"})
        with self.assertRaises(ValueError):
            self._write_and_merge([rec])
        self.assertEqual(len(ledger.get_primary_entries()), 0)

    def test_03_modified_outer_pass1_and_pass10_rejected(self):
        ledger = self._seed_ledger()
        raw = self._make_raw_probe(pass1=0.0, pass10=0.0, empirical_difficulty=1.0)
        for bad in ({"base_pass1": 1.0}, {"base_pass10": 1.0}):
            rec = self._make_outer_record(raw, **bad)
            with self.assertRaises(ValueError):
                self._write_and_merge([rec])
        self.assertEqual(len(ledger.get_primary_entries()), 0)

    def test_04_modified_outer_empirical_difficulty_rejected(self):
        ledger = self._seed_ledger()
        raw = self._make_raw_probe(pass1=0.0, pass10=0.0, empirical_difficulty=1.0)
        rec = self._make_outer_record(raw, empirical_difficulty=0.2)
        with self.assertRaises(ValueError):
            self._write_and_merge([rec])
        self.assertEqual(len(ledger.get_primary_entries()), 0)

    def test_05_modified_condition_type_cannot_convert_targeted_to_uniform(self):
        ledger = self._seed_ledger(problem_id="PROB_TGT_CONVERT", cluster="FC_01_MICRO_CORRECTNESS")
        raw = self._make_raw_probe(problem_id="PROB_TGT_CONVERT", failure_cluster_id=None, failure_category=None, failure_evidence={})
        rec = self._make_outer_record(
            raw,
            condition="UNIFORM",
            target_cluster="UNIFORM_CONTROL",
            val_status="NOT_APPLICABLE",
        )
        with self.assertRaises(ValueError):
            self._write_and_merge([rec])
        self.assertEqual(len(ledger.get_primary_entries()), 0)

    def test_06_modified_problem_id_mismatch_rejected(self):
        ledger = self._seed_ledger(problem_id="PROB_A")
        raw = self._make_raw_probe(problem_id="PROB_B")
        rec = self._make_outer_record(raw)
        rec["problem_id"] = "PROB_A"
        with self.assertRaises(ValueError):
            self._write_and_merge([rec])
        self.assertEqual(len(ledger.get_primary_entries()), 0)

    def test_07_missing_raw_probe_payload_rejected(self):
        import hashlib, json
        self._seed_ledger()
        empty_hash = hashlib.sha256(json.dumps({}, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        rec = {
            "problem_id": "PROB_SEC_01",
            "condition_type": "TARGETED",
            "target_failure_cluster": "FC_01_MICRO_CORRECTNESS",
            "target_validation_status": "VALIDATED",
            "target_evidence": {"exception_type": "MismatchError"},
            "probe_result_hash": empty_hash,
            "base_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "probing_policy_hash": self._make_raw_probe()["probing_policy_hash"],
        }
        with self.assertRaises(ValueError):
            self._write_and_merge([rec])

    def test_08_malformed_raw_payload_rejected(self):
        self._seed_ledger()
        # Missing required fields in raw_probe_result even with matching digest
        rec = self._make_outer_record(self._make_raw_probe())
        bad_raw = {"problem_id": "PROB_SEC_01"}
        rec["raw_probe_result"] = bad_raw
        import hashlib, json
        rec["probe_result_hash"] = hashlib.sha256(json.dumps(bad_raw, sort_keys=True).encode()).hexdigest()[:16]
        with self.assertRaises(ValueError):
            self._write_and_merge([rec])

        # Invalid empirical_difficulty != 1.0 - pass10 inside raw_probe_result
        bad_diff_raw = self._make_raw_probe(pass1=0.0, pass10=0.0, empirical_difficulty=0.3)
        with self.assertRaises(ValueError):
            self._write_and_merge([self._make_outer_record(bad_diff_raw)])

    def test_09_invalid_raw_digest_rejected(self):
        self._seed_ledger()
        raw = self._make_raw_probe()
        rec = self._make_outer_record(raw, probe_result_hash="0000000000000000")
        with self.assertRaises(ValueError):
            self._write_and_merge([rec])

    def test_10_wrong_probing_model_rejected(self):
        self._seed_ledger()
        raw_bad_model = self._make_raw_probe(base_model_id="meta-llama/Llama-3-8B")
        with self.assertRaises(ValueError):
            self._write_and_merge([self._make_outer_record(raw_bad_model)])
        raw_bad_tok = self._make_raw_probe(tokenizer_name_or_path="other/tokenizer")
        with self.assertRaises(ValueError):
            self._write_and_merge([self._make_outer_record(raw_bad_tok)])

    def test_11_wrong_probing_policy_rejected(self):
        self._seed_ledger()
        raw_bad_pol = self._make_raw_probe(probing_policy_hash="deadbeefdeadbeef")
        with self.assertRaises(ValueError):
            self._write_and_merge([self._make_outer_record(raw_bad_pol)])
        raw_bad_ver = self._make_raw_probe(probing_policy_version="v0_tampered")
        with self.assertRaises(ValueError):
            self._write_and_merge([self._make_outer_record(raw_bad_ver)])

    def test_12_raw_cluster_inconsistent_with_requested_routes_auxiliary(self):
        ledger = self._seed_ledger(cluster="FC_01_MICRO_CORRECTNESS")
        raw = self._make_raw_probe(
            failure_cluster_id="FC_04_BOUNDS_VIOLATION",
            failure_category="BOUNDS_VIOLATION",
            failure_evidence={"exception_type": "IndexError", "error_msg": "list index out of range"},
        )
        rec = self._make_outer_record(raw, val_status="UNVERIFIED")
        summary = self._write_and_merge([rec])
        self.assertEqual(summary["primary_approved"], 0)
        self.assertEqual(summary["auxiliary_routed"], 1)
        self.assertEqual(len(ledger.get_primary_entries()), 0)

    def test_13_missing_or_contradictory_evidence_rejected(self):
        ledger = self._seed_ledger(cluster="FC_01_MICRO_CORRECTNESS")
        # Empty evidence claiming VALIDATED
        raw_empty = self._make_raw_probe(failure_evidence={})
        with self.assertRaises(ValueError):
            self._write_and_merge([self._make_outer_record(raw_empty)])

        # IndexError classifies as FC_04_BOUNDS_VIOLATION, contradicts FC_01_MICRO_CORRECTNESS
        raw_contra = self._make_raw_probe(
            failure_cluster_id="FC_01_MICRO_CORRECTNESS",
            failure_category="CORRECTNESS_FAILURE_MICRO",
            failure_evidence={
                "exception_type": "IndexError",
                "error_msg": "list index out of range",
                "execution_time_s": 0.01,
                "memory_usage_mb": 10.0,
                "small_scale_passed": False,
                "large_scale_failed": False,
            },
        )
        with self.assertRaises(ValueError):
            self._write_and_merge([self._make_outer_record(raw_contra)])
        self.assertEqual(len(ledger.get_primary_entries()), 0)

    def test_14_duplicate_probe_records_rejected(self):
        self._seed_ledger(problem_id="PROB_DUP_01")
        raw = self._make_raw_probe(problem_id="PROB_DUP_01")
        rec = self._make_outer_record(raw)
        # Duplicate inside single file
        with self.assertRaises(ValueError):
            self._write_and_merge([rec, rec])
        # Valid single merge succeeds, second merge into same DB is rejected
        self._write_and_merge([rec])
        with self.assertRaises(ValueError):
            self._write_and_merge([rec])

    def test_15_valid_targeted_uniform_and_auxiliary_routing(self):
        ledger = self._seed_ledger(problem_id="PROB_T_OK", cluster="FC_01_MICRO_CORRECTNESS")
        self._seed_ledger(problem_id="PROB_U_OK", cluster="UNIFORM_CONTROL")
        self._seed_ledger(problem_id="PROB_A_FB", cluster="FC_01_MICRO_CORRECTNESS", fallback=True)

        rec_t = self._make_outer_record(self._make_raw_probe(problem_id="PROB_T_OK"))
        raw_u = self._make_raw_probe(
            problem_id="PROB_U_OK",
            pass1=0.0,
            pass10=1.0,
            empirical_difficulty=0.0,
            failure_cluster_id=None,
            failure_category=None,
            failure_evidence={},
        )
        rec_u = self._make_outer_record(
            raw_u,
            condition="UNIFORM",
            target_cluster="UNIFORM_CONTROL",
            val_status="NOT_APPLICABLE",
        )
        rec_a = self._make_outer_record(self._make_raw_probe(problem_id="PROB_A_FB"))

        summary = self._write_and_merge([rec_t, rec_u, rec_a])
        self.assertEqual(summary["primary_approved"], 2)
        self.assertEqual(summary["auxiliary_routed"], 1)
        prim_ids = {e["problem_id"] for e in ledger.get_primary_entries()}
        self.assertEqual(prim_ids, {"PROB_T_OK", "PROB_U_OK"})

    def test_16_atomic_batch_validation_prevents_partial_commit(self):
        ledger = self._seed_ledger(problem_id="PROB_BATCH_1")
        self._seed_ledger(problem_id="PROB_BATCH_2")
        rec1 = self._make_outer_record(self._make_raw_probe(problem_id="PROB_BATCH_1"))
        rec2_bad = self._make_outer_record(self._make_raw_probe(problem_id="PROB_BATCH_2"), probe_result_hash="badhash")
        with self.assertRaises(ValueError):
            self._write_and_merge([rec1, rec2_bad])
        self.assertEqual(len(ledger.get_primary_entries()), 0)
        self.assertFalse(os.path.exists(self.approved_jsonl))


class TestSyntaxRetryFallbackIntegrity(unittest.TestCase):
    """Verifies syntax_repair works with 6-tuple _call_llm_paced and tracks retry fallback."""

    def test_six_tuple_llm_caller_and_fallback_tracking(self):
        blocks = {
            "spec": "Return sum.",
            "solve_opt": "def solve(nums):\n    return sum(nums)",
            "solve_brute": "def solve_brute(nums)\n    return sum(nums)",
            "test_gen": "def generate_test_cases(seed, scale): return [([1, 2],)]",
        }

        def mock_paced_6tuple(sys_p, user_p):
            return (
                "### SOLVE_BRUTE\ndef solve_brute(nums):\n    return sum(nums)",
                "gemini-3.1-flash-lite",
                0.2,
                2,
                True,
                "rate_limit: 429",
            )

        ok, new_blocks, prov, calls = regenerate_syntax_component(
            component_name="solve_brute",
            blocks=blocks,
            cluster_id="FC_01_MICRO_CORRECTNESS",
            subtype="Type A: sliding-window extrema",
            seed=42,
            llm_caller=mock_paced_6tuple,
            original_error="SyntaxError",
        )
        self.assertTrue(ok)
        self.assertEqual(calls, 2)
        self.assertTrue(prov["fallback_used"])
        self.assertEqual(prov["model_name"], "gemini-3.1-flash-lite")
        self.assertIn("rate_limit", prov["fallback_reason"])


class TestProberContractAndDocs(unittest.TestCase):
    """Verifies prober docstring/schema fidelity, mixed-decoding contract, and VGCL_REQUIRE_SANDBOX fail-closed behavior."""

    def test_prober_docstring_and_schema_fingerprints(self):
        from dataclasses import fields
        import base_model_prober
        from base_model_prober import PROBING_POLICY, ProbingResult

        doc = (base_model_prober.__doc__ or "").lower()
        self.assertNotIn("tokenizer hash", doc)
        field_names = {f.name for f in fields(ProbingResult)}
        self.assertIn("tokenizer_name_or_path", field_names)
        self.assertIn("tokenizer_vocab_size", field_names)
        self.assertNotIn("tokenizer_hash", field_names)
        self.assertNotIn("model_weight_hash", field_names)
        self.assertEqual(PROBING_POLICY["k_samples"], 10)
        self.assertEqual(PROBING_POLICY["temperature_pass1"], 0.0)
        self.assertEqual(PROBING_POLICY["temperature_pass10"], 0.8)

    def test_merge_schema_enforces_pass1_le_pass10(self):
        import time
        from base_model_prober import BASE_MODEL_ID, PROBING_POLICY, _PROBING_POLICY_HASH
        from merge_probe_results import _validate_raw_probe_schema

        base_payload = {
            "problem_id": "PROB_PASS_CONTRACT",
            "base_model_id": BASE_MODEL_ID,
            "probing_policy_version": PROBING_POLICY["policy_version"],
            "probing_policy_hash": _PROBING_POLICY_HASH,
            "probe_timestamp": time.time(),
            "probe_seeds": [42 * 100 + i for i in range(10)],
            "pass1": 1.0,
            "pass10": 1.0,
            "empirical_difficulty": 0.0,
            "failure_cluster_id": None,
            "failure_category": None,
            "failure_evidence": {},
            "tokenizer_vocab_size": 151936,
            "tokenizer_name_or_path": BASE_MODEL_ID,
        }
        _validate_raw_probe_schema(base_payload, "PROB_PASS_CONTRACT")

        contradictory = dict(base_payload, pass1=1.0, pass10=0.0, empirical_difficulty=1.0)
        with self.assertRaises(ValueError):
            _validate_raw_probe_schema(contradictory, "PROB_PASS_CONTRACT")

    def test_require_sandbox_env_does_not_skip(self):
        from unittest.mock import patch
        old_val = os.environ.get("VGCL_REQUIRE_SANDBOX")
        os.environ["VGCL_REQUIRE_SANDBOX"] = "1"
        try:
            with patch("isolated_executor.get_active_sandbox", side_effect=AssertionError("should not probe when VGCL_REQUIRE_SANDBOX=1")):
                _skip_if_sandbox_unavailable(self)
        finally:
            if old_val is None:
                os.environ.pop("VGCL_REQUIRE_SANDBOX", None)
            else:
                os.environ["VGCL_REQUIRE_SANDBOX"] = old_val


if __name__ == "__main__":
    unittest.main()

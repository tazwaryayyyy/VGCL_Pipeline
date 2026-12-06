"""statistical_analysis.py

Statistical Analysis Engine & Pre-Registered Endpoints for VGCL Phase 0.

Evaluates effect sizes and hypothesis tests between Failure-Targeted Synthetic Curricula
and Uniform-Sampled Synthetic Control under matched compute budgets across seed runs.

Primary Endpoint: Cluster-specific Pass@1 improvement.
Secondary Endpoints: Overall Pass@1, Pass@10, Transfer Matrix Density, Cross-Cluster Transfer,
                     Difficulty-Stratified Improvement.

Methodological Notes:
- Default design is ``independent`` (two-sample two-sided Welch's t-test with
  Welch-Satterthwaite degrees of freedom and independent-samples Cohen's d).
- Optional ``paired`` design performs a paired two-sided Student's t-test on
  within-seed differences (requiring equal sample lengths) with paired Cohen's d_z.
- Exact Student-t tail probabilities are computed via the regularized incomplete
  beta function (no normal-tail approximation).
- Insufficient sample sizes (n < 2) and degenerate zero-variance comparisons are
  reported as descriptive-only with ``inference_status`` indicating not evaluated
  and nullable inferential fields (``p_value=None``, ``statistically_significant=None``).
- Hardcoded example inputs in ``__main__`` are synthetic illustrations only and
  are never empirical VGCL training results.
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


VALID_DESIGNS = ("independent", "paired")
VALID_ENDPOINT_TIERS = ("PRIMARY", "SECONDARY", "UNSPECIFIED")
SYNTHETIC_DEMO_PROVENANCE = "SYNTHETIC_ILLUSTRATIVE_EXAMPLE"


@dataclass
class EndpointResult:
    endpoint_name: str
    targeted_mean: float
    targeted_std: float
    uniform_mean: float
    uniform_std: float
    absolute_delta: float
    relative_gain_pct: Optional[float]
    p_value: Optional[float]
    statistically_significant: Optional[bool]  # alpha = 0.05
    effect_size_cohens_d: Optional[float]
    endpoint_tier: str = "UNSPECIFIED"
    design: str = "independent"
    test_method: str = "welch_t_test"
    inference_status: str = "EVALUATED"
    n_targeted: int = 0
    n_uniform: int = 0
    t_statistic: Optional[float] = None
    degrees_of_freedom: Optional[float] = None
    p_value_adjusted: Optional[float] = None
    statistically_significant_adjusted: Optional[bool] = None
    meets_minimum_detectable_effect: Optional[bool] = None


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluates continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h

    raise RuntimeError(f"Incomplete beta continued fraction failed to converge for a={a}, b={b}, x={x}")


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Computes regularized incomplete beta function I_x(a, b) for a > 0, b > 0, 0 <= x <= 1."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta shape parameters must be positive (got a={a}, b={b})")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)

    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p_value(t_stat: float, df: float) -> float:
    """Computes exact two-sided Student-t p-value P(|T_df| >= |t_stat|)."""
    if not math.isfinite(t_stat):
        raise ValueError(f"t_stat must be finite, got {t_stat!r}")
    if not math.isfinite(df) or df <= 0.0:
        raise ValueError(f"Degrees of freedom must be positive and finite, got {df!r}")
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    p_val = _regularized_incomplete_beta(0.5 * df, 0.5, x)
    return float(min(1.0, max(0.0, p_val)))


def _validate_sample_series(values: Any, label: str) -> np.ndarray:
    """Validates that sample observations form a non-empty 1D sequence of finite numbers."""
    if isinstance(values, (str, bytes, dict)):
        raise TypeError(f"{label} must be a 1D numeric sequence, got {type(values).__name__}")
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{label} must be 1D, got shape {values.shape}")
        if values.dtype == np.bool_:
            raise TypeError(f"{label} cannot contain boolean values")
        seq = values.tolist()
    elif isinstance(values, Sequence):
        seq = list(values)
    else:
        raise TypeError(f"{label} must be a 1D numeric sequence, got {type(values).__name__}")

    if not seq:
        raise ValueError(f"{label} must contain at least one observation")

    cleaned: List[float] = []
    for idx, item in enumerate(seq):
        if isinstance(item, bool):
            raise TypeError(f"{label}[{idx}] cannot be a boolean")
        if isinstance(item, (int, float, np.integer, np.floating)):
            val = float(item)
        else:
            raise TypeError(f"{label}[{idx}] must be numeric, got {type(item).__name__}")
        if not math.isfinite(val):
            raise ValueError(f"{label}[{idx}] must be finite, got {item!r}")
        cleaned.append(val)

    return np.asarray(cleaned, dtype=np.float64)


def _exact_sample_variance(arr: np.ndarray) -> float:
    """Computes sample variance (ddof=1), returning exact 0.0 when all elements are equal."""
    if len(arr) < 2 or float(np.ptp(arr)) == 0.0:
        return 0.0
    return float(np.var(arr, ddof=1))


def compute_cohens_d(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    paired: bool = False,
) -> Optional[float]:
    """Computes Cohen's d (independent pooled SD) or Cohen's d_z (paired differences).

    Returns None when sample size is insufficient (< 2) or dispersion is zero.
    """
    arr_x = _validate_sample_series(x, "targeted_seeds")
    arr_y = _validate_sample_series(y, "uniform_seeds")

    if paired:
        if len(arr_x) != len(arr_y):
            raise ValueError(
                f"Paired Cohen's d requires equal sample sizes (got {len(arr_x)} vs {len(arr_y)})"
            )
        if len(arr_x) < 2:
            return None
        diffs = arr_x - arr_y
        var_diff = _exact_sample_variance(diffs)
        if var_diff <= 0.0:
            return None
        return float(np.mean(diffs) / math.sqrt(var_diff))

    nx, ny = len(arr_x), len(arr_y)
    if nx < 2 or ny < 2:
        return None
    var_x = _exact_sample_variance(arr_x)
    var_y = _exact_sample_variance(arr_y)
    pooled_var = ((nx - 1) * var_x + (ny - 1) * var_y) / (nx + ny - 2)
    if pooled_var <= 0.0:
        return None
    return float((np.mean(arr_x) - np.mean(arr_y)) / math.sqrt(pooled_var))


def welch_t_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    """Performs an independent two-sample two-sided Welch's t-test.

    Returns (t_statistic, degrees_of_freedom, p_value, inference_status).
    """
    arr_x = _validate_sample_series(x, "targeted_seeds")
    arr_y = _validate_sample_series(y, "uniform_seeds")
    nx, ny = len(arr_x), len(arr_y)
    if nx < 2 or ny < 2:
        return None, None, None, "NOT_EVALUATED_INSUFFICIENT_SAMPLES"

    vx = _exact_sample_variance(arr_x)
    vy = _exact_sample_variance(arr_y)
    se_sq = vx / nx + vy / ny
    if se_sq <= 0.0:
        return None, None, None, "NOT_EVALUATED_ZERO_VARIANCE"

    t_stat = float((np.mean(arr_x) - np.mean(arr_y)) / math.sqrt(se_sq))
    df_num = se_sq ** 2
    df_den = ((vx / nx) ** 2) / (nx - 1) + ((vy / ny) ** 2) / (ny - 1)
    df = float(df_num / df_den)
    p_val = student_t_two_sided_p_value(abs(t_stat), df)
    return t_stat, df, p_val, "EVALUATED"


def paired_t_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    """Performs a paired two-sided Student's t-test on within-seed differences (x - y).

    Returns (t_statistic, degrees_of_freedom, p_value, inference_status).
    """
    arr_x = _validate_sample_series(x, "targeted_seeds")
    arr_y = _validate_sample_series(y, "uniform_seeds")
    if len(arr_x) != len(arr_y):
        raise ValueError(
            f"Paired t-test requires equal observation counts (got {len(arr_x)} vs {len(arr_y)})"
        )
    n = len(arr_x)
    if n < 2:
        return None, None, None, "NOT_EVALUATED_INSUFFICIENT_SAMPLES"

    diffs = arr_x - arr_y
    var_d = _exact_sample_variance(diffs)
    if var_d <= 0.0:
        return None, None, None, "NOT_EVALUATED_ZERO_VARIANCE"

    se = math.sqrt(var_d / n)
    t_stat = float(np.mean(diffs) / se)
    df = float(n - 1)
    p_val = student_t_two_sided_p_value(abs(t_stat), df)
    return t_stat, df, p_val, "EVALUATED"


def _classify_endpoint_tier(name: str, explicit_tiers: Optional[Dict[str, str]] = None) -> str:
    if explicit_tiers is not None and name in explicit_tiers:
        tier = str(explicit_tiers[name]).upper()
        if tier not in VALID_ENDPOINT_TIERS:
            raise ValueError(f"Invalid endpoint tier {tier!r} for {name!r}; expected one of {VALID_ENDPOINT_TIERS}")
        return tier
    lowered = name.strip().lower()
    if lowered.startswith("primary"):
        return "PRIMARY"
    if lowered.startswith("secondary"):
        return "SECONDARY"
    return "UNSPECIFIED"


def _holm_bonferroni(p_values: List[Optional[float]]) -> List[Optional[float]]:
    """Applies Holm-Bonferroni step-down multiplicity adjustment to non-None p-values."""
    indexed = [(idx, p) for idx, p in enumerate(p_values) if p is not None]
    adjusted: List[Optional[float]] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return adjusted

    indexed.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, p_val * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def _build_synthetic_demo_data() -> Tuple[Dict[str, List[float]], Dict[str, List[float]], str]:
    """Returns explicitly tagged synthetic demonstration arrays (never empirical results)."""
    tgt_runs = {
        "Primary: Cluster Pass@1 (FC_01)": [0.42, 0.45, 0.43],
        "Secondary: Overall Pass@1": [0.38, 0.40, 0.39],
        "Secondary: Pass@10": [0.65, 0.68, 0.66],
        "Secondary: Transfer Density": [0.28, 0.31, 0.29],
    }
    uni_runs = {
        "Primary: Cluster Pass@1 (FC_01)": [0.15, 0.18, 0.16],
        "Secondary: Overall Pass@1": [0.25, 0.27, 0.26],
        "Secondary: Pass@10": [0.48, 0.50, 0.49],
        "Secondary: Transfer Density": [0.10, 0.12, 0.11],
    }
    return tgt_runs, uni_runs, SYNTHETIC_DEMO_PROVENANCE


class VGCLStatisticalAnalyzer:
    """Statistical verification engine evaluating experimental hypothesis."""

    def __init__(
        self,
        alpha: float = 0.05,
        minimum_detectable_effect: float = 0.25,
        design: str = "independent",
    ):
        if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        if not math.isfinite(minimum_detectable_effect) or minimum_detectable_effect < 0.0:
            raise ValueError(
                f"minimum_detectable_effect must be finite and >= 0, got {minimum_detectable_effect!r}"
            )
        if design not in VALID_DESIGNS:
            raise ValueError(f"Unsupported design {design!r}; must be one of {VALID_DESIGNS}")

        self.alpha = float(alpha)
        self.minimum_detectable_effect = float(minimum_detectable_effect)
        self.design = design

    def evaluate_endpoint(
        self,
        name: str,
        targeted_seeds: Sequence[float],
        uniform_seeds: Sequence[float],
        endpoint_tier: Optional[str] = None,
    ) -> EndpointResult:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Endpoint name must be a non-empty string")

        tgt_arr = _validate_sample_series(targeted_seeds, f"{name} (targeted)")
        uni_arr = _validate_sample_series(uniform_seeds, f"{name} (uniform)")

        tier = _classify_endpoint_tier(name, {name: endpoint_tier} if endpoint_tier else None)
        nx, ny = len(tgt_arr), len(uni_arr)

        tgt_m = float(np.mean(tgt_arr))
        tgt_s = math.sqrt(_exact_sample_variance(tgt_arr))
        uni_m = float(np.mean(uni_arr))
        uni_s = math.sqrt(_exact_sample_variance(uni_arr))

        delta = float(tgt_m - uni_m)
        rel_gain: Optional[float] = (delta / uni_m * 100.0) if uni_m > 0.0 else None

        if self.design == "paired":
            test_method = "paired_t_test"
            t_stat, df, p_val, status = paired_t_test(tgt_arr, uni_arr)
            effect_d = compute_cohens_d(tgt_arr, uni_arr, paired=True)
        else:
            test_method = "welch_t_test"
            t_stat, df, p_val, status = welch_t_test(tgt_arr, uni_arr)
            effect_d = compute_cohens_d(tgt_arr, uni_arr, paired=False)

        if status == "EVALUATED" and p_val is not None:
            is_sig: Optional[bool] = bool(p_val <= self.alpha)
        else:
            is_sig = None

        meets_mde: Optional[bool] = (
            bool(abs(effect_d) >= self.minimum_detectable_effect)
            if effect_d is not None
            else None
        )

        return EndpointResult(
            endpoint_name=name,
            targeted_mean=tgt_m,
            targeted_std=tgt_s,
            uniform_mean=uni_m,
            uniform_std=uni_s,
            absolute_delta=delta,
            relative_gain_pct=rel_gain,
            p_value=p_val,
            statistically_significant=is_sig,
            effect_size_cohens_d=effect_d,
            endpoint_tier=tier,
            design=self.design,
            test_method=test_method,
            inference_status=status,
            n_targeted=nx,
            n_uniform=ny,
            t_statistic=t_stat,
            degrees_of_freedom=df,
            p_value_adjusted=p_val,
            statistically_significant_adjusted=is_sig,
            meets_minimum_detectable_effect=meets_mde,
        )

    def run_full_statistical_audit(
        self,
        targeted_data: Dict[str, List[float]],
        uniform_data: Dict[str, List[float]],
        endpoint_tiers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Evaluates all declared endpoints after validating treatment/control mappings."""
        if not isinstance(targeted_data, dict) or not targeted_data:
            raise ValueError("targeted_data must be a non-empty dictionary mapping endpoint names to observation lists")
        if not isinstance(uniform_data, dict) or not uniform_data:
            raise ValueError("uniform_data must be a non-empty dictionary mapping endpoint names to observation lists")

        for k in targeted_data:
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"Invalid endpoint key in targeted_data: {k!r}")
        for k in uniform_data:
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"Invalid endpoint key in uniform_data: {k!r}")

        if endpoint_tiers is not None and not isinstance(endpoint_tiers, dict):
            raise TypeError("endpoint_tiers must be a dict or None")

        missing_control = sorted(set(targeted_data.keys()) - set(uniform_data.keys()))
        if missing_control:
            raise KeyError(f"Missing control (uniform_data) endpoints: {missing_control}")

        missing_treatment = sorted(set(uniform_data.keys()) - set(targeted_data.keys()))
        if missing_treatment:
            raise KeyError(f"Missing treatment (targeted_data) endpoints: {missing_treatment}")

        evaluated: List[EndpointResult] = []
        for endpoint_name in targeted_data:
            tier = _classify_endpoint_tier(endpoint_name, endpoint_tiers)
            res = self.evaluate_endpoint(
                endpoint_name,
                targeted_data[endpoint_name],
                uniform_data[endpoint_name],
                endpoint_tier=tier,
            )
            evaluated.append(res)

        # Apply Holm-Bonferroni multiplicity adjustment within each declared tier
        for tier in VALID_ENDPOINT_TIERS:
            tier_indices = [i for i, r in enumerate(evaluated) if r.endpoint_tier == tier]
            if not tier_indices:
                continue
            tier_pvals = [evaluated[i].p_value for i in tier_indices]
            adj_pvals = _holm_bonferroni(tier_pvals)
            for idx, adj_p in zip(tier_indices, adj_pvals):
                evaluated[idx].p_value_adjusted = adj_p
                evaluated[idx].statistically_significant_adjusted = (
                    bool(adj_p <= self.alpha) if adj_p is not None else None
                )

        return {res.endpoint_name: asdict(res) for res in evaluated}

    def print_statistical_report(
        self,
        audit_results: Dict[str, Any],
        is_empirical: bool = False,
        data_provenance: str = "UNSPECIFIED",
    ) -> None:
        """Prints a formatted summary table with mandatory provenance guardrails."""
        prov_upper = str(data_provenance).upper()
        if is_empirical and any(tag in prov_upper for tag in ("SYNTHETIC", "DEMO", "ILLUSTRATIVE", "UNSPECIFIED")):
            raise ValueError(
                f"Cannot present results as empirical with data_provenance={data_provenance!r}."
            )

        banner = (
            "EMPIRICAL STATISTICAL AUDIT REPORT: VGCL HYPOTHESIS TEST"
            if is_empirical
            else "SYNTHETIC / ILLUSTRATIVE STATISTICAL DEMONSTRATION (NON-EMPIRICAL)"
        )
        print("\n==========================================================================")
        print(f"  {banner}")
        print(f"  Provenance: {data_provenance}")
        print("==========================================================================")
        print(
            f"{'Endpoint':<35} | {'Tier':<11} | {'Targeted (mu +/- sd)':<20} | "
            f"{'Uniform (mu +/- sd)':<20} | {'Delta':<8} | {'p-value':<10} | {'p-adj':<10} | {'Cohen d':<8} | {'Status'}"
        )
        print("-" * 150)

        for name, data in audit_results.items():
            tgt_str = f"{data['targeted_mean']:.4f} +/- {data['targeted_std']:.4f}"
            uni_str = f"{data['uniform_mean']:.4f} +/- {data['uniform_std']:.4f}"
            p_str = f"{data['p_value']:.4f}" if data["p_value"] is not None else "N/A"
            padj_str = f"{data['p_value_adjusted']:.4f}" if data.get("p_value_adjusted") is not None else "N/A"
            d_str = f"{data['effect_size_cohens_d']:.2f}" if data["effect_size_cohens_d"] is not None else "N/A"
            if data["inference_status"] != "EVALUATED":
                sig_str = data["inference_status"]
            elif data["statistically_significant"]:
                sig_str = "SIGNIFICANT (DEMO ONLY)" if not is_empirical else "SIGNIFICANT"
            else:
                sig_str = "NOT SIGNIFICANT"
            print(
                f"{name:<35} | {data.get('endpoint_tier', 'UNSPECIFIED'):<11} | {tgt_str:<20} | {uni_str:<20} | "
                f"{data['absolute_delta']:+7.4f} | {p_str:<10} | {padj_str:<10} | {d_str:<8} | {sig_str}"
            )

        print("==========================================================================\n")


if __name__ == "__main__":
    analyzer = VGCLStatisticalAnalyzer(alpha=0.05)
    tgt_demo, uni_demo, demo_provenance = _build_synthetic_demo_data()
    report = analyzer.run_full_statistical_audit(tgt_demo, uni_demo)
    analyzer.print_statistical_report(
        report,
        is_empirical=False,
        data_provenance=demo_provenance,
    )

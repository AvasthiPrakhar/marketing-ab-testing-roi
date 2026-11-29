"""
Phase 2: Experiment Health & Randomization Integrity Audit.
Runs Sample Ratio Mismatch (SRM), Covariate Balance (SMD, Mann-Whitney U, Chi-Square +
Cramer's V), and Impression Skewness/Outlier profiling BEFORE evaluating conversion lift.
"""

import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("phase2_audit")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_experiment.parquet"

# Intended holdout design: 96% Treatment (ad), 4% Control (psa)
EXPECTED_AD_SHARE = 0.96
EXPECTED_PSA_SHARE = 0.04

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def compute_smd(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
    """Standardized Mean Difference (industry balance threshold: |SMD| < 0.10)."""
    mean_diff = float(np.mean(arr_a) - np.mean(arr_b))
    pooled_sd = math.sqrt((float(np.var(arr_a, ddof=1)) + float(np.var(arr_b, ddof=1))) / 2.0)
    return mean_diff / pooled_sd if pooled_sd > 0 else 0.0


def compute_cramers_v(chi2_stat: float, n: int, rows: int, cols: int) -> float:
    """Effect size for Chi-Square independence test (0 = identical, <0.10 = negligible)."""
    denom = n * min(rows - 1, cols - 1)
    return math.sqrt(chi2_stat / denom) if denom > 0 else 0.0


def run_experiment_audit() -> None:
    if not PARQUET_PATH.is_file():
        raise FileNotFoundError(f"Run Phase 1 first. Missing: {PARQUET_PATH}")

    df = pd.read_parquet(PARQUET_PATH, engine="pyarrow")
    n_total = len(df)

    # ------------------------------------------------------------------
    # 1. SAMPLE RATIO MISMATCH (SRM) TEST AGAINST 96% / 4% HOLDOUT DESIGN
    # ------------------------------------------------------------------
    group_counts = df["test_group"].value_counts()
    n_ad = int(group_counts["ad"])
    n_psa = int(group_counts["psa"])

    exp_ad = n_total * EXPECTED_AD_SHARE
    exp_psa = n_total * EXPECTED_PSA_SHARE
    srm_res = stats.chisquare(f_obs=[n_ad, n_psa], f_exp=[exp_ad, exp_psa])

    print("\n" + "=" * 78)
    print("1. SAMPLE RATIO MISMATCH (SRM) CHECK — 96% AD / 4% PSA HOLDOUT DESIGN")
    print("=" * 78)
    print(f"Total Users : {n_total:,}")
    print(f"Ad Group    : {n_ad:,} ({n_ad / n_total:.4%}) | Expected: {exp_ad:,.1f} (96.0000%)")
    print(f"PSA Group   : {n_psa:,} ({n_psa / n_total:.4%}) | Expected: {exp_psa:,.1f} (4.0000%)")
    print(f"Chi2 Stat   : {srm_res.statistic:.6f} | p-value: {srm_res.pvalue:.6f}")
    srm_verdict = "PASS (No SRM detected)" if srm_res.pvalue >= 0.01 else "FAIL (Potential SRM!)"
    print(f"SRM Verdict : {srm_verdict}")

    # ------------------------------------------------------------------
    # 2. COVARIATE BALANCE: EXPOSURE VOLUME (total_ads)
    # ------------------------------------------------------------------
    ad_ads = df.loc[df["test_group"] == "ad", "total_ads"].to_numpy()
    psa_ads = df.loc[df["test_group"] == "psa", "total_ads"].to_numpy()

    smd_ads = compute_smd(ad_ads, psa_ads)
    mwu_res = stats.mannwhitneyu(ad_ads, psa_ads, alternative="two-sided")

    print("\n" + "=" * 78)
    print("2. COVARIATE BALANCE — IMPRESSION VOLUME (total_ads)")
    print("=" * 78)
    for label, arr in [("Ad ", ad_ads), ("PSA", psa_ads)]:
        print(
            f"{label} | Mean: {np.mean(arr):6.2f} | Median: {np.median(arr):5.1f} | "
            f"Std: {np.std(arr, ddof=1):6.2f} | P95: {np.percentile(arr, 95):6.1f} | "
            f"P99: {np.percentile(arr, 99):6.1f} | Max: {np.max(arr):5d}"
        )
    print(f"Standardized Mean Diff (SMD) : {smd_ads:+.5f} (Rule of thumb: |SMD| < 0.10 = Balanced)")
    print(f"Mann-Whitney U p-value       : {mwu_res.pvalue:.6e}")
    if abs(smd_ads) < 0.10:
        print("Balance Verdict              : PASS (Practically balanced on total_ads volume)")
    else:
        print("Balance Verdict              : WARN (Meaningful imbalance on total_ads!)")

    # ------------------------------------------------------------------
    # 3. COVARIATE BALANCE: DAY OF WEEK & HOUR OF DAY (pd.crosstab + Cramer's V)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("3. COVARIATE BALANCE — TIMING DISTRIBUTIONS (most_ads_day & most_ads_hour)")
    print("=" * 78)

    for col_name, sort_keys in [("most_ads_day", DAY_ORDER), ("most_ads_hour", list(range(24)))]:
        ct = pd.crosstab(df[col_name], df["test_group"]).reindex(
            index=sort_keys, columns=["ad", "psa"], fill_value=0
        )
        contingency = ct.to_numpy()
        chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
        cramers_v = compute_cramers_v(chi2, n_total, contingency.shape[0], contingency.shape[1])

        print(
            f"{col_name:<15} | Chi2={chi2:8.2f} (dof={dof:2d}) | "
            f"p={p_val:.4e} | Cramer's V={cramers_v:.5f} "
            f"({'Balanced (<0.10)' if cramers_v < 0.10 else 'Imbalanced!'})"
        )

        if col_name == "most_ads_day":
            print("\n  Day-of-Week Share Breakdown (Ad % vs PSA %):")
            for day_name, row in ct.iterrows():
                ad_pct = 100.0 * row["ad"] / n_ad
                psa_pct = 100.0 * row["psa"] / n_psa
                diff_pp = ad_pct - psa_pct
                print(
                    f"    {day_name:<10} | Ad: {ad_pct:5.2f}% | "
                    f"PSA: {psa_pct:5.2f}% | Diff: {diff_pp:+5.2f} pp"
                )
            print()

    # ------------------------------------------------------------------
    # 4. SKEWNESS & HEAVY-TAIL AD IMPRESSION PROFILE
    # ------------------------------------------------------------------
    print("=" * 78)
    print("4. IMPRESSION SKEWNESS & HEAVY-TAIL AUDIT (All Users)")
    print("=" * 78)
    all_ads = df["total_ads"].to_numpy()
    total_impressions = int(np.sum(all_ads))
    for q in [50, 75, 90, 95, 99, 99.9]:
        val = np.percentile(all_ads, q)
        print(f"  P{q:<4} : {val:8.1f} ads")

    heavy_mask = all_ads > 200
    heavy_users = int(np.sum(heavy_mask))
    heavy_imps = int(np.sum(all_ads[heavy_mask]))
    print(
        f"\n  Heavy-Tail Check (>200 ads): {heavy_users:,} users ({heavy_users / n_total:.2%}) "
        f"consume {heavy_imps:,} impressions ({heavy_imps / total_impressions:.2%} of total spend!)"
    )


if __name__ == "__main__":
    try:
        run_experiment_audit()
    except Exception as exc:
        logger.error("Phase 2 failed: %s", exc)
        sys.exit(1)
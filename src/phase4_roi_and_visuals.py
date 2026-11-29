"""
Phase 4: Business Deep-Dive — Ad Frequency Diminishing Returns (with Holm-Bonferroni
Multiple-Testing Correction), Day/Hour Optimization, Incremental ROI Sensitivity Matrix,
and 4 Publication-Quality Visuals (300 DPI).
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures cleanly without blocking GUI popups

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("phase4_roi_visuals")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_experiment.parquet"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FREQ_BINS = [0, 10, 25, 50, 100, 200, float("inf")]
FREQ_LABELS = ["1-10", "11-25", "26-50", "51-100", "101-200", "200+"]

NAVY = "#1B365D"
TEAL = "#2A9D8F"
CORAL = "#E05A47"
SLATE = "#6C7A89"

sns.set_theme(style="whitegrid", font_scale=1.05)


def analyze_frequency_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate conversion lift & ROI efficiency across ad frequency buckets with Holm correction."""
    df = df.copy()
    df["freq_bucket"] = pd.cut(df["total_ads"], bins=FREQ_BINS, labels=FREQ_LABELS)

    total_ad_impressions = int(df.loc[df["test_group"] == "ad", "total_ads"].sum())
    rows = []

    for bucket in FREQ_LABELS:
        sub = df.loc[df["freq_bucket"] == bucket]
        ad = sub.loc[sub["test_group"] == "ad"]
        psa = sub.loc[sub["test_group"] == "psa"]

        n_ad, c_ad = len(ad), int(ad["converted"].sum())
        n_psa, c_psa = len(psa), int(psa["converted"].sum())
        cr_ad = c_ad / n_ad
        cr_psa = c_psa / n_psa
        abs_lift = cr_ad - cr_psa

        _, p_raw = proportions_ztest([c_ad, c_psa], [n_ad, n_psa])
        ci_lo, ci_hi = confint_proportions_2indep(c_ad, n_ad, c_psa, n_psa, method="newcomb")

        ad_imps = int(ad["total_ads"].sum())
        inc_orders = n_ad * abs_lift
        inc_per_1k_imps = (inc_orders / ad_imps) * 1000.0 if ad_imps > 0 else 0.0

        rows.append(
            {
                "bucket": bucket,
                "n_ad": n_ad,
                "n_psa": n_psa,
                "cr_ad_pct": cr_ad * 100,
                "cr_psa_pct": cr_psa * 100,
                "abs_lift_pp": abs_lift * 100,
                "ci_lo_pp": ci_lo * 100,
                "ci_hi_pp": ci_hi * 100,
                "p_raw": p_raw,
                "ad_imps": ad_imps,
                "spend_share_pct": 100.0 * ad_imps / total_ad_impressions,
                "inc_orders": inc_orders,
                "inc_per_1k_imps": inc_per_1k_imps,
            }
        )

    res = pd.DataFrame(rows)
    reject, p_adj, _, _ = multipletests(res["p_raw"], alpha=0.05, method="holm")
    res["p_holm"] = p_adj
    res["sig_holm"] = reject
    return res


def analyze_day_of_week(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate Ad vs PSA conversion lift across Monday..Sunday with Holm correction."""
    rows = []
    for day in DAY_ORDER:
        sub = df.loc[df["most_ads_day"] == day]
        ad = sub.loc[sub["test_group"] == "ad"]
        psa = sub.loc[sub["test_group"] == "psa"]

        n_ad, c_ad = len(ad), int(ad["converted"].sum())
        n_psa, c_psa = len(psa), int(psa["converted"].sum())
        cr_ad, cr_psa = c_ad / n_ad, c_psa / n_psa
        _, p_raw = proportions_ztest([c_ad, c_psa], [n_ad, n_psa])
        rows.append(
            {
                "day": day,
                "n_ad": n_ad,
                "n_psa": n_psa,
                "cr_ad_pct": cr_ad * 100,
                "cr_psa_pct": cr_psa * 100,
                "abs_lift_pp": (cr_ad - cr_psa) * 100,
                "p_raw": p_raw,
            }
        )
    res = pd.DataFrame(rows)
    reject, p_adj, _, _ = multipletests(res["p_raw"], alpha=0.05, method="holm")
    res["p_holm"] = p_adj
    res["sig_holm"] = reject
    return res


def plot_fig1_overall_lift(df: pd.DataFrame) -> None:
    ad = df.loc[df["test_group"] == "ad"]
    psa = df.loc[df["test_group"] == "psa"]
    n_ad, c_ad = len(ad), int(ad["converted"].sum())
    n_psa, c_psa = len(psa), int(psa["converted"].sum())
    p_ad, p_psa = c_ad / n_ad, c_psa / n_psa

    rng = np.random.default_rng(42)
    boot_diff_pp = (rng.binomial(n_ad, p_ad, 10_000) / n_ad - rng.binomial(n_psa, p_psa, 10_000) / n_psa) * 100
    ci_lo, ci_hi = np.percentile(boot_diff_pp, [2.5, 97.5])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Conversion Rate comparison with 95% CI
    se_ad = np.sqrt(p_ad * (1 - p_ad) / n_ad) * 100
    se_psa = np.sqrt(p_psa * (1 - p_psa) / n_psa) * 100
    groups = ["Control (PSA)\nn = 23,524", "Treatment (Ad)\nn = 564,577"]
    rates = [p_psa * 100, p_ad * 100]
    errs = [1.96 * se_psa, 1.96 * se_ad]

    bars = axes[0].bar(groups, rates, yerr=errs, capsize=6, color=[SLATE, NAVY], width=0.52, edgecolor="none")
    axes[0].set_ylim(0, max(rates) * 1.32)
    axes[0].set_ylabel("Conversion Rate (%)")
    axes[0].set_title("Overall Conversion Rate (95% CI)", fontweight="bold", pad=12)
    for bar, rate in zip(bars, rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, rate + 0.14, f"{rate:.2f}%", ha="center", fontweight="bold", fontsize=11)
    axes[0].annotate(
        f"+{(p_ad - p_psa) * 100:.2f} pp (+{(p_ad - p_psa) / p_psa * 100:.1f}% rel. lift)\np = 1.71e-13",
        xy=(1, p_ad * 100), xytext=(0.48, max(rates) * 1.15),
        ha="center", fontsize=9.5, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EBF2FA", edgecolor=NAVY, alpha=0.9),
    )

    # Right: Bootstrap distribution of Absolute Lift
    axes[1].hist(boot_diff_pp, bins=45, color=TEAL, alpha=0.80, edgecolor="white")
    axes[1].axvline(0, color=CORAL, linestyle="--", linewidth=1.8, label="Zero Effect (Null)")
    axes[1].axvline(ci_lo, color=NAVY, linestyle=":", linewidth=1.8, label=f"95% CI: [{ci_lo:+.2f}, {ci_hi:+.2f}] pp")
    axes[1].axvline(ci_hi, color=NAVY, linestyle=":", linewidth=1.8)
    axes[1].set_xlabel("Absolute Conversion Lift (Percentage Points)")
    axes[1].set_ylabel("Bootstrap Resamples (10,000 Iterations)")
    axes[1].set_title("Bootstrap Distribution of Absolute Lift", fontweight="bold", pad=12)
    axes[1].legend(frameon=True)

    fig.suptitle("Marketing A/B Test: Overall Causal Conversion Lift", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_overall_ab_lift.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig2_frequency_caps(freq_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    x = np.arange(len(freq_df))
    w = 0.36

    # Left: Ad vs PSA Conversion Rate by Impression Bucket
    axes[0].bar(x - w / 2, freq_df["cr_psa_pct"], width=w, color=SLATE, label="Control (PSA)")
    axes[0].bar(x + w / 2, freq_df["cr_ad_pct"], width=w, color=NAVY, label="Treatment (Ad)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(freq_df["bucket"])
    axes[0].set_xlabel("Total Impressions per User")
    axes[0].set_ylabel("Conversion Rate (%)")
    axes[0].set_title("Conversion Rate by Ad Frequency Bucket (* = Holm p < 0.05)", fontweight="bold", pad=12)
    axes[0].legend(frameon=True)

    for idx, row in freq_df.iterrows():
        top_y = max(row["cr_ad_pct"], row["cr_psa_pct"]) + 0.6
        star = "*" if row["sig_holm"] else "ns"
        color = NAVY if row["sig_holm"] else CORAL
        axes[0].text(idx, top_y, f"{row['abs_lift_pp']:+.1f}pp ({star})", ha="center", fontsize=8.5, fontweight="bold", color=color)

    # Right: ROI Efficiency (Incremental Conversions per 1,000 Impressions) + Spend Share
    bar_colors = [TEAL if val > 0.3 else CORAL for val in freq_df["inc_per_1k_imps"]]
    bars = axes[1].bar(x, freq_df["inc_per_1k_imps"], color=bar_colors, width=0.55)
    axes[1].axhline(0, color="black", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(freq_df["bucket"])
    axes[1].set_xlabel("Total Impressions per User")
    axes[1].set_ylabel("Incremental Conversions per 1,000 Ad Impressions")
    axes[1].set_title("Ad Spend Efficiency vs. Budget Share per Bucket", fontweight="bold", pad=12)

    for bar, (_, row) in zip(bars, freq_df.iterrows()):
        y_pos = bar.get_height() + (0.04 if bar.get_height() >= 0 else -0.10)
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{row['inc_per_1k_imps']:.2f}\n({row['spend_share_pct']:.1f}% spend)",
            ha="center", va="bottom" if bar.get_height() >= 0 else "top", fontsize=8, fontweight="bold",
        )

    fig.suptitle("Ad Frequency Diminishing Returns & Budget Efficiency Analysis", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_frequency_diminishing_returns.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig3_day_hour(df: pd.DataFrame, day_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Day-of-Week Conversion Rate (Ad vs PSA)
    x = np.arange(len(day_df))
    w = 0.36
    axes[0].bar(x - w / 2, day_df["cr_psa_pct"], width=w, color=SLATE, label="Control (PSA)")
    axes[0].bar(x + w / 2, day_df["cr_ad_pct"], width=w, color=NAVY, label="Treatment (Ad)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([d[:3] for d in day_df["day"]])
    axes[0].set_ylabel("Conversion Rate (%)")
    axes[0].set_title("Conversion Rate by Peak Exposure Day", fontweight="bold", pad=12)
    axes[0].legend(frameon=True)

    # Right: Hour-of-Day Conversion Rate (Ad vs PSA)
    hr = (
        df.groupby(["most_ads_hour", "test_group"], observed=False)["converted"]
        .mean()
        .unstack("test_group")
        .reindex(range(24))
        * 100
    )
    axes[1].plot(hr.index, hr["ad"], marker="o", linewidth=2.2, color=NAVY, label="Treatment (Ad)")
    axes[1].plot(hr.index, hr["psa"], marker="s", linewidth=1.8, linestyle="--", color=SLATE, label="Control (PSA)")
    axes[1].axvspan(14, 21, color="#EBF2FA", alpha=0.6, label="Prime Window (2 PM - 9 PM)")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].set_xlabel("Peak Exposure Hour of Day (0-23)")
    axes[1].set_ylabel("Conversion Rate (%)")
    axes[1].set_title("Hourly Conversion Rate Trend (Ad vs. PSA)", fontweight="bold", pad=12)
    axes[1].legend(frameon=True)

    fig.suptitle("Temporal Ad Performance: Day-of-Week & Hour-of-Day Optimization", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_day_hour_conversion_lift.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig4_roi_sensitivity(total_ad_imps: int, inc_orders: float) -> pd.DataFrame:
    """Build & plot Net ROI % sensitivity matrix across realistic CPM & Gross Margin scenarios."""
    cpms = [2, 5, 10, 15]
    margins = [20, 40, 60, 100, 150]

    roi_matrix = pd.DataFrame(index=[f"${c} CPM" for c in cpms], columns=[f"${m} Margin" for m in margins], dtype=float)
    for cpm in cpms:
        ad_spend = (total_ad_imps / 1000.0) * cpm
        for margin in margins:
            inc_profit = inc_orders * margin
            roi_pct = ((inc_profit - ad_spend) / ad_spend) * 100.0
            roi_matrix.loc[f"${cpm} CPM", f"${margin} Margin"] = roi_pct

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.heatmap(
        roi_matrix,
        annot=True,
        fmt="+.0f",
        cmap="RdYlGn",
        center=0,
        linewidths=0.8,
        cbar_kws={"label": "Net Campaign ROI (%)"},
        ax=ax,
    )
    ax.set_title(
        f"Incremental Campaign ROI (%) Sensitivity Matrix\n"
        f"(Based on {total_ad_imps / 1e6:.2f}M Ad Impressions & +{inc_orders:,.0f} Incremental Orders)",
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Gross Profit Margin per Converted Order (USD)")
    ax.set_ylabel("Display Media Cost (CPM = Cost per 1,000 Impressions)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_roi_sensitivity_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()
    return roi_matrix


def run_phase4() -> None:
    if not PARQUET_PATH.is_file():
        raise FileNotFoundError(f"Run Phase 1 first. Missing: {PARQUET_PATH}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PARQUET_PATH, engine="pyarrow")

    # 1. Frequency-Cap Diminishing Returns
    freq_df = analyze_frequency_buckets(df)
    print("\n" + "=" * 96)
    print("1. AD FREQUENCY DIMINISHING RETURNS & HOLM-BONFERRONI MULTIPLE-TESTING CORRECTION")
    print("=" * 96)
    display_cols = [
        "bucket", "n_ad", "n_psa", "cr_ad_pct", "cr_psa_pct",
        "abs_lift_pp", "p_holm", "sig_holm", "spend_share_pct", "inc_per_1k_imps",
    ]
    print(freq_df[display_cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 2. Day of Week Lift
    day_df = analyze_day_of_week(df)
    print("\n" + "=" * 86)
    print("2. DAY-OF-WEEK CONVERSION LIFT (HOLM-BONFERRONI CORRECTED)")
    print("=" * 86)
    print(day_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 3. Incremental ROI & Break-Even Economics
    ad = df.loc[df["test_group"] == "ad"]
    psa = df.loc[df["test_group"] == "psa"]
    p_ad = ad["converted"].mean()
    p_psa = psa["converted"].mean()
    inc_orders = len(ad) * (p_ad - p_psa)
    total_ad_imps = int(ad["total_ads"].sum())
    inc_per_1k_overall = (inc_orders / total_ad_imps) * 1000.0

    print("\n" + "=" * 86)
    print("3. INCREMENTAL ECONOMICS, BREAK-EVEN MARGIN & FREQUENCY-CAP BUDGET SAVINGS")
    print("=" * 86)
    print(f"Total Ad Impressions Served        : {total_ad_imps:,}")
    print(f"Estimated Incremental Conversions  : +{inc_orders:,.1f} orders")
    print(f"Overall Efficiency                 : {inc_per_1k_overall:.3f} incremental orders per 1,000 impressions")
    for cpm in [2, 5, 10, 15]:
        spend = (total_ad_imps / 1000.0) * cpm
        cpa = spend / inc_orders
        print(f"  At ${cpm:2d} CPM -> Total Spend: ${spend:10,.0f} | Break-Even Margin (iCPA): ${cpa:6.2f} / order")

    print("\n  Frequency-Cap Impression Savings (Trimming impressions > cap per Ad user):")
    ad_ads_arr = ad["total_ads"].to_numpy()
    for cap in [100, 150, 200]:
        excess_imps = int(np.maximum(ad_ads_arr - cap, 0).sum())
        pct_saved = 100.0 * excess_imps / total_ad_imps
        users_capped = int((ad_ads_arr > cap).sum())
        print(
            f"    Cap = {cap:3d} ads/user | Users Capped: {users_capped:6,} ({100*users_capped/len(ad):4.2f}%) "
            f"| Impressions Saved: {excess_imps:9,} ({pct_saved:5.2f}% of budget!)"
        )

    # 4. Generate & Save all 4 Publication-Grade Figures
    plot_fig1_overall_lift(df)
    plot_fig2_frequency_caps(freq_df)
    plot_fig3_day_hour(df, day_df)
    plot_fig4_roi_sensitivity(total_ad_imps, inc_orders)
    logger.info("Saved all 4 publication-quality figures (300 DPI) to %s", FIG_DIR)


if __name__ == "__main__":
    try:
        run_phase4()
    except Exception as exc:
        logger.error("Phase 4 failed: %s", exc)
        sys.exit(1)
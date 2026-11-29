# Marketing Campaign A/B Testing & Ad-Spend ROI Analysis

An end-to-end statistical experimentation analysis of **588,101 real users** in a **96% / 4% PSA holdout display ad test**, built in Python (`Pandas 3.x`, `PyArrow`, `SciPy`, `Statsmodels`). Beyond basic hypothesis testing, this project audits randomization integrity, checks for timing confounding via logistic regression, identifies ad-frequency diminishing returns with Holm-Bonferroni correction, and models break-even ROI across CPM and profit-margin scenarios.

---

## 1. Business Questions Answered
1. **Did the display ads actually cause higher conversions**, or would active browsers have bought anyway?
2. **Was randomization clean**, or did day/hour scheduling differences bias the raw conversion lift?
3. **At what impression frequency do ads stop working**, and how much budget can a frequency cap save?
4. **Under what CPM and profit-margin assumptions is this campaign profitable?**

---

## 2. Executive Summary & Recommendations

| Decision Area | Verified Finding | Recommended Action |
| :--- | :--- | :--- |
| **Campaign Decision** | **Ship / Continue** — Ads drove **`+0.77 pp`** (`+43.1%` relative) lift (`2.55%` vs `1.79%`, `p = 1.71e-13`), generating **~4,343 incremental orders** (`95% CI: +3,316 to +5,284`). | Keep campaign live; lift holds at **`+0.76 pp`** after controlling for exposure volume, day, and hour. |
| **Frequency Capping** | Peak efficiency occurs at **51–100 ads** (`0.844` incremental orders / 1k impressions). Above **200 ads**, incremental lift drops to **zero** (`+0.07 pp`, `p_holm = 1.00`), even though that 1.01% tail consumes **13.2% of total spend**. | Implement a hard **200 ads/user frequency cap** immediately to save **708,495 impressions (5.06% of budget)** with zero measurable conversion loss, and test a 150-ad cap (`7.80%` savings). |
| **Dayparting / Scheduling** | Statistically significant lift peaks **Monday–Wednesday** (`+0.96` to `+1.60 pp`, Holm-adjusted `p <= 0.003`), while **Thursday** (`p = 0.555`) and **Sunday** (`p = 0.314`) show no significant lift. | Reallocate low-lift Thursday/Sunday impression budget into high-converting Monday–Wednesday afternoon/evening windows. |
| **Profitability Guardrail** | Overall efficiency is **0.310 incremental orders per 1,000 impressions** (`14.01M` total Ad impressions). | At `$5 CPM`, the campaign breaks even at **$16.13 gross margin/order**; at `$10 CPM`, break-even rises to **$32.27/order**. |

---

## 3. Experiment Health & Randomization Audit (Phase 2)

Before measuring conversions, the dataset was validated for 1-row-per-user independence (`588,101` unique `user_id`s, `0` nulls) and audited for bias:
* **Sample Ratio Mismatch (SRM):** `564,577` Ad (`96.0000%`) vs. `23,524` PSA (`4.0000%`) — Chi-Square Goodness-of-Fit against the 96/4 holdout design passed cleanly (`p = 0.9998`).
* **Impression Volume Balance (`total_ads`):** Ad mean `24.82` (median `13`) vs. PSA mean `24.76` (median `12`). Standardized Mean Difference **`SMD = +0.0014`** (`|SMD| < 0.10` threshold = well balanced, illustrating why effect sizes matter alongside p-values at large N).
* **Timing Balance (`most_ads_day` & `most_ads_hour`):** Small overall imbalance (`Cramér's V = 0.020` and `0.018`, both `< 0.10`), with minor drift on Thursday (`-2.59 pp` Ad) and Sat/Sun (`+1.81 / +1.58 pp` Ad)—explicitly controlled via logistic regression in Phase 3.

---

## 4. Key Visual Findings

### Overall Causal Conversion Lift & 10,000-Iteration Bootstrap
![Overall A/B Test Lift](reports/figures/fig1_overall_ab_lift.png)
* Analytical **95% Newcombe-Wilson CI (`[+0.59, +0.94] pp`)** aligns closely with the **10,000-iteration Bootstrap CI (`[+0.60, +0.94] pp`)**.
* Power analysis confirms the 4% PSA holdout (`23,524` users) achieves **100% power** on the observed lift and an **80%-power MDE of `+0.26 pp`**.
* **Covariate-Adjusted Logistic Regression** (`converted ~ is_ad + log1p(total_ads) + day + hour`) confirms an adjusted Odds Ratio of **`1.48` (`p = 3.75e-14`)** and an Average Marginal Effect of **`+0.76 pp`**, ruling out timing confounding.

### Ad Frequency Diminishing Returns (Holm-Bonferroni Corrected)
![Frequency Diminishing Returns](reports/figures/fig2_frequency_diminishing_returns.png)

| Impressions Bucket | Ad Users | PSA Users | Ad CR % | PSA CR % | Abs Lift (pp) | Holm Adj. p-val | Spend Share % | Inc. Orders / 1k Imps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1–10** | 249,499 | 11,276 | 0.33% | 0.40% | -0.07 | 0.552 (ns) | 7.5% | -0.174 |
| **11–25** | 163,135 | 6,112 | 1.02% | 1.00% | +0.02 | 1.000 (ns) | 20.0% | 0.011 |
| **26–50** | 85,740 | 3,273 | 3.54% | 2.66% | +0.88 | 0.028 (*) | 21.7% | 0.249 |
| **51–100** | 44,149 | 1,853 | 11.63% | 5.77% | **+5.86** | **<0.001 (*)** | 21.9% | **0.844** |
| **101–200** | 16,360 | 752 | 17.68% | 10.64% | **+7.04** | **<0.001 (*)** | 15.8% | 0.521 |
| **200+** | 5,694 | 258 | 15.58% | 15.50% | +0.07 | 1.000 (ns) | **13.2%** | **0.002** |

### Day-of-Week & Hourly Conversion Patterns
![Day and Hour Lift](reports/figures/fig3_day_hour_conversion_lift.png)

### Incremental Campaign ROI Sensitivity Matrix
![ROI Sensitivity Heatmap](reports/figures/fig4_roi_sensitivity_heatmap.png)

---

## 5. How to Reproduce This Analysis

```powershell
git clone <your-repo-url>
cd marketing-ab-testing-roi
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Place Kaggle marketing_AB.csv into data/raw/
# https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing

python src\phase1_ingest_clean.py
python src\phase2_experiment_audit.py
python src\phase3_statistical_inference.py
python src\phase4_roi_and_visuals.py
```

---

## 6. Assumptions & Limitations
* **Post-Treatment Exposure Caveat:** `total_ads` is observed cumulatively over the campaign rather than pre-assigned; users who browse more frequently naturally enter higher impression buckets. While the PSA group controls for browsing activity within each bucket, frequency-cap savings should be validated with an actual capped-vs-uncapped follow-up test.
* **Simulated Unit Economics:** Because the public dataset omits order values and media CPMs, profitability is presented as a transparent break-even sensitivity matrix rather than a single hardcoded ROI assumption.
* **No User Timestamps:** Individual conversion timestamps are absent, preventing time-to-conversion survival analysis or novelty-effect decay tracking over campaign weeks.

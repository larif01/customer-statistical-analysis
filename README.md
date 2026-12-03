# Customer Behavior & Statistical Analysis

[![Tests](https://github.com/larif01/customer-statistical-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/larif01/customer-statistical-analysis/actions/workflows/ci.yml)

An end-to-end statistical investigation of customer purchasing behavior using real UK online retail transactions.

## Research questions
- Do repeat customers have different average order values from one-time customers?
- Is purchase frequency associated with average order value?
- Can historical customer behavior predict subsequent spending?

## Data
Chen, D. (2015). [Online Retail](https://doi.org/10.24432/C5BW33). UCI Machine Learning Repository. CC BY 4.0. 541,909 source records, December 2010–December 2011. The application downloads the original dataset on demand. Missing customer IDs, cancellations and nonpositive prices or quantities are excluded. Gross purchase value is not net revenue. Duplicate lines are retained because their business meaning is unknown.

## Methodology
Customer is the unit of inference. Mann–Whitney U compares ticket distributions, with rank-biserial effect size. A seeded percentile bootstrap estimates a 95% confidence interval for the difference in mean ticket. Spearman correlation measures monotonic association. Both tests are exploratory; p-values are unadjusted. Frequency and ticket share an order-count denominator, and observation windows differ by customer; results are not causal. Monthly trends are descriptive, not proof of seasonality. Linear regression uses earlier-window customer features and later-window spending targets, including zero spend for nonreturners. A customer-disjoint random holdout is compared with a training-median baseline; this is not a rolling temporal backtest.

## Run locally
```bash
python -m venv .venv
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```
Activate the virtual environment before installing dependencies. Internet access is required for the original dataset. Alternatively, pass a local Excel path to load_data in the notebook.

## Structure
- src/analysis.py: ingestion, cleaning, customer metrics, inference and modeling
- notebooks/analysis.ipynb: reproducible exploratory workflow
- app.py: interactive dashboard
- tests/: deterministic unit tests
- .github/workflows/ci.yml: continuous integration

## Results
Run the notebook or dashboard to calculate results from the original dataset. No empirical results are claimed before execution.

## Advanced analysis
- RFM: percentile scores from 1 to 5, with higher scores representing more recent, frequent and valuable customers. Ties may create unequal groups. Segment rules are illustrative business heuristics.
- Classical ANOVA, median-centered Levene and Kruskal–Wallis tests compare ticket values across frequency segments. ANOVA is exploratory when assumptions fail; Kruskal–Wallis does not directly test means. No causal interpretation or confirmatory multiple-testing claim is made.
- Held-out residual plots diagnose the raw OLS model, before the nonnegative prediction clipping used in the performance report.

## Reproduce real-data results
Run `python -m scripts.run_analysis` to generate `reports/results.json`. The [Real data analysis workflow](https://github.com/larif01/customer-statistical-analysis/actions/workflows/analysis.yml) also generates a downloadable aggregate JSON artifact. Results are not committed automatically.

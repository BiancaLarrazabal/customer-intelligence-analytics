# Customer Intelligence System

**Behavioral Segmentation, Retention Modelling and Predictive Analytics**

Bianca Larrazabal Greppo | Data Science & Business Analytics | v1.0.0

An AI-assisted learning and portfolio project investigating historical retail transactions through data engineering, SQL, unsupervised learning, temporal purchase prediction and an interactive decision-support dashboard. The application explores precomputed results, rather than performing live inference.

## Key results

| Indicator | Result |
|---|---:|
| Raw transaction lines | 541,909 |
| Cleaned transaction lines | 536,641 |
| Descriptive customer population | 4,324 |
| RFM segments | 4 |
| Predictive customer-date observations | 24,244 |
| Held-out temporal test observations | 10,881 |
| Test ROC-AUC | 0.7314 |
| Test Average Precision | 0.5950 |
| Test F1 | 0.5429 |
| Top 10% monthly prioritization lift | 2.5054 |

## Methodology

1. Audit transaction quality, missing identifiers and exact duplicates. Classify special stock codes and reconcile cancellations using FIFO within matching customer, product, country and unit price.
2. Build relational SQLite tables and validate references. Engineer cutoff-specific customer features.
3. Compare K-Means and hierarchical clustering; assess resampling stability; select four descriptive RFM segments and use PCA for visualization.
4. Analyze observed repurchases and cohorts, excluding incomplete follow-up periods.
5. Construct eight temporal snapshots and a binary 30-day observed purchase target. Train on April–July 2011, validate in August and evaluate the frozen model on September–November. Select Random Forest, sigmoid calibration and an F1-based threshold (0.3127025102893771).
6. Evaluate individual and grouped permutation importance and integrate descriptive segments and predicted probabilities into rule-based decision support.

## Run the dashboard

From the repository root, using a Python 3.13 environment comparable to the original Colab runtime:

```bash
python -m venv .venv
# Activate the virtual environment for your operating system
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The five pages cover overview, customer exploration, cohorts, predictive performance and model explainability. No model training or data download is required for the dashboard.

## Research workflow and tests

Install `requirements-research.txt` in a separate research environment and open `notebooks/customer_intelligence_research.ipynb`. Run cells sequentially, starting with dataset acquisition (internet access required). The notebook retains experimental code and generates SQLite files and a separate `reproduced-artifacts/` directory. Its outputs are cleared for publication. The original Colab version is archived separately by the author. Full replay in a fresh environment has not yet been verified; research dependency versions are partially specified.

Reusable functions extracted from the notebook are in `src/`. The notebook still contains its own definitions, so it remains a standalone research workflow rather than a fully modular pipeline.

```bash
python -m unittest discover -s tests -v
```

The original Colab run recorded eight FIFO unit tests and twelve successful application regression tests. The latter report is in `reports/application_test_results.csv`. Browser review and a clean-environment installation remain pending.

## Limitations

FIFO matching is heuristic, not verified against actual return links. Exact duplicate removal is an assumption. Observed tenure is not actual customer lifetime; repeated customer snapshots are dependent. Temporal test performance does not imply external validity. Test class prevalence was inspected during dataset construction; test metrics did not drive fitting or threshold optimization. December 2011 scoring predicts an unobserved horizon ending January 9, 2012. Historical value is neither profit nor future revenue. Lift measures predictive concentration, not causal campaign uplift. The application is a research demonstration, not a production forecasting system.

## Data and attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33. Original data: CC BY 4.0. See `data/README.md` for transformations and attribution.

## Development transparency

ChatGPT provided substantial assistance with code generation, methodological guidance, debugging and documentation. The author executed the experiments in Colab and reviewed the results. Independent reproduction, modification and technical understanding are ongoing learning objectives.

## Code license

A code license has not yet been selected. The dataset attribution and license are separate from the code. Review and choose a code license before public release.

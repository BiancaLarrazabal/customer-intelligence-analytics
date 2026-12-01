
# Customer Intelligence System

### Behavioral Segmentation, Retention Modelling and Predictive Analytics

**Bianca Larrazabal Greppo**  
Data Science & Business Analytics | Research & Portfolio Project | Version 1.0.0

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-SQLite-003B57?logo=sqlite&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-F7931E)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-v1.0.0-26766F)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24729822.svg)](https://doi.org/10.5281/zenodo.24729822)
[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Launch%20Application-26766F?logo=streamlit&logoColor=white)](https://bianca-customer-intelligence.streamlit.app/)

**Live Interactive Application:**  
https://bianca-customer-intelligence.streamlit.app/

---

## 1. Project Overview

Customer Intelligence System is an end-to-end, AI-assisted data science research and portfolio project designed to investigate customer purchasing behavior, retention patterns and future repurchase probability using historical retail transactions.

The project integrates data engineering, relational database design, statistical analysis, unsupervised learning, supervised machine learning, model calibration, explainability and interactive business intelligence within a unified analytical workflow.

Its primary objective is to explore how transactional data can be transformed into interpretable customer intelligence and structured decision-support information.

The research uses the Online Retail dataset from the UCI Machine Learning Repository, comprising 541,909 transaction lines recorded between December 2010 and December 2011.

The final deliverable includes a historical research workflow, reusable Python functions, automated tests, processed analytical datasets and an interactive Streamlit dashboard.

The dashboard presents precomputed analytical and predictive results rather than performing live model inference.

## 2. Research Objectives

The project addresses six principal research objectives:

- Establish a reliable transactional data foundation through systematic quality assessment, cleaning and cancellation reconciliation.
- Identify meaningful customer segments based on historical purchasing behavior and retained monetary value.
- Investigate customer retention, repeat purchasing and cohort-level behavioral patterns.
- Estimate the probability of an observed purchase within a subsequent 30-day period.
- Evaluate predictive discrimination, calibration, temporal generalization and operational prioritization.
- Translate analytical findings into interpretable, rule-based commercial decision-support scenarios.

## 3. Key Results

### Dataset and Analytical Scope

| Indicator | Result |
|---|---:|
| Raw transaction lines | 541,909 |
| Cleaned transaction lines | 536,641 |
| Descriptive customer population | 4,324 |
| Customer behavioral features | 16 |
| Selected RFM segments | 4 |
| Predictive temporal snapshots | 8 |
| Predictive customer-date observations | 24,244 |
| Training observations | 10,223 |
| Validation observations | 3,140 |
| Held-out temporal test observations | 10,881 |
| Historical retained customer value | £8.29 million |

### Cancellation Reconciliation

A deterministic First-In, First-Out (FIFO) reconciliation procedure was implemented to associate eligible cancellation records with previous purchase transactions.

| Indicator | Result |
|---|---:|
| Eligible cancelled units | 267,711 |
| Matched cancelled units | 246,423 |
| Unmatched cancelled units | 21,288 |
| Unit reconciliation coverage | 92.05% |
| Monetary reconciliation coverage | 93.76% |

These figures represent reconciliation coverage under the defined matching assumptions, not independently verified matching accuracy.

Sensitivity analysis was conducted to examine the influence of two exceptional high-volume cancellation events on aggregate reconciliation coverage.

### Predictive Model Performance

The selected predictive configuration combines a Random Forest classifier, sigmoid probability calibration and a decision threshold optimized on the temporal validation period.

| Held-Out Test Metric | Result |
|---|---:|
| ROC-AUC | 0.7314 |
| Average Precision | 0.5950 |
| Accuracy | 72.25% |
| Balanced Accuracy | 67.29% |
| Precision | 53.76% |
| Recall | 54.83% |
| F1 Score | 0.5429 |
| Brier Score | 0.1746 |
| Log Loss | 0.5296 |
| Decision threshold | 0.3127 |

The held-out temporal test population has a positive-class prevalence of approximately 30.05%, providing a reference baseline for interpreting Average Precision.

Model selection, probability calibration and decision threshold optimization were completed without using held-out test performance as a tuning criterion.

### Customer Prioritization Performance

| Monthly Prioritization Group | Positive Outcomes Captured | Predictive Lift |
|---|---:|---:|
| Top 10% | 25.08% | 2.5054 |
| Top 20% | 40.73% | 2.0359 |
| Top 30% | 54.04% | 1.8009 |
| Top 50% | 72.48% | 1.4491 |

Prioritization lift measures the concentration of observed positive outcomes relative to random selection within the evaluated customer populations.

It does not represent incremental sales, causal campaign uplift or guaranteed financial returns.

## 4. Analytical Architecture

The project follows a sequential research architecture connecting transactional data with customer-level analytical and predictive outputs.

```mermaid
flowchart TD
    A[UCI Online Retail Dataset] --> B[Data Quality Assessment]
    B --> C[Data Cleaning and Classification]
    C --> D[FIFO Cancellation Reconciliation]
    D --> E[Relational SQLite Database]
    E --> F[Exploratory Data Analysis]
    F --> G[Customer Feature Engineering]
    G --> H[RFM Segmentation]
    G --> I[Retention and Cohort Analysis]
    G --> J[Temporal Predictive Dataset]
    J --> K[Machine Learning Comparison]
    K --> L[Hyperparameter Optimization]
    L --> M[Probability Calibration]
    M --> N[Held-Out Temporal Evaluation]
    N --> O[Model Explainability]
    H --> P[Customer Intelligence Layer]
    I --> P
    O --> P
    P --> Q[Interactive Streamlit Dashboard]
```

## 5. Research Methodology

### 5.1 Data Acquisition and Quality Assessment

The initial research stage evaluates the original dataset's structure, temporal coverage, missing values, duplicate records, exceptional transaction quantities, negative prices and inconsistencies between invoice identifiers and transaction types.

Particular attention is given to distinguishing merchandise transactions from logistics charges, discounts, accounting adjustments and other non-standard records.

The original dataset is preserved separately from the analytical transformations.

### 5.2 Data Engineering and Transaction Reconciliation

The cleaning workflow standardizes data types, customer identifiers, invoice references, product codes, country names and temporal attributes.

A FIFO-based reconciliation algorithm links eligible cancellation quantities to previously recorded purchases using matching customer, product, country and unit price.

The procedure supports partial cancellations, multiple purchase allocations and unmatched cancellation records.

Validation checks assess quantity conservation, chronological consistency and non-negative remaining purchase balances.

### 5.3 Relational Database Design

The project constructs a relational SQLite database to organize transactional records, matched cancellations and unmatched cancellations.

Primary keys, foreign keys, integrity constraints and indexes support structured querying, referential integrity and analytical validation.

SQL is used to investigate transaction volumes, customer populations, merchandise values and geographical patterns.

### 5.4 Exploratory Data Analysis

Exploratory analysis investigates:

- Transaction distributions and purchasing activity.
- Monthly sales and cancellation patterns.
- Geographical concentration.
- Customer monetary concentration.
- Purchase frequency and retained customer value.
- Exceptional observations and their influence on aggregate indicators.

The analysis distinguishes observed transaction values from accounting revenue and business profitability.

### 5.5 Customer Feature Engineering

Customer-level features are constructed using information available before each analytical cutoff date.

The predictive feature set comprises 16 behavioral variables covering:

| Feature Category | Variables |
|---|---|
| RFM behavior | Recency, Frequency, Monetary |
| Purchase value | Gross purchase value, average order value |
| Purchase volume | Gross units, retained units |
| Cancellation behavior | Cancellation value, cancellation ratio |
| Product diversity | Unique products |
| Customer history | Observed tenure, active months |
| Purchase intervals | Mean interval, interval variability |
| Interval availability | Two binary availability indicators |

Cancellation reconciliation is performed within the historical information available at each cutoff to reduce the risk of future-information leakage.

### 5.6 Unsupervised Customer Segmentation

Traditional RFM and extended behavioral feature configurations are compared using clustering techniques.

The research evaluates:

- K-Means clustering.
- Hierarchical agglomerative clustering.
- Feature transformations and scaling.
- Silhouette Score.
- Davies-Bouldin Index.
- Calinski-Harabasz Index.
- Cluster size distribution.
- Resampling stability using Adjusted Rand Index.
- Principal Component Analysis for visualization.

The selected descriptive segmentation uses four RFM-based customer groups.

| Customer Segment | Customers | Population Share |
|---|---:|---:|
| High-Value Frequent | 704 | 16.28% |
| Established Mid-Value | 1,232 | 28.49% |
| Recent Developing | 814 | 18.83% |
| Low-Engagement Inactive | 1,574 | 36.40% |

Segment names are descriptive analytical labels assigned according to observed purchasing characteristics.

They are not independently validated customer classifications.

### 5.7 Retention and Cohort Analysis

Customer retention is examined through observed repeat purchasing, time to second purchase and monthly acquisition-proxy cohorts.

| Repurchase Horizon | Observed Repurchase Rate |
|---|---:|
| 30 days | 21.93% |
| 60 days | 37.29% |
| 90 days | 47.30% |
| 180 days | 66.65% |

Each horizon is evaluated using its corresponding eligible customer population with sufficient follow-up time.

The analysis therefore does not interpret these values as a single survival curve.

Monthly cohorts are based on first observed purchases within the dataset, rather than verified customer acquisition dates.

### 5.8 Temporal Predictive Modelling

The supervised learning task estimates whether an eligible customer will record a purchase within 30 days following a specified cutoff date.

A chronological evaluation strategy is used instead of a conventional random train-test split.

| Partition | Snapshot Months | Observations |
|---|---|---:|
| Training | April–July 2011 | 10,223 |
| Validation | August 2011 | 3,140 |
| Held-out test | September–November 2011 | 10,881 |

The model comparison includes:

- Dummy Classifier.
- Logistic Regression.
- Decision Tree.
- Random Forest.
- Gradient Boosting.

Hyperparameter optimization uses expanding temporal validation windows within the training period.

The selected Random Forest model is subsequently combined with sigmoid calibration and a validation-based decision threshold.

The target represents an observed purchase event, not customer profitability, permanent churn or future net revenue.

### 5.9 Model Explainability

The research investigates the contribution of individual variables and related behavioral feature groups through:

- Mean Decrease in Impurity feature importance.
- Individual permutation importance.
- Grouped permutation importance.
- Comparison of feature importance rankings.

Purchase frequency and purchasing interval behavior emerge as important predictive information groups in the validation analysis.

The results provide global model interpretation and should not be understood as causal explanations or individual customer-level attribution.

### 5.10 Business Intelligence and Decision Support

The final analytical layer integrates descriptive customer segments, calibrated purchase probabilities, decision thresholds and historical monetary indicators.

Rule-based recommendations support the exploration of customer development, onboarding, retention and reactivation scenarios.

These recommendations are analytical hypotheses and have not been evaluated through controlled commercial interventions.

## 6. Interactive Dashboard

The Streamlit application provides five interconnected analytical modules.

| Module | Functionality |
|---|---|
| Executive Overview | Customer population, segmentation, monetary indicators and prioritization scenarios |
| Customer Explorer | Customer-level exploration, interactive filters and CSV export |
| Retention & Cohorts | Monthly cohort visualization and weighted retention indicators |
| Model Performance | Predictive metrics, temporal evaluation, calibration and prioritization lift |
| Model Explainability | Individual and grouped feature importance analysis |

The application includes interactive charts, customer filters, probability thresholds and scenario exploration.

The operational scoring example uses December 10, 2011 as the reference date and a 30-day prediction horizon ending January 9, 2012.

Observed outcomes for that final scoring horizon are unavailable.

The dashboard is intended as an analytical demonstration and does not constitute a production forecasting system.

## 7. Technology Stack

| Domain | Technologies and Methods |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Database management | SQL, SQLite |
| Statistical analysis | SciPy, descriptive statistics |
| Machine learning | scikit-learn |
| Unsupervised learning | K-Means, hierarchical clustering, PCA |
| Supervised learning | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting |
| Model validation | Temporal validation, GridSearchCV, classification metrics |
| Probability calibration | Sigmoid calibration |
| Explainable AI | Feature importance, permutation importance |
| Research visualization | Matplotlib, Seaborn |
| Interactive visualization | Plotly |
| Application development | Streamlit |
| Research environment | Google Colab, Jupyter Notebook |
| Software testing | unittest, Streamlit AppTest |
| Version control | Git, GitHub |

## 8. Repository Structure

```text
customer-intelligence-analytics/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   └── customer_intelligence_research.ipynb
│
├── reports/
│   ├── application_test_results.csv
│   └── refactoring_unit_tests.txt
│
├── src/
│   ├── __init__.py
│   ├── cleaning.py
│   ├── reconciliation.py
│   ├── features.py
│   └── evaluation.py
│
├── tests/
│   └── test_reconciliation.py
│
├── .gitignore
├── app.py
├── CITATION.cff
├── LICENSE
├── README.md
├── requirements.txt
└── requirements-research.txt
```

### Repository Components

- `notebooks/`: comprehensive research and experimental workflow.
- `src/`: reusable analytical functions extracted from the research notebook.
- `data/processed/`: precomputed analytical outputs required by the dashboard.
- `reports/`: documented automated testing results.
- `tests/`: reconciliation unit tests.
- `app.py`: interactive Streamlit application.
- `requirements.txt`: dashboard runtime dependencies.
- `requirements-research.txt`: extended research dependencies.
- `CITATION.cff`: machine-readable project citation information.

The raw dataset, generated SQLite databases, virtual environments and temporary research artifacts are excluded from version control.

## 9. Installation and Local Execution

### Requirements

- Python 3.13 recommended.
- Git or GitHub Desktop to obtain the repository.
- A modern web browser.

### Clone the Repository

```bash
git clone https://github.com/BiancaLarrazabal/customer-intelligence-analytics.git
cd customer-intelligence-analytics
```

Access permissions are required while the repository remains private.

### Windows — Command Prompt

Create a dedicated virtual environment.

```bat
py -3.13 -m venv "%USERPROFILE%\ci-env"
"%USERPROFILE%\ci-env\Scripts\activate.bat"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

A short virtual environment path is recommended on Windows to reduce potential filesystem path-length issues.

### macOS and Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The application is available locally at:

```text
http://localhost:8501
```

The dashboard uses processed datasets included in the repository. No model retraining, API credentials or original dataset download is required for local dashboard execution.

## 10. Research Reproduction

The complete experimental workflow is available in:

```text
notebooks/customer_intelligence_research.ipynb
```

To reproduce the research, install the extended dependencies in a separate Python environment.

```bash
python -m pip install -r requirements-research.txt
```

Open the research notebook in a compatible Jupyter or Google Colab environment and execute the cells sequentially, starting with dataset acquisition.

Internet access is required to retrieve the original dataset from the UCI Machine Learning Repository.

The notebook retains its experimental definitions and generates relational databases and research outputs in a separate `reproduced-artifacts/` directory.

Notebook outputs have been cleared for publication. The original executed Colab notebook is archived separately by the author.

Reusable functions are available in `src/`. The notebook retains its own function definitions and therefore remains a standalone research workflow rather than a fully modular production pipeline.

### Reproducibility Status

| Component | Status |
|---|---|
| Original research execution in Google Colab | Completed |
| Processed analytical artifacts | Available |
| Reconciliation unit testing | Completed |
| Dashboard regression testing | Completed |
| Fresh dashboard environment installation | Verified |
| Local dashboard execution on Windows | Verified |
| Browser-based visual review | Completed |
| Full notebook replay in a fresh environment | Pending |
| Complete research dependency locking | Pending |
| Cross-platform runtime verification | Pending |

The dashboard runtime and the complete research reproduction environment are treated as separate components.

## 11. Software Testing and Quality Assurance

The project includes automated reconciliation tests and documented application regression testing.

### Unit Tests

Run the reconciliation test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The test cases cover:

- Complete cancellation reconciliation.
- Partial cancellation reconciliation.
- Unmatched cancellations.
- FIFO allocation across multiple purchases.
- Protection against future purchase matching.
- Customer-level matching isolation.
- Unit price matching constraints.
- Excess cancellation quantities.

Eight reconciliation unit tests were successfully executed during the research and refactoring stages.

### Application Testing

Twelve automated Streamlit application regression tests were successfully executed during dashboard development.

The tests cover page initialization, customer filters, search functionality, empty-result handling, prioritization scenarios and explainability visualization.

The recorded results are available in:

```text
reports/application_test_results.csv
```

The dashboard was subsequently installed in a fresh Python virtual environment and visually reviewed using Google Chrome on Windows.

The application regression report documents the original development tests; it is not a continuous integration guarantee.

## 12. Research Limitations

The interpretation of this project is subject to several methodological and operational limitations.

**Data quality and reconciliation:** FIFO cancellation matching is heuristic and cannot be verified against actual return-to-purchase identifiers. Exact duplicate removal is an analytical assumption.

**Observation period:** The dataset represents a historical retail population observed over approximately one year. Observed tenure and first recorded purchase dates do not necessarily represent actual customer lifetime or acquisition dates.

**Temporal dependence:** Repeated customer snapshots are statistically dependent. Temporal evaluation reduces certain leakage risks but does not establish external validity.

**Retrospective research:** Test-class prevalence was inspected during dataset construction. Descriptive analyses also cover the broader historical period. Held-out predictive performance was not used for model fitting or decision threshold optimization.

**Prediction target:** The model estimates observed purchasing events. It does not estimate permanent churn, customer lifetime value, net profitability or causal customer response.

**Explainability:** Feature importance describes predictive contributions under the evaluated model and data distribution. Correlated variables and permutation assumptions affect interpretation.

**Commercial interpretation:** Historical retained monetary value is neither accounting profit nor future revenue. Prioritization lift measures predictive concentration rather than incremental campaign performance.

**Operational deployment:** The application presents precomputed historical results. It does not implement continuous model retraining, real-time inference, production monitoring or external CRM integration.

**Reproducibility:** A complete fresh-environment replay of the research notebook remains to be verified.

## 13. Data Source and Attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.

**Dataset DOI:**  
https://doi.org/10.24432/C5BW33

**Dataset repository:**  
https://archive.ics.uci.edu/dataset/352/online+retail

**Original dataset license:**  
Creative Commons Attribution 4.0 International (CC BY 4.0).

https://creativecommons.org/licenses/by/4.0/

The project applies data cleaning, transaction classification, cancellation reconciliation, feature engineering and analytical transformations to the original dataset.

Additional attribution and transformation information is provided in `data/README.md`.

## 14. Development Transparency

This project was developed as an AI-assisted research and learning initiative within the author's continuing education in data science and business analytics.

ChatGPT provided substantial assistance with code generation, methodological guidance, debugging, software development and documentation.

The author executed the experiments in Google Colab, reviewed the analytical results, organized the repository and performed local dashboard installation and visual verification.

Independent reproduction, code modification and deeper technical understanding remain active learning objectives.

This repository documents the research process, its analytical outputs and the current implementation rather than claiming fully independent software development or production-level engineering expertise.

## 15. Future Development

Potential extensions of the research include:

- Complete fresh-environment reproduction of the experimental workflow.
- Research dependency version locking.
- Automated continuous integration.
- Additional data quality and feature engineering tests.
- Fully modular research pipelines.
- Alternative temporal validation strategies.
- External dataset validation.
- Customer lifetime value estimation.
- Survival analysis and time-to-event modelling.
- Commercial intervention evaluation through controlled experimentation.
- Production-oriented model monitoring and inference architecture.

These items are proposed research extensions and are not implemented capabilities of the current release.

## 16. Citation

This software is archived in Zenodo and has a persistent Digital Object Identifier (DOI).

### Suggested citation (APA 7)

Larrazabal Greppo, B. (2026). *Customer Intelligence System: Behavioral Segmentation, Retention Modelling and Predictive Analytics* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24729822

### Persistent identifiers

- Version-specific DOI: https://doi.org/10.5281/zenodo.24729822
- All versions DOI: https://doi.org/10.5281/zenodo.24729821
- Author ORCID: https://orcid.org/0009-0002-9033-1235
- Source code: https://github.com/BiancaLarrazabal/customer-intelligence-analytics
- Interactive dashboard: https://bianca-customer-intelligence.streamlit.app/

Machine-readable citation metadata is available in the `CITATION.cff` file.

## 17. License

The project's original software components are distributed under the MIT License.

See the [LICENSE](LICENSE) file for the complete license text.

The original UCI Online Retail dataset remains subject to its separate Creative Commons Attribution 4.0 International license.

Third-party software dependencies retain their respective licenses.

## 18. Author

**Bianca Larrazabal Greppo**

Data Science & Business Analytics  
Research, Applied Data Analysis and Predictive Analytics

- Portfolio: https://biancalarrazabal.github.io/
- GitHub: https://github.com/BiancaLarrazabal
- ORCID: https://orcid.org/0009-0002-9033-1235

---

*Customer Intelligence System | Research & Portfolio Project | Version 1.0.0 | 2026*

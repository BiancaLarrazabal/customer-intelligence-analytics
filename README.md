# Customer Intelligence System

### Behavioral Segmentation, Retention Modelling and Predictive Analytics

**Bianca Larrazabal Greppo**  
Data Science & Business Analytics | Research & Portfolio Project | Version 1.1.0

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-SQLite-003B57?logo=sqlite&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-F7931E)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-v1.1.0-26766F)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)
[![Docker CI](https://github.com/BiancaLarrazabal/customer-intelligence-analytics/actions/workflows/docker-ci.yml/badge.svg?branch=main)](https://github.com/BiancaLarrazabal/customer-intelligence-analytics/actions/workflows/docker-ci.yml)
[![Azure](https://img.shields.io/badge/Cloud-Azure%20Container%20Apps-0078D4)](https://customer-intelligence.icyplant-34a21a55.spaincentral.azurecontainerapps.io)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24986459.svg)](https://doi.org/10.5281/zenodo.24986459)
[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Launch%20Application-26766F?logo=streamlit&logoColor=white)](https://bianca-customer-intelligence.streamlit.app/)

**Live interactive applications:**

- [Microsoft Azure Container Apps](https://customer-intelligence.icyplant-34a21a55.spaincentral.azurecontainerapps.io) — containerized cloud deployment.
- [Streamlit Community Cloud](https://bianca-customer-intelligence.streamlit.app/) — original deployment.
- [Public Docker Image](https://github.com/users/BiancaLarrazabal/packages/container/package/customer-intelligence-analytics) — GitHub Container Registry.

The Azure application may take longer to respond after inactivity because it is configured to scale to zero.

Version 1.1.0 extends the original v1.0.0 research release with containerization, automated software validation, image distribution and cloud deployment infrastructure. The analytical methodology and research results remain unchanged.

---

## 1. Project Overview

Customer Intelligence System is an end-to-end, AI-assisted data science research and portfolio project designed to investigate customer purchasing behavior, retention patterns and future repurchase probability using historical retail transactions.

The project integrates data engineering, relational database design, statistical analysis, unsupervised learning, supervised machine learning, model calibration, explainability and interactive business intelligence within a unified analytical workflow.

Its primary objective is to explore how transactional data can be transformed into interpretable customer intelligence and structured decision-support information.

The research uses the Online Retail dataset from the UCI Machine Learning Repository, comprising 541,909 transaction lines recorded between December 2010 and December 2011.

The final deliverable includes a historical research workflow, reusable Python functions, automated tests, processed analytical datasets and an interactive Streamlit dashboard.

The dashboard presents precomputed analytical and predictive results rather than performing live model inference.

The application runtime is packaged with Docker, validated through GitHub Actions and deployed on Microsoft Azure Container Apps using a public image hosted in GitHub Container Registry (GHCR).

The cloud deployment was manually validated on December 8, 2026.

## 2. Research Objectives

The project addresses six principal research objectives:

- Establish a reliable transactional data foundation through systematic quality assessment, cleaning and cancellation reconciliation.
- Identify meaningful customer segments based on historical purchasing behavior and retained monetary value.
- Investigate customer retention, repeat purchasing and cohort-level behavioral patterns.
- Estimate the probability of an observed purchase within a subsequent 30-day period.
- Evaluate predictive discrimination, calibration, temporal generalization and operational prioritization.
- Translate analytical findings into interpretable, rule-based commercial decision-support scenarios.

The application engineering extension introduces additional objectives:

- Provide a consistent and portable dashboard runtime.
- Automate dependency validation and reconciliation unit testing.
- Establish a versioned container distribution mechanism.
- Deploy the analytical application on managed cloud infrastructure.
- Evaluate initial application resource consumption and operational behavior.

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

### Available Deployment Environments

| Environment | Status | Access |
|---|---|---|
| Streamlit Community Cloud | Original deployment | [Open dashboard](https://bianca-customer-intelligence.streamlit.app/) |
| Microsoft Azure Container Apps | Containerized cloud deployment | [Open dashboard](https://customer-intelligence.icyplant-34a21a55.spaincentral.azurecontainerapps.io) |
| Local Python environment | Verified on Windows | localhost:8501 |
| Local Docker container | Verified | localhost:8501 |
| GitHub Container Registry | Public container distribution | [Open package](https://github.com/users/BiancaLarrazabal/packages/container/package/customer-intelligence-analytics) |

Both public cloud deployments provide the same historical analytical dashboard.

## 7. Technology Stack

| Domain | Technologies and Methods |
|---|---|
| Programming | Python 3.13 |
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
| Development environment | Visual Studio Code |
| Containerization | Docker, Docker Desktop |
| Container runtime | Linux-based Python 3.13 slim image |
| Local virtualization | WSL 2 |
| Continuous integration | GitHub Actions |
| Container registry | GitHub Container Registry (GHCR) |
| Cloud computing | Microsoft Azure Container Apps |
| Cloud infrastructure | Azure Resource Groups, managed Container Apps environment |
| Application networking | HTTPS ingress, HTTP routing |
| Scalability | HTTP-based automatic scaling |
| Operational monitoring | Azure native metrics |
| Cost governance | Azure Cost Management, budget alerts |

## 8. Repository Structure

```text
customer-intelligence-analytics/
│
├── .github/
│   └── workflows/
│       ├── docker-ci.yml
│       └── publish-image.yml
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
│   ├── refactoring_unit_tests.txt
│   └── docker-test-results.txt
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
├── .dockerignore
├── .gitignore
├── Dockerfile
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
- `Dockerfile`: application container definition.
- `.dockerignore`: exclusions from the Docker build context.
- `.github/workflows/docker-ci.yml`: automated build and validation workflow.
- `.github/workflows/publish-image.yml`: manually triggered image publication workflow.
- `CITATION.cff`: machine-readable project citation information.

The raw dataset, generated SQLite databases, virtual environments and temporary research artifacts are excluded from version control.

Research notebooks and raw datasets are also excluded from the Docker build context because the deployed dashboard uses precomputed analytical outputs.

## 9. Installation and Local Execution

### Requirements

- Python 3.13 recommended for native execution.
- Git or GitHub Desktop to obtain the repository.
- Docker Engine or Docker Desktop for containerized execution.
- A modern web browser.

### Option A — Native Python Environment

#### Clone the Repository

```bash
git clone https://github.com/BiancaLarrazabal/customer-intelligence-analytics.git
cd customer-intelligence-analytics
```

The repository is publicly accessible.

#### Windows — Command Prompt

Create a dedicated virtual environment.

```bat
py -3.13 -m venv "%USERPROFILE%\ci-env"
"%USERPROFILE%\ci-env\Scripts\activate.bat"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

A short virtual environment path is recommended on Windows to reduce potential filesystem path-length issues.

#### macOS and Linux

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

### Option B — Docker Container from GitHub Container Registry

The dashboard can be executed using the published container image without installing Python dependencies directly on the host operating system.

Pull the public container image:

```bash
docker pull ghcr.io/biancalarrazabal/customer-intelligence-analytics:1.0.0
```

Start the container:

```bash
docker run -d --name customer-intelligence -p 127.0.0.1:8501:8501 ghcr.io/biancalarrazabal/customer-intelligence-analytics:1.0.0
```

Open the application:

```text
http://localhost:8501
```

Check the container status:

```bash
docker ps
```

Inspect application logs:

```bash
docker logs customer-intelligence
```

Stop the application:

```bash
docker stop customer-intelligence
```

Restart the application:

```bash
docker start customer-intelligence
```

Remove the stopped container if required:

```bash
docker rm customer-intelligence
```

The validated container image currently uses the tag `1.0.0`. This image contains the dashboard runtime deployed on Microsoft Azure, while version 1.1.0 represents the expanded research software and engineering documentation.

### Option C — Build the Docker Image from Source

From the repository root:

```bash
docker build -t customer-intelligence:local .
```

Run the image:

```bash
docker run -d --name customer-intelligence-local -p 127.0.0.1:8501:8501 customer-intelligence:local
```

Run reconciliation unit tests within the container image:

```bash
docker run --rm customer-intelligence:local python -m unittest discover -s tests -v
```

Validate Python dependencies:

```bash
docker run --rm customer-intelligence:local python -m pip check
```

Check container health:

```bash
docker inspect --format="{{.State.Health.Status}}" customer-intelligence-local
```

The Dockerfile defines the Python runtime, dependency installation, application startup command and an HTTP health check.

The application listens on port 8501 within the container.

The container packages the dashboard runtime and its processed datasets, rather than the complete research execution environment.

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
| Dashboard regression testing | Completed during original development |
| Fresh dashboard environment installation | Verified |
| Local dashboard execution on Windows | Verified |
| Browser-based visual review | Completed |
| Docker image build | Verified |
| Containerized application execution | Verified |
| Python dependency validation within Docker | Passed |
| Containerized reconciliation unit tests | 8/8 passed |
| Linux-based GitHub Actions runtime validation | Passed |
| Public container image publication | Completed |
| Microsoft Azure deployment | Completed |
| Cloud dashboard functional validation | 5/5 modules |
| Full notebook replay in a fresh environment | Pending |
| Complete research dependency locking | Pending |
| Native macOS runtime verification | Pending |
| Multi-architecture container validation | Pending |
| Sustained cloud load testing | Pending |

The dashboard runtime and the complete research reproduction environment are treated as separate components.

Docker-based execution and cloud deployment improve application portability but do not constitute independent reproduction of the complete research workflow.

## 11. Software Testing and Quality Assurance

The project includes automated reconciliation tests, documented application regression testing, container validation and continuous integration.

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

### Container Validation

The dashboard container was tested locally on December 8, 2026.

| Validation | Result |
|---|---|
| Docker image build | Successful |
| Python runtime | Python 3.13 |
| Application startup | Successful |
| Dependency compatibility | Passed |
| Reconciliation unit tests | 8/8 passed |
| Container health check | Healthy |
| Browser access | Successful |

The recorded reconciliation test execution completed in 0.042 seconds.

The local container test results are available in:

```text
reports/docker-test-results.txt
```

This duration refers to one recorded unit test execution and does not represent application latency or cloud performance.

### Continuous Integration

The Docker CI workflow is defined in:

```text
.github/workflows/docker-ci.yml
```

The workflow runs on pushes to configured branches, pull requests targeting `main`, and manual dispatch.

```mermaid
flowchart TD
    A[Git Push or Pull Request] --> B[Checkout Repository]
    B --> C[Build Docker Image]
    C --> D[Validate Python Dependencies]
    D --> E[Run Reconciliation Unit Tests]
    E --> F[Start Application Container]
    F --> G[Validate HTTP Health Endpoint]
    G --> H{Validation Successful?}
    H -->|Yes| I[Successful CI Run]
    H -->|No| J[Display Available Application Logs]
    I --> K[Clean Up Container]
    J --> K
```

The workflow performs the following operations:

1. Checkout the repository.
2. Build the application container image.
3. Validate Python dependency compatibility.
4. Execute the reconciliation unit test suite.
5. Start the application container.
6. Validate the Streamlit health endpoint.
7. Display available application logs if validation fails.
8. Remove temporary containers after execution.

The workflow was successfully validated on the development branch, pull request and subsequent integration into `main`.

The original twelve dashboard regression tests are documented separately and are not currently rerun by this CI workflow.

### Development Workflow and Pull Request Validation

The Docker implementation was initially developed in a dedicated feature branch.

```text
feature/docker-containerization
```

The implementation was reviewed and integrated into the main branch through a GitHub Pull Request.

- [Pull Request #1](https://github.com/BiancaLarrazabal/customer-intelligence-analytics/pull/1)
- [Docker CI Workflow](https://github.com/BiancaLarrazabal/customer-intelligence-analytics/actions/workflows/docker-ci.yml)

The pull request incorporated four new files and 119 additional lines without deleting existing application code.

Both pre-merge automated checks passed successfully.

The main branch was subsequently validated through an additional CI execution.

### Container Image Publication

A separate GitHub Actions workflow builds, validates and publishes the application image to GitHub Container Registry.

```text
.github/workflows/publish-image.yml
```

The workflow is manually triggered and uses GitHub's workflow authentication token for registry access.

Its operations include:

- Build the Docker image.
- Validate installed Python dependencies.
- Execute reconciliation unit tests.
- Authenticate to GitHub Container Registry.
- Publish the validated container image.

The published image is publicly accessible:

```text
ghcr.io/biancalarrazabal/customer-intelligence-analytics:1.0.0
```

Publication evidence:

- [GitHub Container Registry Package](https://github.com/users/BiancaLarrazabal/packages/container/package/customer-intelligence-analytics)
- [Publish Docker Image Workflow](https://github.com/BiancaLarrazabal/customer-intelligence-analytics/actions/workflows/publish-image.yml)
- [Successful Publication Run #1](https://github.com/BiancaLarrazabal/customer-intelligence-analytics/actions/runs/4817944819)

The publication workflow does not automatically deploy the image to Azure.

### Cloud Deployment and Operational Architecture

The cloud deployment architecture separates the historical research workflow from application delivery and operational infrastructure.

```mermaid
flowchart LR
    A[GitHub Source Code] --> B[Docker CI]
    B --> C[Automated Software Validation]
    A --> D[Manual Image Publication Workflow]
    D --> E[Docker Image Build and Tests]
    E --> F[GitHub Container Registry]
    F -->|Manual Deployment| G[Azure Container Apps]
    H[Web Browser] <-->|HTTPS| G
    G --> I[Azure Native Metrics]
    G --> J[HTTP-Based Scaling]
    K[Azure Cost Management] --> L[Budget Notifications]
```

The containerized dashboard is deployed on Microsoft Azure Container Apps using a managed consumption-based environment.

The public application is available at:

https://customer-intelligence.icyplant-34a21a55.spaincentral.azurecontainerapps.io

### Cloud Infrastructure Configuration

| Parameter | Configuration |
|---|---|
| Deployment date | December 8, 2026 |
| Cloud provider | Microsoft Azure |
| Service | Azure Container Apps |
| Application | customer-intelligence |
| Container Apps environment | env-customer-intelligence |
| Resource group | rg-customer-intelligence |
| Region | Spain Central |
| Workload profile | Consumption |
| CPU allocation | 0.5 vCPU |
| Memory allocation | 1 GiB |
| Container registry | GitHub Container Registry |
| Container image tag | 1.0.0 |
| Public ingress | Enabled |
| Transport | HTTPS |
| Container target port | 8501 |
| Minimum replicas | 0 |
| Maximum replicas | 1 |
| Scaling mechanism | HTTP-based automatic scaling |
| Persistent log storage | Not configured |
| Monitoring | Azure native metrics and live log streaming |
| Deployment method | Manual deployment from published image |

The deployment was configured to minimize infrastructure complexity and resource consumption.

At the time of validation, the project resource group contained two resources:

- The Container App.
- The Container Apps environment.

No separate Azure Container Registry or Log Analytics workspace appeared in the project resource group.

### Cloud Functional Validation

All five dashboard modules were manually verified after deployment.

| Dashboard Module | Validation Status |
|---|---|
| Executive Overview | Passed |
| Customer Explorer | Passed |
| Retention & Cohorts | Passed |
| Model Performance | Passed |
| Model Explainability | Passed |

The application was accessed through its public HTTPS endpoint and the dashboard's charts, data presentation and interactive functionality were reviewed.

### Operational Monitoring

Azure native metrics were used to inspect:

- CPU usage.
- Memory working set.
- HTTP requests.
- Replica count.

The following results were observed during the initial deployment validation session on December 8, 2026.

| Indicator | Observed Result |
|---|---:|
| Reconciliation unit tests | 8/8 passed |
| Dashboard modules manually validated | 5/5 |
| Maximum memory working set | 332.7 MB |
| Allocated memory | 1 GiB |
| Approximate peak memory utilization | 31% |
| HTTP requests recorded | 142 |
| Maximum replica count observed | 1 |

The metrics were inspected using a one-hour monitoring window during initial application testing.

These figures represent initial functional observations rather than controlled benchmark results.

HTTP requests do not represent unique visitors. The observed memory utilization does not establish capacity under sustained or concurrent workloads.

### Automatic Scaling

The application is configured with HTTP-based automatic scaling, allowing the number of active replicas to vary between zero and one.

```mermaid
flowchart LR
    A[No Active Traffic] --> B[Scale-to-Zero Configuration]
    C[Incoming HTTP Request] --> D[Activate Application Replica]
    D --> E[Serve Dashboard]
    E --> F[Inactivity Period]
    F --> B
```

This configuration is intended to reduce idle resource consumption while maintaining public accessibility.

Actual scale-to-zero behavior after inactivity and cold-start performance remain to be independently observed.

### Cloud Cost Governance

A monthly budget and consumption alerts have been configured through Azure Cost Management.

| Budget Parameter | Configuration |
|---|---|
| Budget period | Monthly |
| Budget amount | EUR 5 |
| Notification threshold 1 | 50% |
| Notification threshold 2 | 80% |
| Notification threshold 3 | 100% |
| Budget scope | Azure for Students subscription |

Additional cost-management decisions include:

- Consumption-based infrastructure.
- Minimum replica count of zero.
- Maximum replica count of one.
- Public GitHub Container Registry instead of a dedicated Azure registry.
- No persistent application log storage configured.
- Native infrastructure metrics for initial monitoring.

Budget notifications do not impose an automatic spending cap.

Actual ongoing cloud costs remain to be evaluated through Azure Cost Management.

### Integration and Deployment Status

| Engineering Capability | Status |
|---|---|
| Version-controlled application | Implemented |
| Feature branch development | Implemented |
| Pull request validation | Implemented |
| Docker containerization | Implemented |
| Automated unit testing | Implemented |
| Automated dependency validation | Implemented |
| Continuous integration | Implemented |
| Automated container publication workflow | Implemented, manually triggered |
| Public container distribution | Implemented |
| Managed cloud deployment | Implemented |
| HTTPS application access | Implemented |
| Automatic scaling configuration | Implemented |
| Basic infrastructure monitoring | Implemented |
| Budget notifications | Implemented |
| Continuous delivery to Azure | Not implemented |
| Automated cloud deployment | Not implemented |
| Sustained load testing | Pending |
| Model drift monitoring | Not implemented |
| Continuous model retraining | Not implemented |

The current architecture represents a cloud-deployed analytical demonstration with continuous integration and container distribution, rather than a fully automated production MLOps platform.

## 12. Research Limitations

The interpretation of this project is subject to several methodological and operational limitations.

**Data quality and reconciliation:** FIFO cancellation matching is heuristic and cannot be verified against actual return-to-purchase identifiers. Exact duplicate removal is an analytical assumption.

**Observation period:** The dataset represents a historical retail population observed over approximately one year. Observed tenure and first recorded purchase dates do not necessarily represent actual customer lifetime or acquisition dates.

**Temporal dependence:** Repeated customer snapshots are statistically dependent. Temporal evaluation reduces certain leakage risks but does not establish external validity.

**Retrospective research:** Test-class prevalence was inspected during dataset construction. Descriptive analyses also cover the broader historical period. Held-out predictive performance was not used for model fitting or decision threshold optimization.

**Prediction target:** The model estimates observed purchasing events. It does not estimate permanent churn, customer lifetime value, net profitability or causal customer response.

**Explainability:** Feature importance describes predictive contributions under the evaluated model and data distribution. Correlated variables and permutation assumptions affect interpretation.

**Commercial interpretation:** Historical retained monetary value is neither accounting profit nor future revenue. Prioritization lift measures predictive concentration rather than incremental campaign performance.

**Operational deployment:** The application presents precomputed historical results. It does not implement continuous model retraining, real-time inference, model drift monitoring or external CRM integration.

**Cloud validation:** The cloud deployment has been functionally validated, but sustained load, concurrent user capacity, failure recovery, cold-start performance and long-term availability have not been evaluated.

**Infrastructure monitoring:** The available operational metrics describe application infrastructure behavior rather than predictive model quality or changes in customer data distributions.

**Scaling and cost:** Scale-to-zero is configured, but actual idle scaling and ongoing cloud expenditure require further observation.

**Continuous delivery:** Image publication and cloud deployment are separate operations. Automated deployment of new application versions to Azure has not been implemented.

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

The author also carried out the guided Docker, GitHub Actions, GitHub Container Registry and Microsoft Azure deployment steps, reviewed automated validation results and manually checked the cloud application.

Independent reproduction, code modification and deeper technical understanding remain active learning objectives.

This repository documents the research process, its analytical outputs and the current implementation rather than claiming fully independent software development or production-level engineering expertise.

## 15. Future Development

Potential extensions of the research include:

### Research and Data Science

- Complete fresh-environment reproduction of the experimental workflow.
- Research dependency version locking.
- Additional data quality and feature engineering tests.
- Fully modular research pipelines.
- Alternative temporal validation strategies.
- External dataset validation.
- Customer lifetime value estimation.
- Survival analysis and time-to-event modelling.
- Commercial intervention evaluation through controlled experimentation.

### Software Engineering and Cloud Infrastructure

- Extend continuous integration to additional application regression tests.
- Introduce automated data validation checks.
- Expand automated testing coverage.
- Establish immutable release image tags.
- Automate deployment to Azure through continuous delivery.
- Evaluate application cold-start performance.
- Verify scale-to-zero behavior under inactive conditions.
- Conduct controlled concurrent-user and load testing.
- Evaluate long-term resource consumption and cloud expenditure.
- Investigate infrastructure-as-code deployment.
- Evaluate container security hardening and image vulnerability scanning.

### Machine Learning Operations

- Modular model training and inference architecture.
- Version-controlled model artifacts.
- Automated model evaluation pipelines.
- Predictive performance monitoring.
- Data quality and model drift detection.
- Controlled retraining mechanisms.
- Production-oriented model governance.

These items are proposed research and engineering extensions and are not implemented capabilities of the current release.

## 16. Citation

The Customer Intelligence System is archived in Zenodo with persistent Digital Object Identifiers (DOIs), ensuring academic citation, version traceability and long-term accessibility.

Version 1.1.0 extends the original research software with Docker containerization, continuous integration, public container image distribution, Microsoft Azure deployment and infrastructure monitoring.

The original analytical methodology and predictive results remain unchanged.

### Suggested Citation (APA 7)

Larrazabal Greppo, B. (2026). *Customer Intelligence System: Behavioral Segmentation, Retention Modelling and Predictive Analytics* (Version 1.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24986459

### Persistent Identifiers and Project Resources

- Current version DOI (v1.1.0): https://doi.org/10.5281/zenodo.24986459
- Original version DOI (v1.0.0): https://doi.org/10.5281/zenodo.24729822
- All versions DOI: https://doi.org/10.5281/zenodo.24729821
- Author ORCID: https://orcid.org/0009-0002-9033-1235
- Source code: https://github.com/BiancaLarrazabal/customer-intelligence-analytics
- Interactive dashboard (Azure): https://customer-intelligence.icyplant-34a21a55.spaincentral.azurecontainerapps.io
- Interactive dashboard (Streamlit): https://bianca-customer-intelligence.streamlit.app/
- Container package: https://github.com/users/BiancaLarrazabal/packages/container/package/customer-intelligence-analytics

Machine-readable citation metadata is available in the `CITATION.cff` file.

### Version History

| Version | Release Date | Scope |
|---|---|---|
| 1.0.0 | December 1, 2026 | Original analytical research, predictive modelling, software implementation and interactive dashboard |
| 1.1.0 | December 8, 2026 | Docker containerization, continuous integration, public container registry, Azure cloud deployment, automatic scaling configuration and infrastructure monitoring |

Version 1.1.0 represents an application engineering and cloud infrastructure extension of the original research software, without introducing changes to the analytical methodology, historical datasets or trained predictive models.

## 17. License

The project's original software components are distributed under the MIT License.

See the [LICENSE](LICENSE) file for the complete license text.

The original UCI Online Retail dataset remains subject to its separate Creative Commons Attribution 4.0 International license.

Third-party software dependencies retain their respective licenses.

## 18. Author

**Bianca Larrazabal Greppo**

Data Science & Business Analytics  
Research, Applied Data Analysis and Predictive Analytics  
Machine Learning, Business Intelligence and Cloud Application Development

- Portfolio: https://biancalarrazabal.github.io/
- GitHub: https://github.com/BiancaLarrazabal
- ORCID: https://orcid.org/0009-0002-9033-1235

---

*Customer Intelligence System | Research & Portfolio Project | Version 1.1.0 | 2026*

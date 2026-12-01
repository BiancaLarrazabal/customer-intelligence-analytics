
# ==========================================
# CUSTOMER INTELLIGENCE SYSTEM
# Interactive Analytical Dashboard
# ==========================================

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Intelligence System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

NAVY = "#11283a"
TEAL = "#26766f"
GOLD = "#D6AB52"
GREY = "#899AA4"
BLUE = "#6588B3"

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"

SEGMENT_ORDER = [
    "High-Value Frequent",
    "Established Mid-Value",
    "Recent Developing",
    "Low-Engagement Inactive"
]

SEGMENT_COLORS = {
    "High-Value Frequent": NAVY,
    "Established Mid-Value": TEAL,
    "Recent Developing": GOLD,
    "Low-Engagement Inactive": GREY
}


# ==========================================
# 2. VISUAL IDENTITY
# ==========================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        color: #11283a;
        letter-spacing: -0.5px;
    }

    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e1e6e5;
        border-radius: 10px;
        padding: 18px;
    }

    div[data-testid="stMetricValue"] {
        color: #11283a;
        font-weight: 600;
    }

    section[data-testid="stSidebar"] {
        background-color: #edf2f1;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 3. DATA LOADING
# ==========================================

@st.cache_data
def load_data():

    filenames = [

        "customers",
        "segment_summary",
        "action_summary",
        "operational_prioritization",
        "test_evaluation",
        "monthly_test_evaluation",
        "test_prioritization",
        "test_calibration",
        "feature_importance",
        "grouped_feature_importance",
        "cohort_retention",
        "weighted_retention",
        "confusion_matrix"

    ]

    datasets = {}

    for name in filenames:

        path = DATA_DIR / f"{name}.csv"

        if name == "customers":

            datasets[name] = pd.read_csv(
                path,
                dtype={"CustomerID": str}
            )

        else:

            datasets[name] = pd.read_csv(path)

    with (DATA_DIR / "metadata.json").open(
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return datasets, metadata


try:

    datasets, metadata = load_data()

except (OSError, ValueError) as error:

    st.error(f"Unable to load analytical data: {error}")
    st.stop()


customers = datasets["customers"]

segments = datasets["segment_summary"]

threshold = metadata["decision_threshold"]

test_metrics = metadata["test_metrics"]


# ==========================================
# 4. REUSABLE DISPLAY FUNCTIONS
# ==========================================

def money(value):

    return f"£{value:,.2f}"


def percentage(value):

    return f"{value:.2%}"


def format_figure(fig, height=440):

    fig.update_layout(

        height=height,

        template="plotly_white",

        font=dict(
            family="Arial",
            color=NAVY
        ),

        margin=dict(
            l=25,
            r=25,
            t=45,
            b=35
        ),

        legend_title_text="",

        paper_bgcolor="#ffffff",

        plot_bgcolor="#ffffff"

    )

    return fig


def page_header(title, description):

    st.title(title)

    st.caption(description)

    st.divider()


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("Customer Intelligence")

    st.caption(
        "Behavioral Segmentation & Predictive Analytics"
    )

    st.divider()

    page = st.radio(

        "Navigation",

        [

            "Executive Overview",

            "Customer Explorer",

            "Retention & Cohorts",

            "Model Performance",

            "Model Explainability"

        ],

        label_visibility="collapsed"

    )

    st.divider()

    st.markdown("**Project information**")

    st.caption(
        f"Version: {metadata['project_version']}"
    )

    st.caption(
        f"Scoring date: {metadata['scoring_date']}"
    )

    st.caption(
        f"Prediction horizon: "
        f"{metadata['prediction_horizon_days']} days"
    )

    st.caption(
        "Model: Random Forest + Sigmoid Calibration"
    )

    st.caption(
        f"Decision threshold: {threshold:.4f}"
    )

    st.divider()

    st.markdown(
        "[Original UCI dataset]"
        f"({metadata['dataset_url']})"
    )

    st.caption(
        "Historical research demonstration. "
        "Not a live commercial forecasting service."
    )


# ==========================================
# 6. EXECUTIVE OVERVIEW
# ==========================================

if page == "Executive Overview":

    page_header(

        "Customer Intelligence System",

        "Customer segmentation, retention analytics "
        "and predictive decision support."

    )

    st.info(

        f"Historical scoring simulation: "
        f"{metadata['scoring_date']} to "
        f"{metadata['prediction_horizon_end']}. "
        "Future observed outcomes are unavailable."

    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Customers",
        f"{len(customers):,}"
    )

    k2.metric(

        "Historical retained value",

        f"£{customers['Monetary'].sum()/1e6:.2f}M"

    )

    k3.metric(

        "Mean purchase probability",

        percentage(
            customers[
                "Repurchase_Probability_30D"
            ].mean()
        )

    )

    k4.metric(

        "Above decision threshold",

        f"{customers['Predicted_Repurchase_30D'].sum():,}"

    )

    st.subheader("Customer segmentation")

    left, right = st.columns(2)

    with left:

        fig = px.pie(

            segments,

            names="Segment",

            values="Customers",

            color="Segment",

            color_discrete_map=SEGMENT_COLORS,

            hole=0.55,

            title="Customer population"

        )

        fig.update_traces(
            textinfo="percent+label",
            textposition="inside"
        )

        st.plotly_chart(
            format_figure(fig),
            width="stretch"
        )

    with right:

        fig = px.bar(

            segments,

            x="Total_Monetary",

            y="Segment",

            color="Segment",

            color_discrete_map=SEGMENT_COLORS,

            orientation="h",

            title="Historical retained monetary value"

        )

        fig.update_layout(
            showlegend=False,
            xaxis_tickprefix="£"
        )

        st.plotly_chart(
            format_figure(fig),
            width="stretch"
        )

    st.subheader("Segment purchase probability")

    fig = px.bar(

        segments,

        x="Mean_Predicted_Probability",

        y="Segment",

        color="Segment",

        color_discrete_map=SEGMENT_COLORS,

        orientation="h",

        text="Mean_Predicted_Probability"

    )

    fig.update_traces(
        texttemplate="%{text:.1%}",
        textposition="outside"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_tickformat=".0%",
        xaxis_range=[0, 1]
    )

    st.plotly_chart(
        format_figure(fig, 350),
        width="stretch"
    )

    st.subheader("Commercial decision support")

    actions = datasets["action_summary"].sort_values(
        "Customers"
    )

    fig = px.bar(

        actions,

        x="Customers",

        y="Recommended_Action",

        orientation="h",

        text="Customers",

        color_discrete_sequence=[TEAL]

    )

    st.plotly_chart(
        format_figure(fig),
        width="stretch"
    )

    st.caption(
        "Commercial recommendations are rule-based "
        "hypotheses and have not been causally validated."
    )

    st.subheader("Customer prioritization scenarios")

    scenarios = datasets[
        "operational_prioritization"
    ]

    options = [
        10, 20, 30, 50
    ]

    selected_fraction = st.select_slider(

        "Customer population to prioritize (%)",

        options=options,

        value=10

    )

    scenario = scenarios.loc[

        np.isclose(

            scenarios["Targeted_Fraction"],

            selected_fraction / 100

        )

    ].iloc[0]

    a, b, c, d = st.columns(4)

    a.metric(

        "Targeted customers",

        f"{int(scenario['Targeted_Customers']):,}"

    )

    b.metric(

        "Mean probability",

        percentage(
            scenario["Mean_Predicted_Probability"]
        )

    )

    c.metric(

        "Expected purchasing customers",

        f"{scenario['Expected_Purchase_Events']:,.1f}"

    )

    d.metric(

        "Historical value share",

        f"{scenario['Historical_Monetary_Share_Pct']:.2f}%"

    )

    st.caption(
        "Expected purchasing customers are model-based "
        "estimates, not observed outcomes or incremental sales."
    )


# ==========================================
# 7. CUSTOMER EXPLORER
# ==========================================

elif page == "Customer Explorer":

    page_header(

        "Customer Explorer",

        "Explore historical customer characteristics, "
        "estimated probabilities and proposed commercial actions."

    )

    f1, f2, f3 = st.columns(3)

    selected_segments = f1.multiselect(

        "Customer segments",

        options=SEGMENT_ORDER,

        default=SEGMENT_ORDER

    )

    selected_actions = f2.multiselect(

        "Commercial actions",

        options=sorted(
            customers["Recommended_Action"].unique()
        )

    )

    search_id = f3.text_input(

        "Customer ID",

        placeholder="Search customer..."

    )

    probability_range = st.slider(

        "Estimated purchase probability",

        min_value=0.0,

        max_value=1.0,

        value=(0.0, 1.0),

        step=0.01

    )

    minimum_value = st.number_input(

        "Minimum historical monetary value (GBP)",

        min_value=0.0,

        value=0.0,

        step=100.0

    )

    filtered = customers.loc[

        customers["Segment"].isin(
            selected_segments
        )

        &

        customers[
            "Repurchase_Probability_30D"
        ].between(*probability_range)

        &

        customers["Monetary"].ge(minimum_value)

    ].copy()

    if selected_actions:

        filtered = filtered.loc[

            filtered["Recommended_Action"].isin(
                selected_actions
            )

        ]

    if search_id.strip():

        filtered = filtered.loc[

            filtered["CustomerID"].str.contains(

                search_id.strip(),

                regex=False

            )

        ]

    filtered = filtered.sort_values(
        "Probability_Rank"
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(

        "Filtered customers",

        f"{len(filtered):,}"

    )

    m2.metric(

        "Historical monetary value",

        money(filtered["Monetary"].sum())

    )

    m3.metric(

        "Mean purchase probability",

        percentage(
            filtered["Repurchase_Probability_30D"].mean()
        ) if len(filtered) else "N/A"

    )

    if filtered.empty:

        st.warning(
            "No customers match the selected filters."
        )

    else:

        st.subheader("Customer value and purchase probability")

        fig = px.scatter(

            filtered,

            x="Monetary",

            y="Repurchase_Probability_30D",

            color="Segment",

            color_discrete_map=SEGMENT_COLORS,

            hover_data=[
                "CustomerID",
                "Frequency",
                "Recency"
            ],

            log_x=True,

            opacity=0.65

        )

        fig.add_hline(

            y=threshold,

            line_dash="dash",

            line_color=GREY,

            annotation_text="Decision threshold"

        )

        fig.update_yaxes(
            tickformat=".0%",
            range=[0, 1]
        )

        st.plotly_chart(
            format_figure(fig),
            width="stretch"
        )

        st.subheader("Customer intelligence table")

        visible_columns = [

            "CustomerID",

            "Segment",

            "Recency",

            "Frequency",

            "Monetary",

            "Repurchase_Probability_30D",

            "Probability_Rank",

            "Priority_Tier",

            "Recommended_Action"

        ]

        display_table = filtered[
            visible_columns
        ].copy()

        display_table["Repurchase_Probability_30D"] *= 100

        st.dataframe(

            display_table,

            hide_index=True,

            width="stretch",

            column_config={

                "Monetary": st.column_config.NumberColumn(
                    "Historical value (GBP)",
                    format="£%.2f"
                ),

                "Repurchase_Probability_30D":
                    st.column_config.ProgressColumn(
                        "Purchase probability (%)",
                        min_value=0,
                        max_value=100,
                        format="%.1f%%"
                    ),

                "Recency": "Recency (days)",

                "Frequency": "Purchase invoices",

                "Probability_Rank": "Priority rank",

                "Recommended_Action": "Proposed action"

            }

        )

        st.download_button(

            "Download filtered customers",

            data=filtered.to_csv(index=False),

            file_name="customer_intelligence_filtered.csv",

            mime="text/csv"

        )

    st.caption(
        "Probability ranks refer to the full scoring "
        "population, not the filtered subset."
    )


# ==========================================
# 8. RETENTION AND COHORTS
# ==========================================

elif page == "Retention & Cohorts":

    page_header(

        "Customer Retention & Cohorts",

        "Historical purchasing activity and monthly "
        "customer cohort analysis."

    )

    cohort = datasets[
        "cohort_retention"
    ].set_index("CohortMonth")

    fig = go.Figure(

        data=go.Heatmap(

            z=cohort.to_numpy(),

            x=cohort.columns.astype(str),

            y=cohort.index.astype(str),

            colorscale=[

                [0, "#f7f8f6"],

                [0.5, "#83b5af"],

                [1, TEAL]

            ],

            zmin=0,

            zmax=100,

            text=cohort.round(1).to_numpy(),

            texttemplate="%{text:.1f}",

            hoverongaps=False,

            colorbar=dict(
                title="Retention %"
            )

        )

    )

    fig.update_layout(

        xaxis_title="Months since first observed purchase",

        yaxis_title="Customer cohort"

    )

    fig.update_yaxes(
        autorange="reversed"
    )

    st.plotly_chart(

        format_figure(fig, 600),

        width="stretch"

    )

    st.caption(
        "Blank cells represent unavailable follow-up periods. "
        "The final incomplete calendar month is excluded."
    )

    st.subheader("Weighted monthly retention")

    retention = datasets["weighted_retention"]

    fig = px.line(

        retention,

        x="Month_Since_First_Purchase",

        y="Weighted_Retention_Pct",

        markers=True,

        hover_data=[
            "Observable_Cohorts",
            "Eligible_Customers"
        ],

        color_discrete_sequence=[TEAL]

    )

    fig.update_layout(

        xaxis_title="Months since first observed purchase",

        yaxis_title="Weighted retention (%)"

    )

    fig.update_yaxes(range=[0, 105])

    st.plotly_chart(
        format_figure(fig),
        width="stretch"
    )

    st.warning(

        "The eligible population changes across retention "
        "horizons. An increase in weighted retention does "
        "not necessarily indicate improving customer loyalty."

    )

    st.dataframe(

        retention.round(2),

        hide_index=True,

        width="stretch"

    )


# ==========================================
# 9. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    page_header(

        "Predictive Model Performance",

        "Reserved out-of-time evaluation — "
        "September to November 2011."

    )

    a, b, c, d = st.columns(4)

    a.metric(
        "ROC-AUC",
        f"{test_metrics['ROC_AUC']:.4f}"
    )

    b.metric(
        "Average Precision",
        f"{test_metrics['Average_Precision']:.4f}"
    )

    c.metric(
        "F1-Score",
        f"{test_metrics['F1']:.4f}"
    )

    d.metric(
        "Recall",
        percentage(test_metrics["Recall"])
    )

    st.caption(

        f"Test observations: "
        f"{metadata['test_observations']:,} | "

        f"Unique customers: "
        f"{metadata['test_unique_customers']:,}"

    )

    st.subheader("Evaluation across historical periods")

    monthly = datasets[
        "monthly_test_evaluation"
    ].copy()

    monthly["Month"] = pd.to_datetime(

        monthly["CutoffDate"]

    ).dt.strftime("%b %Y")

    fig = px.line(

        monthly,

        x="Month",

        y=["ROC_AUC", "Average_Precision", "F1"],

        markers=True,

        color_discrete_sequence=[
            NAVY, TEAL, GOLD
        ]

    )

    fig.update_yaxes(range=[0, 1])

    fig.update_layout(
        yaxis_title="Metric value"
    )

    st.plotly_chart(
        format_figure(fig),
        width="stretch"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Confusion matrix")

        confusion = datasets[
            "confusion_matrix"
        ].set_index("Outcome")["Observations"]

        matrix = [

            [

                confusion["True Negatives"],

                confusion["False Positives"]

            ],

            [

                confusion["False Negatives"],

                confusion["True Positives"]

            ]

        ]

        fig = go.Figure(

            data=go.Heatmap(

                z=matrix,

                x=["No purchase", "Purchase"],

                y=["No purchase", "Purchase"],

                text=matrix,

                texttemplate="%{text}",

                colorscale="Teal",

                showscale=False

            )

        )

        fig.update_layout(

            xaxis_title="Predicted class",

            yaxis_title="Observed class"

        )

        fig.update_yaxes(
            autorange="reversed"
        )

        st.plotly_chart(
            format_figure(fig, 370),
            width="stretch"
        )

    with right:

        st.subheader("Probability calibration")

        calibration = datasets[
            "test_calibration"
        ]

        st.dataframe(

            calibration.round(4),

            hide_index=True,

            width="stretch"

        )

        st.caption(
            "Probability calibration was selected using "
            "development data and frozen before test evaluation."
        )

        st.metric(

            "Brier Score",

            f"{test_metrics['Brier_Score']:.4f}"

        )

    st.subheader("Customer prioritization and lift")

    lift_data = datasets[
        "test_prioritization"
    ].copy()

    lift_data["Targeted_Pct"] = (

        lift_data["Targeted_Fraction"] * 100

    )

    lift_data["Captured_Pct"] = (

        lift_data["Buyer_Capture_Rate"] * 100

    )

    lift_data["Random_Capture_Pct"] = (

        lift_data["Expected_Random_Buyers"]

        / lift_data["Total_Buyers"]

        * 100

    )

    fig = px.line(

        lift_data,

        x="Targeted_Pct",

        y=["Captured_Pct", "Random_Capture_Pct"],

        markers=True,

        color_discrete_sequence=[TEAL, GREY]

    )

    fig.update_layout(

        xaxis_title="Monthly population targeted (%)",

        yaxis_title="Observed buyers captured (%)"

    )

    fig.update_yaxes(range=[0, 100])

    st.plotly_chart(
        format_figure(fig),
        width="stretch"
    )

    top10 = lift_data.loc[

        np.isclose(
            lift_data["Targeted_Fraction"],
            0.10
        )

    ].iloc[0]

    p1, p2, p3 = st.columns(3)

    p1.metric(

        "Top 10% lift",

        f"{top10['Lift']:.2f}x"

    )

    p2.metric(

        "Positive observations captured",

        f"{int(top10['Buyers_Captured']):,}"

    )

    p3.metric(

        "Buyer capture rate",

        percentage(top10["Buyer_Capture_Rate"])

    )

    st.caption(
        "Lift measures predictive concentration, "
        "not causal marketing uplift."
    )

    st.subheader("Complete test evaluation")

    st.dataframe(

        datasets["test_evaluation"].round(4),

        hide_index=True,

        width="stretch"

    )


# ==========================================
# 10. MODEL EXPLAINABILITY
# ==========================================

elif page == "Model Explainability":

    page_header(

        "Model Explainability",

        "Global interpretation of the frozen Random Forest "
        "using August 2011 validation observations."

    )

    importance = datasets["feature_importance"]

    grouped = datasets[
        "grouped_feature_importance"
    ]

    st.subheader("Individual feature importance")

    method = st.radio(

        "Interpretation method",

        [

            "Permutation importance",

            "Impurity-based importance"

        ],

        horizontal=True

    )

    if method == "Permutation importance":

        metric = "Permutation_Importance_Mean"

        error = "Permutation_Importance_Std"

        axis_label = "Mean decrease in Average Precision"

    else:

        metric = "Importance_Pct"

        error = None

        axis_label = "Relative importance (%)"

    plot_data = importance.sort_values(metric)

    fig = px.bar(

        plot_data,

        x=metric,

        y="Feature",

        orientation="h",

        error_x=error,

        color_discrete_sequence=[TEAL]

    )

    fig.update_layout(
        xaxis_title=axis_label
    )

    st.plotly_chart(

        format_figure(fig, 570),

        width="stretch"

    )

    st.subheader("Grouped permutation importance")

    fig = px.bar(

        grouped.sort_values("AP_Decrease_Mean"),

        x="AP_Decrease_Mean",

        y="Feature_Group",

        error_x="AP_Decrease_Std",

        orientation="h",

        color_discrete_sequence=[NAVY]

    )

    fig.update_layout(

        xaxis_title="Mean decrease in Average Precision",

        yaxis_title="Behavioral feature group"

    )

    st.plotly_chart(
        format_figure(fig),
        width="stretch"
    )

    st.info(

        "Purchase frequency and purchase intervals "
        "were the strongest feature groups in the "
        "grouped permutation experiments."

    )

    st.subheader("Methodological limitations")

    st.markdown(

        """
        - Feature importance does not establish causality.
        - Correlated features may share predictive information.
        - Permutations may create unrealistic combinations.
        - Global importance does not explain individual predictions.
        - Feature groups differ in size and composition.
        """

    )

    st.dataframe(

        grouped.round(5),

        hide_index=True,

        width="stretch"

    )


# ==========================================
# 11. PROJECT FOOTER
# ==========================================

st.divider()

with st.expander("Research methodology and limitations"):

    for limitation in metadata["limitations"]:

        st.markdown(f"- {limitation}")

    st.markdown(

        "Data source: [UCI Online Retail Dataset]"
        f"({metadata['dataset_url']})."

    )

st.caption(

    "Customer Intelligence System | "
    "Bianca Larrazabal Greppo | "
    "Data Science & Business Analytics | v1.0.0"

)

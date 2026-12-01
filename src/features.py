import pandas as pd
from .reconciliation import reconcile_transactions

def build_customer_features(data, cutoff_date):

    cutoff_date = pd.Timestamp(cutoff_date)

    # Prevent future information leakage

    history = data.loc[
        data["InvoiceDate"] < cutoff_date
    ].copy()

    # Reconcile transactions using only
    # information available at the cutoff date

    (
        eligible,
        matches,
        unmatched,
        balances
    ) = reconcile_transactions(history)

    # Extract original positive purchases

    purchases = eligible.loc[
        eligible["Quantity"] > 0
    ].copy()

    purchases["RetainedQuantity"] = (
        purchases["RowID"]
        .map(balances)
        .astype(int)
    )

    purchases["RetainedValue"] = (
        purchases["RetainedQuantity"] *
        purchases["UnitPrice"]
    )

    # Keep purchases with remaining units

    effective_purchases = purchases.loc[
        purchases["RetainedQuantity"] > 0
    ].copy()

    # --------------------------------------
    # ORIGINAL PURCHASE CHARACTERISTICS
    # --------------------------------------

    gross_features = (
        purchases.groupby("CustomerID")
        .agg(
            GrossPurchaseValue=(
                "TransactionValue", "sum"
            ),
            GrossUnits=("Quantity", "sum"),
            FirstObservedPurchase=(
                "InvoiceDate", "min"
            )
        )
    )

    # --------------------------------------
    # EFFECTIVE RFM FEATURES
    # --------------------------------------

    rfm = (
        effective_purchases
        .groupby("CustomerID")
        .agg(
            LastPurchase=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("RetainedValue", "sum"),
            RetainedUnits=(
                "RetainedQuantity", "sum"
            ),
            UniqueProducts=("StockCode", "nunique"),
            ActiveMonths=("YearMonth", "nunique")
        )
    )

    rfm["Recency"] = (
        cutoff_date - rfm["LastPurchase"]
    ).dt.days

    rfm["AverageOrderValue"] = (
        rfm["Monetary"] /
        rfm["Frequency"]
    )

    # --------------------------------------
    # CANCELLATION CHARACTERISTICS
    # --------------------------------------

    cancellations = eligible.loc[
        eligible["Quantity"] < 0
    ].copy()

    cancellation_features = (
        cancellations.groupby("CustomerID")
        .agg(
            CancellationValue=(
                "TransactionValue", "sum"
            )
        )
    )

    cancellation_features["CancellationValue"] = (
        cancellation_features[
            "CancellationValue"
        ].abs()
    )

    # --------------------------------------
    # PURCHASE INTERVAL CHARACTERISTICS
    # --------------------------------------

    invoice_dates = (
        effective_purchases.groupby(
            ["CustomerID", "InvoiceNo"],
            as_index=False
        )["InvoiceDate"]
        .min()
        .sort_values(
            ["CustomerID", "InvoiceDate"]
        )
    )

    invoice_dates["PurchaseInterval"] = (
        invoice_dates.groupby("CustomerID")
        ["InvoiceDate"]
        .diff()
        .dt.total_seconds() / 86400
    )

    interval_features = (
        invoice_dates.groupby("CustomerID")
        .agg(
            PurchaseIntervalMean=(
                "PurchaseInterval", "mean"
            ),
            PurchaseIntervalStd=(
                "PurchaseInterval", "std"
            )
        )
    )

    # --------------------------------------
    # COMBINE CUSTOMER FEATURES
    # --------------------------------------

    features = (
        rfm
        .join(gross_features)
        .join(cancellation_features)
        .join(interval_features)
    )

    features["CancellationValue"] = (
        features["CancellationValue"]
        .fillna(0)
    )

    features["CancellationRatio"] = (
        features["CancellationValue"] /
        features["GrossPurchaseValue"]
    )

    features["CustomerTenure"] = (
        cutoff_date -
        features["FirstObservedPurchase"]
    ).dt.days

    # Identify customers without sufficient
    # purchase history to estimate intervals

    features["HasPurchaseInterval"] = (
        features["PurchaseIntervalMean"]
        .notna()
        .astype(int)
    )

    features["HasIntervalVariability"] = (
        features["PurchaseIntervalStd"]
        .notna()
        .astype(int)
    )

    # --------------------------------------
    # SELECT MODEL FEATURES
    # --------------------------------------

    feature_columns = [
        "Recency",
        "Frequency",
        "Monetary",
        "GrossPurchaseValue",
        "GrossUnits",
        "RetainedUnits",
        "CancellationValue",
        "CancellationRatio",
        "AverageOrderValue",
        "UniqueProducts",
        "CustomerTenure",
        "ActiveMonths",
        "PurchaseIntervalMean",
        "PurchaseIntervalStd",
        "HasPurchaseInterval",
        "HasIntervalVariability"
    ]

    features = features[feature_columns].copy()

    # --------------------------------------
    # DATA VALIDATION
    # --------------------------------------

    assert features.index.is_unique

    assert (features["Frequency"] > 0).all()

    assert (features["Monetary"] > 0).all()

    assert (features["Recency"] >= 0).all()

    assert (
        features["RetainedUnits"] <=
        features["GrossUnits"]
    ).all()

    assert (
        features["Monetary"] <=
        features["GrossPurchaseValue"] + 0.000001
    ).all()

    assert (
        features["Recency"] <=
        features["CustomerTenure"]
    ).all()

    return features

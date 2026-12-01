import pandas as pd

special_code_mapping = {
    "POST": "Logistics",
    "DOT": "Logistics",
    "C2": "Logistics",
    "M": "Manual Adjustment",
    "D": "Discount",
    "S": "Sample",
    "BANK CHARGES": "Financial Charge",
    "AMAZONFEE": "Marketplace Fee",
    "CRUK": "Commission",
    "B": "Accounting Adjustment"
}

def clean_retail_data(data):

    cleaned = data.copy()

    # Remove additional exact duplicates

    cleaned = cleaned.drop_duplicates().copy()

    # Convert data types

    cleaned["InvoiceDate"] = pd.to_datetime(
        cleaned["InvoiceDate"],
        format="%m/%d/%Y %H:%M",
        errors="coerce"
    )

    cleaned["CustomerID"] = (
        cleaned["CustomerID"]
        .astype("Int64")
        .astype("string")
    )

    cleaned["InvoiceNo"] = (
        cleaned["InvoiceNo"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    cleaned["StockCode"] = (
        cleaned["StockCode"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    cleaned["Country"] = (
        cleaned["Country"]
        .astype("string")
        .str.strip()
        .replace({"EIRE": "Ireland"})
    )

    # Calculate signed transaction value

    cleaned["TransactionValue"] = (
        cleaned["Quantity"] *
        cleaned["UnitPrice"]
    )

    # Identify cancellation-coded transactions

    cleaned["IsCancellation"] = (
        cleaned["InvoiceNo"]
        .str.startswith("C", na=False)
    )

    # Classify product and special codes

    cleaned["ProductCategory"] = (
        cleaned["StockCode"]
        .map(special_code_mapping)
        .fillna("Merchandise Candidate")
    )

    # Identify gift vouchers

    gift_mask = (
        cleaned["StockCode"]
        .str.startswith("GIFT_", na=False)
    )

    cleaned.loc[
        gift_mask,
        "ProductCategory"
    ] = "Gift Voucher"

    # Create analytical time variables

    cleaned["Year"] = cleaned["InvoiceDate"].dt.year

    cleaned["Month"] = cleaned["InvoiceDate"].dt.month

    cleaned["YearMonth"] = (
        cleaned["InvoiceDate"]
        .dt.to_period("M")
        .astype(str)
    )

    cleaned["DayOfWeek"] = (
        cleaned["InvoiceDate"]
        .dt.day_name()
    )

    cleaned["Hour"] = cleaned["InvoiceDate"].dt.hour

    # Customer identification flag

    cleaned["CustomerIdentified"] = (
        cleaned["CustomerID"].notna()
    )

    return cleaned

from collections import defaultdict, deque
import pandas as pd

def reconcile_transactions(data):

    data = data.copy()

    # Restrict reconciliation to identifiable
    # merchandise transactions with positive prices

    eligible = data.loc[
        (data["ProductCategory"] == "Merchandise Candidate") &
        (data["CustomerIdentified"]) &
        (data["UnitPrice"] > 0) &
        (
            (
                (data["Quantity"] > 0) &
                ~data["IsCancellation"]
            ) |
            (
                (data["Quantity"] < 0) &
                data["IsCancellation"]
            )
        )
    ].copy()

    eligible["RowID"] = eligible.index

    eligible = eligible.sort_values(
        ["InvoiceDate", "RowID"]
    )

    # Store outstanding purchases

    purchase_queues = defaultdict(deque)

    # Store matching results

    matches = []
    unmatched = []
    purchase_balances = {}

    # Process transactions chronologically

    for row in eligible.itertuples(index=False):

        key = (
            row.CustomerID,
            row.StockCode,
            row.Country,
            row.UnitPrice
        )

        quantity = int(row.Quantity)

        # Register a new purchase

        if quantity > 0:

            purchase = {
                "RowID": row.RowID,
                "InvoiceNo": row.InvoiceNo,
                "InvoiceDate": row.InvoiceDate,
                "RemainingQuantity": quantity
            }

            purchase_queues[key].append(purchase)

            purchase_balances[row.RowID] = quantity

        # Process cancellation

        else:

            remaining = abs(quantity)

            queue = purchase_queues[key]

            while remaining > 0 and queue:

                purchase = queue[0]

                # Only match earlier purchases

                if purchase["InvoiceDate"] >= row.InvoiceDate:
                    break

                allocated = min(
                    remaining,
                    purchase["RemainingQuantity"]
                )

                matches.append({
                    "CustomerID": row.CustomerID,
                    "StockCode": row.StockCode,
                    "PurchaseRowID": purchase["RowID"],
                    "CancellationRowID": row.RowID,
                    "PurchaseInvoice": purchase["InvoiceNo"],
                    "CancellationInvoice": row.InvoiceNo,
                    "PurchaseDate": purchase["InvoiceDate"],
                    "CancellationDate": row.InvoiceDate,
                    "MatchedQuantity": allocated,
                    "UnitPrice": row.UnitPrice,
                    "MatchedValueGBP": allocated * row.UnitPrice
                })

                purchase["RemainingQuantity"] -= allocated

                purchase_balances[
                    purchase["RowID"]
                ] -= allocated

                remaining -= allocated

                if purchase["RemainingQuantity"] == 0:
                    queue.popleft()

            # Preserve unmatched cancellation quantities

            if remaining > 0:

                unmatched.append({
                    "CustomerID": row.CustomerID,
                    "StockCode": row.StockCode,
                    "CancellationRowID": row.RowID,
                    "CancellationInvoice": row.InvoiceNo,
                    "CancellationDate": row.InvoiceDate,
                    "UnmatchedQuantity": remaining,
                    "UnitPrice": row.UnitPrice,
                    "UnmatchedValueGBP": remaining * row.UnitPrice
                })

    match_columns = [
        "CustomerID", "StockCode",
        "PurchaseRowID", "CancellationRowID",
        "PurchaseInvoice", "CancellationInvoice",
        "PurchaseDate", "CancellationDate",
        "MatchedQuantity", "UnitPrice",
        "MatchedValueGBP"
    ]

    unmatched_columns = [
        "CustomerID", "StockCode",
        "CancellationRowID", "CancellationInvoice",
        "CancellationDate", "UnmatchedQuantity",
        "UnitPrice", "UnmatchedValueGBP"
    ]

    return (
        eligible,
        pd.DataFrame(matches, columns=match_columns),
        pd.DataFrame(unmatched, columns=unmatched_columns),
        purchase_balances
    )

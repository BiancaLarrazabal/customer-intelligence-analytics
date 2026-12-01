import unittest
import pandas as pd
from src.reconciliation import reconcile_transactions

def create_test_data(transactions):

    rows = []

    for i, transaction in enumerate(transactions):

        quantity = transaction["Quantity"]

        rows.append({
            "InvoiceNo": (
                f"C{i + 1}" if quantity < 0
                else str(i + 1)
            ),
            "StockCode": transaction.get(
                "StockCode", "10001"
            ),
            "CustomerID": transaction.get(
                "CustomerID", "TEST001"
            ),
            "Country": transaction.get(
                "Country", "United Kingdom"
            ),
            "Quantity": quantity,
            "UnitPrice": transaction.get(
                "UnitPrice", 10.0
            ),
            "InvoiceDate": pd.Timestamp(
                transaction["Date"]
            ),
            "ProductCategory": "Merchandise Candidate",
            "CustomerIdentified": True,
            "IsCancellation": quantity < 0
        })

    return pd.DataFrame(rows)

class TestReconciliation(unittest.TestCase):

    # Test 1: Full cancellation

    def test_full_cancellation(self):

        data = create_test_data([
            {"Quantity": 100, "Date": "2011-01-01"},
            {"Quantity": -100, "Date": "2011-01-02"}
        ])

        _, matched, unmatched, balances = (
            reconcile_transactions(data)
        )

        self.assertEqual(
            matched["MatchedQuantity"].sum(), 100
        )

        self.assertEqual(len(unmatched), 0)

        self.assertEqual(sum(balances.values()), 0)


    # Test 2: Partial cancellation

    def test_partial_cancellation(self):

        data = create_test_data([
            {"Quantity": 100, "Date": "2011-01-01"},
            {"Quantity": -30, "Date": "2011-01-02"}
        ])

        _, matched, unmatched, balances = (
            reconcile_transactions(data)
        )

        self.assertEqual(
            matched["MatchedQuantity"].sum(), 30
        )

        self.assertEqual(len(unmatched), 0)

        self.assertEqual(sum(balances.values()), 70)


    # Test 3: Cancellation without purchase

    def test_unmatched_cancellation(self):

        data = create_test_data([
            {"Quantity": -50, "Date": "2011-01-01"}
        ])

        _, matched, unmatched, _ = (
            reconcile_transactions(data)
        )

        self.assertEqual(len(matched), 0)

        self.assertEqual(
            unmatched["UnmatchedQuantity"].sum(), 50
        )


    # Test 4: Cancellation across multiple purchases

    def test_fifo_multiple_purchases(self):

        data = create_test_data([
            {"Quantity": 40, "Date": "2011-01-01"},
            {"Quantity": 60, "Date": "2011-01-02"},
            {"Quantity": -70, "Date": "2011-01-03"}
        ])

        _, matched, unmatched, balances = (
            reconcile_transactions(data)
        )

        self.assertEqual(
            matched["MatchedQuantity"].tolist(),
            [40, 30]
        )

        self.assertEqual(len(unmatched), 0)

        self.assertEqual(sum(balances.values()), 30)


    # Test 5: Prevent matching future purchases

    def test_future_purchase_protection(self):

        data = create_test_data([
            {"Quantity": -50, "Date": "2011-01-01"},
            {"Quantity": 50, "Date": "2011-01-02"}
        ])

        _, matched, unmatched, balances = (
            reconcile_transactions(data)
        )

        self.assertEqual(len(matched), 0)

        self.assertEqual(
            unmatched["UnmatchedQuantity"].sum(), 50
        )

        self.assertEqual(sum(balances.values()), 50)


    # Test 6: Prevent cross-customer matching

    def test_customer_isolation(self):

        data = create_test_data([
            {
                "Quantity": 100,
                "Date": "2011-01-01",
                "CustomerID": "A"
            },
            {
                "Quantity": -100,
                "Date": "2011-01-02",
                "CustomerID": "B"
            }
        ])

        _, matched, unmatched, balances = (
            reconcile_transactions(data)
        )

        self.assertEqual(len(matched), 0)

        self.assertEqual(
            unmatched["UnmatchedQuantity"].sum(), 100
        )

        self.assertEqual(sum(balances.values()), 100)


    # Test 7: Prevent matching different prices

    def test_price_consistency(self):

        data = create_test_data([
            {
                "Quantity": 50,
                "Date": "2011-01-01",
                "UnitPrice": 10.0
            },
            {
                "Quantity": -50,
                "Date": "2011-01-02",
                "UnitPrice": 12.0
            }
        ])

        _, matched, unmatched, _ = (
            reconcile_transactions(data)
        )

        self.assertEqual(len(matched), 0)

        self.assertEqual(
            unmatched["UnmatchedQuantity"].sum(), 50
        )


    # Test 8: Cancellation exceeds available quantity

    def test_excess_cancellation(self):

        data = create_test_data([
            {"Quantity": 40, "Date": "2011-01-01"},
            {"Quantity": -100, "Date": "2011-01-02"}
        ])

        _, matched, unmatched, balances = (
            reconcile_transactions(data)
        )

        self.assertEqual(
            matched["MatchedQuantity"].sum(), 40
        )

        self.assertEqual(
            unmatched["UnmatchedQuantity"].sum(), 60
        )

        self.assertEqual(sum(balances.values()), 0)

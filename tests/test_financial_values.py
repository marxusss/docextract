import unittest
from decimal import Decimal, localcontext

from metric_toolkit.financial import decimal_value, normalize_amount, map_accounts


class FinancialTests(unittest.TestCase):
    def test_accounting_sign_scale_and_aliases_preserve_source_rows(self):
        self.assertEqual(normalize_amount("(1,250.50)", scale="thousands"), Decimal("-1250500"))
        for value in (True, None, "NaN", "1,2", "(-2)", float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                decimal_value(value)
        rows = [
            {"label": "Net sales", "page": 2, "value": 10},
            {"label": "Other", "page": 3, "value": 5},
        ]
        result = map_accounts(rows, {"revenue": [" net SALES "]})
        self.assertEqual(
            result,
            [{**rows[0], "canonical_account": "revenue"}, {**rows[1], "canonical_account": None}],
        )
        with self.assertRaises(ValueError):
            map_accounts(rows, {"a": ["Net sales"], "b": ["NET SALES"]})

    def test_accounting_sign_does_not_round_at_ambient_precision(self):
        with localcontext() as context:
            context.prec = 2
            self.assertEqual(decimal_value("(12345.6789)"), Decimal("-12345.6789"))

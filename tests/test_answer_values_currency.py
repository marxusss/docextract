import unittest
from fractions import Fraction

from metric_toolkit.answer_values import iter_quantities, normalize_quantity


class CurrencyAnswerTests(unittest.TestCase):
    def test_scale_suffix_requires_a_word_boundary(self):
        self.assertIsNone(normalize_quantity("4.50 to 1.00"))
        self.assertEqual(list(iter_quantities("4.50 to 1.00")), [])
        self.assertEqual(
            normalize_quantity("4.5t"), (Fraction(9, 2), 1000000000000, "number", None)
        )


if __name__ == "__main__":
    unittest.main()

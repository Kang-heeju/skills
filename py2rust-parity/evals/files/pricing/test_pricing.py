import json
import unittest

from pricing import bulk_packs, loose_items, short_name, summarize, to_won


class PricingTest(unittest.TestCase):
    def test_bulk(self):
        self.assertEqual(bulk_packs(24), 2)
        self.assertEqual(loose_items(25), 1)

    def test_to_won(self):
        self.assertEqual(to_won(1234.4), 1234)
        self.assertEqual(to_won(1234.6), 1235)

    def test_short_name(self):
        self.assertEqual(short_name("Alice"), "Alice.")
        self.assertEqual(short_name("Christopher"), "Christ")

    def test_summarize(self):
        out = json.loads(
            summarize(
                [
                    {"customer": "Alice", "qty": 30, "unit_price": 10.0},
                    {"customer": "Bob", "qty": 5, "unit_price": 3.5, "discount": 0.1},
                ]
            )
        )
        self.assertEqual(out["count"], 2)
        self.assertEqual(out["rows"][0]["customer"], "Alice.")
        self.assertEqual(out["rows"][0]["packs"], 2)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for the two-pass comparison report."""
from collections import Counter
import csv
import unittest

from gaps import ROOT, compare


class Report(unittest.TestCase):
    def setUp(self):
        with (ROOT / "separate.csv").open() as source:
            self.rows = list(csv.reader(source))[1:]

    def test_archived_scope(self):
        statuses = Counter((r[0], r[-1]) for r in compare(self.rows))
        self.assertEqual(sum(statuses.values()), 80)
        self.assertEqual(statuses["products", "gap"], 33)
        self.assertEqual(statuses["products", "unresolved"], 5)
        self.assertEqual(statuses["auto", "lead"], 2)

    def test_reject_incomplete_or_duplicate_data(self):
        for rows in (self.rows[1:], self.rows + self.rows[:1],
                     [r for r in self.rows if r[5] != "faer"]):
            with self.assertRaises(ValueError):
                list(compare(rows))

    def test_reject_invalid_measurement(self):
        for index, value in [(6, "prefactored"), (7, "0"), (-1, "nan"), (-1, "1")]:
            bad = self.rows[0].copy()
            bad[index] = value
            with self.assertRaises(ValueError):
                list(compare([bad, *self.rows[1:]]))

    def test_require_the_same_peer_in_both_process_orders(self):
        for row in self.rows:
            if row[1:5] == ["Gemm", "128x128x128", "1", "1"]:
                fastest = "onemkl" if row[0] == "products-a" else "openblas"
                t = 100 if row[5] == "bismuth" else 10 if row[5] == fastest else 200
                row[7:13] = [str(t)] * 6
        result = next(r for r in compare(self.rows) if r[1:5] == ["Gemm", "128x128x128", "1", "1"])
        self.assertEqual(result[-1], "unresolved")

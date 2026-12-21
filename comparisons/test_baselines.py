import unittest
from unittest.mock import patch

from comparisons import upstream
from comparisons.paired import score


class Baselines(unittest.TestCase):
    def test_selects_annotated_release_not_head_or_lexical_max(self):
        old, new = "a" * 40, "b" * 40
        refs = (f"{old} HEAD\n{old} refs/tags/v0.3.9\n{old} refs/tags/v0.3.10\n"
                f"{new} refs/tags/v0.3.10^{{}}\n{old} refs/tags/v0.3.11-rc1\n")
        with patch("comparisons.upstream.subprocess.check_output", return_value=refs):
            self.assertEqual(upstream.check("openblas", new)["tag"], "v0.3.10")
            with self.assertRaises(ValueError):
                upstream.check("openblas", old)

    def test_no_fallback_to_default_branch(self):
        with patch("comparisons.upstream.subprocess.check_output", return_value="a" * 40 + " HEAD\n"):
            with self.assertRaises(KeyError):
                upstream.check("quda_laph")

    def test_openqcd_checks_content_and_marker(self):
        page = b'<a href="openQCD-2.4.3.tar.gz">file</a> (latest stable release)'
        with patch("comparisons.upstream.download", side_effect=[page, b"\x1f\x8bchanged", b"no release"]):
            with self.assertRaisesRegex(ValueError, "stale pin"):
                upstream.check("openqcd", "0" * 64)
            with self.assertRaises(ValueError):
                upstream.check("openqcd")

    def test_real_slice_pairing(self):
        # GPU269 Light: retain the slow first MG delivery; do not divide medians.
        times = {"GPU8": [129.000372677, 128.893647541, 129.056395083],
                 "MG": [188.492870865, 116.130101977, 115.658938514]}
        rows = [("A", i, a, t) for a, ts in times.items() for i, t in enumerate(ts)]
        _, _, worst = score("GPU8", ["MG"], ["A"], range(3), reversed(rows))
        self.assertAlmostEqual(worst, 1.1099072966157206)

    def test_cannot_hide_fast_rival_or_bad_field(self):
        plan = ("BI", ["default", "tuned"], ["A", "B"], range(3))
        rows = [(f, i, a, t) for f in plan[2] for i in plan[3]
                for a, t in [("BI", 10), ("default", 30), ("tuned", 8 if f == "B" else 15)]]
        _, limiting, worst = score(*plan, rows)
        self.assertEqual((limiting, worst), (("B", "tuned"), 1.25))
        for bad in (rows[:-1], rows + rows[:1], [r for r in rows if r[2] != "tuned"],
                    rows + [("C", 0, "BI", 10)]):
            with self.assertRaises(ValueError):
                score(*plan, bad)
        for t in (True, 0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                score(*plan, rows[:-1] + [("B", 2, "tuned", t)])


if __name__ == "__main__":
    unittest.main()

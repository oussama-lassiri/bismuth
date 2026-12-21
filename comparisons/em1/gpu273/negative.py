"""Exercise local rejection conditions against the archived logs."""

import math
import sys
import unittest
from pathlib import Path

from check_window import inspect

from screen import validate
from trials import raw_samples

folder = Path(sys.argv.pop(1))


class FailClosed(unittest.TestCase):
    def test_visit(self):
        row = {"batch": "N1l0", "method": "flow", "width": 12}
        warm, score = raw_samples(folder, row)
        row.update(phase="rank", method="GPU12")
        validate(row, [warm, score], {})
        for change in (
            {"cpu": [0] * 15 + [math.nan]},
            {"worst": math.inf},
            {"switches": 1},
            {"input": warm["input"]},
            {"delivery_ms": 0},
        ):
            with self.assertRaises(ValueError):
                validate(row, [warm, dict(score, **change)], {})
        with self.assertRaises(ValueError):
            validate(row, [warm], {})

    def test_stream(self):
        lines = (folder / "stream/flow.log").read_text().splitlines()
        inspect(lines, "flow")
        for marker in ("VERIFY ", "TILE ", "LOADED ", "STREAM "):
            with self.assertRaises(ValueError):
                inspect([s for s in lines if not s.startswith(marker)], "flow")
        for old, new in (
            ('"switches":0', '"switches":1'),
            ("errors=[", "errors=[NaN,"),
            ('"rc":0', '"rc":1'),
            ('"degree":12', '"degree":8'),
        ):
            with self.assertRaises(ValueError):
                inspect([s.replace(old, new) for s in lines], "flow")


if __name__ == "__main__":
    unittest.main()

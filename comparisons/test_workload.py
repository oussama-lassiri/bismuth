"""Run from the repository root with python3 -m unittest comparisons.test_workload."""
import io
import unittest

from comparisons.workload import HEADER, summarize


def trace(*events):
    return summarize(io.StringIO("\n".join([",".join(HEADER), *events])))


class WorkloadTests(unittest.TestCase):
    def test_overlap_not_double_counted(self):
        result = trace(
            "run,0,100,,,ok",
            "solve,5,55,,,ok",
            "solve,8,35,,,ok",
            "project,45,80,,,ok",
            "check,45,50,,,failed",
        )
        self.assertEqual(result["stage_ns"], {"solve": 50, "project": 35, "check": 5})
        self.assertEqual(result["excess_stage_ns_from_overlap"], 15)
        self.assertEqual(result["uncovered_ns"], 25)
        self.assertEqual(result["failed_stage_intervals"], 1)
        self.assertIsNone(result["repeated_request_pct"])

    def test_overlap_in_requests_is_not_stage_time(self):
        result = trace(
            "run,5,95,,,ok",
            "request,10,90,A,x,ok",
            "request,11,91,B,x,ok",
            "request,15,20,A,y,ok",
            "request,30,40,A,y,ok",
            "request,50,60,B,y,failed",
        )
        self.assertEqual(result["ids_shared_by_multiple_teams"], 1)
        self.assertEqual(result["successful_requests"], 4)
        self.assertEqual(result["failed_requests"], 1)
        self.assertEqual(result["repeated_request_pct"], 50)
        self.assertEqual(result["uncovered_ns"], 90)

    def test_missing_or_ambiguous_evidence_is_rejected(self):
        run = "run,0,10,,,ok"
        for bad in (run, "io,2,11,,,ok", "solve,5,5,,,ok", "other,-1,5,,,ok",
                    "request,1,3,x,,ok", "request,2,3,,id,ok", "invalid,0,7,,,ok"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trace(run, bad)
        with self.assertRaises(ValueError):
            trace("solve,0,7,,,ok")

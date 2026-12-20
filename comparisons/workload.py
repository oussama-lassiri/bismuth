"""Offline accounting for one authorized workflow trace (technical manual `13)."""
import argparse
import csv
import json
from collections import defaultdict

HEADER = ["stage", "start_ns", "end_ns", "team", "work_id", "status"]
STAGES = "gauge basis setup solve project contract io check wait other".split()


def coverage(intervals):
    """Duration of the union, even with nested or simultaneous intervals."""
    total = end = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize(stream):
    rows = csv.reader(stream, strict=True)
    if next(rows, []) != HEADER:
        raise ValueError(f"expected CSV header: {','.join(HEADER)}")
    spans = defaultdict(list)
    teams = defaultdict(set)
    requests = failures = failed_requests = 0
    for line, row in enumerate(rows, 2):
        if len(row) != 6:
            raise ValueError(f"line {line}: expected six fields")
        stage, start, end, team, work, status = row
        if stage not in STAGES + ["request", "run"] or status not in ("ok", "failed"):
            raise ValueError(f"line {line}: invalid stage or status")
        start, end = int(start), int(end)
        if not 0 <= start < end:
            raise ValueError(f"line {line}: expected 0 <= start_ns < end_ns")
        spans[stage].append((start, end))
        if stage == "run":
            run_status = status
        elif stage == "request":
            if not team.strip() or not work.strip():
                raise ValueError(f"line {line}: missing team or work ID")
            if status == "ok":
                teams[work].add(team)
                requests += 1
            else:
                failed_requests += 1
        elif status == "failed":
            failures += 1

    if len(spans["run"]) != 1:
        raise ValueError("expected exactly one run interval")
    first, last = spans.pop("run")[0]
    if any(a < first or b > last for group in spans.values() for a, b in group):
        raise ValueError("event outside run interval")
    spans.pop("request", None)
    wall = last - first
    covered = coverage(pair for group in spans.values() for pair in group)
    durations = {stage: coverage(group) for stage, group in spans.items()}
    return {
        "run_status": run_status,
        "wall_ns": wall,
        "stage_ns": durations,
        "stage_pct_of_wall": {s: 100 * ns / wall for s, ns in durations.items()},
        "uncovered_ns": wall - covered,
        "excess_stage_ns_from_overlap": sum(durations.values()) - covered,
        "failed_stage_intervals": failures,
        "failed_requests": failed_requests,
        "successful_requests": requests,
        "unique_successful_ids": len(teams),
        "ids_shared_by_multiple_teams": sum(len(ids) > 1 for ids in teams.values()),
        "repeated_request_pct": 100 * (requests - len(teams)) / requests if requests else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=argparse.FileType("r", encoding="utf-8"))
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.trace), indent=2))
    except (ValueError, csv.Error) as error:
        parser.error(str(error))

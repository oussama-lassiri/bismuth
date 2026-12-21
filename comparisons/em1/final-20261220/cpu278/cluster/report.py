"""Read one job log. Stops at anything partial, unchecked or inconsistent."""

import json
import math
import sys
from pathlib import Path
from statistics import median


def parse(path):
    pairs, rivals, checked, external = {}, {}, {}, {}
    verified, head, worst = [], {}, []
    for line in path.read_text().splitlines():
        tag, _, data = line.partition(" ")
        if tag in ("CASE", "PLAN", "GAUGE", "INPUTS", "SOURCE", "CPU278"):
            assert tag not in head, tag
            head[tag] = data
        elif tag == "PAIR":
            item = json.loads(data)
            key = item["method"], item["run"]
            assert key not in pairs
            starts = sorted(int(r["start"]) for r in item["rows"])
            assert starts == list(range(0, item["n"], item["n"] // len(starts)))
            worst += [float(r["worst"]) for r in item["rows"]]
            pairs[key] = item
        elif tag == "RIVAL":
            item = json.loads(data)
            prefix, run, name = item["name"].split("-")
            assert prefix == "open" and (name, int(run)) not in rivals
            assert item["verified"].startswith(f"VERIFIED n={item['n']} ")
            worst.append(float(item["verified"].split("=")[-1]))
            rivals[name, int(run)] = item
        elif tag == "OPENQCD_CHECK":
            name, n, error = data.split()
            prefix, run, method = name.split("-", 2)
            assert prefix == "external" and (method, int(run)) not in external
            external[method, int(run)] = int(n.split("=")[1])
            worst.append(float(error.split("=")[1]))
        elif tag == "DELIVERED":
            method, _, word, n, error = data.split()
            assert word == "VERIFIED"
            verified.append((method, int(n.split("=")[1])))
            worst.append(float(error.split("=")[1]))
        elif tag == "CHECKED":
            item = json.loads(data)
            checked[item["method"], item["run"]] = item["seconds"]
    if not head.get("CPU278", "").startswith("COMPLETE "):
        raise ValueError(f"{path}: not complete")
    plan = json.loads(head["PLAN"])
    _, _, n, _, rounds = head["CPU278"].split()
    names, n, rounds = plan["methods"], int(n), int(rounds)
    assert rounds <= plan["rounds"]
    keys = {(m, i) for m in names for i in range(rounds)}
    assert rounds > 0 and keys == set(checked) == set(pairs) | set(rivals) and not set(pairs) & set(rivals)
    assert set(external) == set(pairs) and set(external.values()) == {n}
    assert sorted(verified) == sorted((m, n) for m, _ in pairs)
    assert worst and all(0 <= e <= 1e-10 for e in worst)
    rows = {}
    for key in keys:
        if key in pairs:
            item = pairs[key]
            total, setup, wall = item["solve"], item["build"], item["wall"]
            memory = sum(int(r["peak_kib"]) for r in item["rows"])
        else:
            item = rivals[key]
            setup, wall = item["setup_s"], item["process_wall_s"]
            total, memory = setup + n * item["solve_s"], item["peak_sum_kib"]
        assert item["n"] == n and math.isclose(total, checked[key], rel_tol=1e-9) and 0 <= setup < total < math.inf
        rows[key] = dict(total=total, setup=setup, each=(total - setup) / n, wall=wall, memory=memory / 2**20)
    return head, names, rounds, n, rows, {m for m, _ in pairs}, {m for m, _ in rivals}, pairs, max(worst)


def report(path):
    head, names, rounds, n, rows, mine, rivals, pairs, worst = parse(path)
    print(f"\n{path.name}: {head['CASE']}, {rounds} rounds, worst error {worst:.2e}")
    print("field", head["GAUGE"][:16], "inputs", head["INPUTS"][:16], head["SOURCE"])
    print(f"{'method':14}{'all ' + str(n) + ' inputs':>15}{'setup':>9}{'per input':>11}{'whole process':>15}{'memory':>10}")
    for m in names:
        mid = {k: median(rows[m, i][k] for i in range(rounds)) for k in rows[m, 0]}
        who = "Bismuth " if m in mine else "openQCD "
        print(f"{who + m:20}{mid['total']:8.3f}s{mid['setup']:8.3f}s{mid['each']:10.4f}s{mid['wall']:14.1f}s{mid['memory']:6.1f}GiB")
    for m in sorted(mine):
        for clock, text in (("total", f"all {n} inputs with setup"), ("each", "per input after setup")):
            # Against the fastest openQCD setting of the same round.
            ratios = sorted(rows[m, i][clock] / min(rows[r, i][clock] for r in rivals) for i in range(rounds))
            print(f"RATIO {m} / best openQCD, {text}: {median(ratios):.3f} [{ratios[0]:.3f}, {ratios[-1]:.3f}]")
    for (m, i), item in sorted(pairs.items()):
        if i == 0:
            for r in item["rows"]:
                k = int(r["n"]), int(r["steps"])
                print(f"DETAIL {m}: {k[1] * 8 / k[0]:.0f} steps and {int(r['corrections']) * 8 / k[0]:.1f} corrections per input, "
                      f"{1e3 * float(r['steps_s']) / k[1] / 8:.4f} ms per step and input, "
                      f"defects {1e3 * float(r['defect_s']) / k[0]:.2f}, copies {1e3 * float(r['copy_s']) / k[0]:.2f} ms per input, "
                      f"matrix {float(r['common_s']):.3f}, solver setup {float(r['build_s']):.3f} s")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) < 2:
        raise SystemExit("usage: python3 report.py LOG ... (without -O)")
    for arg in sys.argv[1:]:
        report(Path(arg))

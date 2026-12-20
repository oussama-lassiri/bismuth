"""Reject partial runs and recompute paired results from raw JSONL."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
import schedule

KIT = Path(__file__).resolve().parent
TOL = 1e-10
DIGEST = re.compile('[0-9a-f]{64}')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(phase):
    with (KIT/'A100-schedule.csv').open() as stream:
        reader = csv.reader(stream)
        require(next(reader) == schedule.header, 'column names')
        rows = list(reader)
    schedule.check(rows)
    return [dict(zip(schedule.header, r)) for r in rows if r[0] == phase]


def passes(row):
    extra = (row['phase'] == 'diagnostic' and row['block'] == '0'
             and row['memory'] == 'pinned' and row['pack'] == 'parallel')
    return [-1, 0, 1, 2] if extra else [-1, 0]


def validate(row, samples, identities, smoke=False):
    require([s['pass'] for s in samples] == passes(row), 'missing or misplaced delivery')
    for s in samples:
        tag = ('W' if s['pass'] < 0 else '') + row['batch_id']
        require(s['id'] == tag and s['workers'] == 16, 'wrong ID or worker count')
        lanes = s['lanes']
        require(len(lanes) == len(set(lanes)) == 16 and
                all(DIGEST.fullmatch(h) for h in lanes), 'missing or repeated input')
        digest = hashlib.sha256(bytes.fromhex(''.join(lanes))).hexdigest()
        require(s['input'] == digest and DIGEST.fullmatch(s['output']), 'bad fingerprint')
        if tag in identities:
            require(identities[tag] == lanes, 'different input bytes for same ID')
        else:
            require(all(set(lanes).isdisjoint(old) for old in identities.values()), 'source reuse')
            identities[tag] = lanes
        for key in ('delivery_ms', 'api_ms', 'verify_ms', 'elapsed_ms', 'prep_ms',
                    'setup_ms', 'cpu_setup_ms', 'canonical_alloc_ms', 'peak_kib'):
            require(math.isfinite(s[key]) and s[key] > 0, key)
        require(s['delivery_ms'] >= s['api_ms'] + s['pack_ms'] + s['unpack_ms'] - .001,
                'inconsistent clocks')
        require(len(s['cpu']) == 16 and all(0 <= v <= TOL for v in s['cpu']), 'CPU residual')
        if row['solver'] == 'Poly8':
            require(s['rc'] == 0 and 0 <= s['worst'] <= TOL and s['mv'] > 0
                    and s['rst'] >= 0 and s['native_alloc_ms'] > 0, 'Poly8 status')
            require(s['pack_ms'] > 0 and s['unpack_ms'] > 0 and
                    0 <= s['internal_ms'] < math.inf, 'Poly8 clocks')
            if row['phase'] == 'diagnostic':
                require(len(s['events']) == 8 and all(0 <= v < math.inf for v in s['events'])
                        and s['switches'] in (0, 1), 'instrumentation')
            else:
                require('events' not in s, 'instrumented ranking')
        else:
            require(len(s['true_res']) == 16 and all(0 <= v <= TOL for v in s['true_res'])
                    and 0 <= s['agreement'] <= TOL, 'QUDA residual or operator')
            require(len(s['iter']) * int(row['width']) == 16 and
                    all(i > 0 for i in s['iter']), 'QUDA tile counters')
            require((s['mg_setup_ms'] > 0) == (row['solver'] == 'MG'), 'hierarchy')
            require(s['pack_ms'] == s['unpack_ms'] == 0, 'QUDA layout')
            if not smoke and s['pass'] == 0:
                require(s['tune_entries_after'] == s['tune_entries_before'], 'scored tuning miss')
        if s['pass'] > 0:
            require(len(s['repeat_delta']) == 16 and
                    all(0 <= v < math.inf for v in s['repeat_delta']), 'repeat check')


def ranked(data):
    for mass in schedule.families:
        for clock in ('delivery_ms', 'api_ms'):
            ratios = []
            for field in schedule.fields:
                table = {}
                for row, sample in data:
                    if (row['mass'], row['field']) == (mass, field):
                        key = row['solver'] + '/' + row['width']
                        table.setdefault(key, []).append(sample[clock]/16)
                for key, times in table.items():
                    print('RAW', mass, field, clock, key, times, 'median', median(times),
                          'range', min(times), max(times))
                    if key != 'Poly8/16':
                        paired = [a/b for a, b in zip(table['Poly8/16'], times)]
                        ratios.append(median(paired))
                        print('RATIO', mass, field, clock, key, paired, 'median', median(paired))
            print('DECISION', mass, clock, 'worst_paired_median', max(ratios),
                  'lead', max(ratios) < 1, 'ten_percent', max(ratios) <= .90)


def diagnostic(data):
    for mass in schedule.families:
        table = {}
        for row, sample in data:
            if row['mass'] == mass:
                table.setdefault((row['memory'], row['pack']), []).append(sample)
        for key, samples in table.items():
            stages = ('pack_ms', 'api_ms', 'unpack_ms', 'delivery_ms')
            times = {k: median(s[k] for s in samples)/16 for k in stages}
            conversion = median(s['pack_ms']+s['unpack_ms'] for s in samples)/16
            print('DIAG', mass, *key, 'ms/input', times, 'conversion', conversion,
                  'events_ms/batch', [median(col) for col in zip(*(s['events'] for s in samples))])
            if key == ('pinned', 'parallel'):
                print('TEST_GPU_TRANSPOSE', mass, conversion > 5)
        for fixed in ('serial', 'parallel', 'pinned', 'pageable'):
            a, b = ((('pinned', fixed), ('pageable', fixed)) if fixed in ('serial', 'parallel')
                    else ((fixed, 'parallel'), (fixed, 'serial')))
            for clock in ('delivery_ms', 'api_ms'):
                print('CONTRAST', mass, a, '/', b, clock,
                      median(x[clock]/y[clock] for x, y in zip(table[a], table[b])))


def analyze(path, phase):
    expected = plan(phase)
    visits = [json.loads(line) for line in Path(path).read_text().splitlines()]
    require([v['row'] for v in visits] == expected, 'visit list does not match schedule')
    devices = {s['gpu_uuid'] for v in visits for s in v['samples']}
    require(len(devices) == 1 and re.fullmatch('[a-f0-9]{32}', next(iter(devices))), 'mixed devices')
    identities, fields, data = {}, {}, []
    for v in visits:
        row = v['row']
        sha = v['field_sha']
        require(DIGEST.fullmatch(sha) and fields.setdefault(row['field'], sha) == sha
                and len(set(fields.values())) == len(fields), 'field identity')
        validate(row, v['samples'], identities)
        data.append((row, v['samples'][1]))
    (ranked if phase == 'rank' else diagnostic)(data)
    print('COMPLETE', phase, len(data), 'visits', sum(len(v['samples']) for v in visits),
          'batches', 'max_cpu_error', max(max(s['cpu']) for v in visits for s in v['samples']))


if __name__ == '__main__':
    analyze(sys.argv[1], sys.argv[2])

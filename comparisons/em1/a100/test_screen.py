"""CPU-only rejection tests. Synthetic records are never written to a job directory."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from analyze import analyze, passes, plan, validate
from run import command


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fixture(row):
    samples = []
    for p in passes(row):
        tag = ('W' if p < 0 else '')+row['batch_id']
        lanes = [digest(tag+str(i)) for i in range(16)]
        sample = dict(gpu_uuid='a'*32, id=tag, lanes=lanes, output=digest('answer'), workers=16,
                      input=hashlib.sha256(bytes.fromhex(''.join(lanes))).hexdigest(),
                      cpu=[1e-11]*16, peak_kib=1, elapsed_ms=15, prep_ms=1, verify_ms=1,
                      setup_ms=1, cpu_setup_ms=1, canonical_alloc_ms=1, api_ms=9,
                      delivery_ms=11, pack_ms=0, unpack_ms=0)
        sample['pass'] = p
        if row['solver'] == 'Poly8':
            sample.update(mv=1, rst=1, worst=1e-11, rc=0, native_alloc_ms=1,
                          internal_ms=8, pack_ms=1, unpack_ms=1)
            if row['phase'] == 'diagnostic':
                sample.update(events=[1]*8, switches=0)
        else:
            sample.update(iter=[2]*(16//int(row['width'])), true_res=[1e-11]*16,
                          agreement=1e-15, mg_setup_ms=int(row['solver'] == 'MG'),
                          tune_entries_before=8, tune_entries_after=8)
        if p > 0:
            sample['repeat_delta'] = [0]*16
        samples.append(sample)
    return dict(row=row, samples=samples, field_sha=digest(row['field']))


class Validation(unittest.TestCase):
    def test_plans(self):
        for phase, count in [('rank', 168), ('diagnostic', 68)]:
            data = [fixture(row) for row in plan(phase)]
            self.assertEqual(sum(len(v['samples']) for v in data), count)
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                path = Path(tmp)/'fake'
                path.write_text(''.join(json.dumps(v)+'\n' for v in data))
                analyze(path, phase)
                with path.open('a') as f:
                    print(json.dumps(data[-1]), file=f)
                with self.assertRaises(ValueError):
                    analyze(path, phase)

    def test_corruption(self):
        row = plan('rank')[7]
        for k, v in [('true_res', [0]*15+[float('nan')]), ('cpu', [0]*15+[1.1e-10]),
                     ('workers', 8), ('tune_entries_after', 9), ('iter', []),
                     ('input', digest('wrong')), ('agreement', float('inf'))]:
            samples = fixture(row)['samples']
            samples[-1][k] = v
            with self.assertRaises(ValueError, msg=k):
                validate(row, samples, {})

    def test_pairing(self):
        rows = plan('rank')
        samples = fixture(rows[0])['samples']
        with self.assertRaises(ValueError):
            validate(rows[0], samples[::-1], {})
        with self.assertRaises(ValueError):
            validate(rows[0], samples, {'previous': samples[-1]['lanes']})
        with self.assertRaises(ValueError):
            validate(rows[0], samples, {samples[-1]['id']: ['different']})
        for row in plan('diagnostic'):
            cmd, _ = command(row, False)
            self.assertEqual(cmd[-5], '16')
            self.assertEqual(cmd[-9], row['field'])


if __name__ == '__main__':
    unittest.main()

"""Small deterministic tests for per-cell eligibility. No Slurm allocation needed."""
import csv
from pathlib import Path
import tempfile
import unittest
from measure import HEADER
from report import summarize


class Eligibility(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tags = ['candidate','previous','fast','slow']
        self.rows = []
        for rd in range(4):
            for pos,tag in enumerate(self.tags):
                for i in range(4):
                    self.rows.append(dict(case='projection',cpus='1,2',engine=tag,slot=pos,
                                          iteration=i,ms=[2,4,1,3][pos],peak_kib=100,
                                          max_rel=0,failed=0,output_sha256='same',input_sha256='input',
                                          throttle_before='NA',throttle_after='NA',**{'pass':rd}))

    def evaluate(self):
        raw,summary = self.root/'raw.csv',self.root/'summary.csv'
        with raw.open('w') as f:
            log = csv.DictWriter(f,fieldnames=HEADER)
            log.writeheader()
            log.writerows(self.rows)
        summarize(raw,summary,self.tags,4)
        with summary.open() as f:
            return {r['engine']:r for r in csv.DictReader(f)}

    def test_strict_failure(self):
        self.rows[8]['failed'] = 1
        data = self.evaluate()
        self.assertEqual(data['candidate']['fastest_passing_vendor'],'slow')
        self.assertEqual(data['fast']['paired_wins_vs_vendor'],'NA')
        self.assertEqual(data['candidate']['paired_wins_vs_vendor'],'4')

    def test_no_passing_vendor(self):
        self.rows[8]['output_sha256'] = 'different'
        self.rows[12]['failed'] = 1
        self.assertEqual(self.evaluate()['candidate']['fastest_passing_vendor'],'NONE')

    def test_input_mismatch(self):
        self.rows[-1]['input_sha256'] = 'different'
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_missing_pass(self):
        del self.rows[-4:]
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_missing_iteration(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.evaluate()


if __name__=='__main__':
    unittest.main()

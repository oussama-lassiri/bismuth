    def test_schedule(self):
        plan = list(schedule(mass, False))
        primes = [r for r in plan if r["phase"] == "prime"]
        rows = [r for r in plan if r["phase"] == "rank"]
        n = 6 if mass == "light" else 11
        self.assertEqual(len(primes), 6 if mass == "light" else 18)
        self.assertEqual(plan, primes+rows)
        self.assertEqual(len(rows), 6*n)
        self.assertEqual(len({r["batch"] for r in rows}), 6)
        positions = defaultdict(list)
        for i, r in enumerate(rows):
            positions[(r["method"], r["width"])].append(i % n + 1)
        self.assertEqual(len(positions), n)
        for pos in positions.values():
            self.assertEqual(len(pos), 6)
            self.assertEqual(mean(pos), (n+1)/2)


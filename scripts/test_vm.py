"""Negative controls for the offline VM study validator."""
import re
import unittest

from verify_vm import GUESTS, validate


class GuestStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = GUESTS[-1].read_text(encoding="utf-8")

    def test_complete_runs(self):
        for path in GUESTS:
            with self.subTest(kernel=path.name):
                data = validate(path.read_text(encoding="utf-8"))
                self.assertEqual({size: len(rows) for size, rows in data.items()},
                                 {65536: 16, 1048576: 16})

    def reject(self, old, new):
        self.assertIn(old, self.sample)
        with self.assertRaises(ValueError):
            validate(self.sample.replace(old, new))

    def test_missing_or_duplicate_trials(self):
        self.reject("\n2\trestore\t", "\n1\trestore\t")
        last = next(line for line in self.sample.splitlines() if line.startswith("44\t"))
        self.reject(last, "")
        self.reject("== recovery end", "== recovery end\n== recovery end")

    def test_reject_damaged_results(self):
        self.reject("dropped=0", "dropped=1")
        self.reject("jobs_err=82", "jobs_err=81")
        self.reject("fault case=cancel outcome=error", "fault case=cancel outcome=done")
        self.reject("reload 3: ok", "reload 3 failed")
        self.reject("== end", "Oops: unexpected\n== end")
        hook = re.search(r"^drm_sched_job_arm +yes +35105 +0$", self.sample, re.M)
        self.assertIsNotNone(hook)
        self.reject(hook[0], hook[0][:-1] + "1")

    def test_reject_false_success_or_bad_timing(self):
        for mode, column, replacement in (
            ("corrupt", 6, "65536"), ("alloc_fail", 5, "1"),
            ("restore", 6, "0"), ("restore", 5, "1"),
            ("restore", 3, "-5"), ("empty", 4, "NaN"),
        ):
            with self.subTest(mode=mode, column=column):
                line = next(row for row in self.sample.splitlines() if f"\t{mode}\t" in row)
                columns = line.split("\t")
                columns[column] = replacement
                self.reject(line, "\t".join(columns))


if __name__ == "__main__":
    unittest.main()

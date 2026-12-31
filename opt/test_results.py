"""Offline checks for experiment logs, estimators and sensor handling."""
import hashlib
import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path

import overhead
from rocm_guard import check_gpu


RESULTS = Path(__file__).with_name("results")


class Results(unittest.TestCase):
    def test_speed_study_preserves_trials_and_rejected_candidates(self):
        for experiment in ("optimizer", "train"):
            path = RESULTS.parents[1] / "docs" / "results" / f"jax-speed-{experiment}-cpu.json"
            run = json.loads(path.read_text())
            self.assertEqual(run["experiment"], experiment)
            self.assertEqual(run["backend"], "cpu")
            self.assertEqual(run["precision"], "fp32")
            self.assertEqual(run["verified_steps"], 3)
            cases = run["variants"]
            baseline = cases["tree" if experiment == "optimizer" else "scan_remat"]["median_ms"]
            self.assertEqual(len(run["rounds"]), 4)
            for sequence in run["rounds"]:
                self.assertCountEqual(sequence, cases)
            self.assertTrue(cases.keys().isdisjoint(run["rejected"]))
            for name, row in cases.items():
                with self.subTest(experiment=experiment, case=name):
                    times = row["samples_ms"]
                    self.assertEqual(len(times), len(run["rounds"]) * run["steps_per_round"])
                    self.assertTrue(all(math.isfinite(t) and t > 0 for t in times))
                    self.assertAlmostEqual(statistics.median(times), row["median_ms"])
                    quartiles = statistics.quantiles(times, n=4, method="inclusive")
                    self.assertAlmostEqual(quartiles[2] - quartiles[0], row["iqr_ms"])
                    self.assertAlmostEqual(baseline / row["median_ms"], row["speedup"])
            for row in run["rejected"].values():
                self.assertGreater(row["mismatches"], 0)

    def test_jax_summaries_match_the_raw_observations(self):
        for exp, count in (("train", 8), ("leaves", 3)):
            path = RESULTS.parents[1] / "docs" / "results" / f"jax-{exp}-cpu.json"
            run = json.loads(path.read_text())
            self.assertEqual(run["backend"], "cpu")
            self.assertEqual(run["experiment"], exp)
            cases = {item["variant"]: item for item in run["variants"]}
            self.assertEqual(len(cases), count)
            for name, item in cases.items():
                with self.subTest(variant=name):
                    times = item["samples_ms"]
                    self.assertEqual(len(times), run["trials"])
                    self.assertTrue(all(math.isfinite(t) and t > 0 for t in times))
                    self.assertAlmostEqual(item["median_ms"], statistics.median(times))
                    q = statistics.quantiles(times, n=4, method="inclusive")
                    self.assertAlmostEqual(item["iqr_ms"], q[2] - q[0])
                    m = item["memory_bytes"]
                    self.assertEqual(m["estimated"], m["arguments"] + m["outputs"]
                                     + m["temporaries"] - m["aliases"])
                    if exp == "train":
                        losses = item["losses_including_warmup"]
                        self.assertEqual(len(losses), run["trials"] + run["warmup"])
                        self.assertTrue(all(math.isfinite(x) for x in losses))
            if exp == "train":
                for base, compare in (("donated", "fused"), ("donated", "donated_unrolled"),
                                      ("clip_reference", "clip_two_pass")):
                    a, b = (cases[k]["losses_including_warmup"] for k in (base, compare))
                    self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 1e-5)

    def test_import_matches_preserved_snapshot(self):
        for line in (RESULTS / "SHA256SUMS").read_text().splitlines():
            expected, name = line.split()
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((RESULTS / name).read_bytes()).hexdigest(), expected)

    def test_reproduces_paired_estimate(self):
        rows = overhead.read_rows(RESULTS / "overhead_ab.jsonl")
        pairs = overhead.paired_rounds(rows)
        self.assertEqual(len(pairs), 8)
        self.assertEqual([r["loaded"] for r in rows], [True, False, False, True] * 4)
        for field, expected in (("rest", [-0.24, -4.03, 1.46]), ("wall", [-0.32, -3.31, 1.02])):
            result = overhead.paired_effect(pairs, field)
            self.assertEqual([round(x, 2) for x in result], expected)

    def test_invalid_pairs_are_never_silently_discarded(self):
        rows = overhead.read_rows(RESULTS / "overhead_ab.jsonl")
        for group in ([], rows[:-1], [rows[0]] * 2, [rows[1]] * 2 + rows):
            with self.assertRaises(ValueError):
                overhead.paired_rounds(group)

    def test_control_resample_used_for_denominator(self):
        # 50% or -25% are the only possible bootstrap changes with these controls.
        limits = overhead.boot_ci([{"x": 3}], [{"x": 2}, {"x": 4}], "x", n=500)
        self.assertEqual(limits, (-25.0, 50.0))

    def test_nonfinite_or_inconsistent_logs(self):
        rows = overhead.read_rows(RESULTS / "overhead_ab.jsonl")[:2]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trial.jsonl"
            for change in ({"loaded": 1}, {"wall": 0.1}, {"malloc": -1},
                           {"torch": float("nan")}, {"launch": 0}, {"module": "another"}):
                path.write_text(json.dumps(rows[0] | change) + "\n" + json.dumps(rows[1]))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    overhead.read_rows(path)

    def test_synthetic_lora_counts(self):
        run = json.loads((RESULTS / "lora_results.json").read_text())
        self.assertEqual(len(run["losses"]), run["optim"]["steps"])
        self.assertEqual(run["data"]["eval"], 60)
        self.assertAlmostEqual(run["baseline_acc"], 36 / 60)
        self.assertAlmostEqual(run["after_acc"], 59 / 60)
        self.assertAlmostEqual(run["after_acc_by_kind"]["held"], 29 / 30)


class Telemetry(unittest.TestCase):
    def test_requires_amd_low_clocks_and_valid_junction(self):
        with tempfile.TemporaryDirectory() as d:
            dev = Path(d)
            hw = dev / "hwmon" / "hwmon0"
            hw.mkdir(parents=True)
            (dev / "vendor").write_text("0x1002")
            level = dev / "power_dpm_force_performance_level"
            level.write_text("low")
            with self.assertRaisesRegex(RuntimeError, "no usable"):
                check_gpu(dev)
            (hw / "temp2_label").write_text("junction\n")
            temp = hw / "temp2_input"
            for value in ("", "bad", "-200", "85000", "95000"):
                temp.write_text(value)
                with self.subTest(value=value), self.assertRaises(RuntimeError):
                    check_gpu(dev)
            temp.write_text("57000")
            self.assertEqual(check_gpu(dev), 57.0)
            level.write_text("auto")
            with self.assertRaisesRegex(RuntimeError, "low clocks"):
                check_gpu(dev)
            (dev / "vendor").write_text("0x0000")
            with self.assertRaisesRegex(RuntimeError, "AMD"):
                check_gpu(dev)


if __name__ == "__main__":
    unittest.main()

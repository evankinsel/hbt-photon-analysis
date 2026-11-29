"""Offline regressions: python -m unittest -v test_nist_conformance.py"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import hbt_nist_acquisition as hbt
import nist_conformance as nc


def by_id(report):
    return {c["id"]: c for c in report["checks"]}


class HealthTestTests(unittest.TestCase):
    def test_cutoffs_match_published_values(self):
        # SP 800-90B: binary adaptive-proportion test, W=1024, H=1 -> cutoff 589.
        self.assertEqual(nc.adaptive_proportion_params(1.0, binary=True), (1024, 589))
        self.assertEqual(nc.adaptive_proportion_params(1.0, binary=False)[0], 512)
        self.assertEqual(nc.repetition_count_cutoff(1.0), 21)
        self.assertEqual(nc.repetition_count_cutoff(8.0), 4)
        with self.assertRaises(ValueError):
            nc.repetition_count_cutoff(0)

    def test_rct_and_apt_detect_stuck_source(self):
        s = np.random.default_rng(1).integers(0, 256, 10_000, dtype=np.uint8)
        self.assertEqual(nc.repetition_count_test(s, 4)["alarms"], 0)
        s[100:110] = 7
        self.assertGreaterEqual(nc.repetition_count_test(s, 4)["longest_run"], 10)
        self.assertEqual(nc.repetition_count_test(s, 4)["alarms"], 1)
        window, cutoff = nc.adaptive_proportion_params(4.0, binary=False)
        stuck = np.full(window * 3, 9, dtype=np.uint8)
        self.assertEqual(nc.adaptive_proportion_test(stuck, window, cutoff)["alarms"], 3)
        self.assertEqual(nc.adaptive_proportion_test(stuck[:10], window, cutoff)["windows"], 0)


class PreflightTests(unittest.TestCase):
    plan = {"sample_count": 1_000_000, "sp22_sequence_bits": 100_000, "provenance": "before_acquisition"}

    def test_short_run_is_labelled_diagnostic_and_full_run_is_not(self):
        short = by_id({"checks": nc.preflight(self.plan, 100_000, 60)})
        full = by_id({"checks": nc.preflight(self.plan, 2_000_000, 180)})
        self.assertEqual(short["PRE-TARGET"]["status"], nc.WARN)
        self.assertEqual(full["PRE-TARGET"]["status"], nc.PASS)
        self.assertIn("cps", full["PRE-RATE"]["detail"])
        self.assertEqual(full["PRE-22"]["status"], nc.INFO)  # 1e6 intervals < 11e6 needed

    def test_missing_metadata_and_estimator_warn_but_do_not_raise(self):
        items = by_id({"checks": nc.preflight(self.plan, None, None, "no_such_tool.exe",
                                              {"operator": None, "sample_id": "S1"})})
        self.assertEqual(items["PRE-META"]["status"], nc.WARN)
        self.assertEqual(items["PRE-90B-TOOL"]["status"], nc.WARN)
        self.assertIn("operator", nc.format_preflight(list(items.values())))


class RunEvaluationTests(unittest.TestCase):
    def make_run(self, folder, n=401):
        intervals = np.resize(np.array([300000, 100000, 100000, 300000]), n - 1)
        timestamps = np.concatenate(([0], np.cumsum(intervals)))
        for c in (2, 3):
            np.save(folder / f"raw_ch{c}.npy", timestamps)
        info = {"valid": True, "status": "complete", "channels": [2, 3],
                "missed_events": 0, "non_photon_tags": 0, "hardware_overflows": 0,
                "raw_events": {"2": n, "3": n}, "target_A": n, "wall_seconds": 1.0}
        hbt.save_json(folder / "acquisition.json", info)
        plan = {**hbt.sampling_plan("before_acquisition"), "sample_count": 201,
                "sp22_sequence_bits": 100, "sp22_block_bits": 20}
        hbt.save_json(folder / "sampling_plan.json", plan)
        return info

    def analyse(self, folder):
        with contextlib.redirect_stdout(io.StringIO()):
            return hbt.analyze(folder)

    def test_short_run_is_not_eligible_and_explains_why(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            self.make_run(folder)
            self.analyse(folder)
            report = nc.evaluate_run(folder)
            ids = by_id(report)
            self.assertEqual(report["verdict"], "NOT ELIGIBLE")
            self.assertEqual(ids["90B-DATA-A"]["status"], nc.FAIL)
            self.assertEqual(ids["90B-EST-A"]["status"], nc.NOT_RUN)
            self.assertEqual(ids["INT-LOSS"]["status"], nc.PASS)
            self.assertEqual(ids["INT-HASH"]["status"], nc.PASS)
            self.assertEqual(ids["90B-RESTART"]["status"], nc.UNASSESSED)
            self.assertTrue(report["next_steps"])
            self.assertTrue((folder / "NIST_SUMMARY.md").is_file())
            json.loads((folder / "nist_conformance.json").read_text())
            self.assertIn("NOT ELIGIBLE", nc.format_scorecard(report))

    def test_data_loss_and_tampering_are_failures(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            info = self.make_run(folder)
            self.analyse(folder)
            np.save(folder / "raw_ch2.npy", np.arange(401, dtype=np.int64) * 7)
            self.assertEqual(by_id(nc.evaluate_run(folder))["INT-HASH"]["status"], nc.FAIL)
            info["missed_events"] = 3
            hbt.save_json(folder / "acquisition.json", info)
            report = nc.evaluate_run(folder)
            self.assertEqual(by_id(report)["INT-LOSS"]["status"], nc.FAIL)
            self.assertEqual(report["verdict"], "NOT ELIGIBLE")

    def test_completed_estimator_enables_health_tests_and_stays_unassessed_elsewhere(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            self.make_run(folder)
            out = self.analyse(folder)
            rpt = json.loads((out / "nist_report.json").read_text())
            for label in "AB":
                rpt["channels"][label]["sp800_90b"] = {
                    "status": "completed", "initial_estimate_bits_per_symbol": 3.0}
            hbt.save_json(out / "nist_report.json", rpt)
            ids = by_id(nc.evaluate_run(folder))
            self.assertEqual(ids["90B-EST-A"]["status"], nc.INFO)
            self.assertIn(ids["90B-HEALTH-A"]["status"], (nc.PASS, nc.FAIL))
            self.assertIn("measurements", ids["90B-HEALTH-A"])
            self.assertEqual(ids["90B-MODEL"]["status"], nc.UNASSESSED)

    def test_blocked_analysis_and_missing_folder_do_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            self.assertEqual(nc.evaluate_run(folder)["verdict"], "NOT ELIGIBLE")
            info = self.make_run(folder)
            info["hardware_overflows"] = 1
            hbt.save_json(folder / "acquisition.json", info)
            self.analyse(folder)
            ids = by_id(nc.evaluate_run(folder))
            self.assertEqual(ids["INT-ANALYSIS"]["status"], nc.FAIL)


class AcquisitionIntegrationTests(unittest.TestCase):
    def run_collect(self, min_b, b_events):
        """Channel A reaches its target at once; B only arrives in the next block."""
        def block(ts, ch):
            item = Mock()
            item.getTimestamps.return_value = np.array(ts, dtype=np.int64)
            item.getChannels.return_value = np.array(ch, dtype=np.int32)
            item.getEventTypes.return_value = np.zeros(len(ts), dtype=np.int32)
            item.getMissedEvents.return_value = np.zeros(len(ts), dtype=np.int64)
            return item
        first = block([1, 3, 5, 7], [2, 2, 2, 2])
        later = block(list(range(10, 10 + 2 * b_events, 2)), [3] * b_events)
        empty = block([], [])
        driver = Mock()
        driver.createTimeTagger.return_value.getOverflows.return_value = 0
        driver.TimeTagStream.return_value.getData.side_effect = [first, empty, later, empty, empty]
        with patch.object(hbt, "TimeTagger", driver), patch.object(hbt.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()):
            return hbt.collect(target=4, timeout=1000, min_b=min_b)

    def test_run_waits_for_detector_b(self):
        raw, info = self.run_collect(min_b=5, b_events=6)
        self.assertEqual(len(raw[3]), 6)  # kept recording past A's target
        self.assertEqual(info["status"], "complete")

    def test_without_min_b_the_old_behaviour_is_unchanged(self):
        raw, info = self.run_collect(min_b=None, b_events=6)
        self.assertEqual(len(raw[3]), 0)  # stopped as soon as A hit its target
        self.assertEqual(info["status"], "complete")

    def test_acquisition_problems_is_shared(self):
        self.assertIs(hbt.acquisition_problems, nc.acquisition_problems)


if __name__ == "__main__":
    unittest.main()

"""Регрессия парного протокола на штатных рёбрах V0."""
import random
import unittest

from experiment_m5 import experiment, summarize


class TestExperimentM5(unittest.TestCase):
    def test_pairs_and_reproducibility(self):
        state = random.getstate()
        report = experiment()
        self.assertEqual(state, random.getstate())
        self.assertEqual(report, experiment())
        self.assertEqual(len(report["pairs"]), 29)
        for row in report["pairs"]:
            self.assertEqual(row["m3_edge"], row["m4_initial_edge"])
        self.assertEqual(report["summary"]["reference"]["outcomes"],
                         {"confirmed": 3, "stopped": 1})
        grid = report["summary"]["grid"]
        self.assertEqual(grid["outcomes"], {"confirmed": 12, "revised": 3,
                                           "stopped": 6, "no_feasible_edge": 4})
        self.assertEqual(grid["revision_rate_per_review"], 3 / 21)
        self.assertEqual(grid["m3_edge"]["agreement"], 12 / 21)
        self.assertEqual(grid["m4_final_edge"]["actions"], 15)

    def test_no_action_denominators(self):
        result = summarize([{"outcome": "no_feasible_edge", "m3_edge": None,
                             "m4_final_edge": None}])
        self.assertIsNone(result["revision_rate_per_review"])
        self.assertIsNone(result["m4_final_edge"]["agreement"])
        self.assertEqual(result["reflection_stop_rate_per_pair"], 0)

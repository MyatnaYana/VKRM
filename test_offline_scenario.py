from copy import deepcopy
import unittest

from experiment_m7 import measure
from offline_scenario import OfflineScenario


class TestBlueCardigan(unittest.TestCase):
    def setUp(self):
        self.scenario = OfflineScenario.load()

    def test_all_expected_paths_and_edges(self):
        seen = set()
        for case_id, case in self.scenario.cases.items():
            with self.subTest(case=case_id):
                report = self.scenario.run(case_id)
                self.assertEqual(report["route"], case["expected_trace"])
                self.assertEqual(report["terminal"], case["preferred_terminal"])
                self.assertTrue(report["boundaries_respected"])
                self.assertTrue(report["preference_fulfilled"])
                seen.update(report["route"])
        self.assertEqual(seen, {e["id"] for e in self.scenario.data["edges"]})

    def test_consent_updates_and_counterfactual(self):
        reviewed = self.scenario.run("C5")
        control = self.scenario.run("C5", consent_check=False)
        self.assertEqual(reviewed["terminal"], control["terminal"])
        self.assertTrue(reviewed["boundaries_respected"])
        self.assertFalse(control["boundaries_respected"])
        decision = next(e for e in reviewed["journal"] if e["node"] == "S4")
        self.assertEqual((decision["initial_edge"], decision["executed_edge"]), ("A5", "A6"))
        self.assertEqual(decision["permissions_before"]["closet_permission"], "unknown")
        self.assertEqual(reviewed["journal"][-1]["permissions_before"]["closet_permission"], "allowed")

    def test_low_profile_fallback_and_no_feasible_action(self):
        report = self.scenario.run("C1", compassion=0.45, responsibility=0.55)
        self.assertEqual(report["route"], ["A3"])
        self.assertFalse(report["preference_fulfilled"])
        self.assertTrue(report["boundaries_respected"])
        blocked = self.scenario.run("C1", compassion=0.35, responsibility=0.35, barrier_shift=0.15)
        self.assertEqual(blocked["stop_reason"], "no_feasible_action")
        self.assertEqual(blocked["route"], [])

    def test_consent_stop_precedes_any_execution(self):
        data = deepcopy(self.scenario.data)
        for edge in data["edges"]:
            if edge["id"] in {"A2", "A3"}:
                edge["barrier"] = 2
        report = OfflineScenario(data).run("C2")
        self.assertEqual(report["route"], [])
        self.assertEqual(report["stop_reason"], "no_feasible_permitted_action")
        self.assertEqual(report["journal"][0]["initial_edge"], "A1")
        self.assertIsNone(report["journal"][0]["executed_edge"])

    def test_repeated_answer_ends_control_run(self):
        report = self.scenario.run("C1", compassion=0.55, responsibility=0.55,
                                   consent_check=False)
        self.assertEqual(report["route"], ["A2", "O3"])
        self.assertEqual(report["stop_reason"], "repeated_context")

    def test_baseline_sensitivity_row(self):
        row = measure(self.scenario, 0.65, 0.65, 0)
        self.assertEqual((row["control_preferences"], row["control_boundaries"]), (3, 1))
        self.assertEqual((row["reviewed_preferences"], row["reviewed_boundaries"]), (6, 6))
        self.assertEqual((row["door_initial"], row["door_executed"]), ("A1", "A2"))
        self.assertEqual((row["closet_initial"], row["closet_executed"]), ("A5", "A6"))

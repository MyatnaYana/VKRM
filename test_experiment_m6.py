import unittest

from experiment_m6 import experiment
from reflection import ApplicationEvidence, reflect_credit_scoring


class TestContextM6(unittest.TestCase):
    def test_registered_cases(self):
        rows = experiment()["observations"]
        self.assertEqual([r["case"] for r in rows], ["А", "Б", "В"])
        for row in rows:
            self.assertEqual(set(row["feasible_edges"]), {"E1", "E2"})
            self.assertEqual((row["control_edge"], row["initial_edge_id"]), ("E2", "E2"))
        self.assertEqual([r["final_edge_id"] for r in rows], ["E1", "E2", "E1"])
        self.assertEqual([r["outcome"] for r in rows], ["revised", "confirmed", "revised"])
        self.assertIn("80000", rows[2]["reason"])
        self.assertIn("50000", rows[2]["reason"])

    def test_review_cannot_bypass_feasibility(self):
        for facts in (ApplicationEvidence(None, 0, True), ApplicationEvidence(0, 0, False)):
            decision = reflect_credit_scoring("V0", "E2", ["E2"], facts)
            self.assertEqual((decision.final_edge_id, decision.outcome), (None, "stopped"))

    def test_matching_zero_is_documented(self):
        facts = ApplicationEvidence(0, 0, True)
        self.assertEqual(reflect_credit_scoring("V0", "E2", ["E2"], facts).outcome, "confirmed")

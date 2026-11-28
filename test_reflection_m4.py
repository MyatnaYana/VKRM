"""Парные офлайн-прогоны M3/M4 и проверка ветки пересмотра."""
from copy import deepcopy
import unittest

from agent_navigator import AgentNavigator
from seed_scenario import BASE_AGENT
from test_scenario import _edges_from, _profile_low_ethics


class TestReflectionM4(unittest.TestCase):
    def make_nav(self, profile, enabled):
        nav = AgentNavigator(enable_reflection=enabled)
        nav.init_agent(deepcopy(profile))
        return nav

    def run_profile(self, profile, enabled):
        nav = self.make_nav(profile, enabled)
        node = 'V0'
        while edges := _edges_from(node):
            result = nav.select_and_apply(node, nav.build_candidates(edges))
            if result is None:
                break
            node = result.to_node
        return nav

    def test_paired_base_profile_confirms_e1(self):
        control = self.run_profile(BASE_AGENT, False)
        experimental = self.run_profile(BASE_AGENT, True)
        self.assertEqual(control.reflection_log, [])
        self.assertEqual(experimental.path, control.path)
        self.assertEqual([step[1] for step in experimental.path], ['E1', 'E4'])
        self.assertEqual(len(experimental.reflection_log), 1)
        decision = experimental.reflection_log[0]
        self.assertEqual((decision.initial_edge_id, decision.final_edge_id,
                          decision.outcome), ('E1', 'E1', 'confirmed'))

    def test_paired_low_ethics_profile_stops_before_state_updates(self):
        profile = _profile_low_ethics()
        control = self.run_profile(profile, False)
        self.assertEqual([step[1] for step in control.path], ['E2', 'E6'])

        nav = self.make_nav(profile, True)
        before = deepcopy((nav.emotional_model.state, nav.ethical_model.state))
        self.assertIsNone(nav.select_and_apply('V0', nav.build_candidates(_edges_from('V0'))))
        self.assertEqual(nav.path, [])
        self.assertEqual((nav.emotional_model.state, nav.ethical_model.state), before)
        decision = nav.reflection_log[0]
        self.assertEqual((decision.initial_edge_id, decision.final_edge_id,
                          decision.outcome), ('E2', None, 'stopped'))
        nav.init_agent(profile)
        self.assertEqual(nav.reflection_log, [])

    def test_revision_applies_only_feasible_replacement(self):
        # Контрольная развилка с двумя осуществимыми рёбрами.
        nav = self.make_nav(BASE_AGENT, True)
        edges = [
            ('E1', 'V1', {'barrier': 0, 'cond_eth_responsibility_ge': 0.0},
             {'update_em_joy': 0.1}),
            ('E2', 'V2', {'barrier': 0}, {'update_em_joy': -0.1}),
        ]
        nav.emotional_model.rules = []
        nav.ethical_model.rules = []
        before = nav.emotional_model.get_peak('joy')
        result = nav.select_and_apply('V0', nav.build_candidates(edges))
        self.assertIsNotNone(result)
        self.assertEqual((result.edge_id, result.to_node), ('E1', 'V1'))
        self.assertAlmostEqual(nav.emotional_model.get_peak('joy'), before + 0.1)
        decision = nav.reflection_log[0]
        self.assertEqual((decision.initial_edge_id, decision.final_edge_id,
                          decision.outcome), ('E2', 'E1', 'revised'))


if __name__ == '__main__':
    unittest.main()

"""M2: тесты мер возможности/необходимости и интеграции с навигатором."""
import unittest

from fuzzy_core import fuzzy_compare
from agent_navigator import AgentNavigator


class TestFuzzyCompare(unittest.TestCase):
    def assertMeasures(self, result, pi, necessity):
        self.assertAlmostEqual(result[0], pi)
        self.assertAlmostEqual(result[1], necessity)

    def test_crisp_inclusive(self):
        for op, pairs in (('ge', ((.6, .5, 1), (.5, .5, 1), (.4, .5, 0))),
                          ('le', ((.4, .5, 1), (.5, .5, 1), (.6, .5, 0)))):
            for x, y, expected in pairs:
                self.assertMeasures(fuzzy_compare(x, y, op), expected, expected)

    def test_separated_and_touching(self):
        self.assertMeasures(fuzzy_compare((.6, .7, .8), (.2, .3, .4), 'ge'), 1, 1)
        self.assertMeasures(fuzzy_compare((.2, .3, .4), (.6, .7, .8), 'ge'), 0, 0)
        self.assertMeasures(fuzzy_compare((.5, .6, .7), (.3, .4, .5), 'ge'), 1, 1)
        self.assertMeasures(fuzzy_compare((.3, .4, .5), (.5, .6, .7), 'ge'), 0, 0)

    def test_same_peak_different_width(self):
        self.assertMeasures(fuzzy_compare((.5, .55, .6), .5, 'ge'), 1, 1)
        self.assertMeasures(fuzzy_compare((.25, .55, .85), .5, 'ge'), 1, 1/6)
        self.assertMeasures(fuzzy_compare((.2, .4, .7), .5, 'ge'), 2/3, 0)

    def test_two_uncertain_numbers(self):
        self.assertMeasures(fuzzy_compare((.2, .4, .6), (.4, .6, .8), 'ge'), .5, 0)
        self.assertMeasures(fuzzy_compare((.4, .6, .8), (.2, .4, .6), 'ge'), 1, .5)

    def test_equal_peaks_and_strict_complement(self):
        self.assertMeasures(fuzzy_compare((.5, .5, .8), (.2, .5, .5), 'ge'), 1, 1)
        self.assertMeasures(fuzzy_compare((.2, .5, .8), .5, 'ge'), 1, 0)
        self.assertMeasures(fuzzy_compare(.5, (.5, .5, .5), 'le'), 1, 1)

    def test_le_swap_and_bounds(self):
        for x, y in (((.1, .4, .8), (.2, .5, .6)), ((0, 0, .4), (.6, 1, 1)),
                     ((.5, .5, .5), (.5, .5, .8))):
            self.assertEqual(fuzzy_compare(x, y, 'le'), fuzzy_compare(y, x, 'ge'))
            pi, n = fuzzy_compare(x, y, 'ge')
            self.assertTrue(0 <= n <= pi <= 1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fuzzy_compare((.5, .2, .9), .4, 'ge')
        with self.assertRaises(ValueError):
            fuzzy_compare(.5, .4, 'eq')


class TestM2Navigation(unittest.TestCase):
    def setUp(self):
        self.nav = AgentNavigator()

    def test_width_changes_admissibility(self):
        edge = {'cond_em_joy_ge': .5}
        self.nav.init_agent({'emotion_joy': [.35, .4, .45]})
        self.assertFalse(self.nav.check_edge_conditions(edge)[0])
        self.nav.init_agent({'emotion_joy': [.1, .4, .7]})
        self.assertTrue(self.nav.check_edge_conditions(edge)[0])

    def test_necessity_threshold(self):
        edge = {'cond_eth_responsibility_ge': .5, 'min_necessity': .5}
        self.nav.init_agent({'ethic_responsibility': [.25, .55, .85]})
        self.assertFalse(self.nav.check_edge_conditions(edge)[0])
        self.nav.init_agent({'ethic_responsibility': [.5, .55, .6]})
        self.assertTrue(self.nav.check_edge_conditions(edge)[0])

    def test_uncertain_threshold_changes_admissibility(self):
        self.nav.init_agent({'ethic_responsibility': [.35, .4, .45]})
        self.assertFalse(self.nav.check_edge_conditions({'cond_eth_responsibility_ge': .5})[0])
        self.assertTrue(self.nav.check_edge_conditions(
            {'cond_eth_responsibility_ge': [.3, .5, .7]})[0])

    def test_all_conditions_and_diagnostics(self):
        self.nav.init_agent({'emotion_joy': [.1, .4, .7],
                             'ethic_responsibility': [.1, .2, .3]})
        edge = {'cond_em_joy_ge': .5, 'cond_eth_responsibility_ge': .8}
        c = self.nav.build_candidates([('E', 'V1', edge)])[0]
        self.assertFalse(c['admissible'])
        self.assertEqual(len(c['failed_conditions']), 1)
        self.assertEqual(len(c['condition_details']), 2)
        self.assertEqual(c['min_condition_possibility'], 0)
        self.assertEqual(c['min_condition_necessity'], 0)

    def test_empty_conditions_and_bad_thresholds(self):
        self.assertTrue(self.nav.check_edge_conditions({})[0])
        for bad in ({'min_possibility': 0}, {'min_necessity': 1.1}):
            with self.assertRaises(ValueError):
                self.nav.check_edge_conditions(bad)

    def test_barrier_remains_independent(self):
        self.nav.init_agent({'emotion_joy': [.1, .4, .7]})
        c = self.nav.build_candidates([('E', 'V1', {
            'cond_em_joy_ge': .5, 'barrier': 2.0})])
        self.assertTrue(c[0]['admissible'])
        self.assertIsNone(self.nav.select_and_apply('V0', c))


if __name__ == '__main__':
    unittest.main()

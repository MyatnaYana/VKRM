"""Регрессионные тесты M1: python -m unittest -v test_fuzzy_m1."""
import unittest

from fuzzy_core import triangular_overlap
from emotional_model import EmotionalModel, EMOTION_TERMS, tri_membership
from ethical_model import EthicalModel


class TestTriangularOverlap(unittest.TestCase):
    def test_equal_peaks(self):
        self.assertEqual(triangular_overlap((.4, .5, .6), (.1, .5, .9)), 1.0)

    def test_same_peak_different_width(self):
        low = EMOTION_TERMS["low"]
        self.assertEqual(triangular_overlap((.4, .5, .6), low), 0.0)
        self.assertAlmostEqual(triangular_overlap((.2, .5, .8), low), 2 / 7)

    def test_disjoint_and_touching(self):
        self.assertEqual(triangular_overlap((0, .1, .2), (.3, .4, .5)), 0.0)
        self.assertEqual(triangular_overlap((0, .1, .2), (.2, .3, .4)), 0.0)

    def test_symmetry(self):
        a, b = (.1, .3, .7), (.2, .5, .9)
        self.assertAlmostEqual(triangular_overlap(a, b), triangular_overlap(b, a))

    def test_singleton_matches_crisp_membership(self):
        for term in EMOTION_TERMS.values():
            for value in (0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.):
                with self.subTest(term=term, value=value):
                    self.assertAlmostEqual(
                        triangular_overlap((value, value, value), term),
                        tri_membership(value, *term),
                    )

    def test_degenerate_triangles(self):
        self.assertEqual(triangular_overlap((0, 0, 0), (0, 0, .4)), 1.0)
        self.assertEqual(triangular_overlap((1, 1, 1), (.6, 1, 1)), 1.0)
        self.assertEqual(triangular_overlap((.2, .2, .2), (.8, .8, .8)), 0.0)

    def test_invalid_input(self):
        for tri in ((.5, .3, .6), (-.1, .4, .6), (.1, .4, 1.1),
                    (0, float("nan"), 1), (0, 1)):
            with self.subTest(tri=tri), self.assertRaises(ValueError):
                triangular_overlap(tri, (0, .5, 1))


class TestNonSingletonTSK(unittest.TestCase):
    def _check_model(self, model_class, name, prefix):
        def run(tri):
            model = model_class()
            model.set_values({prefix + name: tri})
            model.rules = [
                {"id": "LOW", "conditions": {name: "low"},
                 "consequents": {name: (-.1, 1.)}, "priority": 3,
                 "description": "test low"},
                {"id": "MED", "conditions": {name: "medium"},
                 "consequents": {name: (.1, 1.)}, "priority": 3,
                 "description": "test medium"},
            ]
            activation = model._compute_rule_activation(model.rules[0])
            deltas = model.apply_tsk_rules()
            return activation, deltas[name], model.get_peak(name)

        narrow = run([.4, .5, .6])
        wide = run([.2, .5, .8])
        self.assertAlmostEqual(narrow[0], 0.)
        self.assertAlmostEqual(wide[0], 2 / 7)
        # M3 добавляет вес фонового правила 0.5 в знаменатель.
        narrow_delta = .1 / (1 + .5)
        wide_delta = .1 * (1 - 2 / 7) / (1 + 2 / 7 + .5)
        self.assertEqual(narrow[1], round(narrow_delta, 4))
        self.assertEqual(wide[1], round(wide_delta, 4))
        self.assertAlmostEqual(narrow[2], .5 + narrow_delta)
        self.assertAlmostEqual(wide[2], .5 + wide_delta)
        self.assertNotEqual(narrow[2], wide[2])

    def test_emotional_model_uses_full_tri(self):
        self._check_model(EmotionalModel, "joy", "emotion_")

    def test_ethical_model_uses_full_tri(self):
        self._check_model(EthicalModel, "goodness", "ethic_")


if __name__ == "__main__":
    unittest.main()

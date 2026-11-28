"""Проверки динамического TSK в M3."""
import unittest

from agent_navigator import AgentNavigator
from emotional_model import EmotionalModel
from ethical_model import EthicalModel


class TestDynamicTSK(unittest.TestCase):
    MODELS = (
        (EmotionalModel, "joy", "emotion_"),
        (EthicalModel, "responsibility", "ethic_"),
    )

    def make_model(self, model_class, name, prefix, peak=0.5, **kwargs):
        model = model_class(**kwargs)
        model.set_values({prefix + name: [peak, peak, peak]})
        return model

    def rule(self, name, shift, priority=3, rule_id="test"):
        return {
            "id": rule_id,
            "description": "Проверка M3",
            "conditions": {name: "medium"},
            "consequents": {name: (shift, 1.0)},
            "priority": priority,
        }

    def test_weak_and_strong_activation(self):
        for model_class, name, prefix in self.MODELS:
            for peak, weight in ((0.23, 0.1), (0.5, 1.0)):
                with self.subTest(model=model_class, weight=weight):
                    model = self.make_model(model_class, name, prefix, peak)
                    model.rules = [self.rule(name, 0.1)]
                    delta = weight * 0.1 / (0.5 + weight)
                    self.assertEqual(model.apply_tsk_rules(), {name: round(delta, 4)})
                    self.assertAlmostEqual(model.get_peak(name), peak + delta)
                    self.assertEqual(len(model.last_activations), 1)

    def test_conflicting_rules_cancel(self):
        for model_class, name, prefix in self.MODELS:
            with self.subTest(model=model_class):
                model = self.make_model(model_class, name, prefix)
                model.rules = [self.rule(name, 0.125, rule_id="up"),
                               self.rule(name, -0.125, rule_id="down")]
                self.assertEqual(model.apply_tsk_rules(), {name: 0.0})
                self.assertEqual(model.get_peak(name), 0.5)
                self.assertEqual(len(model.last_activations), 2)

    def test_no_activation_preserves_whole_state(self):
        for model_class, name, prefix in self.MODELS:
            with self.subTest(model=model_class):
                model = self.make_model(model_class, name, prefix, 0.0)
                model.state[name] = [0.0, 0.0, 0.1]
                model.rules = [self.rule(name, 0.1)]
                before = {key: tri.copy() for key, tri in model.get_all().items()}
                self.assertEqual(model.apply_tsk_rules(), {})
                self.assertEqual(model.get_all(), before)
                self.assertEqual(model.last_activations, [])

    def test_ethical_priority_weights_in_numerator_and_denominator(self):
        name = "responsibility"
        model = self.make_model(EthicalModel, name, "ethic_", tsk_lambda=1.0)
        model.rules = [self.rule(name, -0.1, priority=3, rule_id="low"),
                       self.rule(name, 0.1, priority=1, rule_id="high")]
        self.assertEqual(model.apply_tsk_rules(), {name: 0.025})
        self.assertAlmostEqual(model.get_peak(name), 0.525)
        self.assertEqual([row[0] for row in model.last_activations], ["high", "low"])

    def test_custom_lambda(self):
        for model_class, name, prefix in self.MODELS:
            with self.subTest(model=model_class):
                model = self.make_model(model_class, name, prefix, tsk_lambda=1.0)
                model.rules = [self.rule(name, 0.1)]
                self.assertEqual(model.apply_tsk_rules(), {name: 0.05})
                self.assertAlmostEqual(model.get_peak(name), 0.55)

    def test_navigator_passes_lambda_to_both_models(self):
        nav = AgentNavigator(tsk_lambda=1.0)
        nav.init_agent({"emotion_joy": [0.5] * 3,
                        "ethic_responsibility": [0.5] * 3})
        nav.emotional_model.rules = [self.rule("joy", 0.125)]
        nav.ethical_model.rules = [self.rule("responsibility", 0.125)]
        self.assertEqual(nav.apply_all_updates({}),
                         ({"joy": 0.0625}, {"responsibility": 0.0625}))

    def test_invalid_lambda(self):
        for model_class, _, _ in self.MODELS:
            for value in (0, -0.5, float("nan"), float("inf"), -float("inf"),
                          None, "0.5", True, 10**400):
                with self.subTest(model=model_class, value=value):
                    with self.assertRaisesRegex(ValueError, "tsk_lambda"):
                        model_class(tsk_lambda=value)

    def test_reported_delta_precedes_clipping(self):
        for model_class, name, prefix in self.MODELS:
            with self.subTest(model=model_class):
                model = self.make_model(model_class, name, prefix)
                model.rules = [self.rule(name, 1.0)]
                self.assertEqual(model.apply_tsk_rules(), {name: 0.6667})
                self.assertEqual(model.get_peak(name), 1.0)


if __name__ == "__main__":
    unittest.main()

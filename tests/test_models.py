"""Meaningful model contracts: units, training-only state, and finite behavior."""

import json
import unittest

import numpy as np
from sklearn.base import clone

from xaubot.models import (
    REGRESSOR_NAMES, fit_direction_classifier, fit_volatility_model,
    input_sensitivity, make_regressor, trimmed_mean,
)
from xaubot.optimizers import garch_forecast, optimize_small_network


class RegressionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(724)
        cls.X = rng.normal(size=(90, 4))*np.array([.001, .1, 3., 20.])
        cls.y = 17. + 2400*cls.X[:, 0] - 8*cls.X[:, 1] + np.tanh(cls.X[:, 2])

    def test_all_models_preserve_prediction_units_and_training_state(self):
        future = np.array([[.02, -1., 30., 250.], [-.03, 1., -40., -200.]])
        for name in REGRESSOR_NAMES:
            with self.subTest(model=name):
                estimator = make_regressor(name, seed=11, max_iter=30).fit(self.X, self.y)
                feature_mean = estimator.feature_scaler_.mean_.copy()
                target_mean = estimator.target_scaler_.mean_.copy()
                target_scale = estimator.target_scaler_.scale_.copy()
                prediction_before = estimator.predict(self.X[:2])
                # An extreme later observation cannot change preprocessing or
                # the forecast for another observation in the same batch.
                batch = estimator.predict(np.vstack([self.X[:2], future]))
                prediction_after = estimator.predict(self.X[:2])
                self.assertEqual(batch.shape, (4,))
                self.assertTrue(np.isfinite(batch).all())
                np.testing.assert_allclose(prediction_before, prediction_after, atol=0, rtol=0)
                np.testing.assert_allclose(prediction_before, batch[:2], atol=1e-9, rtol=1e-9)
                np.testing.assert_array_equal(estimator.feature_scaler_.mean_, feature_mean)
                np.testing.assert_array_equal(estimator.target_scaler_.mean_, target_mean)
                np.testing.assert_array_equal(estimator.target_scaler_.scale_, target_scale)
                self.assertEqual(estimator.feature_scaler_.n_samples_seen_, len(self.X))
                self.assertEqual(estimator.target_scaler_.n_samples_seen_, len(self.X))
                self.assertIsInstance(estimator.converged_, bool)
                self.assertIsInstance(estimator.convergence_warnings_, list)

    def test_affine_target_scaling_for_ridge_is_inverted(self):
        base = make_regressor("ridge").fit(self.X, self.y)
        transformed = make_regressor("ridge").fit(self.X, 100 + 37*self.y)
        np.testing.assert_allclose(
            transformed.predict(self.X[:8]), 100+37*base.predict(self.X[:8]),
            rtol=1e-12, atol=1e-10,
        )

    def test_constant_target_and_zero_baseline_have_distinct_meaning(self):
        for name in REGRESSOR_NAMES:
            with self.subTest(model=name):
                estimator = make_regressor(name).fit(self.X, np.full(len(self.X), 9.25))
                expected = 0. if name == "zero" else 9.25
                np.testing.assert_array_equal(estimator.predict(self.X[:3]), np.full(3, expected))

    def test_sklearn_clone_and_input_errors(self):
        original = make_regressor("jump", seed=43, max_iter=19)
        duplicate = clone(original)
        self.assertEqual(duplicate.get_params(), original.get_params())
        with self.assertRaises(ValueError):
            make_regressor("unknown")
        with self.assertRaises(ValueError):
            make_regressor("ridge").fit(self.X, self.y[:-1])
        with self.assertRaises(ValueError):
            make_regressor("ridge").fit(np.full((4, 3), np.nan), np.ones(4))
        estimator = make_regressor("ridge").fit(self.X, self.y)
        with self.assertRaises(ValueError):
            estimator.predict(np.zeros((2, 3)))

    def test_sensitivity_matches_ridge_derivative_in_raw_units(self):
        estimator = make_regressor("ridge").fit(self.X, self.y)
        names = ["return", "trend", "factor", "spread"]
        derivatives = input_sensitivity(estimator, self.X[-1:], names, top_n=4)
        by_name = {row["feature"]: row for row in derivatives}
        expected = (estimator.target_scaler_.scale_[0] * estimator.estimator_.coef_
                    / estimator.feature_scaler_.scale_)
        for i, name in enumerate(names):
            self.assertAlmostEqual(by_name[name]["derivative"], expected[i], places=6)
            self.assertGreater(by_name[name]["perturbation"], 0)
        with self.assertRaises(ValueError):
            input_sensitivity(estimator, self.X[-1:], ["missing"])

    def test_joint_networks_can_learn_a_nonlinear_response(self):
        rng = np.random.default_rng(91)
        X = rng.normal(size=(250, 2))
        y = 2*X[:, 0]+8*np.tanh(2*X[:, 1])
        baseline = make_regressor("ridge").fit(X, y)
        mse_ridge = np.mean((baseline.predict(X)-y)**2)
        for name in ("jump", "regime"):
            with self.subTest(model=name):
                model = make_regressor(name, max_iter=150).fit(X, y)
                mse = np.mean((model.predict(X)-y)**2)
                self.assertLess(mse, .6*mse_ridge)
                self.assertTrue(np.isfinite(model.optimization_["objective"]))


class AuxiliaryModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.X = rng.normal(size=(80, 3))

    def test_single_class_direction_preserves_two_columns(self):
        for target, expected in ((np.ones(80), [0., 1.]),
                                 (-np.ones(80), [1., 0.]),
                                 (np.zeros(80), [1., 0.])):
            model = fit_direction_classifier(self.X, target)
            actual = model.predict_proba(self.X[:4])
            np.testing.assert_array_equal(actual, np.tile(expected, (4, 1)))
            self.assertEqual(list(model.classes_), [0, 1])

    def test_mixed_direction_probabilities_and_scaler(self):
        model = fit_direction_classifier(self.X, self.X[:, 0])
        means = model.feature_scaler_.mean_.copy()
        p = model.predict_proba(self.X[:9])
        self.assertEqual(p.shape, (9, 2))
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
        model.predict_proba(self.X[:2]*1e4)
        np.testing.assert_array_equal(means, model.feature_scaler_.mean_)

    def test_absolute_return_model_is_positive_and_rejects_negative_target(self):
        model = fit_volatility_model(self.X, np.full(80, 7.))
        np.testing.assert_allclose(model.predict(self.X[:5]), 7., atol=1e-10)
        zero_model = fit_volatility_model(self.X, np.zeros(80))
        self.assertTrue(np.all(zero_model.predict(self.X[:3]) > 0))
        with self.assertRaises(ValueError):
            fit_volatility_model(self.X, -np.ones(80))

    def test_trimmed_ensemble_and_validation(self):
        values = np.array([[0, 100], [1, 2], [2, 3], [3, 4], [1000, -100]])
        np.testing.assert_allclose(trimmed_mean(values), [2., 3.])
        np.testing.assert_allclose(trimmed_mean(values[:3]), values[:3].mean(axis=0))
        with self.assertRaises(ValueError):
            trimmed_mean(values, .5)
        with self.assertRaises(ValueError):
            trimmed_mean(np.array([[1., np.nan]]))


class OptionalDiagnosticsTests(unittest.TestCase):
    def test_bounded_evolution_is_serializable_and_refinement_nonworsening(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(50, 6))
        y = 3*np.tanh(X[:, 0])+2*X[:, 1]
        report = optimize_small_network(X, y, budget=1)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["settings"]["feature_indices"], [0, 1, 2, 3])
        self.assertLessEqual(report["objective"], report["de_objective"]+1e-12)
        self.assertEqual(report["settings"]["used_training_rows"], len(X))
        with self.assertRaises(ValueError):
            optimize_small_network(X, y, budget=41)

    def test_garch_units_constraints_and_unavailable_cases(self):
        rng = np.random.default_rng(84)
        returns = rng.normal(.2, 3., 180)
        report = garch_forecast(returns)
        scaled = garch_forecast(returns*5)
        self.assertTrue(report["available"])
        self.assertGreater(report["sigma_next_bps"], 0)
        self.assertGreater(report["expected_abs_next_bps"], 0)
        self.assertLess(report["persistence"], .995)
        # Scale-equivariant up to the optimizer's stopping rule, so compare relatively.
        self.assertAlmostEqual(scaled["sigma_next_bps"], 5*report["sigma_next_bps"],
                               delta=1e-4*5*report["sigma_next_bps"])
        json.dumps(report, allow_nan=False)
        self.assertFalse(garch_forecast(np.arange(10.))["available"])
        self.assertFalse(garch_forecast(np.ones(40))["available"])
        with self.assertRaises(ValueError):
            garch_forecast(np.array([1., np.nan]))


if __name__ == "__main__":
    unittest.main()

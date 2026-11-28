"""Проверки формулы FM, аналитических градиентов и serving-кеша."""

import unittest

import numpy as np
from scipy import sparse

from models.fm import FactorizationMachine, _fm_logits, _loss_and_grad


class FactorizationMachineTests(unittest.TestCase):
    def test_formula_equals_explicit_pair_interactions(self):
        # Неединичные и отрицательные признаки проверяют квадраты значений.
        features = sparse.csr_matrix([[1.0, 0.3, 0.0, -0.7], [0.0, 1.0, 2.0, 0.1]])
        rng = np.random.default_rng(12)
        linear = rng.normal(size=4)
        factors = rng.normal(size=(4, 3))
        bias = 0.17
        expected = []
        for row in features.toarray():
            value = bias + row @ linear
            for j in range(len(row)):
                for k in range(j + 1, len(row)):
                    value += (factors[j] @ factors[k]) * row[j] * row[k]
            expected.append(value)
        np.testing.assert_allclose(_fm_logits(features, linear, factors, bias), expected, atol=1e-12)

    def test_analytical_gradient_by_finite_differences(self):
        features = sparse.csr_matrix([[1.0, 0.3, 0.0, -0.7], [0.0, 1.0, 2.0, 0.1]])
        labels = np.array([1.0, 0.0])
        rng = np.random.default_rng(14)
        linear = rng.normal(0, 0.2, size=4)
        factors = rng.normal(0, 0.2, size=(4, 3))
        bias, reg, eps = 0.17, 0.07, 1e-6
        _, grad_w, grad_v, grad_b = _loss_and_grad(features, labels, linear, factors, bias, reg)

        def loss():
            return _loss_and_grad(features, labels, linear, factors, bias, reg)[0]

        for params, expected in [(linear, grad_w), (factors, grad_v)]:
            for ix in np.ndindex(params.shape):
                old = params[ix]
                params[ix] = old + eps
                plus = loss()
                params[ix] = old - eps
                minus = loss()
                params[ix] = old
                self.assertAlmostEqual((plus - minus) / (2 * eps), expected[ix], places=7)
        plus = _loss_and_grad(features, labels, linear, factors, bias + eps, reg)[0]
        minus = _loss_and_grad(features, labels, linear, factors, bias - eps, reg)[0]
        self.assertAlmostEqual((plus - minus) / (2 * eps), grad_b, places=7)

    def test_score_cache_equals_raw_fm_and_training_is_reproducible(self):
        X = sparse.csr_matrix([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 0]])
        meta = sparse.csr_matrix([[1.0, 0.0], [0.3, 0.2], [1.0, 1.0], [0.0, 0.5]])
        kwargs = dict(n_factors=3, n_epochs=3, batch_size=4, random_state=7)
        model = FactorizationMachine(**kwargs).fit(X, meta)
        repeat = FactorizationMachine(**kwargs).fit(X, meta)
        users = np.repeat(np.arange(3), 4)
        items = np.tile(np.arange(4), 3)
        np.testing.assert_allclose(model.score(np.arange(3)).ravel(), model.predict_pairs(users, items), atol=1e-12)
        np.testing.assert_array_equal(model.factors_, repeat.factors_)
        self.assertEqual(model.loss_history_, repeat.loss_history_)

    def test_negative_sampling_excludes_all_train_pairs(self):
        X = sparse.csr_matrix([[1, 1, 1, 0], [1, 1, 1, 1], [0, 1, 0, 0]])
        model = FactorizationMachine(negative_ratio=3)
        pos_users, _ = X.nonzero()
        users, items = model._sample_negatives(pos_users, X, np.random.default_rng(3))
        self.assertFalse((users == 1).any())  # У этого пользователя нет отрицательных пар.
        self.assertTrue(np.all(np.asarray(X[users, items]).ravel() == 0))
        self.assertEqual(len(users), 3 * (3 + 1))

    def test_metadata_ablation_uses_same_negatives_and_batch_order(self):
        class TracedFM(FactorizationMachine):
            def _sample_negatives(self, positive_users, seen, rng):
                if not hasattr(self, "negative_trace"):
                    self.negative_trace = []
                    self.batch_trace = []
                    self.initial_factors = self.factors_.copy()
                users, items = super()._sample_negatives(positive_users, seen, rng)
                self.negative_trace.append((users.copy(), items.copy()))
                return users, items

            def _make_batch(self, users, items, group_features, n_users):
                self.batch_trace.append((users.copy(), items.copy()))
                return super()._make_batch(users, items, group_features, n_users)

        X = sparse.csr_matrix([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 0]])
        meta = sparse.csr_matrix([[1.0, 0.0], [0.3, 0.2], [1.0, 1.0], [0.0, 0.5]])
        kwargs = dict(n_factors=3, n_epochs=3, batch_size=4, random_state=7)
        with_meta = TracedFM(**kwargs).fit(X, meta)
        ids_only = TracedFM(**kwargs).fit(X)
        n_common_features = sum(X.shape)
        np.testing.assert_array_equal(
            with_meta.initial_factors[:n_common_features], ids_only.initial_factors
        )
        for trace_name in ["negative_trace", "batch_trace"]:
            first = getattr(with_meta, trace_name)
            second = getattr(ids_only, trace_name)
            self.assertEqual(len(first), len(second))
            for (users_a, items_a), (users_b, items_b) in zip(first, second):
                np.testing.assert_array_equal(users_a, users_b)
                np.testing.assert_array_equal(items_a, items_b)


if __name__ == "__main__":
    unittest.main()

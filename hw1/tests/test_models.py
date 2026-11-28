"""Маленькие проверки формул, независимые от результатов большого опыта.

Запуск из hw1: python -m unittest discover -s tests -v
"""

import unittest

import numpy as np
from scipy import sparse

from models import CustomALS, EASE, ImplicitALS, ItemKNN


class ModelFormulaTests(unittest.TestCase):
    def setUp(self):
        self.X = sparse.csr_matrix(
            [[2, 1, 0, 0], [0, 1, 3, 0], [1, 0, 1, 2]], dtype=float
        )

    def test_ease_matches_independent_ridge_columns(self):
        model = EASE(reg=2.5).fit(self.X)
        binary = (self.X.toarray() > 0).astype(float)
        np.testing.assert_array_equal(np.diag(model.coef_), 0.0)
        for item in range(binary.shape[1]):
            others = np.arange(binary.shape[1]) != item
            design = binary[:, others]
            expected = np.linalg.solve(
                design.T @ design + 2.5 * np.eye(others.sum()),
                design.T @ binary[:, item],
            )
            np.testing.assert_allclose(model.coef_[others, item], expected, atol=1e-7)

    def test_item_knn_cosine_shrinkage_and_no_self_similarity(self):
        model = ItemKNN(k=3, shrinkage=2).fit(self.X)
        binary = (self.X.toarray() > 0).astype(float)
        common = binary.T @ binary
        pop = binary.sum(axis=0)
        expected = common / np.sqrt(pop[:, None] * pop[None, :])
        expected *= common / (common + 2)
        np.fill_diagonal(expected, 0)
        np.testing.assert_allclose(model.similarity_.toarray(), expected, atol=1e-7)
        np.testing.assert_allclose(model.score([0, 2]), binary[[0, 2]] @ expected, atol=1e-7)

    def test_als_item_updates_solve_weighted_normal_equations(self):
        model = ImplicitALS(factors=3, reg=0.4, alpha=5, iterations=2, random_state=7).fit(self.X)
        counts = self.X.toarray()
        users = model.user_factors_
        for item in range(counts.shape[1]):
            confidence = 1 + 5 * np.log1p(counts[:, item])
            preference = (counts[:, item] > 0).astype(float)
            lhs = users.T @ (users * confidence[:, None]) + 0.4 * np.eye(3)
            rhs = users.T @ (confidence * preference)
            np.testing.assert_allclose(lhs @ model.item_factors_[item], rhs, atol=1e-8)

    def test_custom_targets_really_change_target_not_confidence(self):
        parameters = dict(factors=3, reg=0.4, alpha=5, iterations=3, random_state=7)
        targets = self.X.copy()
        targets.data[:] = 1.0
        base = ImplicitALS(**parameters).fit(self.X)
        same = CustomALS(**parameters).fit(self.X, targets)
        np.testing.assert_allclose(base.score([0, 1, 2]), same.score([0, 1, 2]), atol=1e-10)
        targets.data[:] = 0.4
        changed = CustomALS(**parameters).fit(self.X, targets)
        self.assertGreater(np.linalg.norm(base.score([0, 1, 2]) - changed.score([0, 1, 2])), 0.1)
        with self.assertRaises(ValueError):
            CustomALS(**parameters).fit(self.X)


if __name__ == "__main__":
    unittest.main()

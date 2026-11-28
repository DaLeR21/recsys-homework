"""Ручные примеры для ранжирования, метрик и парного bootstrap."""

import unittest

import numpy as np
import pandas as pd
from scipy import sparse

from evaluation import bootstrap_difference, evaluate


class FixedModel:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=float)

    def score(self, user_ids):
        return self.scores[user_ids]


class EvaluationTests(unittest.TestCase):
    def test_mask_ties_and_hand_calculated_metrics(self):
        known = sparse.csr_matrix(([1, 1], ([0, 1], [0, 4])), shape=(2, 5))
        model = FixedModel([[100, 4, 4, 3, 2], [1, 1, 1, 1, 100]])
        metrics, users, recs = evaluate(
            model, known, np.array([0, 1]), [np.array([2, 3]), np.array([0, 3])], k=3,
            batch_size=1,
        )
        np.testing.assert_array_equal(recs, [[1, 2, 3], [0, 1, 2]])
        ideal = 1 + 1 / np.log2(3)
        expected_ndcg = [(1 / np.log2(3) + 0.5) / ideal, 1 / ideal]
        np.testing.assert_allclose(users["ndcg"], expected_ndcg)
        np.testing.assert_allclose(users["recall"], [1, 0.5])
        np.testing.assert_allclose(users["precision"], [2 / 3, 1 / 3])
        self.assertAlmostEqual(metrics["NDCG@3"], np.mean(expected_ndcg))
        self.assertAlmostEqual(metrics["Recall@3"], 0.75)
        self.assertAlmostEqual(metrics["Precision@3"], 0.5)
        self.assertAlmostEqual(metrics["Coverage@3"], 4 / 5)
        # evaluator не должен портить массив модели во время маскирования.
        self.assertEqual(model.scores[0, 0], 100)

    def test_default_k_and_idcg_is_capped_at_k(self):
        known = sparse.csr_matrix((1, 12))
        model = FixedModel([np.arange(12, 0, -1)])
        metrics, users, recs = evaluate(model, known, np.array([0]), [np.arange(12)])
        self.assertEqual(recs.shape, (1, 10))
        self.assertEqual(metrics["NDCG@10"], 1.0)
        self.assertAlmostEqual(users["recall"].iloc[0], 10 / 12)
        self.assertEqual(users["precision"].iloc[0], 1.0)

    def test_reject_empty_relevance_and_too_few_candidates(self):
        known = sparse.csr_matrix(([1], ([0], [0])), shape=(1, 3))
        model = FixedModel([[1, 2, 3]])
        with self.assertRaisesRegex(ValueError, "нет релевантных"):
            evaluate(model, known, np.array([0]), [np.array([], dtype=int)], k=1)
        with self.assertRaisesRegex(ValueError, "меньше 3"):
            evaluate(model, known, np.array([0]), [np.array([1])], k=3)
        with self.assertRaisesRegex(ValueError, "уже известные"):
            evaluate(model, known, np.array([0]), [np.array([0])], k=1)

    def test_reject_invalid_scores_even_in_masked_column(self):
        known = sparse.csr_matrix(([1], ([0], [0])), shape=(1, 3))
        with self.assertRaisesRegex(ValueError, "NaN"):
            evaluate(FixedModel([[np.nan, 2, 3]]), known, np.array([0]), [np.array([1])], k=1)
        with self.assertRaisesRegex(ValueError, "размер"):
            evaluate(FixedModel([[1, 2]]), known, np.array([0]), [np.array([1])], k=1)

    def test_bootstrap_is_paired_and_has_expected_sign(self):
        first = pd.DataFrame({"user": [0, 1, 2], "ndcg": [0.5, 0.8, 0.2]})
        second = pd.DataFrame({"user": [0, 1, 2], "ndcg": [0.4, 0.7, 0.1]})
        result = bootstrap_difference(first, second, n_boot=200, seed=7)
        for value in result.values():
            self.assertAlmostEqual(value, 0.1)
        with self.assertRaisesRegex(ValueError, "порядок"):
            bootstrap_difference(first, second.iloc[::-1], n_boot=20)


if __name__ == "__main__":
    unittest.main()

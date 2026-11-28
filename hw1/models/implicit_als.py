"""ALS для неявной обратной связи без готовой реализации рекомендателя."""

import numpy as np
from scipy import linalg, sparse


class ImplicitALS:
    """Чередую точные решения для факторов пользователей и товаров.

    Цель: sum_ui c_ui * (p_ui - x_u @ y_i)^2
          + reg * (sum_u ||x_u||² + sum_i ||y_i||²).
    Для купленных товаров p_ui = 1, c_ui = 1 + alpha * log(1 + n_ui).
    Для остальных p_ui = 0 и c_ui = 1. Поэтому обучение учитывает также
    ненаблюдаемые пары, хотя сама матрица покупок хранится разреженно.
    """

    def __init__(self, factors=32, reg=0.1, alpha=20.0, iterations=10, random_state=42):
        if int(factors) != factors or factors < 1:
            raise ValueError("factors должен быть целым >= 1")
        if int(iterations) != iterations or iterations < 1:
            raise ValueError("iterations должен быть целым >= 1")
        if not np.isfinite(reg) or reg <= 0 or not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Требуются конечные reg > 0 и alpha >= 0")
        self.factors = int(factors)
        self.reg = float(reg)
        self.alpha = float(alpha)
        self.iterations = int(iterations)
        self.random_state = random_state

    @staticmethod
    def _prepare_counts(X):
        counts = sparse.csr_matrix(X, dtype=np.float64, copy=True)
        counts.sum_duplicates()
        counts.eliminate_zeros()
        counts.sort_indices()
        if np.any(~np.isfinite(counts.data)) or np.any(counts.data <= 0):
            raise ValueError("Ненулевые количества покупок должны быть конечными и положительными")
        return counts

    @staticmethod
    def _prepare_targets(counts, targets):
        if targets is None:
            preferences = counts.copy()
            preferences.data[:] = 1.0
            return preferences
        preferences = sparse.csr_matrix(targets, dtype=np.float64, copy=True)
        preferences.sum_duplicates()
        preferences.sort_indices()
        if (
            preferences.shape != counts.shape
            or not np.array_equal(preferences.indptr, counts.indptr)
            or not np.array_equal(preferences.indices, counts.indices)
        ):
            raise ValueError("targets должен содержать ровно те же наблюдаемые пары, что X")
        if np.any(~np.isfinite(preferences.data)) or np.any(preferences.data < 0) or np.any(preferences.data > 1):
            raise ValueError("Целевой сигнал должен находиться в диапазоне [0, 1]")
        return preferences

    def _update(self, counts, preferences, fixed, updated):
        """Решаю систему нормальных уравнений отдельно для каждой строки."""
        gram = fixed.T @ fixed + self.reg * np.eye(self.factors)
        for row in range(counts.shape[0]):
            start, stop = counts.indptr[row : row + 2]
            if start == stop:
                updated[row] = 0.0
                continue
            selected = fixed[counts.indices[start:stop]]
            confidence_extra = self.alpha * np.log1p(counts.data[start:stop])
            lhs = gram + selected.T @ (selected * confidence_extra[:, None])
            rhs = selected.T @ ((1.0 + confidence_extra) * preferences.data[start:stop])
            updated[row] = linalg.solve(
                lhs, rhs, assume_a="pos", overwrite_a=True, check_finite=False
            )

    def fit(self, X, targets=None):
        """Обучение; targets нужен только для сравнения с кастомным сигналом."""
        counts = self._prepare_counts(X)
        preferences = self._prepare_targets(counts, targets)
        counts_t = counts.T.tocsr()
        preferences_t = preferences.T.tocsr()
        counts_t.sort_indices()
        preferences_t.sort_indices()
        rng = np.random.default_rng(self.random_state)
        self.user_factors_ = rng.normal(0.0, 0.01, (counts.shape[0], self.factors))
        self.item_factors_ = rng.normal(0.0, 0.01, (counts.shape[1], self.factors))
        for _ in range(self.iterations):
            self._update(counts, preferences, self.item_factors_, self.user_factors_)
            self._update(counts_t, preferences_t, self.user_factors_, self.item_factors_)
        return self

    def score(self, user_ids):
        """Скалярное произведение факторов для каждого пользователя и товара."""
        ids = np.atleast_1d(np.asarray(user_ids, dtype=np.int64))
        return self.user_factors_[ids] @ self.item_factors_.T

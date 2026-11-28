"""EASE: линейная модель восстановления бинарной истории покупок."""

import numpy as np
from scipy import linalg, sparse


class EASE:
    """Минимизирую ||X - XB||_F² + reg ||B||_F² при diag(B) = 0.

    P = (X.T @ X + reg I)^(-1), B_ij = -P_ij / P_jj, B_jj = 0.
    Нулевую диагональ задаю явно, чтобы товар не предсказывал сам себя.
    """

    def __init__(self, reg=1000.0):
        if not np.isfinite(reg) or reg <= 0:
            raise ValueError("reg должен быть конечным положительным числом")
        self.reg = float(reg)

    def fit(self, X):
        X = sparse.csr_matrix(X, dtype=np.float64, copy=True)
        X.sum_duplicates()
        X.eliminate_zeros()
        if np.any(~np.isfinite(X.data)) or np.any(X.data < 0):
            raise ValueError("Количество покупок должно быть конечным и неотрицательным")
        X.data[:] = 1.0
        self.X_ = X.astype(np.float32)
        gram = (X.T @ X).toarray()
        diagonal = np.diag_indices_from(gram)
        gram[diagonal] += self.reg
        # Решение линейной системы устойчивее отдельного вызова inv.
        factor = linalg.cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
        inverse = linalg.cho_solve(factor, np.eye(X.shape[1]), check_finite=False)
        inverse /= -np.diag(inverse).copy()[None, :]
        np.fill_diagonal(inverse, 0.0)
        self.coef_ = inverse.astype(np.float32)
        return self

    def score(self, user_ids):
        """Оценки всех товаров без изменения общего набора кандидатов."""
        ids = np.atleast_1d(np.asarray(user_ids, dtype=np.int64))
        return np.asarray(self.X_[ids] @ self.coef_)

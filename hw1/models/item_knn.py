"""Item-based коллаборативная фильтрация с косинусным сходством."""

import numpy as np
from scipy import sparse


class ItemKNN:
    """Рекомендую товары, похожие на товары из истории пользователя.

    Сходство считаю по бинарным покупкам. Для пары товаров i, j:
    s_ij = n_ij / sqrt(n_i * n_j) * n_ij / (n_ij + shrinkage).
    Второй множитель уменьшает влияние редких совпадений. Для каждого
    рекомендуемого товара оставляю k наиболее похожих товаров из истории.
    """

    def __init__(self, k=100, shrinkage=10.0):
        if int(k) != k or k < 1 or shrinkage < 0:
            raise ValueError("k должен быть целым >= 1, shrinkage >= 0")
        self.k = int(k)
        self.shrinkage = float(shrinkage)

    def fit(self, X):
        """X — CSR-матрица количества покупок размера users × items."""
        X = sparse.csr_matrix(X, dtype=np.float64, copy=True)
        X.sum_duplicates()
        X.eliminate_zeros()
        if np.any(~np.isfinite(X.data)) or np.any(X.data < 0):
            raise ValueError("Количество покупок должно быть конечным и неотрицательным")
        X.data[:] = 1.0
        self.X_ = X.astype(np.float32)
        n_items = X.shape[1]
        popularity = np.asarray(X.sum(axis=0)).ravel()
        common = (X.T @ X).tocsr()
        common.setdiag(0)
        common.eliminate_zeros()

        rows, columns, weights = [], [], []
        for target in range(n_items):
            start, stop = common.indptr[target : target + 2]
            neighbors = common.indices[start:stop]
            n_common = common.data[start:stop]
            similarity = n_common / np.sqrt(popularity[target] * popularity[neighbors])
            similarity *= n_common / (n_common + self.shrinkage)
            # При равном сходстве выбираю меньший ID — результат воспроизводим.
            chosen = np.lexsort((neighbors, -similarity))[: self.k]
            rows.extend(neighbors[chosen])
            columns.extend([target] * len(chosen))
            weights.extend(similarity[chosen])

        # В столбце j находятся соседи товара j. Поэтому score = X @ S.
        self.similarity_ = sparse.csr_matrix(
            (np.asarray(weights, dtype=np.float32), (rows, columns)),
            shape=(n_items, n_items),
        )
        return self

    def score(self, user_ids):
        """Оценки всех товаров; уже известные товары исключает общий evaluator."""
        ids = np.atleast_1d(np.asarray(user_ids, dtype=np.int64))
        return (self.X_[ids] @ self.similarity_).toarray()

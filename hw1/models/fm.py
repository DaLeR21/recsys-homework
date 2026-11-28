"""Факторизационная машина второго порядка на NumPy и SciPy.

Я использую user ID, item ID и переданные метапризнаки товара. Для пары
пользователь–товар модель вычисляет

    z(x) = b + w^T x + 1/2 sum_f ((sum_j v[j,f] x[j])^2
                                 - sum_j v[j,f]^2 x[j]^2).

На наблюдавшихся покупках y=1, на случайных неизвестных парах y=0. Обучение:
средняя binary cross-entropy + reg/2 * (||w||^2 + ||V||^2), собственный Adam.
Готовые обучаемые модели здесь не используются. Нулевой пример означает
«покупка не наблюдалась», поэтому это приближение, а не доказанный отказ.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.special import expit


def _fm_logits(features, linear, factors, bias):
    """Быстрая стандартная формула FM без перебора всех пар признаков."""
    summed = np.asarray(features @ factors)
    diagonal = np.asarray(features.multiply(features) @ (factors * factors))
    return (
        bias
        + np.asarray(features @ linear).ravel()
        + 0.5 * np.sum(summed * summed - diagonal, axis=1)
    )


def _loss_and_grad(features, labels, linear, factors, bias, reg=0.0):
    """Значение loss и его аналитические производные для одного batch.

    Для фактора v[j,f] производная z равна
    x[j] * sum_l(v[l,f] * x[l]) - v[j,f] * x[j]^2.
    Эта запись позволяет пользоваться умножением разреженных матриц.
    """
    squared = features.multiply(features)
    summed = np.asarray(features @ factors)
    logits = (
        bias
        + np.asarray(features @ linear).ravel()
        + 0.5
        * np.sum(summed * summed - squared @ (factors * factors), axis=1)
    )
    error = (expit(logits) - labels) / len(labels)
    grad_bias = float(error.sum())
    grad_linear = np.asarray(features.T @ error).ravel() + reg * linear
    grad_factors = (
        np.asarray(features.T @ (error[:, None] * summed))
        - np.asarray(squared.T @ error).ravel()[:, None] * factors
        + reg * factors
    )
    loss = float(np.mean(np.logaddexp(0.0, logits) - labels * logits))
    loss += 0.5 * reg * (np.sum(linear**2) + np.sum(factors**2))
    return loss, grad_linear, grad_factors, grad_bias


class FactorizationMachine:
    """FM с отрицательным семплированием и метапризнаками объектов.

    Параметры
    ---------
    n_factors : размер скрытого вектора каждого признака.
    learning_rate, n_epochs, batch_size : настройки собственного Adam.
    negative_ratio : число отрицательных примеров на положительную пару.
    reg : коэффициент L2 в явно записанной выше целевой функции.
    random_state : seed инициализации, семплирования и перемешивания.

    Вход ``X`` — CSR матрица train-взаимодействий. Значения используются
    только для определения положительных пар. ``item_features`` — CSR
    матрица n_items × n_metadata. Все её признаки надо строить только по
    train-данным. Если передать None, останутся только user ID и item ID.
    """

    def __init__(
        self,
        n_factors=16,
        learning_rate=0.01,
        n_epochs=3,
        batch_size=1024,
        negative_ratio=1,
        reg=1e-5,
        random_state=42,
    ):
        if int(n_factors) != n_factors or n_factors < 1:
            raise ValueError("n_factors должен быть положительным целым числом")
        if int(n_epochs) != n_epochs or n_epochs < 1:
            raise ValueError("n_epochs должен быть положительным целым числом")
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size должен быть положительным целым числом")
        if int(negative_ratio) != negative_ratio or negative_ratio < 1:
            raise ValueError("negative_ratio должен быть положительным целым числом")
        if learning_rate <= 0 or reg < 0:
            raise ValueError("Нужны learning_rate > 0 и reg >= 0")
        self.n_factors = int(n_factors)
        self.learning_rate = float(learning_rate)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.negative_ratio = int(negative_ratio)
        self.reg = float(reg)
        self.random_state = int(random_state)

    @staticmethod
    def _make_batch(users, items, group_features, n_users):
        """У пары один user-признак и несколько признаков её товара."""
        users = np.asarray(users, dtype=np.int64)
        user_features = sparse.csr_matrix(
            (np.ones(len(users)), (np.arange(len(users)), users)),
            shape=(len(users), n_users),
        )
        return sparse.hstack(
            [user_features, group_features[np.asarray(items, dtype=np.int64)]],
            format="csr",
            dtype=np.float64,
        )

    def _sample_negatives(self, positive_users, seen, rng):
        """Исключаю все известные train-товары пользователя, не только batch.

        Пользователь, купивший весь train-каталог, не даёт отрицательных
        примеров. Для почти полного каталога предусмотрен точный fallback,
        чтобы цикл отбрасывания случайных совпадений не мог затянуться.
        """
        eligible = positive_users[np.diff(seen.indptr)[positive_users] < seen.shape[1]]
        users = np.repeat(eligible, self.negative_ratio)
        items = rng.integers(0, seen.shape[1], size=len(users), dtype=np.int64)
        if not len(users):
            return users, items
        for _ in range(16):
            collisions = np.asarray(seen[users, items]).ravel() > 0
            if not collisions.any():
                return users, items
            items[collisions] = rng.integers(0, seen.shape[1], size=collisions.sum())
        collisions = np.asarray(seen[users, items]).ravel() > 0
        for user in np.unique(users[collisions]):
            known = seen.indices[seen.indptr[user] : seen.indptr[user + 1]]
            candidates = np.setdiff1d(np.arange(seen.shape[1]), known, assume_unique=True)
            positions = np.flatnonzero(collisions & (users == user))
            items[positions] = rng.choice(candidates, size=len(positions), replace=True)
        return users, items

    def fit(self, X, item_features=None):
        """Обучить FM. Для новых моделей и повторных запусков seed фиксирован."""
        X = sparse.csr_matrix(X, dtype=np.float64, copy=True)
        X.sum_duplicates()
        X.eliminate_zeros()
        X.sort_indices()
        if not np.isfinite(X.data).all() or (X.data < 0).any():
            raise ValueError("X должна содержать конечные неотрицательные значения")
        self.n_users_, self.n_items_ = X.shape
        if not self.n_users_ or not self.n_items_ or not X.nnz:
            raise ValueError("Нужна непустая train-матрица")
        if item_features is None:
            item_features = sparse.csr_matrix((self.n_items_, 0), dtype=np.float64)
        else:
            item_features = sparse.csr_matrix(item_features, dtype=np.float64, copy=True)
            item_features.sum_duplicates()
            item_features.eliminate_zeros()
            if item_features.shape[0] != self.n_items_:
                raise ValueError("Число строк item_features должно совпадать с n_items")
            if not np.isfinite(item_features.data).all():
                raise ValueError("Метапризнаки должны иметь конечные значения")

        self.n_metadata_ = item_features.shape[1]
        # Первые признаки этой матрицы — item ID, следующие — метаданные.
        self.group_features_ = sparse.hstack(
            [sparse.eye(self.n_items_, format="csr"), item_features],
            format="csr",
            dtype=np.float64,
        )
        n_features = self.n_users_ + self.group_features_.shape[1]
        # Разные размеры метаданных не должны менять negatives и shuffle.
        # Отдельные потоки делают абляцию с метаданными и без них сопоставимой.
        init_rng = np.random.default_rng(self.random_state)
        rng = np.random.default_rng(self.random_state + 1)
        self.linear_ = np.zeros(n_features, dtype=np.float64)
        self.factors_ = init_rng.normal(0.0, 0.03, size=(n_features, self.n_factors))
        self.bias_ = 0.0

        # Моменты собственного Adam. beta1, beta2 и eps фиксированы.
        m_w, v_w = np.zeros_like(self.linear_), np.zeros_like(self.linear_)
        m_v, v_v = np.zeros_like(self.factors_), np.zeros_like(self.factors_)
        m_b, v_b = 0.0, 0.0
        beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
        seen = X.copy()
        seen.data[:] = 1.0
        positive_users, positive_items = seen.nonzero()
        self.n_positive_pairs_ = len(positive_users)
        self.training_history_ = []
        self.loss_history_ = []

        for epoch in range(self.n_epochs):
            negative_users, negative_items = self._sample_negatives(positive_users, seen, rng)
            users = np.concatenate([positive_users, negative_users])
            items = np.concatenate([positive_items, negative_items])
            labels = np.concatenate([np.ones(len(positive_users)), np.zeros(len(negative_users))])
            order = rng.permutation(len(users))
            loss_sum = 0.0
            for start in range(0, len(order), self.batch_size):
                ix = order[start : start + self.batch_size]
                batch = self._make_batch(users[ix], items[ix], self.group_features_, self.n_users_)
                loss, g_w, g_v, g_b = _loss_and_grad(
                    batch, labels[ix], self.linear_, self.factors_, self.bias_, self.reg
                )
                if not np.isfinite(loss):
                    raise FloatingPointError("FM loss не конечен; проверьте признаки и learning_rate")
                loss_sum += loss * len(ix)
                step += 1
                m_w = beta1 * m_w + (1 - beta1) * g_w
                v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
                m_v = beta1 * m_v + (1 - beta1) * g_v
                v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
                m_b = beta1 * m_b + (1 - beta1) * g_b
                v_b = beta2 * v_b + (1 - beta2) * g_b * g_b
                rate = self.learning_rate / (1 - beta1**step)
                correction = 1 - beta2**step
                self.linear_ -= rate * m_w / (np.sqrt(v_w / correction) + eps)
                self.factors_ -= rate * m_v / (np.sqrt(v_v / correction) + eps)
                self.bias_ -= rate * m_b / (np.sqrt(v_b / correction) + eps)
            mean_loss = float(loss_sum / len(users))
            self.loss_history_.append(mean_loss)
            self.training_history_.append(
                {
                    "epoch": epoch + 1,
                    "loss": mean_loss,
                    "positive_pairs": len(positive_users),
                    "negative_pairs": len(negative_users),
                }
            )
        self._prepare_score_cache()
        return self

    def _prepare_score_cache(self):
        """Кеширую часть FM, которая зависит только от товара.

        Благодаря разложению z(u,i) = b + w_u + item_base_i
        + <v_u, item_sum_i> все товары можно оценить одним matrix multiply.
        Это ровно та же FM, без отдельного приближённого ранжирования.
        """
        group_factors = self.factors_[self.n_users_ :]
        self.item_factor_sum_ = np.asarray(self.group_features_ @ group_factors)
        diagonal = np.asarray(
            self.group_features_.multiply(self.group_features_)
            @ np.sum(group_factors * group_factors, axis=1)
        ).ravel()
        self.item_base_ = (
            self.bias_
            + np.asarray(self.group_features_ @ self.linear_[self.n_users_ :]).ravel()
            + 0.5 * (np.sum(self.item_factor_sum_**2, axis=1) - diagonal)
        )

    def score(self, user_ids):
        """Логиты для всех train-товаров; исключение известных делает evaluator."""
        if not hasattr(self, "item_base_"):
            raise RuntimeError("Сначала вызовите fit")
        users = np.atleast_1d(np.asarray(user_ids, dtype=np.int64))
        if users.ndim != 1 or (users < 0).any() or (users >= self.n_users_).any():
            raise ValueError("user_ids должны быть одномерными индексами train-пользователей")
        return (
            self.linear_[users, None]
            + self.item_base_[None, :]
            + self.factors_[users] @ self.item_factor_sum_.T
        )

    def predict_pairs(self, user_ids, item_ids):
        """Оценки отдельных пар; используется также для проверки кеша."""
        users = np.atleast_1d(np.asarray(user_ids, dtype=np.int64))
        items = np.atleast_1d(np.asarray(item_ids, dtype=np.int64))
        if len(users) != len(items):
            raise ValueError("Нужны одинаковые количества пользователей и товаров")
        batch = self._make_batch(users, items, self.group_features_, self.n_users_)
        return _fm_logits(batch, self.linear_, self.factors_, self.bias_)

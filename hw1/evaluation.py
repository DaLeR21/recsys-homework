"""Единый протокол top-K для всех моделей и парный bootstrap по пользователям."""

import numpy as np
import pandas as pd
from scipy import sparse


def _integer_vector(values, name):
    """Не допускаю незаметного округления ID при преобразовании типов."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} должен быть одномерным массивом")
    if array.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} должен содержать целочисленные ID")
    return array.astype(np.int64, copy=False)


def evaluate(model, known, users, relevant, k=10, batch_size=128):
    """Считаю качество на всём каталоге за исключением известной истории.

    Parameters
    ----------
    model : объект с методом score(user_ids)
        Возвращает матрицу оценок размера [batch, n_items].
    known : scipy.sparse.csr_matrix
        Известные покупки; её столбцы задают общий каталог кандидатов.
    users : одномерный массив целочисленных ID
        Пользователи оценки в строго возрастающем порядке.
    relevant : последовательность одномерных массивов
        Релевантные новые товары для соответствующих users. Повторения
        одного товара объединяю: релевантность в этой работе бинарная.
    k : int
        Длина рекомендаций. В основном эксперименте равна 10.

    Returns
    -------
    metrics, per_user, recommendations
        Средние NDCG@K, Recall@K, Precision@K и общее Coverage@K;
        DataFrame с user, ndcg, recall, precision; массив ID [users, K].
        При равных оценках выше ставлю товар с меньшим ID.
    """
    if int(k) != k or k < 1 or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("k и batch_size должны быть целыми положительными числами")
    k, batch_size = int(k), int(batch_size)
    known = sparse.csr_matrix(known, copy=True)
    known.sum_duplicates()
    known.eliminate_zeros()
    known.sort_indices()
    if np.any(~np.isfinite(known.data)) or np.any(known.data < 0):
        raise ValueError("known должен содержать конечные неотрицательные значения")
    n_users, n_items = known.shape
    users = _integer_vector(users, "users")
    if len(users) == 0:
        raise ValueError("Для оценки нужен хотя бы один пользователь")
    if np.any(users < 0) or np.any(users >= n_users):
        raise ValueError("В users есть ID за пределами матрицы known")
    if np.any(np.diff(users) <= 0):
        raise ValueError("users должен содержать уникальные ID в возрастающем порядке")
    if len(relevant) != len(users):
        raise ValueError("relevant должен содержать один массив для каждого пользователя")
    n_unseen = n_items - np.diff(known.indptr)[users]
    if np.any(n_unseen < k):
        bad_user = int(users[np.flatnonzero(n_unseen < k)[0]])
        raise ValueError(f"У пользователя {bad_user} меньше {k} неизвестных товаров")

    relevant_sets = []
    for position, user in enumerate(users):
        items = np.unique(_integer_vector(relevant[position], f"relevant[{position}]"))
        if len(items) == 0:
            raise ValueError(f"У пользователя {user} нет релевантных товаров для оценки")
        if np.any(items < 0) or np.any(items >= n_items):
            raise ValueError(f"Релевантный товар пользователя {user} отсутствует в каталоге")
        history = known.indices[known.indptr[user] : known.indptr[user + 1]]
        if np.intersect1d(history, items, assume_unique=True).size:
            raise ValueError(f"В relevance пользователя {user} попали уже известные товары")
        relevant_sets.append(items)

    recommendations = np.empty((len(users), k), dtype=np.int64)
    for start in range(0, len(users), batch_size):
        stop = min(start + batch_size, len(users))
        batch = users[start:stop]
        scores = np.array(model.score(batch), dtype=np.float64, copy=True)
        if scores.shape != (len(batch), n_items):
            raise ValueError(
                f"score вернул размер {scores.shape}, ожидался {(len(batch), n_items)}"
            )
        # Проверка идёт до маски: -inf ниже появляется только от исключения истории.
        if not np.all(np.isfinite(scores)):
            raise ValueError("score содержит NaN или бесконечные значения")
        for row, user in enumerate(batch):
            history = known.indices[known.indptr[user] : known.indptr[user + 1]]
            scores[row, history] = -np.inf
        # Столбцы изначально идут по ID; stable гарантирует правило для равных score.
        ranked = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        for row, user in enumerate(batch):
            history = known.indices[known.indptr[user] : known.indptr[user + 1]]
            if np.intersect1d(ranked[row], history, assume_unique=True).size:
                raise RuntimeError("В рекомендации попал уже известный товар")
        recommendations[start:stop] = ranked

    discounts = 1.0 / np.log2(np.arange(k) + 2.0)
    ideal_cumulative = np.cumsum(discounts)
    ndcg, recall, precision = [], [], []
    for ranked, truth in zip(recommendations, relevant_sets):
        hits = np.isin(ranked, truth, assume_unique=True)
        n_hits = int(hits.sum())
        dcg = float(np.dot(hits, discounts))
        ideal_dcg = float(ideal_cumulative[min(k, len(truth)) - 1])
        ndcg.append(dcg / ideal_dcg)
        recall.append(n_hits / len(truth))
        precision.append(n_hits / k)

    per_user = pd.DataFrame(
        {"user": users, "ndcg": ndcg, "recall": recall, "precision": precision}
    )
    metrics = {
        f"NDCG@{k}": float(per_user["ndcg"].mean()),
        f"Recall@{k}": float(per_user["recall"].mean()),
        f"Precision@{k}": float(per_user["precision"].mean()),
        f"Coverage@{k}": float(np.unique(recommendations).size / n_items),
    }
    return metrics, per_user, recommendations


def bootstrap_difference(first, second, metric="ndcg", n_boot=1000, seed=42):
    """95% percentile CI для среднего first - second по тем же пользователям.

    В каждой итерации выбираю пользователей с возвращением и усредняю
    парные разности. Модели при этом заново не обучаю. Интервал описывает
    вариацию по пользователям на данном split, а не по всем возможным данным.
    """
    if int(n_boot) != n_boot or n_boot < 1:
        raise ValueError("n_boot должен быть целым положительным числом")
    required = {"user", metric}
    if not required.issubset(first.columns) or not required.issubset(second.columns):
        raise ValueError(f"Оба DataFrame должны содержать столбцы user и {metric}")
    if len(first) == 0 or len(first) != len(second):
        raise ValueError("Нужны непустые результаты для одного набора пользователей")
    first_users = _integer_vector(first["user"].to_numpy(), "first.user")
    second_users = _integer_vector(second["user"].to_numpy(), "second.user")
    if not np.array_equal(first_users, second_users) or len(np.unique(first_users)) != len(first_users):
        raise ValueError("Пользователи и их порядок должны совпадать, ID не должны повторяться")
    difference = first[metric].to_numpy(dtype=float) - second[metric].to_numpy(dtype=float)
    if not np.all(np.isfinite(difference)):
        raise ValueError("Метрика должна содержать конечные числовые значения")
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_boot), dtype=float)
    # Цикл позволяет не хранить большую матрицу всех bootstrap-индексов.
    for iteration in range(int(n_boot)):
        indices = rng.integers(0, len(difference), size=len(difference))
        means[iteration] = difference[indices].mean()
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean_delta": float(difference.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }

"""Загрузка, очистка и подготовка признаков только по известной истории."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse


SOURCE_URL = "https://archive.ics.uci.edu/dataset/352/online+retail"
DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/352/online%2Bretail.zip"
ARCHIVE_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
VALIDATION_START = pd.Timestamp("2011-09-01")
TEST_START = pd.Timestamp("2011-11-01")


def load_raw(cache_dir=".cache"):
    """Скачиваю официальный архив. Исходные данные не входят в репозиторий."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "online_retail.zip"
    if not archive.exists():
        request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "recsys-homework/1.0"})
        temporary = archive.with_suffix(".part")
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
        temporary.replace(archive)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    if checksum != ARCHIVE_SHA256:
        raise ValueError("SHA256 архива отличается от использованного в работе. Проверьте версию данных.")
    # Читаю только ожидаемый файл, без извлечения неизвестных путей из ZIP.
    with zipfile.ZipFile(archive) as container:
        with container.open("Online Retail.xlsx") as excel:
            return pd.read_excel(excel, engine="openpyxl")


def clean_data(raw):
    """Фиксированные правила качества, без отбора по будущей популярности."""
    data = raw.copy()
    steps = [{"step": "Исходные строки", "remaining": len(data), "removed": 0}]

    def keep(mask, name):
        nonlocal data
        before = len(data)
        data = data.loc[mask].copy()
        steps.append({"step": name, "remaining": len(data), "removed": before - len(data)})

    keep(~data.duplicated(), "Убраны полные дубликаты")
    keep(data["CustomerID"].notna(), "Есть идентификатор покупателя")
    keep(data["Description"].notna() & data["InvoiceDate"].notna(), "Есть описание и время")
    data["StockCode"] = data["StockCode"].astype(str).str.strip().str.upper()
    data["InvoiceNo"] = data["InvoiceNo"].astype(str).str.strip().str.upper()
    keep(~data["InvoiceNo"].str.startswith("C"), "Убраны отмены")
    keep((data["Quantity"] > 0) & (data["UnitPrice"] > 0), "Количество и цена положительные")
    ordinary_product = data["StockCode"].str.fullmatch(r"\d{5}[A-Z]*")
    excluded_codes = sorted(data.loc[~ordinary_product, "StockCode"].unique().tolist())
    keep(ordinary_product, "Убраны служебные коды товаров")
    data["CustomerID"] = data["CustomerID"].astype(np.int64)
    data["Description"] = data["Description"].str.strip().str.upper()
    data = data.sort_values(["InvoiceDate", "InvoiceNo", "StockCode"], kind="stable").reset_index(drop=True)
    assert 100_000 <= len(data) <= 2_000_000
    assert data["CustomerID"].nunique() >= 1_000
    assert data["StockCode"].nunique() >= 1_000
    return data, pd.DataFrame(steps), excluded_codes


def time_split(data):
    """Календарные границы выбраны до подбора; один timestamp не делится."""
    train = data.loc[data.InvoiceDate < VALIDATION_START].copy()
    validation = data.loc[(data.InvoiceDate >= VALIDATION_START) & (data.InvoiceDate < TEST_START)].copy()
    test = data.loc[data.InvoiceDate >= TEST_START].copy()
    assert train.InvoiceDate.max() < validation.InvoiceDate.min()
    assert validation.InvoiceDate.max() < test.InvoiceDate.min()
    assert len(train) + len(validation) + len(test) == len(data)
    return train, validation, test


@dataclass
class TrainingData:
    counts: sparse.csr_matrix
    targets: sparse.csr_matrix
    user_ids: np.ndarray
    item_ids: np.ndarray
    item_features: sparse.csr_matrix
    item_metadata: pd.DataFrame
    feature_names: list
    cutoff: pd.Timestamp
    target_summary: pd.DataFrame


def build_item_features(history, item_ids, max_tokens=500, min_df=5):
    """Токены описания и ценовая группа. Все статистики берутся из history."""
    latest = history.sort_values("InvoiceDate", kind="stable").drop_duplicates("StockCode", keep="last")
    metadata = latest.set_index("StockCode")[["Description"]].reindex(item_ids).copy()
    metadata["median_price"] = history.groupby("StockCode")["UnitPrice"].median().reindex(item_ids)
    stopwords = {"OF", "AND", "THE", "WITH", "FOR", "IN", "TO", "ON", "AS", "AT", "BY", "CM", "PCS"}
    tokens = [sorted(set(re.findall(r"[A-Z]{2,}", str(text))) - stopwords) for text in metadata.Description]
    frequency = Counter(word for row in tokens for word in row)
    vocabulary = sorted((word for word, count in frequency.items() if count >= min_df),
                        key=lambda word: (-frequency[word], word))[:max_tokens]
    token_to_index = {word: i for i, word in enumerate(vocabulary)}
    price_edges = np.quantile(metadata.median_price.to_numpy(), [0.25, 0.50, 0.75])
    price_bucket = np.searchsorted(price_edges, metadata.median_price.to_numpy(), side="right")
    rows, cols, values = [], [], []
    for i, row in enumerate(tokens):
        selected = [token_to_index[word] for word in row if word in token_to_index]
        if selected:
            rows.extend([i] * len(selected))
            cols.extend(selected)
            values.extend([1.0 / np.sqrt(len(selected))] * len(selected))
        rows.append(i)
        cols.append(len(vocabulary) + int(price_bucket[i]))
        values.append(1.0)
    features = sparse.csr_matrix((np.asarray(values, dtype=np.float32), (rows, cols)),
                                 shape=(len(item_ids), len(vocabulary) + 4))
    metadata["price_bucket"] = price_bucket
    metadata["tokens_used"] = [sum(word in token_to_index for word in row) for row in tokens]
    metadata.attrs["price_edges"] = price_edges.tolist()
    names = ["word:" + word for word in vocabulary] + [f"price:{i}" for i in range(4)]
    return features, metadata, names


def build_training(history, cutoff):
    """Матрицы покупок и таргетов используют только события до cutoff."""
    cutoff = pd.Timestamp(cutoff)
    if not (history.InvoiceDate < cutoff).all():
        raise ValueError("В обучающую историю попали события после cutoff")
    user_ids = np.sort(history.CustomerID.unique())
    item_ids = np.sort(history.StockCode.unique())
    user_map = {value: i for i, value in enumerate(user_ids)}
    item_map = {value: i for i, value in enumerate(item_ids)}
    pairs = history.groupby(["CustomerID", "StockCode"], sort=True).agg(
        n_orders=("InvoiceNo", "nunique"), last_purchase=("InvoiceDate", "max")
    ).reset_index()
    row = pairs.CustomerID.map(user_map).to_numpy()
    col = pairs.StockCode.map(item_map).to_numpy()
    counts = sparse.csr_matrix((pairs.n_orders.to_numpy(dtype=float), (row, col)),
                               shape=(len(user_ids), len(item_ids)))
    age_days = (cutoff - pairs.last_purchase).dt.total_seconds().to_numpy() / 86400
    preferences = 0.5 + 0.3 * (1 - np.exp(-pairs.n_orders.to_numpy() / 2)) + 0.2 * np.exp(-age_days / 90)
    targets = sparse.csr_matrix((preferences, (row, col)), shape=counts.shape)
    assert np.array_equal(counts.indptr, targets.indptr)
    assert np.array_equal(counts.indices, targets.indices)
    features, metadata, names = build_item_features(history, item_ids)
    target_summary = pd.DataFrame({"orders": pairs.n_orders.to_numpy(), "age_days": age_days,
                                   "custom_target": preferences}).describe()
    return TrainingData(counts, targets, user_ids, item_ids, features, metadata, names,
                        cutoff, target_summary)


def build_evaluation(holdout, training, k=10):
    """Релевантно то, что пользователь купил впервые среди доступных товаров."""
    user_map = {value: i for i, value in enumerate(training.user_ids)}
    item_map = {value: i for i, value in enumerate(training.item_ids)}
    frame = holdout.copy()
    counters = [{"filter": "Все строки периода", "events": len(frame)}]
    warm_users = frame.CustomerID.isin(user_map)
    counters.append({"filter": "Исключено строк с новым пользователем", "events": int((~warm_users).sum())})
    frame = frame.loc[warm_users].copy()
    warm_items = frame.StockCode.isin(item_map)
    counters.append({"filter": "Исключено строк с новым товаром после фильтра пользователей",
                     "events": int((~warm_items).sum())})
    frame = frame.loc[warm_items].copy()
    frame["u"] = frame.CustomerID.map(user_map).astype(int)
    frame["i"] = frame.StockCode.map(item_map).astype(int)
    old_pair = np.asarray(training.counts[frame.u.to_numpy(), frame.i.to_numpy()]).ravel() > 0
    counters.append({"filter": "Исключено строк с ранее купленным товаром", "events": int(old_pair.sum())})
    frame = frame.loc[~old_pair]
    counters.append({"filter": "Осталось строк с новыми релевантными товарами", "events": len(frame)})
    grouped = frame.groupby("u")["i"].apply(lambda ids: np.sort(ids.unique()))
    users = grouped.index.to_numpy(dtype=np.int64)
    candidates_per_user = training.counts.shape[1] - np.diff(training.counts.indptr)[users]
    enough = candidates_per_user >= k
    counters.append({"filter": "Исключено пользователей с менее K кандидатами", "events": int((~enough).sum())})
    users = users[enough]
    relevant = [grouped.loc[u] for u in users]
    counters.append({"filter": "Пользователей в оценке", "events": len(users)})
    counters.append({"filter": "Уникальных релевантных пар", "events": sum(map(len, relevant))})
    if not len(users):
        raise ValueError("Нет пользователей для оценки")
    return users, relevant, pd.DataFrame(counters)
